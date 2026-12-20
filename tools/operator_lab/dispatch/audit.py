"""Offline auditor verifying manifests, raw sample recomputation, and exported tables."""

from __future__ import annotations

import importlib.util
from pathlib import Path
from typing import Any

from evidence import digest

from ..artifacts import check_version_header, load_json, load_jsonl, policy_sha256, verify_manifest
from ..contracts import BASELINE_VARIANT_ID, require_finite_payload
from ..stats import evaluate_case_variant, load_and_validate_batch_samples
from .selector import select_discovery, verify_heldout


def _collect_stage_evals(
    plan: dict[str, Any],
    root: Path,
    stage: str,
) -> tuple[dict[tuple[str, str], dict[str, Any]], dict[str, dict[str, Any]], str]:
    batches_dir = root / "batches"
    if not batches_dir.is_dir():
        return {}, {}, ""
    matched_samples: list[dict[str, Any]] = []
    batch_digests: dict[str, str] = {}
    for bdir in sorted(p for p in batches_dir.iterdir() if p.is_dir()):
        manifest, samples = load_and_validate_batch_samples(bdir)
        meta = manifest.get("batch") or {}
        if meta.get("stage") == stage or any(s["stage"] == stage for s in samples):
            stage_samples = [s for s in samples if s["stage"] == stage]
            if not stage_samples:
                continue
            matched_samples.extend(stage_samples)
            batch_digests[bdir.name] = digest(bdir / "manifest.json")
    if not matched_samples:
        return {}, {}, ""

    aa_by_case: dict[str, list[dict[str, Any]]] = {}
    var_by_key: dict[tuple[str, str], list[dict[str, Any]]] = {}
    fb_by_case: dict[str, list[dict[str, Any]]] = {}
    for s in matched_samples:
        cid = s["case_id"]
        vid = s["variant_id"]
        if vid == "__aa__":
            aa_by_case.setdefault(cid, []).append(s)
        elif vid == BASELINE_VARIANT_ID:
            fb_by_case.setdefault(cid, []).append(s)
        else:
            var_by_key.setdefault((cid, vid), []).append(s)

    thresholds = plan.get("thresholds") or {}
    min_rounds = int(thresholds.get("min_rounds", 8))
    min_noise_floor = float(thresholds.get("min_noise_floor", 0.01))
    min_abs_saved_us = float(thresholds.get("min_abs_saved_us", 0.0))

    evals: dict[tuple[str, str], dict[str, Any]] = {}
    for (cid, vid), rows in sorted(var_by_key.items()):
        evals[(cid, vid)] = evaluate_case_variant(
            rows,
            aa_by_case.get(cid, []),
            variant_id=vid,
            min_rounds=min_rounds,
            min_noise_floor=min_noise_floor,
            min_abs_saved_us=min_abs_saved_us,
        )

    fallback_summary: dict[str, dict[str, Any]] = {}
    for cid, rows in sorted(fb_by_case.items()):
        by_pair: dict[int, dict[int, dict[str, float]]] = {}
        for r in rows:
            if r.get("elapsed_us") is None:
                continue
            by_pair.setdefault(int(r["pair_id"]), {}).setdefault(int(r["rank"]), {})[str(r["arm"])] = (
                float(r["elapsed_us"]) / int(r["repeats"])
            )
        ref_vals, fb_vals = [], []
        for pid in sorted(by_pair):
            ranks = by_pair[pid]
            if set(ranks.keys()) == {0, 1}:
                r0, r1 = ranks[0], ranks[1]
                if "baseline" in r0 and "baseline" in r1 and "fallback" in r0 and "fallback" in r1:
                    ref_vals.append(max(r0["baseline"], r1["baseline"]))
                    fb_vals.append(max(r0["fallback"], r1["fallback"]))
        if ref_vals and fb_vals:
            import statistics

            fallback_summary[cid] = {
                "median_ref_us": float(statistics.median(ref_vals)),
                "median_fallback_us": float(statistics.median(fb_vals)),
            }

    from hub_records import canonical_sha256

    return evals, fallback_summary, canonical_sha256(batch_digests)


def load_policy_table_module(path: Path) -> Any:
    spec = importlib.util.spec_from_file_location("operator_lab_exported_policy", path)
    if spec is None or spec.loader is None:
        raise ValueError(f"无法加载策略表模块: {path}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def audit_experiment(root: Path, *, require_experiment_eligible: bool = False) -> dict[str, Any]:
    """Verify full chain integrity from raw samples through policy and exported table."""
    root = root.resolve()
    root_manifest = verify_manifest(root)
    plan = load_json(root / "plan.json")
    check_version_header(plan)
    workloads = load_jsonl(root / "workloads.jsonl")

    # Verify selection.json matches recomputed discovery.
    selection = load_json(root / "selection.json")
    check_version_header(selection)
    disc_evals, _, disc_digest = _collect_stage_evals(plan, root, "discovery")
    expected_sel = select_discovery(plan, workloads, disc_evals, discovery_digest=disc_digest)
    if require_finite_payload(selection) != require_finite_payload(expected_sel):
        raise ValueError("selection.json 与原始发现集样本复算结果不一致")

    # Verify policy.json and policy.sha256 match recomputed held-out verification.
    policy = load_json(root / "policy.json")
    check_version_header(policy)
    saved_sha = (root / "policy.sha256").read_text(encoding="utf-8").strip()
    computed_sha = policy_sha256(policy)
    if saved_sha != computed_sha or policy.get("policy_sha256") != computed_sha:
        raise ValueError("policy.sha256 与规范化 policy.json 摘要不一致")

    held_evals, fb_map, held_digest = _collect_stage_evals(plan, root, "heldout")
    if not held_digest:
        raise ValueError("缺少 heldout 留出复核批次")
    expected_policy, _ = verify_heldout(
        plan,
        workloads,
        expected_sel,
        held_evals,
        heldout_digest=held_digest,
        planned_fallback_evals=fb_map,
    )
    expected_policy["policy_sha256"] = policy_sha256(expected_policy)
    if require_finite_payload(policy) != require_finite_payload(expected_policy):
        raise ValueError("policy.json 与原始发现/留出样本复算结果不一致")

    # Validate route keys and known variants.
    known_variants = set(policy["variants"])
    for rk, route in policy["routes"].items():
        if route["selected_variant"] not in known_variants:
            raise ValueError(f"策略键 {rk} 引用了未知实现 {route['selected_variant']!r}")

    if require_experiment_eligible:
        if policy.get("fixture_only") is True:
            raise ValueError("fixture_only 测试夹具不能导出为实验策略")
        if policy.get("source_kind") != "observed":
            raise ValueError("仅允许基于真实 observed 来源导出实验策略")
        if policy.get("global_blocked"):
            raise ValueError("存在未解决的数值或状态错误，禁止导出实验策略")

    # If exported table exists, verify binding & key-by-key equivalence.
    export_checked = False
    binding_path = root / "exports" / "binding.json"
    table_path = root / "exports" / "policy_table.py"
    if binding_path.is_file() or table_path.is_file():
        if not (binding_path.is_file() and table_path.is_file()):
            raise ValueError("exports/ 产物不完整")
        binding = load_json(binding_path)
        if binding.get("policy_sha256") != computed_sha:
            raise ValueError("exports/binding.json 的 policy_sha256 不匹配")
        if binding.get("root_manifest_sha256") != digest(root / "manifest.json"):
            raise ValueError("exports/binding.json 的 root_manifest_sha256 不匹配")
        if binding.get("policy_table_sha256") != digest(table_path):
            raise ValueError("exports/policy_table.py 已被篡改")
        mod = load_policy_table_module(table_path)
        if getattr(mod, "POLICY_SHA256", None) != computed_sha:
            raise ValueError("导出模块的 POLICY_SHA256 与 policy.json 不一致")
        if require_experiment_eligible and getattr(mod, "TEST_ONLY", True):
            raise ValueError("TEST_ONLY 策略模块不能被实际引擎实验加载")
        for rk, route in policy["routes"].items():
            got = mod.select_variant(rk)
            if got != route["selected_variant"]:
                raise ValueError(f"导出策略表在键 {rk} 不一致: got={got!r}, expected={route['selected_variant']!r}")
        if mod.select_variant("__unknown_route_key__") != BASELINE_VARIANT_ID:
            raise ValueError("导出策略表对未知键未回退 baseline")
        export_checked = True

    return {
        "status": "ok",
        "policy_sha256": computed_sha,
        "root_manifest_sha256": digest(root / "manifest.json"),
        "route_count": len(policy["routes"]),
        "verified_files": len(root_manifest["files"]),
        "export_checked": export_checked,
    }
