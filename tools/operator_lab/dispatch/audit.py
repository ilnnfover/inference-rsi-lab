"""Offline read-only auditor verifying manifests, provenance, recomputation, and exported tables."""

from __future__ import annotations

import importlib.util
from pathlib import Path
from typing import Any

from evidence import digest
from hub_records import canonical_sha256

from ..artifacts import (
    check_version_header,
    load_json,
    load_jsonl,
    policy_sha256,
    verify_manifest,
)
from ..batches import verify_batch_inputs
from ..contracts import BASELINE_VARIANT_ID, require_finite_payload
from ..probe_records import numerical_diagnostic, probe_rounds, unverified_cases
from ..replay_inputs import load_batch_inputs
from ..stats import (
    evaluate_case_variant,
    evaluate_fallback_samples,
    load_and_validate_batch_samples,
)
from .render import build_table_source
from .selector import select_discovery, verify_heldout


def verify_experiment_provenance(
    plan: dict[str, Any],
    workloads: list[dict[str, Any]],
    batch_manifests: list[dict[str, Any]],
    *,
    require_experiment_eligible: bool = False,
) -> list[str]:
    """Cross-validate provenance across plan, workloads, and batch manifests."""
    errors: list[str] = []
    plan_fixture = bool(plan.get("fixture_only", False))
    plan_source = plan.get("source_kind", "unknown")
    plan_profile_shas = {
        str(p["inputs_sha256"]) for p in (plan.get("profiles") or []) if isinstance(p, dict) and p.get("inputs_sha256")
    }

    for wl in workloads:
        w_src = wl.get("source_kind", "unknown")
        if plan_source == "observed" and w_src != "observed":
            errors.append(f"workload_source_mismatch:{wl.get('case_id')}:{w_src}")
        if not plan_fixture and w_src == "synthetic":
            errors.append(f"synthetic_workload_in_non_fixture:{wl.get('case_id')}")
        if w_src == "observed" or (not plan_fixture and plan_source == "observed"):
            occ_shas = {
                str(o["inputs_sha256"])
                for o in (wl.get("occurrences") or [])
                if isinstance(o, dict) and o.get("inputs_sha256")
            }
            if not occ_shas:
                errors.append(f"missing_workload_sources:{wl.get('case_id')}")
            elif not plan_profile_shas or not occ_shas.issubset(plan_profile_shas):
                errors.append(f"workload_source_not_in_plan_profiles:{wl.get('case_id')}")

    for bm in batch_manifests:
        meta = bm.get("batch") or {}
        if not plan_fixture and meta.get("fixture_only") is True:
            errors.append(f"fixture_batch_in_non_fixture:{meta.get('batch_id', 'unknown')}")

    if require_experiment_eligible:
        if plan_fixture:
            errors.append("fixture_only_plan")
        if plan_source != "observed":
            errors.append(f"plan_source_not_observed:{plan_source}")
        profiles = plan.get("profiles") or []
        if not isinstance(profiles, list) or not profiles:
            errors.append("missing_observed_profiles")
        else:
            for p in profiles:
                if not isinstance(p, dict) or not p.get("inputs_sha256"):
                    errors.append("invalid_profile_provenance")
        for wl in workloads:
            if wl.get("source_kind") != "observed":
                errors.append(f"workload_not_observed:{wl.get('case_id')}")
            origins = wl.get("field_origins") or {}
            required = {"op_rows", "logical_tokens"} | set(origins)
            required.update(k for k in wl if k.endswith("_stride") or k in {"stride", "runtime_mode", "graph_key"})
            for name in sorted(required):
                if origins.get(name) != "observed":
                    errors.append(f"field_not_observed:{wl.get('case_id')}:{name}")
        for bm in batch_manifests:
            meta = bm.get("batch") or {}
            if meta.get("fixture_only") is not False:
                errors.append(f"batch_not_verified_non_fixture:{meta.get('batch_id', 'unknown')}")
    return sorted(set(errors))


def verify_heldout_bindings(
    root: Path,
    plan: dict[str, Any],
    held_manifests: list[dict[str, Any]],
    *,
    selection_sha: str,
    expected_discovery_digest: str,
) -> None:
    """Verify held-out batches bind the frozen selection_sha256 and discovery_digest."""
    is_fixture = bool(plan.get("fixture_only", False))
    for bm in held_manifests:
        meta = bm.get("batch") or {}
        bid = meta.get("batch_id", "unknown")
        sel_bind = meta.get("selection_sha256")
        disc_bind = meta.get("discovery_digest")
        batch_is_fixture = meta.get("fixture_only") is True
        if not is_fixture and not batch_is_fixture:
            if not sel_bind or not disc_bind:
                raise ValueError(f"非夹具 heldout 批次 {bid} 缺少 selection_sha256 或 discovery_digest 绑定")
        if sel_bind is not None and sel_bind != selection_sha:
            raise ValueError(f"heldout 批次 {bid} 绑定的 selection_sha256 与当前 selection.json 不一致")
        if disc_bind is not None and disc_bind != expected_discovery_digest:
            raise ValueError(f"heldout 批次 {bid} 绑定的 discovery_digest 与当前发现集不一致")
        bp_path = root / "batches" / str(bid) / "batch_plan.json"
        if bp_path.is_file():
            bp = load_json(bp_path)
            bp_sel = bp.get("selection_sha256")
            bp_disc = bp.get("discovery_digest")
            if not is_fixture and not batch_is_fixture and (not bp_sel or not bp_disc):
                raise ValueError(f"非夹具 heldout 批次计划 {bid} 缺少 selection_sha256 或 discovery_digest 绑定")
            if bp_sel is not None and bp_sel != selection_sha:
                raise ValueError(f"heldout 批次计划 {bid} 的 selection_sha256 与当前 selection.json 不一致")
            if bp_disc is not None and bp_disc != expected_discovery_digest:
                raise ValueError(f"heldout 批次计划 {bid} 的 discovery_digest 与当前发现集不一致")


def _expected_sources_map(workloads: list[dict[str, Any]], plan: dict[str, Any]) -> dict[str, set[str] | None]:
    profile_shas = {
        str(p["inputs_sha256"]) for p in (plan.get("profiles") or []) if isinstance(p, dict) and p.get("inputs_sha256")
    }
    out: dict[str, set[str] | None] = {}
    for w in workloads:
        occ = w.get("occurrences") or []
        shas = {str(o["inputs_sha256"]) for o in occ if isinstance(o, dict) and o.get("inputs_sha256")}
        if profile_shas:
            if shas:
                out[w["case_id"]] = shas if shas.issubset(profile_shas) else set()
            elif w.get("source_kind") == "observed":
                out[w["case_id"]] = set()
            else:
                out[w["case_id"]] = profile_shas
        elif shas:
            out[w["case_id"]] = shas
        else:
            out[w["case_id"]] = set() if w.get("source_kind") == "observed" else None
    return out


def batch_evidence_paths(manifests: list[dict[str, Any]]) -> set[str]:
    """Root manifests must bind the same inputs as the replayed batches."""
    return {
        f"batches/{m['batch']['batch_id']}/{rel}"
        for m in manifests
        for rel in ("manifest.json", *m["files"])
    }


def _collect_stage_evals(
    plan: dict[str, Any],
    workloads: list[dict[str, Any]],
    root: Path,
    stage: str,
) -> tuple[dict[tuple[str, str], dict[str, Any]], dict[str, dict[str, Any]], str, list[dict[str, Any]]]:
    batches_dir = root / "batches"
    if not batches_dir.is_dir():
        return {}, {}, "", []
    matched_samples: list[dict[str, Any]] = []
    batch_digests: dict[str, str] = {}
    batch_manifests: list[dict[str, Any]] = []
    for bdir in sorted(p for p in batches_dir.iterdir() if p.is_dir()):
        manifest, samples = load_and_validate_batch_samples(bdir)
        verify_batch_inputs(bdir, manifest, samples, plan, workloads)
        if manifest["batch"]["stage"] == stage and samples:
            matched_samples.extend(samples)
            batch_digests[bdir.name] = digest(bdir / "manifest.json")
            batch_manifests.append(manifest)
    if not matched_samples:
        return {}, {}, "", []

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
        # Keep explicit control-arm failures in the stage evaluations even
        # when noise or fallback metrics cannot be computed.
        if vid not in ("__aa__", BASELINE_VARIANT_ID) or s.get("numerical_status") != "ok":
            var_by_key.setdefault((cid, vid), []).append(s)

    thresholds = plan.get("thresholds") or {}
    min_rounds = int(thresholds.get("min_rounds", 8))
    min_noise_floor = float(thresholds.get("min_noise_floor", 0.01))
    min_abs_saved_us = float(thresholds.get("min_abs_saved_us", 0.0))
    exp_sources = _expected_sources_map(workloads, plan)

    evals: dict[tuple[str, str], dict[str, Any]] = {}
    for (cid, vid), rows in sorted(var_by_key.items()):
        evals[(cid, vid)] = evaluate_case_variant(
            rows,
            aa_by_case.get(cid, []),
            variant_id=vid,
            min_rounds=min_rounds,
            min_noise_floor=min_noise_floor,
            min_abs_saved_us=min_abs_saved_us,
            expected_sources=exp_sources.get(cid),
        )

    fallback_summary: dict[str, dict[str, Any]] = {}
    for cid, rows in sorted(fb_by_case.items()):
        fb = evaluate_fallback_samples(rows, min_rounds=min_rounds, expected_sources=exp_sources.get(cid))
        if fb is not None:
            fallback_summary[cid] = fb

    return evals, fallback_summary, canonical_sha256(batch_digests), batch_manifests


def load_policy_table_module(path: Path) -> Any:
    """Test helper ONLY. Never called by audit_experiment."""
    spec = importlib.util.spec_from_file_location("operator_lab_exported_policy", path)
    if spec is None or spec.loader is None:
        raise ValueError(f"无法加载策略表模块: {path}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def audit_experiment(root: Path, *, require_experiment_eligible: bool = False) -> dict[str, Any]:
    """Read-only full-chain audit without executing any Python file from the target dir."""
    root = root.resolve()
    root_manifest = verify_manifest(root)
    plan, workloads = load_batch_inputs(root)

    selection = load_json(root / "selection.json")
    check_version_header(selection)
    disc_evals, _, disc_digest, disc_manifests = _collect_stage_evals(plan, workloads, root, "discovery")
    expected_sel = select_discovery(plan, workloads, disc_evals, discovery_digest=disc_digest)
    if require_finite_payload(selection) != require_finite_payload(expected_sel):
        raise ValueError("selection.json 与原始发现集样本复算结果不一致")

    policy = load_json(root / "policy.json")
    check_version_header(policy)
    saved_sha = (root / "policy.sha256").read_text(encoding="utf-8").strip()
    computed_sha = policy_sha256(policy)
    if saved_sha != computed_sha or policy.get("policy_sha256") != computed_sha:
        raise ValueError("policy.sha256 与规范化 policy.json 摘要不一致")

    held_evals, fb_map, held_digest, held_manifests = _collect_stage_evals(plan, workloads, root, "heldout")
    if not held_digest:
        raise ValueError("缺少 heldout 留出复核批次")

    verify_heldout_bindings(
        root,
        plan,
        held_manifests,
        selection_sha=digest(root / "selection.json"),
        expected_discovery_digest=disc_digest,
    )
    all_manifests = disc_manifests + held_manifests
    required_files = {"plan.json", "workloads.jsonl", "selection.json", "policy.json", "policy.sha256"}
    missing = (required_files | batch_evidence_paths(all_manifests)) - root_manifest["files"].keys()
    if missing:
        raise ValueError(f"根清单未覆盖证据: {', '.join(sorted(missing))}")
    prov_errors = verify_experiment_provenance(
        plan, workloads, all_manifests, require_experiment_eligible=require_experiment_eligible
    )
    prov_conflict = bool(
        verify_experiment_provenance(plan, workloads, all_manifests, require_experiment_eligible=False)
    )
    if require_experiment_eligible and prov_errors:
        raise ValueError(f"实验导出资格校验失败: {', '.join(prov_errors)}")

    expected_policy, _ = verify_heldout(
        plan,
        workloads,
        expected_sel,
        held_evals,
        heldout_digest=held_digest,
        planned_fallback_evals=fb_map,
        provenance_conflict=prov_conflict,
    )
    expected_policy["policy_sha256"] = policy_sha256(expected_policy)
    if require_finite_payload(policy) != require_finite_payload(expected_policy):
        raise ValueError("policy.json 与原始发现/留出样本复算结果不一致")

    known_variants = set(policy["variants"])
    for rk, route in policy["routes"].items():
        if route["selected_variant"] not in known_variants:
            raise ValueError(f"策略键 {rk} 引用了未知实现 {route['selected_variant']!r}")

    if require_experiment_eligible:
        _check_probe_safety(root, plan, workloads, selection, policy, (disc_evals, held_evals))

    # Read-only verification of exports/policy_table.py by deterministic regeneration (NEVER exec_module!).
    export_checked = False
    binding_path = root / "exports" / "binding.json"
    table_path = root / "exports" / "policy_table.py"
    if binding_path.is_file() or table_path.is_file():
        if not (binding_path.is_file() and table_path.is_file()):
            raise ValueError("exports/ 产物不完整")
        if table_path.is_symlink() or binding_path.is_symlink():
            raise ValueError("exports/ 不接受符号链接")
        binding = load_json(binding_path)
        mode = binding.get("mode")
        if mode not in ("test-only", "experiment"):
            raise ValueError(f"exports/binding.json 包含非法 mode: {mode!r}")
        test_only = bool(mode == "test-only")
        if binding.get("test_only") is not test_only:
            raise ValueError("exports/binding.json 的 mode 与 test_only 矛盾")
        if binding.get("policy_sha256") != computed_sha:
            raise ValueError("exports/binding.json 的 policy_sha256 不匹配")
        if binding.get("root_manifest_sha256") != digest(root / "manifest.json"):
            raise ValueError("exports/binding.json 的 root_manifest_sha256 不匹配")
        if binding.get("policy_table_sha256") != digest(table_path):
            raise ValueError("exports/policy_table.py 已被篡改")
        if require_experiment_eligible and test_only:
            raise ValueError("TEST_ONLY 策略模块不能被实际引擎实验加载")
        expected_source = build_table_source(expected_policy, test_only=test_only)
        actual_source = table_path.read_text(encoding="utf-8")
        if actual_source != expected_source:
            raise ValueError("exports/policy_table.py 与确定性重渲染内容不一致")
        export_checked = True

    return {
        "status": "ok",
        "policy_sha256": computed_sha,
        "root_manifest_sha256": digest(root / "manifest.json"),
        "route_count": len(policy["routes"]),
        "verified_files": len(root_manifest["files"]),
        "export_checked": export_checked,
        "provenance_conflict": prov_conflict,
    }


def probe_parent_sha256(plan: dict, workloads: list[dict], selection: dict) -> str:
    """摘要绑定完整父计划、输入和仅由发现集复算出的冻结选择。"""
    return canonical_sha256({"plan": plan, "workloads": workloads, "selection": selection})


def _check_probe_safety(root, plan, workloads, selection, policy, stages):
    if policy.get("global_blocked"):
        raise ValueError("存在未解决的数值或状态错误，禁止导出实验策略")
    if plan["operator_id"] != "gdn_decode_preprocess":
        return
    if numerical_diagnostic(root) or unverified_cases(*stages):
        raise ValueError("GDN 数值或状态检查未通过，禁止导出实验策略")
    if any(not route["envelope_closed"] for route in policy["routes"].values()):
        raise ValueError("GDN 必测类缺证，禁止导出实验策略")
    parent = probe_parent_sha256(plan, workloads, selection)
    for child in probe_rounds(root):
        current = load_json(child / "plan.json")
        cases = load_jsonl(child / "workloads.jsonl")
        if current["probe"]["parent_sha256"] != parent or numerical_diagnostic(child):
            raise ValueError("补测父摘要冲突或存在数值反例，禁止导出")
        rows, _, sha, batches = _collect_stage_evals(current, cases, child, "discovery")
        frozen = select_discovery(current, cases, rows, discovery_digest=sha)
        if (
            len(batches) != 1
            or frozen.get("numerical_failures")
            or unverified_cases(rows)
            or frozen != load_json(child / "selection.json")
        ):
            raise ValueError("补测未完成、选择冲突或存在数值反例，禁止导出")
        parent = probe_parent_sha256(current, cases, frozen)
