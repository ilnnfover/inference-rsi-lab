"""Orchestrate two-stage offline fitting (discovery freeze -> held-out verify)."""

from __future__ import annotations

import statistics
from pathlib import Path
from typing import Any

from hub_records import canonical_sha256

from .artifacts import check_version_header, load_json, load_jsonl, policy_sha256, save_json, write_manifest
from .contracts import BASELINE_VARIANT_ID, require_finite_payload
from .dispatch.selector import select_discovery, verify_heldout
from .report import render_dispatch_markdown
from .stats import evaluate_case_variant, load_and_validate_batch_samples


def _load_stage_data(
    plan: dict[str, Any], root: Path, stage: str
) -> tuple[dict[tuple[str, str], dict[str, Any]], dict[str, dict[str, Any]], str, list[str]]:
    batches_dir = root / "batches"
    if not batches_dir.is_dir():
        return {}, {}, "", []
    matched: list[dict[str, Any]] = []
    batch_digests: dict[str, str] = {}
    batch_relpaths: list[str] = []
    for bdir in sorted(p for p in batches_dir.iterdir() if p.is_dir()):
        manifest, samples = load_and_validate_batch_samples(bdir)
        stage_samples = [s for s in samples if s["stage"] == stage]
        if not stage_samples:
            continue
        matched.extend(stage_samples)
        from evidence import digest

        batch_digests[bdir.name] = digest(bdir / "manifest.json")
        batch_relpaths.append(f"batches/{bdir.name}/manifest.json")
        for rel in manifest["files"]:
            batch_relpaths.append(f"batches/{bdir.name}/{rel}")

    if not matched:
        return {}, {}, "", []

    aa_by_case: dict[str, list[dict[str, Any]]] = {}
    var_by_key: dict[tuple[str, str], list[dict[str, Any]]] = {}
    fb_by_case: dict[str, list[dict[str, Any]]] = {}
    for s in matched:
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
            fallback_summary[cid] = {
                "median_ref_us": float(statistics.median(ref_vals)),
                "median_fallback_us": float(statistics.median(fb_vals)),
            }

    return evals, fallback_summary, canonical_sha256(batch_digests), batch_relpaths


def fit_experiment(root: Path) -> dict[str, Any]:
    """Run idempotent discovery freeze and (when available) held-out verification."""
    root = root.resolve()
    plan = load_json(root / "plan.json")
    check_version_header(plan)
    workloads = load_jsonl(root / "workloads.jsonl")

    disc_evals, _, disc_digest, disc_files = _load_stage_data(plan, root, "discovery")
    if not disc_digest:
        raise ValueError("缺少 discovery 发现集批次")
    selection = select_discovery(plan, workloads, disc_evals, discovery_digest=disc_digest)

    sel_path = root / "selection.json"
    if sel_path.is_file():
        existing_sel = load_json(sel_path)
        check_version_header(existing_sel)
        if require_finite_payload(existing_sel) != require_finite_payload(selection):
            raise ValueError("已有 selection.json 与当前发现集复算冲突，拒绝覆盖")
    else:
        save_json(sel_path, selection)

    held_evals, fb_map, held_digest, held_files = _load_stage_data(plan, root, "heldout")
    if not held_digest:
        return {
            "status": "awaiting_heldout",
            "selection_path": str(sel_path),
            "discovery_digest": disc_digest,
        }

    policy, probes = verify_heldout(
        plan,
        workloads,
        selection,
        held_evals,
        heldout_digest=held_digest,
        planned_fallback_evals=fb_map,
    )
    sha = policy_sha256(policy)
    policy["policy_sha256"] = sha

    pol_path = root / "policy.json"
    if pol_path.is_file():
        existing_pol = load_json(pol_path)
        check_version_header(existing_pol)
        if require_finite_payload(existing_pol) != require_finite_payload(policy):
            raise ValueError("已有 policy.json 与当前复核复算冲突，拒绝覆盖")
    else:
        save_json(pol_path, policy)
    sha_path = root / "policy.sha256"
    sha_path.write_text(sha + "\n", encoding="utf-8", newline="\n")
    save_json(root / "next_probes.json", {"scope": plan["scope"], "schema_version": plan["schema_version"], "probes": probes})
    md_path = root / "dispatch.md"
    md_path.write_text(render_dispatch_markdown(plan, workloads, policy, probes), encoding="utf-8", newline="\n")

    manifest_files = sorted(
        set(
            ["plan.json", "workloads.jsonl", "selection.json", "policy.json", "policy.sha256", "next_probes.json", "dispatch.md"]
            + disc_files
            + held_files
        )
    )
    write_manifest(root, manifest_files, kind="operator_lab_experiment")
    return {
        "status": "fitted",
        "policy_sha256": sha,
        "aggregate": policy["aggregate"],
        "next_probes_count": len(probes),
    }
