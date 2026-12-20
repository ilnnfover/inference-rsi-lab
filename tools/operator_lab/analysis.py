"""Orchestrate two-stage offline fitting (discovery freeze -> held-out verify)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from evidence import digest
from hub_records import canonical_sha256

from .artifacts import check_version_header, load_json, load_jsonl, policy_sha256, save_json, write_manifest
from .contracts import BASELINE_VARIANT_ID, require_finite_payload
from .dispatch.audit import _expected_sources_map, verify_experiment_provenance, verify_heldout_bindings
from .dispatch.selector import select_discovery, verify_heldout
from .report import render_dispatch_markdown
from .stats import evaluate_case_variant, evaluate_fallback_samples, load_and_validate_batch_samples


def _load_stage_data(
    plan: dict[str, Any], workloads: list[dict[str, Any]], root: Path, stage: str
) -> tuple[dict[tuple[str, str], dict[str, Any]], dict[str, dict[str, Any]], str, list[str], list[dict[str, Any]]]:
    batches_dir = root / "batches"
    if not batches_dir.is_dir():
        return {}, {}, "", [], []
    matched: list[dict[str, Any]] = []
    batch_digests: dict[str, str] = {}
    batch_relpaths: list[str] = []
    batch_manifests: list[dict[str, Any]] = []
    for bdir in sorted(p for p in batches_dir.iterdir() if p.is_dir()):
        manifest, samples = load_and_validate_batch_samples(bdir)
        stage_samples = [s for s in samples if s["stage"] == stage]
        if not stage_samples:
            continue
        matched.extend(stage_samples)
        batch_digests[bdir.name] = digest(bdir / "manifest.json")
        batch_relpaths.append(f"batches/{bdir.name}/manifest.json")
        batch_manifests.append(manifest)
        for rel in manifest["files"]:
            batch_relpaths.append(f"batches/{bdir.name}/{rel}")

    if not matched:
        return {}, {}, "", [], []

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

    return evals, fallback_summary, canonical_sha256(batch_digests), batch_relpaths, batch_manifests


def fit_experiment(root: Path) -> dict[str, Any]:
    """Run idempotent discovery freeze and (when available) held-out verification."""
    root = root.resolve()
    plan = load_json(root / "plan.json")
    check_version_header(plan)
    if plan.get("backend") == "tp2_synthetic" or plan.get("replay_only") is True:
        return {
            "status": "replay_only",
            "root": str(root),
            "operator_id": plan.get("operator_id"),
            "reason": "synthetic_subgraph_replay_only",
            "export_allowed": False,
        }
    workloads = load_jsonl(root / "workloads.jsonl")

    disc_evals, _, disc_digest, disc_files, disc_manifests = _load_stage_data(plan, workloads, root, "discovery")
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

    held_evals, fb_map, held_digest, held_files, held_manifests = _load_stage_data(plan, workloads, root, "heldout")
    if not held_digest:
        return {
            "status": "awaiting_heldout",
            "selection_path": str(sel_path),
            "discovery_digest": disc_digest,
        }

    verify_heldout_bindings(
        root,
        plan,
        held_manifests,
        selection_sha=digest(root / "selection.json"),
        expected_discovery_digest=disc_digest,
    )
    prov_conflict = bool(
        verify_experiment_provenance(
            plan, workloads, disc_manifests + held_manifests, require_experiment_eligible=False
        )
    )
    policy, probes = verify_heldout(
        plan,
        workloads,
        selection,
        held_evals,
        heldout_digest=held_digest,
        planned_fallback_evals=fb_map,
        provenance_conflict=prov_conflict,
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
        "provenance_conflict": prov_conflict,
        "aggregate": policy["aggregate"],
        "next_probes_count": len(probes),
    }
