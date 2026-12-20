"""Orchestrate two-stage offline fitting (discovery freeze -> held-out verify)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from evidence import digest

from .artifacts import check_version_header, load_json, load_jsonl, policy_sha256, save_json, write_manifest
from .contracts import require_finite_payload
from .dispatch.audit import (
    _collect_stage_evals,
    batch_evidence_paths,
    verify_experiment_provenance,
    verify_heldout_bindings,
)
from .dispatch.selector import select_discovery, verify_heldout
from .report import render_dispatch_markdown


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

    disc_evals, _, disc_digest, disc_manifests = _collect_stage_evals(plan, workloads, root, "discovery")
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

    held_evals, fb_map, held_digest, held_manifests = _collect_stage_evals(plan, workloads, root, "heldout")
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

    evidence = batch_evidence_paths(disc_manifests + held_manifests)
    evidence.update(
        {"plan.json", "workloads.jsonl", "selection.json", "policy.json", "policy.sha256", "next_probes.json", "dispatch.md"}
    )
    write_manifest(root, sorted(evidence), kind="operator_lab_experiment")
    return {
        "status": "fitted",
        "policy_sha256": sha,
        "provenance_conflict": prov_conflict,
        "aggregate": policy["aggregate"],
        "next_probes_count": len(probes),
    }
