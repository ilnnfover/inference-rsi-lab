"""Orchestrate two-stage offline fitting (discovery freeze -> held-out verify)."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

from evidence import digest

from .artifacts import (
    check_version_header,
    load_json,
    load_jsonl,
    policy_sha256,
    save_json,
    write_manifest,
)
from .contracts import STATS_VERSION, gdn_trial_variants, require_finite_payload
from .dispatch.audit import (
    _collect_stage_evals,
    audit_experiment,
    batch_evidence_paths,
    verify_experiment_provenance,
    verify_heldout_bindings,
)
from .dispatch.selector import discovery_probes, select_discovery, verify_heldout
from .probe_records import unverified_cases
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


def _trial_runtime(root, manifests):
    environment = None
    for manifest in manifests:
        if "cost.json" not in manifest["files"]:
            raise ValueError("缺少批次环境绑定")
        cost = load_json(root / "batches" / manifest["batch"]["batch_id"] / "cost.json")
        if cost["status"] != "completed" or cost["rank_exit_codes"] != {"0": 0, "1": 0}:
            raise ValueError("双卡批次未成功完成")
        current = cost.get("trial_environment")
        if not current or not {"node_id", "hardware_tag", "devices", "versions", "extensions",
                               "runtime", "f_sha256"}.issubset(current):
            raise ValueError("缺少 F 版本、设备或环境记录")
        if environment and current != environment:
            raise ValueError("GDN 试验环境缺失或阶段间不一致")
        environment = current
    return environment


def _trial_evidence(root, plan, workloads):
    discovery, _, disc_sha, disc = _collect_stage_evals(plan, workloads, root, "discovery")
    if len(disc) != 1:
        raise ValueError(f"{root.name} 需要唯一的 discovery 批次")
    selection = select_discovery(plan, workloads, discovery, discovery_digest=disc_sha)
    sel = root / "selection.json"
    if sel.exists() and load_json(sel) != selection:
        raise ValueError(f"{root.name} selection.json 与发现集不符")
    heldout, fallback, _, held = _collect_stage_evals(plan, workloads, root, "heldout")
    if held:
        if len(held) != 1:
            raise ValueError("heldout 批次不唯一")
        verify_heldout_bindings(root, plan, held, selection_sha=digest(sel), expected_discovery_digest=disc_sha)
    if any((root / name).exists() for name in ("manifest.json", "policy.json", "policy.sha256")):
        audit_experiment(root)
    if verify_experiment_provenance(plan, workloads, disc + held):
        raise ValueError("GDN 试验来源冲突")
    stages = {"discovery": (discovery, {})}
    if held:
        stages["heldout"] = (heldout, fallback)
    return _trial_runtime(root, disc + held), stages


def _comparison_rows(root, workloads, variant, results, fallback):
    stability = ("ab_median", "ba_median", "pos_fraction", "p10_gain", "p90_gain", "margin")
    for wl in workloads:
        cid = wl["case_id"]
        occurrences = wl["occurrences"]
        origin = wl["field_origins"]["packed_stride"]
        row = dict(
            directory=root.name, case_id=cid, op_rows=wl["op_rows"], v_patch_sha256=variant["patch_sha256"],
            profiles=sorted({o["profile"] for o in occurrences}),
            layout_sources=sorted({o.get("layout_source", origin) for o in occurrences}),
            missing_required_fields=wl["missing_required_fields"],
        )
        if cid in fallback:
            yield dict(row, status="fallback", reason_codes=["frozen_baseline"], dual_rank_hit=False,
                       f_us=fallback[cid]["median_ref_us"], v_us=None, saved_us=None,
                       gain=None, noise_floor=None, **dict.fromkeys(stability))
            continue
        ev = results.get((cid, variant["variant_id"]))
        if not ev or ev["status"] in ("incorrect", "missing_evidence", "invalid"):
            raise ValueError(f"{root.name}/{cid} 缺少有效配对样本")
        metrics = ev["metrics"] or {}
        yield dict(row, status=ev["status"], reason_codes=ev["reason_codes"], dual_rank_hit=bool(metrics),
                   f_us=metrics.get("median_ref_us"), v_us=metrics.get("median_var_us"),
                   saved_us=metrics.get("abs_saved_us"), gain=metrics.get("median_gain"),
                   noise_floor=metrics.get("delta"),
                   per_rank_gain=metrics.get("per_rank_median_gain"),
                   **{key: metrics.get(key) for key in stability})


def _trial_plan(root):
    plan = load_json(root / "plan.json")
    check_version_header(plan)
    if plan["operator_id"] != "gdn_decode_preprocess" or plan["variants"][0].get("role") != "F":
        raise ValueError(f"{root.name} 不是以 F 为基线的 GDN 试验")
    if plan.get("fixture_only") is not False or plan.get("stats_version") != STATS_VERSION:
        raise ValueError("GDN 试验需要正式批次与当前统计版本")
    patch = root / "candidate.patch"
    if patch.is_symlink() or not patch.is_file():
        raise ValueError(f"{root.name} 缺少原始 candidate.patch")
    sha = digest(patch)
    if (plan["candidate_patch"] != {"file": patch.name, "sha256": sha}
            or plan["variants"] != gdn_trial_variants(plan["context"]["engine_commit"], sha)):
        raise ValueError(f"{root.name} F/V 版本或补丁摘要不符")
    return plan


def compare_trials(roots: list[Path]) -> dict[str, Any]:
    """Recompute F/V trials without writes, refusing mixed plans, runtime or inputs."""
    if not roots:
        raise ValueError("compare 至少需要一个试验目录")
    conditions = None
    rows = {"discovery": [], "heldout": []}
    for root in roots:
        plan = _trial_plan(root)
        workloads = load_jsonl(root / "workloads.jsonl")
        runtime, stages = _trial_evidence(root, plan, workloads)
        fixed = {k: v for k, v in plan.items() if k not in ("variants", "candidate_patch")}
        fixed.update(environment=runtime, workloads=workloads, baseline=plan["variants"][0])
        if conditions is not None and fixed != conditions:
            diff = sorted(k for k in fixed.keys() | conditions.keys() if fixed.get(k) != conditions.get(k))
            raise ValueError(f"{root.name} F、设备、环境、负载或计时口径不一致: {', '.join(diff)}")
        conditions = fixed
        for stage, (results, fallback) in stages.items():
            rows[stage].extend(_comparison_rows(root, workloads, plan["variants"][1], results, fallback))
    for stage_rows in rows.values():
        stage_rows.sort(key=lambda r: (r["case_id"], r["gain"] is None, -(r["gain"] or 0)))
    repeats = conditions["thresholds"]["repeats"]
    return dict(status="compared", acceptance_passed=None, baseline=conditions["baseline"],
                f_sha256=conditions["environment"]["f_sha256"], rounds=conditions["thresholds"]["min_rounds"],
                devices=conditions["devices"], repeats=repeats, cache_hot_warning=repeats > 1,
                use_graph=conditions["use_graph"], **rows)


@dataclass(frozen=True)
class ProbeEvidence:
    """已核验的发现集、留出反例与批次成本。保留同一轮的原始评估，不混用两个阶段。"""

    selection: dict[str, Any]
    discovery: dict[tuple[str, str], dict[str, Any]]
    requests: list[dict[str, Any]]
    incorrect: list[str]
    unverified: list[str]
    cost: dict[str, Any]


def read_probe_evidence(
    root: Path, plan: dict[str, Any], workloads: list[dict[str, Any]]
) -> ProbeEvidence:
    """只读复算唯一发现批次及可选留出。来源、选择或摘要冲突抛出 ValueError。"""
    discovery, _, disc_sha, disc = _collect_stage_evals(plan, workloads, root, "discovery")
    if len(disc) != 1:
        raise ValueError("补测需要唯一的 discovery 发现批次")
    selection = select_discovery(plan, workloads, discovery, discovery_digest=disc_sha)
    sel = root / "selection.json"
    if sel.exists() and load_json(sel) != selection:
        raise ValueError("selection.json 与发现集不符")
    heldout, fallback, held_sha, held = _collect_stage_evals(plan, workloads, root, "heldout")
    if verify_experiment_provenance(plan, workloads, disc + held):
        raise ValueError("补测来源不一致")
    if any((root / name).exists() for name in ("manifest.json", "policy.json", "policy.sha256")):
        audit_experiment(root)
    requests = _probe_requests(workloads, selection, discovery)
    if held:
        requests += _heldout_requests(
            root, plan, workloads, selection, held, (heldout, fallback, held_sha)
        )
    incorrect = {
        cid
        for stage in (discovery, heldout)
        for (cid, _), row in stage.items()
        if row["status"] == "incorrect"
    }
    cost = _discovery_cost(root, plan, disc, held)
    return ProbeEvidence(
        selection,
        discovery,
        requests,
        sorted(incorrect),
        unverified_cases(discovery, heldout),
        cost,
    )


def _probe_requests(workloads, selection, discovery):
    refs = {
        cid: ev["metrics"]["median_ref_us"] for (cid, _), ev in discovery.items() if ev["metrics"]
    }
    return discovery_probes(workloads, selection, refs)


def _heldout_requests(root, plan, workloads, selection, held, results):
    sel = root / "selection.json"
    if len(held) != 1 or not sel.is_file():
        raise ValueError("留出批次不唯一或缺少冻结选择")
    verify_heldout_bindings(
        root,
        plan,
        held,
        selection_sha=digest(sel),
        expected_discovery_digest=selection["discovery_digest"],
    )
    heldout, fallback, held_sha = results
    _, gaps = verify_heldout(
        plan,
        workloads,
        selection,
        heldout,
        heldout_digest=held_sha,
        planned_fallback_evals=fallback,
    )
    return gaps


def _discovery_cost(root, plan, disc, held):
    if plan["variants"][0].get("role") == "F":
        _trial_runtime(root, disc + held)
    batch = disc[0]["batch"]["batch_id"]
    if "cost.json" not in disc[0]["files"]:
        raise ValueError("缺少批次成本绑定")
    cost = load_json(root / "batches" / batch / "cost.json")
    if (
        cost["batch_id"] != batch
        or cost["status"] != "completed"
        or cost["rank_exit_codes"] != {"0": 0, "1": 0}
    ):
        raise ValueError("发现集双卡回放未完成")
    return cost
