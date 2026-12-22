"""Pure route-key intersection selector, envelope checker, and probe generator."""

from __future__ import annotations

import math
from typing import Any

from ..contracts import (
    BASELINE_VARIANT_ID,
    SCHEMA_VERSION,
    SCOPE,
    make_context_id,
    make_route_key,
)


def evaluate_envelope(
    route_key_id: str,
    cases: list[dict[str, Any]],
    *,
    route_meta: dict[str, Any] | None = None,
    alerts: list[dict[str, Any]] | None = None,
) -> tuple[bool, list[str]]:
    """Verify explicit finite envelope closure, frozen required cases, and no blocking alerts."""
    reasons: list[str] = []
    meta = route_meta or {}
    if meta.get("envelope_closed") is not True:
        reasons.append("envelope_not_closed")
    present_ids = {c["case_id"] for c in cases}
    frozen_required = meta.get("required_cases")
    if frozen_required is None:
        reasons.append("missing_frozen_required_cases")
    else:
        frozen_set = set(frozen_required)
        for cid in sorted(frozen_set - present_ids):
            reasons.append(f"missing_workload:{cid}")
        for cid in sorted(present_ids - frozen_set):
            reasons.append(f"extra_required_workload:{cid}")
    required_classes = meta.get("class_coverage") or {}
    for cls_name, status in sorted(required_classes.items()):
        if status not in ("tested", "proven_unreachable"):
            reasons.append(f"missing_class:{cls_name}")
    for case in cases:
        if case.get("missing_required_fields"):
            for fld in case["missing_required_fields"]:
                reasons.append(f"missing_field:{case['case_id']}:{fld}")
        if case.get("field_origins"):
            for fld, origin in sorted(case["field_origins"].items()):
                if origin == "unknown":
                    reasons.append(f"unknown_field:{case['case_id']}:{fld}")
    for alert in alerts or []:
        if alert.get("resolved") is not True and (
            alert.get("route_key_id") in (None, route_key_id)
            or alert.get("case_id") in present_ids
        ):
            reasons.append(f"unresolved_alert:{alert.get('id', 'unknown')}")
    return len(reasons) == 0, sorted(set(reasons))


def _partition_by_route_key(
    plan: dict[str, Any], workloads: list[dict[str, Any]]
) -> dict[str, list[dict[str, Any]]]:
    context = {k: v for k, v in plan["context"].items() if k != "baseline"}
    if make_context_id(context) != plan["context_id"]:
        raise ValueError("计划 context_id 与上下文不符")
    groups: dict[str, list[dict[str, Any]]] = {}
    seen = set()
    for wl in workloads:
        cid = wl["case_id"]
        if cid in seen:
            raise ValueError(f"重复 case_id: {cid}")
        seen.add(cid)
        for key in ("context_id", "operator_id"):
            if wl.get(key) != plan[key]:
                raise ValueError(f"{cid} 的 {key} 与计划不符")
        route = wl.get("route_key")
        if not isinstance(route, dict):
            raise ValueError(f"{cid} 的 route_key 无效")
        rk, payload = make_route_key(
            runtime_mode=route.get("runtime_mode"),
            graph_key=route.get("graph_key"),
            static_features=route.get("static_features"),
        )
        if rk != wl.get("route_key_id") or route != payload:
            raise ValueError(f"{cid} 的 route_key_id 与路由内容不符")
        groups.setdefault(rk, []).append(wl)
    for key in groups:
        groups[key].sort(key=lambda w: w["case_id"])
    return dict(sorted(groups.items()))


def _is_eligible(case: dict[str, Any], variant_id: str, eval_row: dict[str, Any] | None) -> bool:
    disallowed = set(case.get("ineligible_variants") or [])
    if variant_id in disallowed:
        return False
    if eval_row is None:
        return False
    if eval_row["status"] in ("unsupported", "incorrect", "invalid", "missing_evidence"):
        return False
    return True


def select_discovery(
    plan: dict[str, Any],
    workloads: list[dict[str, Any]],
    discovery_evals: dict[tuple[str, str], dict[str, Any]],
    *,
    discovery_digest: str,
) -> dict[str, Any]:
    """Select one frozen winner per route_key using ONLY discovery evaluations."""
    variants = sorted(v["variant_id"] for v in plan["variants"] if v["variant_id"] != BASELINE_VARIANT_ID)
    route_meta_map = plan.get("route_envelopes") or {}
    alerts = plan.get("alerts") or []
    grouped = _partition_by_route_key(plan, workloads)
    all_route_keys = sorted(set(grouped.keys()) | set(route_meta_map.keys()))

    decisions: dict[str, Any] = {}
    for rk in all_route_keys:
        cases = grouped.get(rk, [])
        meta = route_meta_map.get(rk) or {}
        req_cases = [c for c in cases if c.get("required_for_dispatch", True)]
        current_req_ids = {c["case_id"] for c in req_cases}
        if meta.get("required_cases") is not None:
            frozen_req_ids = sorted(set(meta["required_cases"]) | current_req_ids)
        else:
            frozen_req_ids = sorted(current_req_ids)
        if not req_cases and not frozen_req_ids:
            decisions[rk] = {
                "route_key_id": rk,
                "route_key": cases[0]["route_key"] if cases else {},
                "required_cases": [],
                "frozen_winner": BASELINE_VARIANT_ID,
                "reason": "no_required_cases",
                "envelope_closed": False,
                "envelope_reasons": ["no_required_cases"],
                "candidate_summary": {},
                "conflicts": [],
            }
            continue

        env_ok, env_reasons = evaluate_envelope(rk, req_cases, route_meta=meta, alerts=alerts)
        candidate_summary: dict[str, Any] = {}
        conflicts: list[dict[str, Any]] = []
        pool: list[str] = []

        has_incorrect = False
        case_by_id = {c["case_id"]: c for c in req_cases}
        for vid in variants:
            case_statuses: dict[str, Any] = {}
            all_win = True
            margins: list[float] = []
            weighted_saved = 0.0
            for cid in frozen_req_ids:
                c = case_by_id.get(cid)
                ev = discovery_evals.get((cid, vid))
                if c is None:
                    status = "missing_evidence"
                    metrics = None
                    refs = []
                    reasons = ["missing_workload"]
                    all_win = False
                    conflicts.append(
                        {
                            "variant_id": vid,
                            "case_id": cid,
                            "status": status,
                            "reason_codes": reasons,
                            "evidence_refs": refs,
                        }
                    )
                else:
                    status = ev["status"] if ev else "missing_evidence"
                    metrics = ev["metrics"] if ev else None
                    refs = ev["evidence_refs"] if ev else []
                    reasons = ev["reason_codes"] if ev else ["missing_samples"]
                    if status == "incorrect":
                        has_incorrect = True
                    if not _is_eligible(c, vid, ev) or status != "win":
                        all_win = False
                        if status in ("regression", "incorrect", "missing_evidence", "invalid", "inconclusive"):
                            conflicts.append(
                                {
                                    "variant_id": vid,
                                    "case_id": cid,
                                    "status": status,
                                    "reason_codes": list(reasons),
                                    "evidence_refs": list(refs),
                                }
                            )
                    else:
                        if metrics is None:
                            raise ValueError(f"{cid} 的获胜方案 {vid} 缺少 metrics")
                        margins.append(float(metrics["margin"]))
                        weighted_saved += float(c.get("weight", 1.0)) * float(metrics["abs_saved_us"])
                case_statuses[cid] = {
                    "status": status,
                    "reason_codes": list(reasons),
                    "metrics": metrics,
                    "evidence_refs": list(refs),
                }
            candidate_summary[vid] = {
                "all_discovery_win": all_win,
                "worst_margin": min(margins) if all_win and margins else None,
                "weighted_saved_us": weighted_saved if all_win and margins else None,
                "cases": case_statuses,
            }
            if all_win and margins:
                pool.append(vid)

        route_key_obj = req_cases[0]["route_key"] if req_cases else meta.get("route_key", {})
        if has_incorrect:
            decisions[rk] = {
                "route_key_id": rk,
                "route_key": route_key_obj,
                "required_cases": frozen_req_ids,
                "frozen_winner": BASELINE_VARIANT_ID,
                "reason": "incorrect_variant_blocked",
                "envelope_closed": env_ok,
                "envelope_reasons": env_reasons,
                "candidate_summary": candidate_summary,
                "conflicts": conflicts,
            }
        elif not env_ok:
            decisions[rk] = {
                "route_key_id": rk,
                "route_key": route_key_obj,
                "required_cases": frozen_req_ids,
                "frozen_winner": BASELINE_VARIANT_ID,
                "reason": "unsafe_or_incomplete",
                "envelope_closed": False,
                "envelope_reasons": env_reasons,
                "candidate_summary": candidate_summary,
                "conflicts": conflicts,
            }
        elif not pool:
            decisions[rk] = {
                "route_key_id": rk,
                "route_key": route_key_obj,
                "required_cases": frozen_req_ids,
                "frozen_winner": BASELINE_VARIANT_ID,
                "reason": "no_common_winner",
                "envelope_closed": True,
                "envelope_reasons": [],
                "candidate_summary": candidate_summary,
                "conflicts": conflicts,
            }
        else:
            winner = min(
                pool,
                key=lambda v: (
                    -float(candidate_summary[v]["worst_margin"]),
                    -float(candidate_summary[v]["weighted_saved_us"]),
                    v,
                ),
            )
            decisions[rk] = {
                "route_key_id": rk,
                "route_key": route_key_obj,
                "required_cases": frozen_req_ids,
                "frozen_winner": winner,
                "reason": "discovery_winner_frozen",
                "envelope_closed": True,
                "envelope_reasons": [],
                "candidate_summary": candidate_summary,
                "conflicts": conflicts,
            }

    failures = sorted({cid for (cid, _), row in discovery_evals.items() if row["status"] == "incorrect"})
    return {
        "scope": SCOPE,
        "schema_version": SCHEMA_VERSION,
        "context_id": plan["context_id"],
        "discovery_digest": discovery_digest,
        **({"numerical_failures": failures} if failures else {}),
        "decisions": decisions,
    }


def compute_aggregate_metrics(
    workloads: list[dict[str, Any]],
    case_selection: dict[str, dict[str, Any]],
    *,
    required_production_cases: list[str] | None = None,
) -> dict[str, Any]:
    """Compute production weighted local gain, equal-weight geomean, and coverage."""
    wl_map = {w["case_id"]: w for w in workloads}
    prod = [w for w in workloads if w.get("role", "production") == "production"]
    prod_ids = sorted({w["case_id"] for w in prod} | set(required_production_cases or []))
    total_cases = len(prod_ids)
    total_weight = sum(float((wl_map.get(cid) or {}).get("weight", 1.0)) for cid in prod_ids)
    hit_count = 0
    covered_weight = 0.0
    covered_ref_time = 0.0
    sum_w_ref = 0.0
    sum_w_sel = 0.0
    total_measured_ref_time = 0.0
    missing_prod: list[str] = []
    ratios: list[float] = []
    worst_case: dict[str, Any] | None = None
    fallback_overhead_cases: list[dict[str, Any]] = []

    for cid in prod_ids:
        w = wl_map.get(cid)
        wt = float(w.get("weight", 1.0)) if w else 1.0
        rec = case_selection.get(cid) or {}
        selected = rec.get("selected_variant", BASELINE_VARIANT_ID)
        ref_us = rec.get("ref_us")
        sel_us = rec.get("selected_us")
        if selected != BASELINE_VARIANT_ID:
            hit_count += 1
        if w is None or ref_us is None or sel_us is None:
            missing_prod.append(cid)
            continue
        ref_f = float(ref_us)
        sel_f = float(sel_us)
        total_measured_ref_time += wt * ref_f
        covered_weight += wt
        covered_ref_time += wt * ref_f
        sum_w_ref += wt * ref_f
        sum_w_sel += wt * sel_f
        ratio = ref_f / sel_f
        ratios.append(ratio)
        gain = 1.0 - sel_f / ref_f
        if worst_case is None or gain < worst_case["gain"]:
            worst_case = {"case_id": cid, "selected_variant": selected, "gain": gain, "ref_us": ref_f, "selected_us": sel_f}
        if selected == BASELINE_VARIANT_ID:
            fallback_overhead_cases.append({"case_id": cid, "overhead_us": sel_f - ref_f})

    complete = len(missing_prod) == 0 and total_cases > 0 and sum_w_ref > 0
    weighted_local_gain = (1.0 - sum_w_sel / sum_w_ref) if complete else None
    geomean_speedup = math.exp(sum(math.log(r) for r in ratios) / len(ratios)) if complete else None
    measured_subset_gain = (1.0 - sum_w_sel / sum_w_ref) if (not complete and sum_w_ref > 0) else None
    return {
        "total_production_cases": total_cases,
        "hit_count": hit_count,
        "hit_rate": (hit_count / total_cases) if total_cases else 0.0,
        "weighted_local_gain": weighted_local_gain,
        "equal_weight_geomean_speedup": geomean_speedup,
        "measured_subset_gain": measured_subset_gain,
        "measured_subset_ref_time": sum_w_ref,
        "missing_production_cases": missing_prod,
        "coverage_by_weight": (covered_weight / total_weight) if total_weight > 0 else 0.0,
        "coverage_by_baseline_time": (
            (covered_ref_time / total_measured_ref_time)
            if (complete and total_measured_ref_time > 0)
            else (None if missing_prod else 0.0)
        ),
        "worst_case": worst_case,
        "fallback_overhead_cases": fallback_overhead_cases,
    }


def _build_next_probes(
    workloads: list[dict[str, Any]],
    policy_routes: dict[str, Any],
    case_selection: dict[str, dict[str, Any]],
) -> list[dict[str, Any]]:
    wl_map = {w["case_id"]: w for w in workloads}
    probes: dict[tuple[str, str], dict[str, Any]] = {}

    def _add(priority: int, case_id: str, reason: str, missing_fields: list[str] | None = None) -> None:
        key = (case_id, reason)
        new_fields = sorted(set(missing_fields or []))
        if key in probes:
            probes[key]["missing_fields"] = sorted(set(probes[key]["missing_fields"]) | set(new_fields))
            probes[key]["priority"] = min(probes[key]["priority"], priority)
            return
        w = wl_map.get(case_id) or {}
        rec = case_selection.get(case_id) or {}
        ref_us = float(rec.get("ref_us") or w.get("estimated_ref_us") or 0.0)
        score = float(w.get("weight", 1.0)) * ref_us
        probes[key] = {
            "priority": priority,
            "case_id": case_id,
            "route_key_id": w.get("route_key_id") or rec.get("route_key_id"),
            "reason": reason,
            "missing_fields": new_fields,
            "value_score": score,
        }

    for rk, route in sorted(policy_routes.items()):
        for rsn in route.get("envelope_reasons", []):
            if rsn.startswith("missing_field:"):
                _, cid, fld = rsn.split(":", 2)
                _add(1, cid, "missing_required_field", [fld])
            elif rsn.startswith("unknown_field:"):
                _, cid, fld = rsn.split(":", 2)
                _add(1, cid, "unknown_required_field", [fld])
            elif rsn.startswith("missing_workload:"):
                _, cid = rsn.split(":", 1)
                _add(1, cid, "missing_workload")
            elif rsn.startswith("unresolved_alert:"):
                for cid in route["required_cases"]:
                    _add(1, cid, rsn)
            elif rsn.startswith("missing_class:"):
                for cid in route["required_cases"]:
                    _add(2, cid, rsn)
        if route["reason"] in ("incorrect_variant_blocked", "heldout_incorrect_blocked"):
            for cf in route.get("conflicts", []):
                if cf["status"] == "incorrect":
                    _add(1, cf["case_id"], "correctness_failure")
            for cid, hc in (route.get("heldout_cases") or {}).items():
                if hc["status"] == "incorrect":
                    _add(1, cid, "heldout_correctness_failure")
        if route["reason"] in ("no_common_winner", "unsafe_or_incomplete"):
            for cf in route.get("conflicts", []):
                if cf["status"] in ("missing_evidence", "invalid"):
                    _add(2, cf["case_id"], f"discovery_{cf['status']}")
                elif cf["status"] in ("regression", "inconclusive"):
                    _add(3, cf["case_id"], f"shared_graph_conflict:{cf['variant_id']}")
        if route["reason"] == "heldout_failed":
            for cid, hc in (route.get("heldout_cases") or {}).items():
                if hc["status"] != "win":
                    _add(2, cid, f"heldout_{hc['status']}")

    return sorted(
        probes.values(),
        key=lambda p: (p["priority"], -p["value_score"], p["case_id"], p["reason"]),
    )


def verify_heldout(
    plan: dict[str, Any],
    workloads: list[dict[str, Any]],
    selection: dict[str, Any],
    heldout_evals: dict[tuple[str, str], dict[str, Any]],
    *,
    heldout_digest: str,
    planned_fallback_evals: dict[str, dict[str, Any]] | None = None,
    provenance_conflict: bool = False,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Verify ONLY the frozen winner per route_key against held-out samples.

    Discovery AND held-out incorrect results both trigger global_blocked before
    any route is allowed to keep a candidate. Never picks a runner-up from held-out.
    """
    wl_map = {w["case_id"]: w for w in workloads}
    fallback_map = planned_fallback_evals or {}
    discovery_blocked = bool(selection.get("numerical_failures")) or any(
        d.get("reason") == "incorrect_variant_blocked" for d in selection["decisions"].values()
    )

    # First pass: evaluate held-out for every frozen winner and detect ANY incorrect result.
    heldout_by_rk: dict[str, dict[str, Any]] = {}
    heldout_blocked_rks: set[str] = set()
    for rk, dec in sorted(selection["decisions"].items()):
        winner = dec["frozen_winner"]
        req_cases = dec["required_cases"]
        hc_map: dict[str, Any] = {}
        if winner != BASELINE_VARIANT_ID:
            for cid in req_cases:
                ev = heldout_evals.get((cid, winner))
                st = ev["status"] if ev else "missing_evidence"
                if st == "incorrect":
                    heldout_blocked_rks.add(rk)
                hc_map[cid] = {
                    "variant_id": winner,
                    "status": st,
                    "reason_codes": list(ev["reason_codes"]) if ev else ["missing_heldout_samples"],
                    "metrics": ev["metrics"] if ev else None,
                    "evidence_refs": list(ev["evidence_refs"]) if ev else [],
                }
        heldout_by_rk[rk] = hc_map

    # The winning variants determine performance, but any failed control arm
    # or unselected variant also invalidates the experiment.
    global_blocked = discovery_blocked or any(row["status"] == "incorrect" for row in heldout_evals.values())

    # Second pass: assign final route selections using unified global_blocked.
    policy_routes: dict[str, Any] = {}
    case_selection: dict[str, dict[str, Any]] = {}
    required_prod_cases: list[str] = []

    route_meta_map = plan.get("route_envelopes") or {}
    for rk, dec in sorted(selection["decisions"].items()):
        winner = dec["frozen_winner"]
        req_cases = dec["required_cases"]
        rmeta = route_meta_map.get(rk) or {}
        frozen_prod = rmeta.get("production_cases")
        boundary_set = set(rmeta.get("boundary_cases") or [])
        if frozen_prod is not None:
            required_prod_cases.extend(
                cid for cid in frozen_prod if cid not in wl_map or wl_map[cid].get("role", "production") == "production"
            )
        else:
            required_prod_cases.extend(
                cid
                for cid in req_cases
                if cid not in boundary_set and (cid not in wl_map or wl_map[cid].get("role", "production") == "production")
            )
        heldout_cases = heldout_by_rk[rk]
        selected = BASELINE_VARIANT_ID
        final_reason = dec["reason"]
        status = "fallback"

        if rk in heldout_blocked_rks:
            final_reason = "heldout_incorrect_blocked"
        elif global_blocked:
            if dec["reason"] != "incorrect_variant_blocked":
                final_reason = "global_correctness_block"
        elif winner != BASELINE_VARIANT_ID:
            all_ok = bool(req_cases) and all(heldout_cases[cid]["status"] == "win" for cid in req_cases)
            if all_ok:
                selected = winner
                final_reason = "heldout_net_win"
                status = "proposed"
            else:
                final_reason = "heldout_failed"

        for cid in req_cases:
            w = wl_map.get(cid)
            ref_us: float | None = None
            sel_us: float | None = None
            if selected != BASELINE_VARIANT_ID:
                m = heldout_cases[cid]["metrics"]
                if m:
                    ref_us = m["median_ref_us"]
                    sel_us = m["median_var_us"]
            else:
                fb = fallback_map.get(cid)
                if fb:
                    ref_us = fb.get("median_ref_us")
                    sel_us = fb.get("median_fallback_us")
            case_selection[cid] = {
                "case_id": cid,
                "route_key_id": rk,
                "logical_tokens": w.get("logical_tokens") if w else None,
                "op_rows": w.get("op_rows") if w else None,
                "selected_variant": selected,
                "reason": final_reason,
                "ref_us": ref_us,
                "selected_us": sel_us,
            }

        policy_routes[rk] = {
            "route_key_id": rk,
            "route_key": dec["route_key"],
            "required_cases": req_cases,
            "frozen_winner": winner,
            "selected_variant": selected,
            "status": status,
            "reason": final_reason,
            "envelope_closed": dec["envelope_closed"],
            "envelope_reasons": dec["envelope_reasons"],
            "conflicts": dec["conflicts"],
            "discovery_summary": dec["candidate_summary"],
            "heldout_cases": heldout_cases,
        }

    aggregate = compute_aggregate_metrics(
        workloads, case_selection, required_production_cases=required_prod_cases
    )
    policy = {
        "scope": SCOPE,
        "schema_version": SCHEMA_VERSION,
        "acceptance_passed": None,
        "context_id": plan["context_id"],
        "fixture_only": bool(plan.get("fixture_only", False)),
        "source_kind": plan.get("source_kind", "unknown"),
        "provenance_conflict": bool(provenance_conflict),
        "baseline_variant_id": BASELINE_VARIANT_ID,
        "discovery_digest": selection["discovery_digest"],
        "heldout_digest": heldout_digest,
        "global_blocked": global_blocked,
        "variants": sorted(v["variant_id"] for v in plan["variants"]),
        "routes": policy_routes,
        "cases": dict(sorted(case_selection.items())),
        "aggregate": aggregate,
    }
    probes = _build_next_probes(workloads, policy_routes, case_selection)
    return policy, probes


def discovery_probes(
    workloads: list[dict[str, Any]],
    selection: dict[str, Any],
    baseline_us: dict[str, float],
) -> list[dict[str, Any]]:
    """按已复算的发现集选择和逐次基线微秒数生成缺口，无需留出批次。"""
    refs = {cid: {"ref_us": value} for cid, value in baseline_us.items()}
    return _build_next_probes(workloads, selection["decisions"], refs)
