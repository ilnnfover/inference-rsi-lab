"""Evidence-driven fixed Quick scenario planner (B4 / S4)."""

from __future__ import annotations

import math
from typing import Any, Callable

import hub
from hub_records import canonical_sha256
from tools import profile_matrix

from .contracts import make_context_id
from .sources import extract_context_signature

PRIORITY_TAGS = frozenset({"counterexample", "shared_graph_conflict", "guard_boundary"})


def _shape(wl: dict[str, Any]) -> tuple[Any, ...]:
    return tuple(wl.get(k) for k in ("phase", "batch", "input_len", "output_len", "decode_steps"))


def _scenario_workload(original: dict[str, Any], scenario_id: str) -> dict[str, Any]:
    batch, prompt = profile_matrix.FIXED[scenario_id]
    decode = scenario_id.startswith("D")
    row: dict[str, Any] = {
        "phase": "decode" if decode else "prefill",
        "batch": batch,
        "input_len": prompt,
        "output_len": 128 if decode else 1,
    }
    if decode:
        row["decode_steps"] = 32
    return hub.canonical_workload(dict(original, **row))


def fixed_scenario(workload: dict[str, Any]) -> str | None:
    """Match the complete fixed capture shape. Operator row counts are independent."""
    for sid in profile_matrix.FIXED:
        if sid.startswith("D") == (workload["phase"] == "decode"):
            if _shape(_scenario_workload(workload, sid)) == _shape(workload):
                return sid
    return None


def context_id_for_plan(plan: dict[str, Any]) -> str:
    """Resolve the same context used by Operator Lab builds for ordinary live runs."""
    if plan.get("context_id") is not None:
        return plan["context_id"]
    signature = extract_context_signature(plan)
    signature.pop("baseline")
    return make_context_id(signature)


def compute_evidence_digest(
    context_id: str, scenarios: dict[str, Any], uncovered_cases: list[str] | None = None
) -> str:
    """Bind the entire coverage report, preserving digests for maps without gaps."""
    payload = {"context_id": context_id, "scenarios": scenarios}
    if uncovered_cases:
        payload["uncovered_cases"] = uncovered_cases
    return canonical_sha256(payload)


def validate_evidence_map(
    evidence_map: dict[str, Any],
    *,
    expected_context_id: str | None = None,
) -> dict[str, Any]:
    """Validate an evidence map strictly. Raises ValueError on tamper or conflict."""
    if not isinstance(evidence_map, dict):
        raise ValueError("证据映射必须是 JSON 对象")
    scenarios = evidence_map.get("scenarios")
    if not isinstance(scenarios, dict):
        raise ValueError("证据映射缺少 scenarios 字典")
    ctx = evidence_map.get("context_id")
    if not isinstance(ctx, str) or not ctx.strip():
        raise ValueError("证据映射缺少有效上下文")
    if expected_context_id is not None and ctx != expected_context_id:
        raise ValueError(f"证据映射上下文不一致: 期望 {expected_context_id!r}，实际 {ctx!r}")
    extra_uncovered = evidence_map.get("uncovered_cases", [])
    if not isinstance(extra_uncovered, list) or any(not isinstance(x, str) or not x.strip() for x in extra_uncovered):
        raise ValueError("证据映射 uncovered_cases 必须是字符串数组")
    declared_digest = evidence_map.get("evidence_digest")
    actual_digest = compute_evidence_digest(ctx, scenarios, extra_uncovered)
    if declared_digest != actual_digest:
        raise ValueError("证据映射摘要校验失败")

    normalized: dict[str, list[dict[str, Any]]] = {}
    for sid, cases in scenarios.items():
        if sid not in profile_matrix.FIXED:
            raise ValueError(f"证据映射包含非固定场景 {sid!r}（仅支持 P1-P3、D1-D7）")
        if not isinstance(cases, list):
            raise ValueError(f"场景 {sid!r} 的覆盖案例列表必须是数组")
        norm_cases: list[dict[str, Any]] = []
        for entry in cases:
            if not isinstance(entry, dict):
                raise ValueError(f"场景 {sid!r} 包含非法案例项")
            cid = entry.get("case_id")
            if not isinstance(cid, str) or not cid.strip():
                raise ValueError(f"场景 {sid!r} 存在空 case_id")
            weight = entry.get("baseline_weight_us")
            if isinstance(weight, bool) or not isinstance(weight, (int, float)) or not math.isfinite(weight) or weight < 0:
                raise ValueError(f"场景 {sid!r} 案例 {cid!r} 的 baseline_weight_us 非法")
            rk = entry.get("route_key")
            if rk is not None and not isinstance(rk, str):
                raise ValueError(f"场景 {sid!r} 案例 {cid!r} 的 route_key 非法")
            raw_tags = entry.get("priority_tags") or []
            if not isinstance(raw_tags, (list, tuple)) or any(not isinstance(t, str) for t in raw_tags):
                raise ValueError(f"场景 {sid!r} 案例 {cid!r} 的 priority_tags 非法")
            norm_cases.append(
                {
                    "case_id": cid.strip(),
                    "baseline_weight_us": float(weight),
                    "route_key": rk,
                    "priority_tags": sorted(set(raw_tags)),
                }
            )
        normalized[sid] = norm_cases

    return {
        "context_id": ctx,
        "evidence_digest": actual_digest,
        "scenarios": normalized,
        "extra_uncovered": sorted({x.strip() for x in extra_uncovered}),
    }


def plan_controls(
    original: dict[str, Any],
    target: str,
    method: str,
    flag: str,
    *,
    evidence_map: dict[str, Any] | None = None,
    expected_context_id: str | None = None,
    engine: dict[str, Any] | None = None,
    fallback_controls_fn: Callable[[dict[str, Any], str, str, str], tuple[list[str], str]] | None = None,
) -> dict[str, Any]:
    """Order fixed Quick control scenarios by verified evidence or fall back to keywords."""
    if evidence_map is None:
        if fallback_controls_fn is None:
            raise ValueError("缺少回退 controls 函数")
        order, reason = fallback_controls_fn(original, target, method, flag)
        return {
            "order": list(order),
            "reason": reason,
            "selection_source": "keyword_fallback",
            "covered_cases": [],
            "uncovered_cases": [],
            "evidence_summary": None,
        }

    validated = validate_evidence_map(evidence_map, expected_context_id=expected_context_id)
    scenarios = validated["scenarios"]
    orig_shape = _shape(original)
    phase = original["phase"]

    case_info: dict[str, dict[str, Any]] = {}
    same_phase_scenarios: dict[str, list[dict[str, Any]]] = {}
    source_covered: set[str] = set()
    skipped: dict[str, str] = {}
    all_known_cases = set(validated["extra_uncovered"])

    for sid in sorted(scenarios):
        if sid.startswith("D") != (phase == "decode"):
            continue
        wl = _scenario_workload(original, sid)
        same_phase_scenarios[sid] = scenarios[sid]
        all_known_cases.update(c["case_id"] for c in scenarios[sid])
        if engine is not None:
            try:
                profile_matrix.scenarios("quick", [sid], engine)
            except ValueError as exc:
                skipped[sid] = str(exc)
                continue
        is_source = _shape(wl) == orig_shape
        for c in scenarios[sid]:
            cid = c["case_id"]
            if is_source:
                source_covered.add(cid)
            prev = case_info.get(cid)
            if prev is None:
                case_info[cid] = {
                    "weight": c["baseline_weight_us"],
                    "priority": bool(PRIORITY_TAGS.intersection(c["priority_tags"])),
                }
            else:
                prev["weight"] = max(prev["weight"], c["baseline_weight_us"])
                prev["priority"] = prev["priority"] or bool(PRIORITY_TAGS.intersection(c["priority_tags"]))

    covered = set(source_covered)
    remaining = {
        sid: cases
        for sid, cases in same_phase_scenarios.items()
        if sid not in skipped and _shape(_scenario_workload(original, sid)) != orig_shape
    }

    order: list[str] = []
    while remaining:
        best_sid: str | None = None
        best_score: tuple[int, float] | None = None
        best_cases: set[str] = set()
        for sid in sorted(remaining):
            new_cases = {c["case_id"] for c in remaining[sid]} - covered
            if not new_cases:
                continue
            prio_cnt = sum(1 for cid in new_cases if case_info[cid]["priority"])
            weight_sum = math.fsum(case_info[cid]["weight"] for cid in new_cases)
            score = (prio_cnt, weight_sum)
            if best_score is None or score > best_score:
                best_sid = sid
                best_score = score
                best_cases = new_cases
        if best_sid is None:
            break
        order.append(best_sid)
        covered |= best_cases
        remaining.pop(best_sid)

    kv_diffs = []
    for sid in order:
        wl = _scenario_workload(original, sid)
        if wl["input_len"] != original["input_len"]:
            kv_diffs.append(f"{sid}={wl['input_len']}")
    reason = "按已验证证据优先覆盖反例/共享图冲突/guard 边界，再按未覆盖基线耗时降序"
    if kv_diffs:
        reason += f"（注意初始输入/KV 与源场景 {original['input_len']} 不同: {', '.join(kv_diffs)}）"

    return {
        "order": order,
        "reason": reason,
        "selection_source": "evidence",
        "skipped": skipped,
        "covered_cases": sorted(covered),
        "uncovered_cases": sorted(all_known_cases - covered),
        "evidence_summary": {
            "context_id": validated["context_id"],
            "evidence_digest": validated["evidence_digest"],
            "mapped_scenarios": sorted(same_phase_scenarios),
        },
    }


def coverage_for_selected(
    original: dict[str, Any],
    selected_cases: list[str],
    evidence_map: dict[str, Any],
    *,
    expected_context_id: str | None = None,
) -> tuple[list[str], list[str]]:
    """Recompute covered/uncovered cases strictly against the actually selected scenarios."""
    validated = validate_evidence_map(evidence_map, expected_context_id=expected_context_id)
    scenarios = validated["scenarios"]
    orig_shape = _shape(original)
    phase = original["phase"]

    all_cases: set[str] = set(validated["extra_uncovered"])
    covered: set[str] = set()
    chosen = set(selected_cases)
    for sid, cases in scenarios.items():
        if sid.startswith("D") != (phase == "decode"):
            continue
        wl = _scenario_workload(original, sid)
        cids = {c["case_id"] for c in cases}
        all_cases |= cids
        if sid in chosen or _shape(wl) == orig_shape:
            covered |= cids
    return sorted(covered), sorted(all_cases - covered)


__all__ = [
    "PRIORITY_TAGS",
    "compute_evidence_digest",
    "context_id_for_plan",
    "coverage_for_selected",
    "fixed_scenario",
    "plan_controls",
    "validate_evidence_map",
]
