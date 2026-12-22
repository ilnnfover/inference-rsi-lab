"""Device-free selection of fixed Quick workloads for a development candidate."""

import math
from pathlib import Path

import hub
import lab
from tools import profile_matrix
from tools.operator_lab import planner as op_planner
from tools.operator_lab.registry import resolve as resolve_operator


def workloads(cases, engine):
    if engine["enable_prefix_caching"] or any(case not in profile_matrix.FIXED for case in cases):
        raise ValueError("需要禁用前缀缓存，并使用固定的 P 或 D 场景")
    result = []
    for row in profile_matrix.scenarios("regions", cases, engine):
        primary = "ttft_s" if row["phase"] == "prefill" else "tpot_s"
        wl = hub.canonical_workload(dict(row, primary=primary, rounds=7, blocks=1, noise_floor=.01))
        result.append(dict(wl, case=row["case"]))
    return result


def shape(wl):
    return tuple(wl.get(k) for k in ("phase", "batch", "input_len", "output_len", "decode_steps"))


def controls(wl, target, method, flag):
    """Order contrasts by the proposed mechanism, then the original shape."""
    text = f"{target} {method} {flag}".casefold()
    if wl["phase"] == "prefill":
        if wl["input_len"] >= 4096 or any(k in text for k in ("attention", "gdn", "chunk")):
            return ["P2", "P3", "P1"], "相同总输入下比较长上下文与批量分块"
        return ["P1", "P2", "P3"], "固定输入长度，检查单请求和批量 Prefill"
    if any(k in text for k in ("attention", "kv_cache", "paged", "rope")) or wl["input_len"] >= 4096:
        return ["D3", "D7", "D4"], "固定批量 16，对比 1024 和 4096 初始 KV"
    if any(k in text for k in ("scheduler", "batch_admission", "preemption")):
        return ["D2", "D4", "D1"], "固定批量只能检查回退，调度收益另测 M1、M2"
    if wl["batch"] >= 128 or any(k in text for k in ("moe", "router", "expert", "allreduce", "all_reduce", "linear")):
        return ["D5", "D6", "D4"], "检查高并发扩展和通信开销，D5、D6 初始 KV 均为 512"
    if wl["batch"] <= 8 or any(k in text for k in ("gdn", "norm", "conv")):
        return ["D1", "D2", "D4"], "小批量下检查固定开销和访存"
    return ["D3", "D4", "D2"], "固定初始 KV，比较相邻批量"


def candidate(run: Path, plan: dict) -> dict:
    """Resolve one diagnosis and switch for both archive lookup and replay."""
    diag = lab.read(run / "diagnosis.json")
    change = lab.read(run / "change.json")
    target = diag["target"].removeprefix("vllm_ascend/")
    flag = change.get("flag") or ""
    resolution = resolve_operator(
        {
            "target": target,
            "method": diag["method"],
            "flag": flag,
            "phase": plan["phase"],
            "required_capabilities": ["pipeline_replay"],
        }
    )
    return dict(
        flag=flag,
        target=target,
        method=diag["method"],
        replay_supported=resolution.status == "resolved",
        replay_adapter=resolution.as_dict(),
    )


def _choose(original, engine, info, cases, evidence_map, context):
    if cases:
        if len(set(cases)) != len(cases):
            raise ValueError("场景编号重复")
        return dict(order=cases, reason="显式指定", selection_source="explicit")
    return op_planner.plan_controls(
        original,
        info["target"],
        info["method"],
        info["flag"],
        evidence_map=evidence_map if evidence_map and evidence_map["scenarios"] else None,
        expected_context_id=context,
        engine=engine,
        fallback_controls_fn=controls,
    )


def _workloads(original, engine, planned, limit):
    selected = [dict(original, case="source", reason="保留原实验形状、轮数和主指标")]
    skipped = dict(planned.get("skipped", {}))
    explicit = planned["selection_source"] == "explicit"
    for case in planned["order"]:
        if not explicit and len(selected) >= limit:
            skipped[case] = "达到含原实验的场景上限"
            continue
        if case not in profile_matrix.FIXED:
            raise ValueError("Quick 只支持固定 P、D 场景，M1/M2 另做动态诊断")
        try:
            (row,) = profile_matrix.scenarios("quick", [case], engine)
        except ValueError as exc:
            if explicit:
                raise
            skipped[case] = str(exc)
            continue
        if row["phase"] != original["phase"]:
            raise ValueError("不能为单阶段候选加入其他阶段的负载")
        wl = hub.canonical_workload(dict(original, **row))
        if shape(wl) == shape(original):
            skipped[case] = "已由原实验覆盖"
            continue
        selected.append(dict(wl, case=case, reason=planned["reason"]))
    return selected, skipped


def _explain_rows(source, selected, scenarios):
    seen = set()
    for row in selected:
        sid = source if row["case"] == "source" else row["case"]
        entries = scenarios.get(sid, [])
        new = {c["case_id"]: c for c in entries if c["case_id"] not in seen}
        seen.update(new)
        row.update(
            covered_cases=sorted({c["case_id"] for c in entries}),
            new_cases=sorted(new),
            priority_tags=sorted({t for c in new.values() for t in c.get("priority_tags", [])}),
            new_baseline_us=math.fsum(c["baseline_weight_us"] for c in new.values()),
        )
    return seen


def _coverage(original, selected, skipped, evidence_map, context):
    chosen = [row["case"] for row in selected[1:]]
    covered, uncovered = op_planner.coverage_for_selected(
        original, chosen, evidence_map, expected_context_id=context
    )
    scenarios = evidence_map["scenarios"]
    source = op_planner.fixed_scenario(original)
    seen = _explain_rows(source, selected, scenarios)
    for sid, rows in scenarios.items():
        if sid == source:
            skipped[sid] = "已由原实验覆盖"
        elif sid not in chosen and sid not in skipped:
            skipped[sid] = "无新增覆盖" if all(c["case_id"] in seen for c in rows) else "未指定"
    return dict(
        covered_cases=covered,
        uncovered_cases=uncovered,
        covered_baseline_us=math.fsum(row["new_baseline_us"] for row in selected),
        evidence_summary=dict(evidence_map, mapped_scenarios=sorted(scenarios)),
    )


def select(
    run: Path,
    plan: dict,
    cases: list[str] | None = None,
    limit: int = 3,
    evidence_map: dict | None = None,
    *,
    info: dict | None = None,
) -> dict:
    """Select fixed controls read-only. Refuse incompatible inputs even for explicit cases."""
    if limit < 1:
        raise ValueError("自动选择至少保留原实验")
    if plan.get("mode") != "live" or plan.get("verification_of") or plan.get("combination"):
        raise ValueError("请指定单候选的实机开发实验")
    original = hub.canonical_workload(plan)
    engine = plan["engine"]
    if (original["batch"] > engine["max_num_seqs"]
            or original["input_len"] + original["output_len"] > engine["max_model_len"]
            or original["phase"] == "decode" and original["batch"] > engine["max_num_batched_tokens"]):
        raise ValueError("原始负载超出引擎容量")
    info = info or candidate(run, plan)
    context = op_planner.context_id_for_plan(plan) if evidence_map is not None else None
    planned = _choose(original, engine, info, cases, evidence_map, context)
    selected, skipped = _workloads(original, engine, planned, limit)
    explanation = dict(covered_cases=[], uncovered_cases=[], evidence_summary=None)
    if evidence_map is not None:
        explanation = _coverage(original, selected, skipped, evidence_map, context)
    return {
        "run": run.name,
        "workspace": plan.get("workspace"),
        "devices": plan["devices"],
        **info,
        "workloads": selected,
        "skipped": skipped,
        **explanation,
        "selection_source": planned["selection_source"],
        "selection_reason": planned["reason"],
        "optional_development_order": lab.schedule(original["blocks"]),
        "handoff_starts": 0,
        "follow_up": ["M1", "M2"],
        "acceptance_passed": None,
    }


def combine(plans):
    """Make every arm see the same ordered prefix, including controls from other candidates."""
    seen = {}
    common = []
    for entry in plans:
        for row in entry["workloads"]:
            digest = hub.workload_sha256(row)
            if digest not in seen:
                seen[digest] = len(common)
                common.append(dict(hub.canonical_workload(row), case=f"W{len(common)}"))
            row["index"] = seen[digest]
    return common
