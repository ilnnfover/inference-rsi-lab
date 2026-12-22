"""GDN 独立回放的离散行数规划。所有补点仅作探索，真实图缺口另行采集。"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from itertools import pairwise
from typing import Any

from hub_records import canonical_sha256

from .adapters.gdn_decode_preprocess import MAX_FUSED_DECODE_TOKENS
from .contracts import is_positive_int, make_case_id, make_route_key

_LAYOUT = (
    "packed_width",
    "key_heads",
    "value_heads",
    "head_dim",
    "dtype",
    "packed_stride",
    "a_stride",
    "b_stride",
)
_PRIORITY = {"reversal": 0, "near_noise": 1, "boundary_neighbor": 2, "coverage_hole": 3}


@dataclass(frozen=True)
class Point:
    """单个已测输入。score 单位为微秒，只由生产调用贡献。"""

    case: dict[str, Any]
    result: dict[str, Any]
    score: float


def _valid_stride(stride, width):
    return (
        isinstance(stride, list)
        and len(stride) == 2
        and all(is_positive_int(n) for n in stride)
        and stride[1] == 1
        and stride[0] >= width
    )


def _legal(case):
    if case.get("in_native_guard") is not True or case.get("phase") != "decode":
        return False
    if not all(is_positive_int(case[k]) for k in ("op_rows", "key_heads", "value_heads")):
        return False
    if case["op_rows"] > MAX_FUSED_DECODE_TOKENS or case["dtype"] != "bfloat16":
        return False
    heads = case["value_heads"]
    if (
        case["head_dim"] != 128
        or heads != 2 * case["key_heads"]
        or case["packed_width"] != 256 * heads
    ):
        return False
    for field, width in (
        ("packed_stride", case["packed_width"]),
        ("a_stride", heads),
        ("b_stride", heads),
    ):
        if not _valid_stride(case.get(field), width):
            return False
    return True


def _family(case):
    # 只在同一来源图语义内定位边界。旧版按行数推导的键不证明存在某个真实图。
    if "probe_family" in case:
        return case["probe_family"]
    graph = case["route_key"]
    observed = case["field_origins"].get("graph_key") == "observed"
    return canonical_sha256(
        {
            "layout": {k: case[k] for k in _LAYOUT},
            "origins": {k: case["field_origins"].get(k) for k in _LAYOUT},
            "configured": case["configured_graph_mode"],
            "mode": graph["runtime_mode"],
            "graph_key": graph["graph_key"] if observed else None,
            "padding_class": case.get("padding_class"),
        }
    )


def _probe_case(base, rows, family):
    layout = {k: base[k] for k in _LAYOUT}
    static = {k: layout[k] for k in ("key_heads", "value_heads", "head_dim", "dtype")}
    rk, route = make_route_key(
        runtime_mode="UNKNOWN", graph_key=None, static_features=dict(static, op_rows=rows)
    )
    cid = make_case_id(
        context_id=base["context_id"],
        operator_id=base["operator_id"],
        callsite="independent_probe",
        phase="decode",
        inputs=layout,
        logical_tokens=rows,
        op_rows=rows,
    )
    return {
        "case_id": cid,
        "context_id": base["context_id"],
        "operator_id": base["operator_id"],
        "route_key_id": rk,
        "route_key": route,
        "phase": "decode",
        **layout,
        "probe_family": family,
        "op_rows": rows,
        "logical_tokens": rows,
        "configured_graph_mode": base["configured_graph_mode"],
        "runtime_mode": "UNKNOWN",
        "observed_logical_tokens": [],
        "in_native_guard": True,
        "role": "boundary",
        "required_for_dispatch": False,
        "weight": 0.0,
        "source_kind": "derived",
        "missing_required_fields": ["graph_key", "runtime_mode"],
        "field_origins": {
            **dict.fromkeys(layout, "derived"),
            "op_rows": "synthetic",
            "logical_tokens": "synthetic",
            "runtime_mode": "unknown",
            "graph_key": "unknown",
        },
        # worker 需要输入摘要。合成输入有独立身份，不拷贝采集的调用记录。
        "occurrences": [{"inputs_sha256": canonical_sha256({"synthetic": cid}), "calls": 0}],
    }


def _reason(left, right):
    a, b = left.result, right.result
    if (a["status"] == "win") != (b["status"] == "win"):
        return "reversal"
    if "inconclusive" in (a["status"], b["status"]):
        return "near_noise"
    return "coverage_hole"


def _intervals(measured):
    ordered = sorted(measured)
    for lo, hi in pairwise(ordered):
        if hi - lo > 1 and measured[lo].result["metrics"] and measured[hi].result["metrics"]:
            yield (lo + hi) // 2, _reason(measured[lo], measured[hi]), [lo, hi]
    yield from _boundary_neighbors(measured, ordered)


def _boundary_neighbors(measured, ordered):
    # 单点或已定位到相邻整数的反转只向原始边界外扩一行，避免不断向外漂移。
    anchors = [n for n in ordered if "probe_family" not in measured[n].case]
    for n in anchors:
        point = measured[n]
        if not point.result["metrics"]:
            continue
        for delta in (-1, 1):
            adjacent = measured.get(n - delta)
            if len(anchors) == 1 or (
                adjacent
                and adjacent.result["metrics"]
                and _reason(point, adjacent) != "coverage_hole"
            ):
                yield n + delta, "boundary_neighbor", [n]


def next_cases(points: list[Point]) -> list[dict[str, Any]]:
    """返回同一 GDN 实验未测的合法行数、原因和负载，按优先级、生产成本、行数排序。"""
    families = defaultdict(dict)
    for point in sorted(points, key=lambda p: (-p.score, p.case["case_id"])):
        if _legal(point.case):
            families[_family(point.case)].setdefault(point.case["op_rows"], point)
    proposals = []
    for family, measured in families.items():
        proposals.extend(_proposals(family, measured))
    return _unique_inputs(proposals, points)


def _unique_inputs(proposals, points):
    # worker 只收到合成的满行输入。同图填充和满行的建议保留各自来源，但只启动一次。
    attempted = {p.case["case_id"] for p in points}
    scores = {p.case["case_id"]: p.score for p in points}
    proposals.sort(key=lambda x: (x["priority"], -x["value_score"], x["case_id"]))
    unique = {}
    for probe in proposals:
        cid = probe["case_id"]
        if cid in attempted:
            continue
        job = unique.setdefault(cid, probe)
        job.setdefault("sources", []).append(
            {"reason": probe["reason"], "endpoints": probe["endpoints"]}
        )
        job["endpoints"] = sorted(set(job["endpoints"]) | set(probe["endpoints"]))
        job["value_score"] = sum(scores[endpoint] for endpoint in job["endpoints"])
    return sorted(
        unique.values(),
        key=lambda x: (x["priority"], -x["value_score"], x["op_rows"], x["case_id"]),
    )


def _proposals(family, measured):
    for rows, reason, ends in _intervals(measured):
        if not 1 <= rows <= MAX_FUSED_DECODE_TOKENS or rows in measured:
            continue
        endpoints = [measured[n] for n in ends]
        workload = _probe_case(endpoints[0].case, rows, family)
        yield (
            {
                "case_id": workload["case_id"],
                "op_rows": rows,
                "reason": reason,
                "priority": _PRIORITY[reason],
                "value_score": sum(p.score for p in endpoints),
                "endpoints": [p.case["case_id"] for p in endpoints],
                "workload": workload,
            }
        )
