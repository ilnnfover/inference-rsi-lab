"""Exact read-only recomputation of legacy archive formats (no schema upgrades)."""

from __future__ import annotations

import math
import statistics
from typing import Any


def recompute_legacy_subgraph(plan: dict[str, Any], reports: list[dict[str, Any]]) -> dict[str, Any]:
    """Recompute legacy synthetic_subgraph using per-rank median THEN max across ranks."""
    if not isinstance(plan, dict) or plan.get("scope") != "synthetic_subgraph":
        raise ValueError(f"非法的旧子图归档 scope: {plan.get('scope') if isinstance(plan, dict) else None!r}")
    if "schema_version" in plan and plan["schema_version"] is not None:
        raise ValueError("旧 synthetic_subgraph 不应包含新 schema_version")
    if [r.get("rank") for r in reports] != [0, 1]:
        raise ValueError("缺少双卡回放结果")
    methods = ["reference", "candidate"] if plan.get("candidate_sha256") else ["reference"]
    rounds = plan.get("rounds")
    if not isinstance(rounds, int) or isinstance(rounds, bool) or rounds <= 0:
        raise ValueError("旧子图回放 rounds 无效")
    rows = []
    for case, a, b in zip(plan["cases"], *(r["results"] for r in reports), strict=True):
        if any(x.get("op") != case["op"] or x.get("validated") is not True for x in (a, b)):
            raise ValueError("算子数值验证不完整")
        row: dict[str, Any] = {"op": case["op"]}
        for key in methods:
            samples = [x[key] for x in (a, b)]
            if any(
                len(s) != rounds
                or any(not isinstance(t, (int, float)) or isinstance(t, bool) or not math.isfinite(t) or t <= 0 for t in s)
                for s in samples
            ):
                raise ValueError("回放计时不完整")
            row[key + "_us"] = max(map(statistics.median, samples))
        if len(methods) == 2:
            row["speedup"] = row["reference_us"] / row["candidate_us"]
        rows.append(row)
    return {"scope": "synthetic_subgraph", "acceptance_passed": None, "results": rows}


def recompute_legacy_mmar(plan: dict[str, Any], reports: list[dict[str, Any]]) -> dict[str, Any]:
    """Recompute legacy operator_replay (MM-AllReduce) using per-round slow rank."""
    if not isinstance(plan, dict) or plan.get("scope") != "operator_replay":
        raise ValueError(f"非法的旧 MMAR 归档 scope: {plan.get('scope') if isinstance(plan, dict) else None!r}")
    if "schema_version" in plan and plan["schema_version"] is not None:
        raise ValueError("旧 operator_replay 不应包含新 schema_version")
    if [r.get("rank") for r in reports] != [0, 1]:
        raise ValueError("回放缺少独立双卡结果")
    shapes = plan["shapes"]
    rounds = plan["rounds"]
    grouped: dict[int, list[dict[str, Any]]] = {m: [] for m in shapes}
    for report in reports:
        if [x.get("rows") for x in report["results"]] != shapes:
            raise ValueError("回放形状与采集不符")
        for x in report["results"]:
            if (
                x.get("hit") is not True
                or x.get("fallback") is not True
                or x.get("graph_replayed") is not True
                or not isinstance(x.get("max_abs_error"), (int, float))
                or not math.isfinite(x["max_abs_error"])
                or x["max_abs_error"] < 0
                or x.get("x_stride") != [2048, 1]
                or x.get("weight_stride") != [2048, 1]
            ):
                raise ValueError("回放未通过命中、回退或数值检查")
            for key in ("baseline", "candidate"):
                samples = x["samples_us"][key]
                if len(samples) != rounds or not all(
                    isinstance(t, (int, float)) and not isinstance(t, bool) and math.isfinite(t) and t > 0
                    for t in samples
                ):
                    raise ValueError("缺失有效配对计时")
            grouped[x["rows"]].append(x)

    def slow_rank(ranks: list[dict[str, Any]], method: str) -> list[float]:
        return [max(pair) for pair in zip(*(x["samples_us"][method] for x in ranks), strict=True)]

    results: dict[str, dict[str, float]] = {}
    for m, ranks in grouped.items():
        base, fused = slow_rank(ranks, "baseline"), slow_rank(ranks, "candidate")
        results[str(m)] = {
            "baseline_us": statistics.median(base),
            "candidate_us": statistics.median(fused),
            "paired_gain": statistics.median(1.0 - b / a for a, b in zip(base, fused, strict=True)),
            "max_abs_error": max(x["max_abs_error"] for x in ranks),
        }
    return {
        "scope": "operator_replay",
        "acceptance_passed": None,
        "patch_sha256": plan["patch_sha256"],
        "shapes": shapes,
        "results": results,
    }


def compare_history_direction(
    *,
    operator_gain: float | None,
    dev_verdict: str | None,
    dev_gain: float | None,
    mismatches_count: int | None,
    primary_match: bool,
) -> str:
    """Four-way comparison between historical operator estimate and dev signal."""
    if (
        mismatches_count == 0
        and primary_match
        and operator_gain is not None
        and math.isfinite(operator_gain)
        and operator_gain != 0
        and dev_gain is not None
        and math.isfinite(dev_gain)
    ):
        if dev_verdict == "review_signal" and dev_gain > 0:
            return "same_direction" if operator_gain > 0 else "would_miss_positive"
        if dev_verdict == "regression" and dev_gain < 0:
            return "same_direction" if operator_gain < 0 else "would_miss_regression"
    return "unknown"
