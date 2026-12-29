"""#224 service review and local C8 trial limits. No state changes."""

import math

METRICS = ("q", "ttft", "tpot")
LIMIT = 0.01
# #224 C8: maximum observed absolute R1/R0 drift in three complete trials.
# Frozen separately from the original signals, not a confidence interval.
TRIAL_DRIFT = {
    "4096-formal": {
        "q": 0.012439489469162401,
        "ttft": 0.02587859269440429,
        "tpot": 0.0181462180584,
    },
    "16384-formal": {
        "q": 0.0012561816873040144,
        "ttft": 0.020510682995590557,
        "tpot": 0.007315270282900244,
    },
}
REVIEW_LIMIT = 0.03


def _severity(loss: float) -> str:
    # A computed 101/100 - 1 can exceed the inclusive boundary by one ulp.
    if loss > REVIEW_LIMIT + 1e-12:
        return "stop"
    return "review" if loss > LIMIT + 1e-12 else "clear"


def _window(row: dict, order: list[str]) -> dict:
    arms = row["arms"]
    if set(arms) != set(order):
        raise ValueError("期望完整 R0、候选、R1 三臂")
    metrics = {}
    for name in METRICS:
        values = [arms[k][name] for k in order]
        if not all(type(x) in (int, float) and math.isfinite(x) and x > 0 for x in values):
            raise ValueError(f"{name} 必须是有限正数")
        r0, candidate, r1 = values
        sign = 1 if name == "q" else -1
        metrics[name] = {
            "drift": abs(r1 / r0 - 1),
            "gain_R0": sign * (candidate / r0 - 1),
            "gain_R1": sign * (candidate / r1 - 1),
        }
        if "gain_vs_R0_R1" in row:
            left, right = row["gain_vs_R0_R1"]
            for label, saved in (("gain_R0", left[name]), ("gain_R1", right[name])):
                if type(saved) not in (float, int) or not math.isclose(
                    saved, metrics[name][label], abs_tol=1e-12
                ):
                    raise ValueError(f"{name} 与原报告 {label} 不一致")
    return {
        "original": row["signal"],
        "reference": _severity(max(v["drift"] for v in metrics.values())),
        "candidate": _severity(max(-min(v["gain_R0"], v["gain_R1"]) for v in metrics.values())),
        "metrics": metrics,
    }


def review(plan: dict, report: dict) -> dict:
    """复核已审计的 4K 主窗和 16K 保护窗，倍率为小数，仅报告性能。"""
    order = plan["order"]
    c8 = plan["c8"]
    primary = plan["primary"].split()[:3]
    if not (
        len(order) == len(set(order)) == 3
        and order[::2] == ["R0", "R1"]
        and plan["noise"] == LIMIT
        and tuple(plan["guard"]) == METRICS
        and plan["holdout"] == "16384-formal"
        and primary in (["4096-formal", "mean", "TPOT"], ["4096-formal", "mean", "TTFT"])
        and [
            c8[k]
            for k in (
                "concurrency",
                "warmup_seconds",
                "formal_arrival_seconds",
                "max_output_tokens",
            )
        ]
        == [8, 60, 300, 256]
        and c8["drain_all"] is True
        and report["acceptance_passed"] is None
    ):
        raise ValueError("需要 #224 的 C8 三臂诊断计划与报告")
    windows = {key: _window(report["windows"][key], order) for key in (primary[0], plan["holdout"])}
    target = windows[primary[0]]["metrics"][primary[2].lower()]
    improved = min(target["gain_R0"], target["gain_R1"]) > LIMIT + 1e-12
    # Compare each loss to its own control range, never offset it with another gain.
    trial = min(target["gain_R0"], target["gain_R1"]) > max(
        LIMIT, TRIAL_DRIFT[primary[0]][primary[2].lower()]
    ) and all(
        max(value["drift"], -value["gain_R0"], -value["gain_R1"])
        <= TRIAL_DRIFT[key][metric] + 1e-12
        for key, window in windows.items()
        for metric, value in window["metrics"].items()
    )
    flags = {w[k] for w in windows.values() for k in ("reference", "candidate")}
    diagnosis = "clear" if improved else "inconclusive"
    if "stop" in flags:
        diagnosis = "stop"
    elif "review" in flags:
        diagnosis = "review"
    return {
        "diagnosis": diagnosis,
        "trial_performance": trial,
        "candidate": order[1],
        "primary_gain_over_limit": improved,
        "windows": windows,
        "acceptance_passed": None,
    }
