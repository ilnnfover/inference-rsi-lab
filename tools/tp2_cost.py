"""Report TP2 load-order comparisons separately from amortization estimates."""

import argparse
import json
import math
import re
import statistics
from pathlib import Path


def order(log, offset):
    hits = re.findall(r"RSI TP2 order rank=(\d+) offset=(\d+) tensors=(\d+)", log.read_text(errors="replace"))
    if sorted((rank, mode) for rank, mode, _ in hits) != [("0", str(int(offset))), ("1", str(int(offset)))]:
        raise ValueError("缺少每个 rank 的 TP2 读取顺序证据")
    counts = {rank: int(n) for rank, _, n in hits}
    if not min(counts.values()) or len(set(counts.values())) != 1:
        raise ValueError("双卡读取张量数量不一致")
    return counts


def projection(base, fill, reuse):
    saving = base - reuse
    extra = fill - base
    values = {}
    for n in (2, 4, 8):
        direct = n * base
        with_shards = fill + (n - 1) * reuse
        values[str(n)] = {"original_s": direct, "sharded_s": with_shards,
                          "saved_card_minutes": (direct - with_shards) / 30}
    return {"process_s_saved": saving, "fill_extra_s": extra,
            "break_even_starts": 1 + math.ceil(max(extra, 0) / saving) if saving > 0 else None,
            "estimates": values}


def reference_drift(control, workloads):
    checks = []
    for metric, wl in zip(control["workloads"], workloads, strict=True):
        if metric["phase"] != wl["phase"] or metric["primary"] != wl["primary"]:
            raise ValueError("首尾对照和登记负载不符")
        delta = metric["ratio"] - 1
        limit = wl["noise_floor"]
        if not math.isfinite(delta) or not math.isfinite(limit) or limit < 0:
            raise ValueError("缺少有效的对照或漂移阈值")
        checks.append({"phase": wl["phase"], "delta": delta, "limit": limit,
                       "stable": abs(delta) <= limit})
    if not checks:
        raise ValueError("缺少对照负载")
    return checks


def cpu_report(summary, workloads):
    """The first use includes construction. Charge release even in a one-start estimate."""
    rows = summary["arms"]
    if [r["variant"] for r in rows] != ["start", "serial", "parallel", "again", "end"]:
        raise ValueError("CPU 分片实验缺少对照或顺序错误")
    for row in rows:
        wall = row["arm_wall_s"]
        if row["status"] != "complete" or not math.isfinite(wall) or not wall >= row["process_s"] > 0:
            raise ValueError("分片实验计时不完整")
    start, serial, parallel, again, end = rows
    setup = summary["cpu_runtime"]["setup_s"]
    if not math.isfinite(setup) or setup < 0:
        raise ValueError("锁外 CPU 初始化计时无效")
    for row in (serial, parallel, again):
        measured = row["cpu_shards"]
        if measured.get("fallback") or set(map(str, measured["wait_s"])) != {"0", "1"}:
            raise ValueError("双卡分片未全部就绪")
        if row is not again:
            checks = measured["checks"]
            if len(checks) != 2 or any(c["differences"] or c["checked"] != c["native"]
                                       or c["checked"] <= 0 for c in checks):
                raise ValueError("双卡分片校验失败")
    drift = reference_drift(end, workloads)
    candidates = {r["variant"]: reference_drift(r, workloads) for r in (serial, parallel, again)}
    release = again["cpu_shards"]["release_s"]
    if not math.isfinite(release) or not 0 <= release <= again["arm_wall_s"]:
        raise ValueError("分片回收计时无效")
    baseline = start["arm_wall_s"] + end["arm_wall_s"]
    spread = abs(start["arm_wall_s"] - end["arm_wall_s"])
    first = parallel["arm_wall_s"] + release
    double = parallel["arm_wall_s"] + again["arm_wall_s"]
    reasons = [] if all(c["stable"] for c in drift) else ["reference_drift"]
    result = {"scope": "clean_cpu_shards", "acceptance_passed": None,
              "reference_drift": drift, "candidate_drift": candidates, "control_spread_s": spread,
              "cpu_setup_s": setup, "serial_s": serial["arm_wall_s"] + setup,
              "observed_card_minutes": summary["card_minutes"]}
    for n, old, held in ((1, baseline / 2, first), (2, baseline, double)):
        new = held + setup
        blockers = list(reasons)
        for name in ("parallel", "again")[:n]:
            if not all(c["stable"] for c in candidates[name]):
                blockers.append(name + "_drift")
        if old - new <= n * spread:
            blockers.append("saving_within_control_spread_or_negative")
        result[str(n)] = {
            "control_s": old, "parallel_s": new, "incomparable": blockers,
            "saved_s": None if blockers else old - new,
            "saved_card_minutes": None if blockers else (old - held) / 30,
        }
    return result


def report(summary, workloads):
    rows = summary["arms"]
    variants = [r["variant"] for r in rows]
    if "parallel" in variants:
        return cpu_report(summary, workloads)
    old = ["start", "fill", "reuse-1", "reuse-2", "end"]
    paired = ["start", "fill", "reuse-key-1", "reuse-offset-1", "reuse-offset-2", "reuse-key-2", "end"]
    if variants not in (old, paired) or any(r["status"] != "complete" for r in rows):
        raise ValueError("需要完整的 TP2 分片对照")
    baseline = [rows[0]["process_s"], rows[-1]["process_s"]]
    checks = reference_drift(rows[-1], workloads)
    result = {"scope": "process_only_estimates", "acceptance_passed": None,
              "reference_drift": checks,
              "observed_card_minutes": summary["card_minutes"],
              "control_spread_s": abs(baseline[0] - baseline[1])}
    if variants == paired and len({tuple(sorted(r["tensors"].items())) for r in rows[2:-1]}) != 1:
        raise ValueError("分片数量变化")
    for name, group in (("key", [rows[2], rows[-2]]), ("offset", rows[3:5] if variants == paired else [])):
        if not group:
            continue
        times = [r["process_s"] for r in group]
        reasons = []
        if not all(c["stable"] for c in checks):
            reasons.append("reference_drift")
        if statistics.mean(baseline) - statistics.mean(times) <= result["control_spread_s"]:
            reasons.append("saving_within_control_spread_or_negative")
        result[name] = {
            "process_s": times, "load_model_s": [r["load_model_s"] for r in group],
            "incomparable": reasons,
            "mean": None if reasons else projection(statistics.mean(baseline), rows[1]["process_s"],
                                                     statistics.mean(times)),
            "conservative": None if reasons else projection(min(baseline), rows[1]["process_s"], max(times)),
        }
    if "offset" in result:
        result["paired_load_model_saved_s"] = [
            a - b for a, b in zip(result["key"]["load_model_s"], result["offset"]["load_model_s"], strict=True)
        ]
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("summary", type=Path)
    args = parser.parse_args()
    plan = json.loads(args.summary.with_name("probe.json").read_text())
    summary = json.loads(args.summary.read_text())
    if plan["order"] != [r["variant"] for r in summary["arms"]]:
        raise ValueError("计划和实测的启动顺序不符")
    print(json.dumps(report(summary, plan["workloads"]), indent=2, allow_nan=False))
