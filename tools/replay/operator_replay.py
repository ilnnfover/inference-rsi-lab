"""Shadow-only replay of the BF16 TP2 MM-AllReduce subgraph from aligned traces."""

import argparse
import csv
import math
import os
import re
import statistics
import subprocess
import tempfile
import time
from collections import Counter
from pathlib import Path

import lab
from tools.operator_lab import runner as _lab_runner
from tools.operator_lab import sources as _lab_sources
from tools.quick import quick_submissions as quick

WORKER = Path(__file__).with_name("mmar_worker.py")
FLAG = "VLLM_HUST_MM_ALLREDUCE_FUSED"
FLAGS = {"VLLM_HUST_MM_ALLREDUCE_FUSED", "qwen35_mm_allreduce_fused"}
# The pinned Qwen3.5-35B-A3B trace has one matching projection per text layer.
PROJECTIONS_PER_STEP = 40


def trace_counts(path, rank, steps):
    """Match only adjacent kernels in the same model and profiler step."""
    counts = Counter()
    prev = None
    with path.open(encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            mm, prev = prev, row
            if not mm or mm["Type"] not in ("MatMulV2", "MatMulV3") or row["Type"] != "hcom_allReduce_":
                continue
            step = mm["Step Id"]
            if (step not in steps or row["Step Id"] != step or not mm["Model ID"].isdecimal()
                    or mm["Model ID"] != row["Model ID"]
                    or mm["Device_id"] != rank or row["Device_id"] != rank):
                continue
            match = re.fullmatch(r"(\d+),2048;2048,2048", mm["Input Shapes"].strip('"'))
            if (not match or mm["Input Formats"] != "ND;ND" or mm["Input Data Types"] != "DT_BF16;DT_BF16"
                    or mm["Output Formats"] != "ND" or mm["Output Data Types"] != "DT_BF16"
                    or mm["Output Shapes"].strip('"') != f"{match[1]},2048"):
                continue
            counts[steps[step]["logical_step"], int(match[1])] += 1
    return counts


def profile_inputs(profile):
    return _lab_sources.profile_inputs(profile)


def extract(profile, sub):
    files, paths, plan, graph, steps, pairs = profile_inputs(profile)
    sizes = graph["cudagraph_capture_sizes"]
    env = plan["environment"]
    if (plan.get("mode") != "live" or plan["engine"] != lab.engine_config()
            or plan["engine"]["dtype"] != "bfloat16" or plan["engine"]["tensor_parallel_size"] != 2
            or plan["baseline"] != lab.catalog.switches()
            or env["commit"] != sub["base_commit"] or env["host_commit"] != sub["host_commit"]
            or lab.hub.workload_sha256(plan) != sub["workload_sha256"]):
        raise ValueError("采集基线或负载与提交不符")
    left, right = (trace_counts(profile / paths[r], r, steps[r]) for r in ("0", "1"))
    if left != right or len(left) != len(pairs) or any(len(v) != len(pairs) for v in steps.values()):
        raise ValueError("MM-AllReduce 形状、调用次数或逻辑步不匹配，请转整机验证")
    observed = []
    for pair in pairs:
        key = pair["logical_step"]
        tokens = pair["ranks"]["0"]["anchor"]["tokens"]
        matches = [(m, n) for (logical, m), n in left.items() if logical == key]
        if len(matches) != 1:
            raise ValueError("缺少唯一的 MM-AllReduce 执行形状")
        m, count = matches[0]
        if count != PROJECTIONS_PER_STEP:
            raise ValueError("采集未覆盖每步 40 个投影，请转整机验证")
        if not 0 < tokens <= m <= 8192 or (tokens != m and m != min((s for s in sizes if s >= tokens), default=None)):
            raise ValueError("调度 token 与实际执行行数不符")
        observed.append({"logical_step": key, "scheduled": tokens, "rows": m, "calls": count})
    lab.validate_files(profile, files)
    identity = {"submission_id": sub["submission_id"]} if "submission_id" in sub else {"run": sub["run"]}
    return {**identity, "binding_sha256": sub.get("binding_sha256") or sub["patch_sha256"],
            "workload_sha256": sub["workload_sha256"],
            "phase": plan["phase"], "profile": profile.name, "sources": files, "steps": observed}


def summarize(plan, reports):
    grouped = {m: [] for m in plan["shapes"]}
    if [r["rank"] for r in reports] != [0, 1]:
        raise ValueError("回放缺少独立双卡结果")
    for report in reports:
        if [x["rows"] for x in report["results"]] != plan["shapes"]:
            raise ValueError("回放形状与采集不符")
        for x in report["results"]:
            if (x["hit"] is not True or x["fallback"] is not True or x["graph_replayed"] is not True
                    or not math.isfinite(x["max_abs_error"]) or x["max_abs_error"] < 0
                    or x["x_stride"] != [2048, 1] or x["weight_stride"] != [2048, 1]):
                raise ValueError("回放未通过命中、回退或数值检查")
            for key in ("baseline", "candidate"):
                samples = x["samples_us"][key]
                if len(samples) != plan["rounds"] or not all(math.isfinite(t) and t > 0 for t in samples):
                    raise ValueError("缺失有效配对计时")
            grouped[x["rows"]].append(x)

    def slow_rank(ranks, method):
        return [max(pair) for pair in zip(*(x["samples_us"][method] for x in ranks), strict=True)]

    results = {}
    for m, ranks in grouped.items():
        base, fused = slow_rank(ranks, "baseline"), slow_rank(ranks, "candidate")
        results[m] = {"baseline_us": statistics.median(base), "candidate_us": statistics.median(fused),
                      "paired_gain": statistics.median(1 - b / a for a, b in zip(base, fused, strict=True)),
                      "max_abs_error": max(x["max_abs_error"] for x in ranks)}
    return results


def shadow(traces, subs, results):
    """Compare the sign of a call-weighted estimate with past dev signals, never gate submissions."""
    rows = []
    for trace, sub in zip(traces, subs, strict=True):
        expected_fp = sub.get("binding_sha256") or sub.get("patch_sha256")
        if (trace["submission_id"] != sub["submission_id"]
                or trace["workload_sha256"] != sub["workload_sha256"]
                or trace["binding_sha256"] != expected_fp):
            raise ValueError("历史提交与回放负载不符")
        total = {
            key: sum(step["calls"] * results[step["rows"]][key] for step in trace["steps"])
            for key in ("baseline_us", "candidate_us")
        }
        gain = 1 - total["candidate_us"] / total["baseline_us"]
        history = sub.get("dev_result") or {}
        verdict = history.get("verdict")
        primary = sub["workload"]["primary"]
        dev_gain = (history.get("gains") or {}).get(primary)
        comparison = "unknown"
        if (history.get("mismatches_count") == 0 and gain != 0 and history.get("primary") == primary
                and dev_gain is not None and math.isfinite(dev_gain)):
            if verdict == "review_signal" and dev_gain > 0:
                comparison = "same_direction" if gain > 0 else "would_miss_positive"
            elif verdict == "regression" and dev_gain < 0:
                comparison = "same_direction" if gain < 0 else "would_miss_regression"
        rows.append({"submission_id": sub["submission_id"], "phase": trace["phase"],
                     "operator_gain_estimate": gain, "dev_verdict": verdict,
                     "dev_gain": dev_gain,
                     "comparison": comparison, "next": "needs_engine"})
    return rows


def launch(folder, trial, *, worker=WORKER, timeout_s=240.0):
    env = lab.runtime_env(trial.plan, trial.engine)
    env.update(trial.plan["baseline"]["env"])
    _lab_runner.launch_dual_rank(
        folder,
        env=env,
        worker=worker,
        timeout_s=timeout_s,
        popen_fn=subprocess.Popen,
        killpg_fn=os.killpg,
        monotonic_fn=time.monotonic,
        sleep_fn=time.sleep,
    )


def replay_plan(traces, devices, patch_sha256, extract_only=False):
    shapes = sorted({step["rows"] for t in traces for step in t["steps"]})
    return {"scope": "operator_replay", "acceptance_passed": None, "extract_only": extract_only,
            "devices": devices, "traces": traces, "shapes": shapes, "seed": 42, "rounds": 8, "repeats": 20,
            "input": "synthetic_contiguous_bf16_nd", "trace_stride": None, "patch_sha256": patch_sha256,
            "worker_sha256": lab.digest(WORKER), "driver_sha256": lab.digest(Path(__file__))}


def measure(folder, trial, plan, owner):
    """Keep the source, plan and worker fixed for both local and submitted patches."""
    frozen = lab.evidence_files(folder)

    def check():
        trial.check()
        lab.validate_files(folder, frozen)
        if lab.digest(WORKER) != plan["worker_sha256"] or lab.digest(Path(__file__)) != plan["driver_sha256"]:
            raise ValueError("回放脚本变化")

    ids = lab._parse_tp2_devices(plan["devices"])
    with lab.node.acquire_devices(ids, owner, lab.NODE_CFG["locks_dir"]):
        locked = time.monotonic()
        try:
            check()
            launch(folder, trial)
            check()
        finally:
            occupied = time.monotonic() - locked
            lab.save(folder / "cost.json", {"locked_s": occupied, "card_minutes": occupied / 30})
    return occupied


def run(cases, devices, *, extract_only=False):
    start = time.monotonic()
    lab._parse_tp2_devices(devices)
    cfg = lab.NODE_CFG
    profiles = {sid: Path(p).resolve() for sid, p in cases}
    groups, pin = quick.load_groups([sid for sid, _ in cases], shared=False)
    (subs, path), = groups
    if any(s["flag"] not in FLAGS or s["target"] != "ops/linear.py" for s in subs):
        raise ValueError("仅支持 VLLM_HUST_MM_ALLREDUCE_FUSED（及历史 qwen35_mm_allreduce_fused），同一补丁其他路径请转整机验证")
    root = lab.RUNS / ".operator-replay"
    root.mkdir(parents=True, exist_ok=True)
    folder = Path(tempfile.mkdtemp(prefix="trial-", dir=root)).resolve()
    print(folder, flush=True)
    with lab.record_failure(folder, "operator-replay"):
        traces = [extract(profiles[s["submission_id"]], s) for s in subs]
        plan = replay_plan(traces, devices, subs[0]["patch_sha256"], extract_only)
        lab.save(folder / "replay.json", plan)
        if extract_only:
            return folder
        with lab.node.temporary_workspace("replay-", pin, cfg=cfg, seed_repo=lab.ENGINE) as ws:
            common = {"mode": "operator_replay", "devices": devices, "engine": lab.engine_config(),
                      "baseline": lab.catalog.switches(), "screen_script_sha256": lab.digest(Path(quick.__file__)),
                      "runtime_env_sha256": lab.digest(Path(cfg["runtime_env"]))}
            trial = quick.prepare(folder / "source", common, ws.engine, subs, path, shared=True)
            owner = dict(lab.node.identity(cfg), run=folder.name, stage="operator-replay", scope="experiment")
            occupied = measure(folder, trial, plan, owner)
        results = summarize(plan, [lab.read(folder / f"rank-{r}.json") for r in (0, 1)])
        comparisons = shadow(traces, subs, results)
        counts = Counter(row["comparison"] for row in comparisons)
        labels = ("same_direction", "would_miss_positive", "would_miss_regression", "unknown")
        lab.save(folder / "summary.json", {"scope": "operator_replay", "acceptance_passed": None,
                                          "wall_s": time.monotonic() - start, "card_minutes": occupied / 30,
                                          "results": results, "shadow": comparisons,
                                          "comparison_counts": {k: counts[k] for k in labels}})
    return folder


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", action="append", required=True, nargs=2, metavar=("SUBMISSION", "PROFILE"))
    parser.add_argument("--devices", required=True)
    parser.add_argument("--extract-only", action="store_true")
    args = parser.parse_args()
    run(args.case, args.devices, extract_only=args.extract_only)
