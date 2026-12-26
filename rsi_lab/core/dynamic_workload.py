"""Diagnostic arrivals for mixed, continuous and serving-smoke workloads."""

import asyncio
import hashlib
import json
import math
import random
import statistics
import time

from rsi_lab.core.alignment import percentile
from rsi_lab.core.evidence import save

SMOKE_QA_PROMPTS = (
    "What is 17 * 23? Show the calculation step by step and give the final integer answer.",
    "Write a Python function fib(n) that returns the n-th Fibonacci number iteratively.",
    "Explain in two concise sentences why KV cache reduces redundant computation during LLM decoding.",
    "请用一句话解释什么是注意力机制中的因果掩码（causal mask）。",
)


def requests_for(case):
    """Freeze request lengths, output budgets and seeds before launching either process."""
    if case == "M1":
        inputs = [128, 256, 512, 1024, 2048, 4096, 512, 128] * 2
    elif case == "M2":
        inputs = [128, 512, 1024, 256, 2048, 128, 256, 512] * 12
    elif case == "SMOKE":
        inputs = [128, 256, 512, 1024, 2048, 4096] * 2
        budgets = (16, 64, 32, 64, 16, 32)
        reqs = [
            {
                "id": i,
                "kind": "mixed",
                "seed": 1042 + i,
                "input_len": n,
                "max_tokens": budgets[i % len(budgets)],
            }
            for i, n in enumerate(inputs)
        ]
        offset = len(reqs)
        for j, text in enumerate(SMOKE_QA_PROMPTS):
            reqs.append(
                {
                    "id": offset + j,
                    "kind": "qa",
                    "seed": 2000 + j,
                    "input_len": None,
                    "prompt": text,
                    "max_tokens": 64,
                }
            )
        return reqs
    else:
        raise ValueError(case)
    return [
        {"id": i, "seed": 42 + i, "input_len": n, "max_tokens": (8, 64, 32, 128, 16)[i % 5]}
        for i, n in enumerate(inputs)
    ]


def summary(rows):
    start = min(row["start_s"] for row in rows)
    end = max(row["end_s"] for row in rows)
    elapsed = end - start
    if elapsed <= 0:
        raise ValueError("动态负载耗时必须为正数")
    peak = max(sum(r["start_s"] <= t < r["end_s"] for r in rows) for t in (r["start_s"] for r in rows))
    result = {
        "requests": len(rows), "peak_in_flight": peak, "elapsed_s": elapsed,
        "output_tokens_per_s": sum(row["output_len"] for row in rows) / elapsed,
    }
    for key in ("ttft_s", "tpot_s", "e2e_s"):
        values = [r[key] for r in rows if r[key] is not None]
        result[key] = {
            "samples": len(values),
            "mean": statistics.mean(values) if values else None,
            "p95": percentile(values, .95) if values else None,
            "p99": percentile(values, .99) if values else None,
        }
    return result


def _latency_metric(b0_val, b1_val):
    if b0_val is None or b1_val is None or b0_val <= 0 or b1_val <= 0:
        return {"b0_s": b0_val, "b1_s": b1_val, "gain": None}
    return {"b0_s": b0_val, "b1_s": b1_val, "gain": 1.0 - b1_val / b0_val}


def evaluate_serving_smoke(b0_rows, b1_rows, *, max_regression=0.02, long_input_threshold=2048):
    """Evaluate paired B0 vs B1 serving-smoke rows for token parity and mixed-batch regressions."""
    if type(max_regression) not in (int, float) or not math.isfinite(max_regression) or not 0 < max_regression < 1:
        raise ValueError("max_regression 必须在 (0, 1) 内")
    if type(long_input_threshold) is not int or long_input_threshold < 1:
        raise ValueError("long_input_threshold 必须为正整数")
    if not b0_rows or not b1_rows or len(b0_rows) != len(b1_rows):
        raise ValueError("B0 与 B1 请求记录为空或数量不一致")
    b0_map = {row["id"]: row for row in b0_rows}
    b1_map = {row["id"]: row for row in b1_rows}
    if len(b0_map) != len(b0_rows) or set(b0_map) != set(b1_map):
        raise ValueError("B0 与 B1 请求编号集合不一致")

    mismatches = []
    qa_count = 0
    mixed_count = 0
    qa_mismatches = 0
    mixed_mismatches = 0
    ordered_b0 = []
    ordered_b1 = []
    for req_id in sorted(b0_map):
        r0 = b0_map[req_id]
        r1 = b1_map[req_id]
        for key in ("kind", "input_len", "max_tokens", "prompt"):
            if r0.get(key) != r1.get(key):
                raise ValueError(f"请求 {req_id} 的 {key} 在 B0/B1 间不一致")
        ordered_b0.append(r0)
        ordered_b1.append(r1)
        kind = r0.get("kind") or ("qa" if r0.get("prompt") is not None else "mixed")
        if kind == "qa":
            qa_count += 1
        else:
            mixed_count += 1
        if (
            r0.get("output_sha256") != r1.get("output_sha256")
            or r0.get("output_len") != r1.get("output_len")
            or r0.get("finish_reason") != r1.get("finish_reason")
        ):
            if kind == "qa":
                qa_mismatches += 1
            else:
                mixed_mismatches += 1
            mismatches.append(
                {
                    "id": req_id,
                    "kind": kind,
                    "input_len": r0.get("input_len"),
                    "b0_output_len": r0.get("output_len"),
                    "b1_output_len": r1.get("output_len"),
                    "b0_finish_reason": r0.get("finish_reason"),
                    "b1_finish_reason": r1.get("finish_reason"),
                    "b0_sha256": r0.get("output_sha256"),
                    "b1_sha256": r1.get("output_sha256"),
                    "b0_tokens_head": r0.get("tokens_head"),
                    "b1_tokens_head": r1.get("tokens_head"),
                }
            )

    b0_sum = summary(ordered_b0)
    b1_sum = summary(ordered_b1)
    long_b0 = [r["ttft_s"] for r in ordered_b0 if (r.get("input_len") or 0) >= long_input_threshold and r.get("ttft_s") is not None]
    long_b1 = [r["ttft_s"] for r in ordered_b1 if (r.get("input_len") or 0) >= long_input_threshold and r.get("ttft_s") is not None]
    long_b0_p95 = percentile(long_b0, 0.95) if long_b0 else None
    long_b1_p95 = percentile(long_b1, 0.95) if long_b1 else None

    tput_b0 = b0_sum["output_tokens_per_s"]
    tput_b1 = b1_sum["output_tokens_per_s"]
    metrics = {
        "ttft_p95": _latency_metric(b0_sum["ttft_s"]["p95"], b1_sum["ttft_s"]["p95"]),
        "ttft_mean": _latency_metric(b0_sum["ttft_s"]["mean"], b1_sum["ttft_s"]["mean"]),
        "tpot_p95": _latency_metric(b0_sum["tpot_s"]["p95"], b1_sum["tpot_s"]["p95"]),
        "tpot_mean": _latency_metric(b0_sum["tpot_s"]["mean"], b1_sum["tpot_s"]["mean"]),
        "long_ttft_p95": _latency_metric(long_b0_p95, long_b1_p95),
        "e2e_p95": _latency_metric(b0_sum["e2e_s"]["p95"], b1_sum["e2e_s"]["p95"]),
        "output_tokens_per_s": {
            "b0": tput_b0,
            "b1": tput_b1,
            "gain": (tput_b1 / tput_b0 - 1.0) if tput_b0 > 0 else None,
        },
    }

    reasons = []
    if mismatches:
        reasons.append(f"token_mismatch:{len(mismatches)}/{len(ordered_b0)}")
    for key, label in (
        ("ttft_p95", "ttft_p95_regression"),
        ("tpot_p95", "tpot_p95_regression"),
        ("long_ttft_p95", "long_ttft_p95_regression"),
    ):
        g = metrics[key]["gain"]
        if g is not None and g < -max_regression - 1e-12:
            reasons.append(f"{label}:{g * 100:+.2f}%")

    return {
        "status": "pass" if not reasons else "fail",
        "reasons": reasons,
        "max_regression": max_regression,
        "long_input_threshold": long_input_threshold,
        "requests": len(ordered_b0),
        "qa_requests": qa_count,
        "mixed_requests": mixed_count,
        "mismatches_count": len(mismatches),
        "qa_mismatches_count": qa_mismatches,
        "mixed_mismatches_count": mixed_mismatches,
        "mismatches": mismatches,
        "metrics": metrics,
        "b0": b0_sum,
        "b1": b1_sum,
    }


async def run_dynamic(engine, folder, arm, plan, timing, prefix=""):
    from vllm import SamplingParams

    is_smoke = plan.get("mode") == "serving_smoke"
    allowed = ("smoke-B0", "smoke-B1", "B0", "B1") if is_smoke else ("profile", "R0")
    if arm not in allowed:
        raise ValueError("Serving Smoke 仅支持 B0/B1 对照" if is_smoke else "动态诊断仅支持采集和独立基线计时")
    requests = plan["requests"]
    prompts = []
    for req in requests:
        if isinstance(req.get("prompt"), str):
            prompts.append(req["prompt"])
        else:
            rng = random.Random(req["seed"])
            prompts.append({"prompt_token_ids": [rng.randrange(1000, 32000) for _ in range(req["input_len"])]})
    first_token = asyncio.Event()
    slots = asyncio.Semaphore(plan["batch"])

    async def generate(prompt, ident, budget, notify=False):
        params = SamplingParams(temperature=0, max_tokens=budget, ignore_eos=False, detokenize=False)
        start = time.perf_counter()
        first = None
        async for out in engine.generate(prompt, params, prefix + ident):
            if first is None and out.outputs and out.outputs[0].token_ids:
                first = time.perf_counter()
                if notify:
                    first_token.set()
        end = time.perf_counter()
        if first is None or not out.finished or not out.outputs:
            raise ValueError(f"请求 {ident} 未正常完成")
        tokens = out.outputs[0].token_ids
        if not 0 < len(tokens) <= budget or out.outputs[0].finish_reason not in ("stop", "length"):
            raise ValueError(f"请求 {ident} 输出或结束原因异常")
        return {
            "start_s": start, "end_s": end, "ttft_s": first - start, "e2e_s": end - start,
            "tpot_s": (end - first) / (len(tokens) - 1) if len(tokens) > 1 else None,
            "output_len": len(tokens), "finish_reason": out.outputs[0].finish_reason,
            "output_sha256": hashlib.sha256(json.dumps(list(tokens)).encode()).hexdigest(),
            "tokens_head": list(tokens[:16]),
        }

    async def submit(req):
        i = req["id"]
        if plan["case"] in ("M1", "SMOKE") and i >= plan["batch"] // 2:
            await first_token.wait()
        async with slots:
            return {**req, **await generate(prompts[i], str(i), req["max_tokens"], notify=True)}

    start = time.perf_counter()
    await generate(prompts[0], "warmup", 4)
    timing["warmup_s"] = time.perf_counter() - start
    if arm == "profile":
        await engine.start_profile()
    try:
        async with asyncio.TaskGroup() as group:
            tasks = [group.create_task(submit(req)) for req in requests]
        rows = [task.result() for task in tasks]
    finally:
        if arm == "profile":
            await engine.stop_profile()
    save(folder / f"{arm}.requests.json", rows)
    timing.update(measurement_s=max(r["end_s"] for r in rows) - min(r["start_s"] for r in rows), rounds=1)
