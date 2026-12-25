"""Diagnostic arrivals for the mixed and continuous cases, separate from A/B timing."""

import asyncio
import hashlib
import json
import random
import statistics
import time

from rsi_lab.core.alignment import percentile
from rsi_lab.core.evidence import save


def requests_for(case):
    """Freeze request lengths, output budgets and seeds before launching either process."""
    if case == "M1":
        inputs = [128, 256, 512, 1024, 2048, 4096, 512, 128] * 2
    elif case == "M2":
        inputs = [128, 512, 1024, 256, 2048, 128, 256, 512] * 12
    else:
        raise ValueError(case)
    return [
        {"id": i, "seed": 42 + i, "input_len": n, "max_tokens": (8, 64, 32, 128, 16)[i % 5]}
        for i, n in enumerate(inputs)
    ]


def summary(rows):
    start = min(row["start_s"] for row in rows)
    end = max(row["end_s"] for row in rows)
    peak = max(sum(r["start_s"] <= t < r["end_s"] for r in rows) for t in (r["start_s"] for r in rows))
    result = {
        "requests": len(rows), "peak_in_flight": peak, "elapsed_s": end - start,
        "output_tokens_per_s": sum(row["output_len"] for row in rows) / (end - start),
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


async def run_dynamic(engine, folder, arm, plan, timing, prefix=""):
    from vllm import SamplingParams

    if arm not in ("profile", "R0"):
        raise ValueError("动态诊断仅支持采集和独立基线计时")
    requests = plan["requests"]
    prompts = []
    for req in requests:
        rng = random.Random(req["seed"])
        prompts.append([rng.randrange(1000, 32000) for _ in range(req["input_len"])])
    first_token = asyncio.Event()
    slots = asyncio.Semaphore(plan["batch"])

    async def generate(prompt, ident, budget, notify=False):
        params = SamplingParams(temperature=0, max_tokens=budget, ignore_eos=False, detokenize=False)
        start = time.perf_counter()
        first = None
        async for out in engine.generate({"prompt_token_ids": prompt}, params, prefix + ident):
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
        }

    async def submit(req):
        i = req["id"]
        if plan["case"] == "M1" and i >= plan["batch"] // 2:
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
