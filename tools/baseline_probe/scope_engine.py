"""One instrumented engine for a diagnostic arm. This process cannot issue performance scores."""

import asyncio
import hashlib
import json
import os
import random
import sys
from pathlib import Path

from worker import record_graph_config


async def batch(engine, case, repeat, lengths, counts):
    from vllm import SamplingParams
    from vllm.sampling_params import RequestOutputKind

    rng = random.Random(42 + len(lengths) * 100 + repeat)
    prompts = [[rng.randrange(1000, 32000) for _ in range(n)] for n in lengths]

    async def collect(collector):
        while True:
            out = collector.get_nowait() or await collector.get()
            if out.finished:
                tokens = list(out.outputs[0].token_ids)
                return dict(tokens=tokens)

    await engine.pause_generation(mode="keep", clear_cache=False)
    collectors = []
    try:
        for i, (prompt, num) in enumerate(zip(prompts, counts, strict=True)):
            params = SamplingParams(
                temperature=0,
                max_tokens=num,
                ignore_eos=True,
                detokenize=False,
                output_kind=RequestOutputKind.CUMULATIVE,
            )
            collectors.append(
                await engine.add_request(
                    f"{case}:{repeat}:{i}", {"prompt_token_ids": prompt}, params
                )
            )
    finally:
        await engine.resume_generation()
    results = await asyncio.gather(*(collect(q) for q in collectors))
    if [len(r["tokens"]) for r in results] != counts:
        raise ValueError("truncated generation")
    return dict(
        case=case,
        repeat=repeat,
        lengths=lengths,
        counts=counts,
        prompt_sha256=hashlib.sha256(json.dumps(prompts).encode()).hexdigest(),
        requests=results,
    )


async def run(folder):
    import vllm
    import vllm_ascend
    from vllm.engine.arg_utils import AsyncEngineArgs
    from vllm.v1.engine.async_llm import AsyncLLM

    for package, root in ((vllm_ascend, "ASCEND_QWEN_SOURCE"), (vllm, "ASCEND_VLLM_HOST")):
        if not Path(package.__file__).resolve().is_relative_to(os.environ[root]):
            raise ValueError("运行时源码路径偏离计划")
    plan = json.loads((folder / "plan.json").read_text())
    settings = plan["settings"]
    if {k: v for k, v in os.environ.items() if k.startswith("VLLM_HUST_")} != settings["env"]:
        raise ValueError("运行时开关偏离计划")
    config = {
        "ascend_compilation_config": {"enable_npugraph_ex": False},
        **settings["additional_config"],
    }
    if plan["trace"] is not True or plan["scope"] != "diagnostic":
        raise ValueError("仅限诊断")
    args = AsyncEngineArgs(
        **plan["engine"], additional_config=config, worker_cls="range_worker.TraceWorker"
    )
    engine = AsyncLLM.from_engine_args(args)
    try:
        record_graph_config(folder, "scope", engine.vllm_config.compilation_config)
        with (folder / "outputs.jsonl").open("x") as log:
            for name, lengths, counts, rounds in plan["cases"]:
                if not await engine.reset_prefix_cache():
                    raise ValueError("unreleased KV cache")
                for i in range(rounds):
                    row = await batch(engine, name, i, lengths, counts)
                    print(json.dumps(row), file=log, flush=True)
                print("completed", name, flush=True)
    finally:
        engine.shutdown(timeout=60)


if __name__ == "__main__":
    asyncio.run(run(Path(sys.argv[1])))
