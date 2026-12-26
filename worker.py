"""One independent engine process per profile, reference, OFF or ON launch."""

import asyncio
import hashlib
import importlib.util
import json
import logging
import os
import random
import subprocess
import sys
import tempfile
import time
from contextlib import contextmanager
from pathlib import Path


def prompts(plan, index):
    rng = random.Random(42 + plan["batch"] * 100 + index)
    return [[rng.randrange(1000, 32000) for _ in range(plan["input_len"])] for _ in range(plan["batch"])]


MODEL_CLASS = "Qwen3_5MoeForConditionalGeneration"
MODEL_INFO = f"vllm-model_executor-models-qwen3_5-{MODEL_CLASS}.json"


def check_quick_arm(plan, arm):
    if (not plan.get("quick") or not plan.get("screen_workloads") or plan.get("cache_probe")
            or arm not in ("R0", "R1", "00-0-B1") or arm not in plan.get("order", ())):
        raise ValueError("启动优化仅限 Quick 预筛")


def configure_compile_cache(plan, arm):
    """Set policy in this arm's process before vLLM or its plugins inspect the environment."""
    if "startup_compiler" in plan:
        check_quick_arm(plan, arm)
        if (plan["startup_compiler"] not in ("aot", "jit") or not plan.get("shared_reference")
                or plan["order"] != ["R0"] or plan.get("quick_compile_cache") is not False):
            raise ValueError("编译路径探测只允许独立干净的 R0，且须关闭编译缓存")
    if "quick_compile_cache" not in plan:
        return
    check_quick_arm(plan, arm)
    enabled = plan["quick_compile_cache"]
    if type(enabled) is not bool or plan["engine"].get("enforce_eager"):
        raise ValueError("编译缓存对照需要启用图编译")
    aot = "0" if plan.get("startup_compiler") == "jit" else "1"
    if os.getenv("VLLM_USE_AOT_COMPILE", aot) != aot or os.getenv("VLLM_FORCE_AOT_LOAD", "0") != "0":
        raise ValueError("当前 AOT 环境与 Quick 编译缓存选项冲突")
    # The host otherwise defaults AOT to off along with the disk cache.
    os.environ.update(VLLM_USE_AOT_COMPILE=aot, VLLM_DISABLE_COMPILE_CACHE="0" if enabled else "1")


def read_model_info(path):
    """Accept only the pinned host registry's small, JSON-only architecture record."""
    if path.is_symlink() or not path.is_file() or path.stat().st_size > 16384:
        raise ValueError("模型描述文件无效")
    data = path.read_bytes()
    obj = json.loads(data)
    if (not isinstance(obj, dict) or set(obj) != {"hash", "modelinfo"}
            or not isinstance(obj["hash"], str) or not obj["hash"]
            or not isinstance(obj["modelinfo"], dict) or obj["modelinfo"].get("architecture") != MODEL_CLASS):
        raise ValueError("模型描述与当前架构不匹配")
    return data


def inspect_model_info():
    """Run the pinned registry's class inspection in a fresh interpreter."""
    from vllm.model_executor.models import registry
    from vllm.plugins import load_general_plugins

    load_general_plugins()
    model = registry.ModelRegistry.models[MODEL_CLASS]
    if (not isinstance(model, registry._LazyRegisteredModel)
            or model.module_name != "vllm.model_executor.models.qwen3_5" or model.class_name != MODEL_CLASS):
        raise ValueError("模型注册入口与当前固定基线不一致")
    # This is already the child. Calling inspect_model_cls here would
    # recursively start a second interpreter for the same inspection.
    module_hash = model._get_modelinfo_module_hash(Path(registry.__file__).with_name("qwen3_5.py"))
    info = registry._ModelInfo.from_model_cls(model.load_model_cls())
    model._save_modelinfo_to_cache(info, module_hash)


@contextmanager
def overlap_model_info(plan, arm):
    """Only the clean R0 may prepare its own metadata alongside frontend imports."""
    if not plan.get("overlap_model_info") or arm != "R0":
        yield
        return
    check_quick_arm(plan, arm)
    engine = plan["engine"]
    if not engine.get("language_model_only") or plan.get("quick_compile_cache") is not False:
        raise ValueError("并行检查模型描述仅适用于纯文本快速预筛")
    if plan.get("pipeline") and (
        plan.get("mode") != "live" or engine.get("safetensors_load_strategy") != "lazy"
        or engine.get("worker_cls") or "compact_graphs" in plan
        or "cudagraph_capture_sizes" in engine.get("compilation_config", {})
    ):
        raise ValueError("开发预筛并行检查需要默认图配置与快速启动")
    dest = Path(os.environ["VLLM_CACHE_ROOT"]) / "modelinfos" / MODEL_INFO
    with tempfile.TemporaryDirectory(prefix="rsi-model-info-") as root:
        child = subprocess.Popen([sys.executable, __file__, "--inspect-model-info"],
                                 env=dict(os.environ, VLLM_CACHE_ROOT=root))
        try:
            yield
            start = time.perf_counter()
            if child.wait(timeout=120):
                raise RuntimeError("并行检查模型描述失败")
            print(f"Quick model info wait {time.perf_counter() - start:.6f} s")
        finally:
            if child.poll() is None:
                child.kill()
                child.wait()
        data = read_model_info(Path(root) / "modelinfos" / MODEL_INFO)
        dest.parent.mkdir(exist_ok=True)
        with dest.open("xb") as out:
            out.write(data)


@contextmanager
def model_info_cache(folder, arm, plan):
    """Seed only a fresh Quick cache. vLLM still checks its own module hash and schema."""
    if not plan.get("reuse_model_info") and not (arm == "R0" and plan.get("overlap_model_info")):
        yield
        return
    check_quick_arm(plan, arm)
    cache = Path(os.environ["VLLM_CACHE_ROOT"]) / "modelinfos" / MODEL_INFO
    seed = folder / "R0.modelinfo.json"
    if arm != "R0" and seed.exists():
        data = read_model_info(seed)
        cache.parent.mkdir()
        with cache.open("xb") as out:
            out.write(data)
        print("Quick model info seeded", hashlib.sha256(data).hexdigest())

    # The pinned registry logs both the actual lookup outcome and its elapsed time.
    logger = logging.getLogger("vllm.model_executor.models.registry")
    level = logger.level
    handler = logging.StreamHandler()
    logger.addHandler(handler)
    logger.setLevel(logging.DEBUG)
    try:
        yield
    finally:
        logger.removeHandler(handler)
        logger.setLevel(level)
    if arm == "R0" and cache.exists():
        data = read_model_info(cache)
        with seed.open("xb") as out:
            out.write(data)
        print("Quick model info captured", hashlib.sha256(data).hexdigest())


def record_graph_config(folder, arm, config):
    """Save the engine's resolved graph settings before warmup, outside timed rounds."""
    graph = {
        "cudagraph_mode": str(config.cudagraph_mode),
        "cudagraph_capture_sizes": list(config.cudagraph_capture_sizes),
        "max_cudagraph_capture_size": config.max_cudagraph_capture_size,
    }
    with (folder / f"{arm}.graph.json").open("x") as out:
        json.dump(graph, out)
    # Independent verification starts with R0 and has no local profile.
    for reference in ("profile", "R0"):
        path = folder / f"{reference}.graph.json"
        if arm != reference and path.exists() and graph != json.loads(path.read_text()):
            raise ValueError(f"{arm} 与 {reference} 的引擎图配置不一致")


async def matrix_r0(engine, folder, arm, plan, timing):
    """One clean process, serial workloads with separate warmups and request namespaces."""
    from rsi_lab.core.dynamic_workload import run_dynamic

    cases = plan["matrix_workloads"]
    if (arm != "R0" or not cases or plan["engine"].get("enable_prefix_caching", True)
            or plan.get("quick") or plan.get("screen_workloads")):
        raise ValueError("矩阵复用仅允许无前缀缓存的独立 R0")
    timing.update(warmup_s=0.0, workloads=[])
    for i, wl in enumerate(cases):
        if i and not await engine.reset_prefix_cache():
            raise RuntimeError("上个矩阵负载的 KV 块未释放")
        stats = dict(case=wl["case"], measurement_s=0.0, rounds=0)
        measure = run_dynamic if wl["phase"] == "dynamic" else run_workload
        await measure(engine, folder / str(i), arm, wl, stats, prefix=f"matrix-{i}:")
        timing["workloads"].append(stats)
        for key in ("warmup_s", "measurement_s", "rounds"):
            timing[key] += stats[key]


async def run(folder, arm):
    run_start = time.perf_counter()
    plan = json.loads((folder / "plan.json").read_text())
    configure_compile_cache(plan, arm)
    vllm_host = os.environ.get("ASCEND_VLLM_HOST", "/root/npu-stack/git/vllm-partial")
    for name, path in [
        ("vllm_ascend", os.environ["ASCEND_QWEN_SOURCE"]),
        ("vllm", vllm_host),
    ]:
        src = Path(importlib.util.find_spec(name).origin).resolve()
        if not src.is_relative_to(Path(path).resolve()):
            raise RuntimeError(f"源码加载错误 {src}")
        print(name, src)

    with overlap_model_info(plan, arm):
        from vllm.engine.arg_utils import AsyncEngineArgs
        from vllm.v1.engine.async_llm import AsyncLLM

    if "quick_compile_cache" in plan:
        from vllm import envs

        aot = plan.get("startup_compiler") != "jit"
        if envs.VLLM_USE_AOT_COMPILE != aot or envs.VLLM_DISABLE_COMPILE_CACHE == plan["quick_compile_cache"]:
            raise RuntimeError("vLLM 编译配置与 Quick 计划不符")
        print("Quick AOT compile" if aot else "Quick JIT compile", "enabled, compile cache enabled", plan["quick_compile_cache"])
    settings = json.loads((folder / f"{arm}.settings.json").read_text())
    if {k: v for k, v in os.environ.items() if k.startswith("VLLM_HUST_")} != settings["env"]:
        raise RuntimeError("进程环境开关漂移")
    config = {"ascend_compilation_config": {"enable_npugraph_ex": False}, **settings["additional_config"]}
    extra = {}
    if arm == "profile":
        extra["worker_cls"] = "rsi_lab.core.step_worker.StepWorker"
        extra["profiler_config"] = {
            "profiler": "torch",
            "torch_profiler_dir": str(folder / "raw"),
            "ignore_frontend": True,
            # The pinned Ascend wrapper maps this to Python module tracing.
            # Keep CPU/NPU events and manual ProfilerStep markers without it.
            "torch_profiler_with_stack": False,
        }
    print("additional_config", config)
    args = AsyncEngineArgs(**plan["engine"], additional_config=config, **extra)
    engine = None
    try:
        with model_info_cache(folder, arm, plan):
            init_start = time.perf_counter()
            engine = AsyncLLM.from_engine_args(args)
            timing = {"engine_init_s": time.perf_counter() - init_start, "measurement_s": 0.0, "rounds": 0}
            timing["before_engine_s"] = init_start - run_start
        record_graph_config(folder, arm, engine.vllm_config.compilation_config)
        workloads = plan.get("screen_workloads")
        if plan.get("mode") == "matrix_r0":
            await matrix_r0(engine, folder, arm, plan, timing)
        elif plan.get("mode") in ("dynamic_profile", "serving_smoke"):
            from rsi_lab.core.dynamic_workload import run_dynamic

            await run_dynamic(engine, folder, arm, plan, timing)
        elif workloads is None:
            await run_workload(engine, folder, arm, plan, timing)
        else:
            allowed = ("R0", "R1") if plan.get("shared_reference") else ("R0", "00-0-B1")
            if not plan.get("quick") or arm not in allowed or not workloads:
                raise ValueError("多负载仅用于 Quick 预筛")
            timing.update(warmup_s=0.0, workloads=[])
            for index, workload in enumerate(workloads):
                if index and not await engine.reset_prefix_cache():
                    raise RuntimeError("上一个负载的 KV 块未释放，终止预筛")
                stats = {"measurement_s": 0.0, "rounds": 0}
                await run_workload(engine, folder / str(index), arm, workload, stats, f"{index}:")
                timing["workloads"].append(stats)
                for key in ("warmup_s", "measurement_s", "rounds"):
                    timing[key] += stats[key]
    finally:
        if engine is not None:
            shutdown_start = time.perf_counter()
            engine.shutdown(timeout=60)
            timing["shutdown_s"] = time.perf_counter() - shutdown_start
            # Release the reference captured by request() before interpreter teardown.
            engine = None
    with (folder / f"{arm}.timing.json").open("x") as out:
        json.dump(timing, out, allow_nan=False)
    if plan.get("startup_inventory"):
        check_quick_arm(plan, arm)
        if arm != "R0" or not plan.get("shared_reference") or plan.get("quick_compile_cache") is not True:
            raise ValueError("编译文件诊断仅适用于隔离的干净 Quick 进程")
        from tools.probes import cache_audit

        files = cache_audit.inventory(Path(os.environ["VLLM_CACHE_ROOT"]))
        with (folder / f"{arm}.inventory.json").open("x") as out:
            json.dump(cache_audit.summarize(files), out, allow_nan=False)


async def run_workload(engine, folder, arm, plan, timing, prefix=""):
    from vllm import SamplingParams
    from vllm.sampling_params import RequestOutputKind

    params = SamplingParams(
        temperature=0,
        max_tokens=plan["output_len"],
        ignore_eos=True,
        output_kind=RequestOutputKind.CUMULATIVE,
        detokenize=False,
    )

    async def request(prompt, ident):
        start, first = time.perf_counter(), None
        tokens = []
        async for output in engine.generate({"prompt_token_ids": prompt}, params, ident):
            tokens = output.outputs[0].token_ids
            if tokens and first is None:
                first = time.perf_counter() - start
        if first is None or len(tokens) != plan["output_len"]:
            raise ValueError("返回长度异常")
        return {"tokens": list(tokens), "ttft_s": first, "e2e_s": time.perf_counter() - start}

    async def consume(collector, start):
        first = None
        tokens = []
        finished = False
        while not finished:
            output = collector.get_nowait() or await collector.get()
            finished = bool(getattr(output, "finished", False))
            outputs = getattr(output, "outputs", None)
            if outputs:
                tokens = outputs[0].token_ids
                if tokens and first is None:
                    first = time.perf_counter() - start
        if first is None or len(tokens) != plan["output_len"]:
            raise ValueError("返回长度异常")
        return {"tokens": list(tokens), "ttft_s": first, "e2e_s": time.perf_counter() - start}

    async def measure(i):
        inputs = prompts(plan, i)
        if len(inputs) > 1 and all(
            hasattr(engine, attr) for attr in ("pause_generation", "add_request", "resume_generation")
        ):
            # Pause scheduler before enqueueing a multi-request batch so every
            # request lands in the waiting queue in exact order before step 0,
            # eliminating chunked-prefill arrival races across runs/arms.
            await engine.pause_generation(mode="keep", clear_cache=False)
            resumed = False
            try:
                collectors = [
                    await engine.add_request(f"{prefix}{i}-{j}", {"prompt_token_ids": p}, params)
                    for j, p in enumerate(inputs)
                ]
                start = time.perf_counter()
                await engine.resume_generation()
                resumed = True
            except BaseException:
                if not resumed:
                    await engine.resume_generation()
                raise
            rows = await asyncio.gather(*(consume(q, start) for q in collectors))
        else:
            start = time.perf_counter()
            rows = await asyncio.gather(*(request(p, f"{prefix}{i}-{j}") for j, p in enumerate(inputs)))
        elapsed = time.perf_counter() - start
        if i >= 0:
            timing["measurement_s"] += elapsed
            timing["rounds"] += 1
        return {
            "batch": len(inputs),
            "round": i,
            "requests": rows,
            "elapsed_s": elapsed,
            "prompt_sha256": hashlib.sha256(json.dumps(inputs).encode()).hexdigest(),
            "input_tokens_per_s": len(rows) * plan["input_len"] / elapsed,
            "output_tokens_per_s": len(rows) * plan["output_len"] / elapsed,
        }

    warmup_start = time.perf_counter()
    await measure(-1)
    timing["warmup_s"] = time.perf_counter() - warmup_start
    if arm == "profile":
        await engine.start_profile()
        try:
            with (folder / "profile-rounds.jsonl").open("x") as log:
                # A Decode window uses one persistent cohort, with the profiler
                # armed but inactive while the worker builds the prompt KV.
                rounds = 1 if plan["phase"] == "decode" else plan["profile_rounds"]
                for i in range(rounds):
                    print(json.dumps(await measure(i)), file=log, flush=True)
        finally:
            await engine.stop_profile()
        return
    reference = []
    if arm != "R0":
        reference = [json.loads(x) for x in (folder / "R0.jsonl").read_text().splitlines()]
    with (folder / f"{arm}.jsonl").open("x") as out:
        for i in range(plan["rounds"]):
            row = await measure(i)
            print(json.dumps(row), file=out, flush=True)
            if reference:
                if row["prompt_sha256"] != reference[i]["prompt_sha256"]:
                    raise ValueError("输入不匹配")
                if any(
                    a["tokens"] != b["tokens"]
                    for a, b in zip(row["requests"], reference[i]["requests"], strict=True)
                ):
                    print("token mismatch, stopping", arm, i)
                    break


if __name__ == "__main__":
    if sys.argv[1:] == ["--inspect-model-info"]:
        inspect_model_info()
    else:
        asyncio.run(run(Path(sys.argv[1]), sys.argv[2]))
