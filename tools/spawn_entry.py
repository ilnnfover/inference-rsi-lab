"""Entrypoint for the TP2 startup probe and opt-in Quick. No hooks in the regular worker."""

import asyncio
import atexit
import getpass
import json
import os
import subprocess
import sys
import tempfile
from contextlib import ExitStack, contextmanager
from multiprocessing import context, current_process
from pathlib import Path

from tools.early_spawn import matches, prepared

CORE = "EngineCore"
RANKS = ("VllmWorker-0", "VllmWorker-1")
# The pinned Ascend platform replaces run_engine_core during plugin loading,
# even when DyntraLB is off. Preload the same module native spawn unpickles.
TARGETS = {
    CORE: (
        ("vllm.v1.engine.core", "EngineCoreProc.run_engine_core"),
        ("vllm_ascend.patch.platform.patch_dyntra_lb_core", "_dyntra_lb_run_engine_core"),
    ),
    **dict.fromkeys(RANKS, (("vllm.v1.executor.multiproc_executor", "WorkerProc.worker_main"),)),
}
# Only these import/config side effects may be projected ahead of time.
# Never persist the full environment, device assignment or credentials.
ALLOWED = {
    "LD_LIBRARY_PATH", "PYTORCH_NPU_ALLOC_CONF", "PYTORCH_NVML_BASED_CUDA_CHECK",
    "TILELANG_CLEANUP_TEMP_FILES", "TORCHINDUCTOR_CACHE_DIR", "TORCHINDUCTOR_COMPILE_THREADS",
    "TORCH_DEVICE_BACKEND_AUTOLOAD", "TRITON_CACHE_AUTOTUNING", "VLLM_DISABLE_SHARED_EXPERTS_STREAM",
    "VLLM_USE_BREAKABLE_CUDAGRAPH",
}


def changes(before, after):
    keys = {k for k in set(before) | set(after) if before.get(k) != after.get(k)}
    if not keys <= ALLOWED or not keys <= after.keys():
        raise ValueError(f"unrecognized child environment changes: {sorted(keys)}")
    return {k: after[k] for k in keys}


@contextmanager
def record(folder, targets=TARGETS):
    before = dict(os.environ)
    original = context.SpawnProcess._Popen

    def launch(proc):
        if proc.name in targets:
            for module, target in targets[proc.name]:
                if matches(proc, {"module": module, "target": target}):
                    break
            else:
                raise ValueError(f"unexpected spawn target: {proc.name}")
            with (folder / f"{proc.name}.env.json").open("x") as out:
                json.dump({"module": module, "target": target, "env": changes(before, os.environ)}, out)
        return original(proc)

    context.SpawnProcess._Popen = staticmethod(launch)
    try:
        yield
    finally:
        context.SpawnProcess._Popen = staticmethod(original)


def specs(folder, targets=TARGETS):
    def spec(name):
        data = json.loads((folder / f"{name}.env.json").read_text())
        if not isinstance(data, dict) or (data.get("module"), data.get("target")) not in targets[name]:
            raise ValueError(f"unexpected recorded spawn target: {name}")
        env = data.get("env")
        if not isinstance(env, dict) or not env.keys() <= ALLOWED or not all(isinstance(v, str) for v in env.values()):
            raise ValueError("invalid launch settings")
        return {"env": env, "module": data["module"], "target": data["target"], "check_runtime": True}

    return {CORE: dict(spec(CORE), children={rank: spec(rank) for rank in RANKS})}


if __name__ == "__mp_main__" and sys.argv[-1] == "record" and current_process().name == CORE:
    # CPython runs this after preparing sys.argv, before loading the
    # target module. Measure the core -> worker delta independently.
    observer = ExitStack()
    observer.enter_context(record(Path(sys.argv[1])))
    atexit.register(observer.close)


# Defaults observed between frontend import and EngineCore.start() on the
# pinned Ascend TP2 stack. They only apply to speculative children. At handoff
# _Slot.ready compares the entire environment with the actual parent's.
IMPORT_DEFAULTS = {
    "TORCH_DEVICE_BACKEND_AUTOLOAD": "1",
    "TILELANG_CLEANUP_TEMP_FILES": "1",
    "VLLM_USE_BREAKABLE_CUDAGRAPH": "0",
    "PYTORCH_NPU_ALLOC_CONF": "expandable_segments:True",
    "TRITON_CACHE_AUTOTUNING": "1",
    "VLLM_DISABLE_SHARED_EXPERTS_STREAM": "1",
    "PYTORCH_NVML_BASED_CUDA_CHECK": "1",
    "TORCHINDUCTOR_COMPILE_THREADS": "1",
}


def library_prefix():
    # Read the installed OpenCV loader's actual prepend without changing
    # frontend import order, guessing a wheel layout or consuming a saved path.
    probe = (
        "import os, json; old = os.environ.get('LD_LIBRARY_PATH', ''); "
        "import cv2; new = os.environ.get('LD_LIBRARY_PATH', ''); "
        "print(json.dumps(new.removesuffix(old) if new.endswith(old) else None))"
    )
    output = subprocess.check_output([sys.executable, "-P", "-c", probe], timeout=5)
    prefix = json.loads(output)
    if (not isinstance(prefix, str) or not prefix.startswith("/") or not prefix.endswith(":")
            or prefix.count(":") != 1 or "\x00" in prefix):
        raise ValueError("unexpected OpenCV loader paths")
    return prefix


def quick_specs():
    prefix = library_prefix()
    library = prefix + os.environ.get("LD_LIBRARY_PATH", "")
    env = {key: value for key, value in IMPORT_DEFAULTS.items() if key not in os.environ}
    if "TORCHINDUCTOR_CACHE_DIR" not in os.environ:
        user = getpass.getuser()
        if not user or not all(c.isalnum() or c in ".-_" for c in user):
            raise ValueError("unsupported cache directory")
        env["TORCHINDUCTOR_CACHE_DIR"] = str(Path(tempfile.gettempdir()) / f"torchinductor_{user}")
    env["LD_LIBRARY_PATH"] = library
    # Each new interpreter imports cv2 once before spawning its children.
    children = {}
    for rank in RANKS:
        module, target = TARGETS[rank][0]
        children[rank] = {"module": module, "target": target, "check_runtime": True,
                          "env": {"LD_LIBRARY_PATH": prefix + library}}
    module, target = TARGETS[CORE][1]  # Ascend wraps EngineCore even with DyntraLB disabled.
    return {CORE: {"module": module, "target": target, "check_runtime": True,
                   "env": env, "children": children}}


def quick_context(folder, arm):
    import worker

    plan = json.loads((folder / "plan.json").read_text())
    worker.check_quick_arm(plan, arm)
    if (plan.get("mode") != "live" or not plan.get("early_spawn") or not plan.get("reuse_model_info")
            or plan["order"] != ["R0", "00-0-B1"] or plan.get("quick_compile_cache") is not False
            or not plan["engine"].get("language_model_only") or plan["engine"].get("tensor_parallel_size") != 2
            or plan["engine"].get("safetensors_load_strategy") != "lazy" or "tp2_shards" in plan):
        raise ValueError("提前导入需要可复用模型描述的 TP2 Quick 双臂预筛")
    # Apply the same per-process settings before recording or projecting
    # changes. worker.run repeats this idempotently before importing vLLM.
    worker.configure_compile_cache(plan, arm)
    if (sys.platform != "linux" or sys.implementation.name != "cpython"
            or sys.version_info[:2] != (3, 12)):
        print("RSI spawn fallback EngineCore unsupported runtime", flush=True)
        return prepared({})
    try:
        return prepared(quick_specs())
    except (OSError, ValueError, KeyError, subprocess.SubprocessError):
        print("RSI spawn fallback EngineCore launch settings unavailable", flush=True)
        return prepared({})


if __name__ == "__main__":
    import worker

    folder, arm, mode = Path(sys.argv[1]), sys.argv[2], sys.argv[3]
    if mode == "quick":
        launch_context = quick_context(folder, arm)
    elif mode == "record":
        launch_context = record(folder)
    elif mode in ("early", "serial"):
        launch_context = prepared(specs(folder.parent / "0-record") if mode == "early" else {})
    else:
        raise ValueError("unexpected launch mode")
    with launch_context:
        asyncio.run(worker.run(folder, arm))
