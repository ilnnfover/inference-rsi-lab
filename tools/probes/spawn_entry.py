"""Entrypoint for the isolated TP2 startup probe. No hooks in the regular worker."""

import asyncio
import atexit
import json
import os
import sys
from contextlib import ExitStack, contextmanager
from multiprocessing import context, current_process
from pathlib import Path

from tools.probes.early_spawn import matches, prepared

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


if __name__ == "__main__":
    import worker

    folder, arm, mode = Path(sys.argv[1]), sys.argv[2], sys.argv[3]
    if mode not in ("record", "early", "serial"):
        raise ValueError("unexpected launch mode")
    with (record(folder) if mode == "record" else
          prepared(specs(folder.parent / "0-record") if mode == "early" else {})):
        asyncio.run(worker.run(folder, arm))
