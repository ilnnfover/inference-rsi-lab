"""Spawn isolated import stages. Executed with the selected NPU runtime, never by verify."""

import importlib
import json
import multiprocessing as mp
import os
import sys
import time
from pathlib import Path

MODULES = {
    "frontend": ("vllm.engine.arg_utils", "vllm.v1.engine.async_llm"),
    "core": ("vllm.v1.engine.core",),
    "tp0": ("vllm.v1.executor.multiproc_executor",),
    "tp1": ("vllm.v1.executor.multiproc_executor",),
}
STAGES = (("frontend",), ("core",), ("tp0", "tp1"))


def check_runtime():
    import torch

    if torch.npu.is_initialized() or torch.distributed.is_initialized():
        raise RuntimeError("导入期间意外初始化了 NPU 或分布式通信")
    for name, key in (("vllm", "ASCEND_VLLM_HOST"), ("vllm_ascend", "ASCEND_QWEN_SOURCE")):
        path = Path(sys.modules[name].__file__).resolve()
        if not path.is_relative_to(Path(os.environ[key]).resolve()):
            raise RuntimeError(f"导入源码路径错误 {path}")


def prepare(role, pipe):
    # Only the modules needed to deserialize each spawn target run before
    # the simulated parent handoff. No engine config, device or HCCL setup.
    start = time.monotonic()
    for name in MODULES[role]:
        importlib.import_module(name)
    imported = time.monotonic()
    pipe.recv()
    released = time.monotonic()
    from vllm.plugins import load_general_plugins

    load_general_plugins()
    plugins = time.monotonic()
    if role.startswith("tp"):
        importlib.import_module("vllm_ascend.worker.worker")
    check_runtime()
    pipe.send({"pid": os.getpid(), "started": start, "imported": imported, "released": released,
               "plugins": plugins, "ready": time.monotonic(), "cpu_s": time.process_time()})
    pipe.recv()


def measure(overlap):
    ctx = mp.get_context("spawn")
    processes, pipes, rows = {}, {}, {}
    start = time.monotonic()

    def launch(role):
        parent, child = ctx.Pipe()
        proc = ctx.Process(target=prepare, args=(role, child), name=role)
        rows[role] = {"created": time.monotonic()}
        proc.start()
        child.close()
        processes[role] = proc
        pipes[role] = parent

    try:
        if overlap:
            for role in MODULES:
                launch(role)
        for stage in STAGES:
            for role in stage:
                if not overlap:
                    launch(role)
                pipes[role].send("go")
            for role in stage:
                rows[role].update(pipes[role].recv())
        ready_s = time.monotonic() - start
        # Read all four live processes, not the sum of per-process RSS peaks.
        for row in rows.values():
            lines = Path(f"/proc/{row['pid']}/smaps_rollup").read_text().splitlines()
            row["pss_kib"] = next(int(s.split()[1]) for s in lines if s.startswith("Pss:"))
            for key in ("created", "started", "imported", "released", "plugins", "ready"):
                row[key] -= start
        for pipe in pipes.values():
            pipe.send("stop")
        for proc in processes.values():
            proc.join()
            if proc.exitcode:
                raise RuntimeError(f"{proc.name} 导入进程退出异常")
        return {"mode": "overlap" if overlap else "serial", "ready_s": ready_s,
                "wall_s": time.monotonic() - start, "roles": rows}
    finally:
        for proc in processes.values():
            if proc.is_alive():
                proc.kill()
            proc.join()
            proc.close()
        for pipe in pipes.values():
            pipe.close()


if __name__ == "__main__":
    report = measure(sys.argv[1] == "overlap")
    with Path(sys.argv[2]).open("x") as out:
        json.dump(report, out, allow_nan=False, indent=2)
