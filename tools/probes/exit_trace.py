"""Separate parent, executor and worker shutdown events. No signal or timeout changes."""

import argparse
import gc
import json
import os
import re
import select
import subprocess
import sys
import threading
import time
from contextlib import contextmanager
from functools import wraps
from itertools import pairwise
from pathlib import Path

from tools.probes import startup

RUNTIME_PHASES = ("_npu_shutdown_synchronize", "_destructor_process_group", "_npu_shutdown")

LOG_MARKERS = {
    "frontend": "MPClient: start timeout=",
    "core_term": "Process manager: send sigterm to process EngineCore",
    "core_received": "EngineCore: trigger received signal=",
    "executor_wait": "Executor: waiting for worker exit",
    "death_pipe": "Parent process exited, terminating worker queues",
    "worker_term": "Executor: workers still running after grace period",
    "worker_kill": "Executor: workers still running after SIGTERM",
    "graceful": "Executor: all workers exited gracefully",
    "frontend_done": "MPClient: complete",
}


def inspect(log):
    markers = {}
    with log.open(errors="replace") as lines:
        for line in lines:
            for name, prefix in LOG_MARKERS.items():
                if prefix in line:
                    stamp = re.search(r"\b\d\d-\d\d \d\d:\d\d:\d\d\b", line)
                    count = re.search(r"\bcount=(\d+)", line)
                    markers.setdefault(name, []).append({
                        "time": stamp[0] if stamp else None, "count": int(count[1]) if count else None,
                    })
    timing = startup.read(log.with_suffix(".timing.json"))
    return {"signals": markers, "shutdown_s": startup.seconds(timing.get("shutdown_s"))}


def hbm(text):
    """Read visible physical 910 device IDs and used MiB from the pinned driver table."""
    rows = {}
    device = None
    for line in text.splitlines():
        if match := re.match(r"\|\s*(\d+)\s+910\w*\s+\|", line):
            device = match[1]
        elif device is not None and (match := re.search(r"\s(\d+)\s*/\s*\d+\s*\|\s*$", line)):
            rows[device] = int(match[1])
            device = None
    return rows


def emit(root, rank, phase, edge):
    row = {"pid": os.getpid(), "rank": rank, "phase": phase, "edge": edge,
           "thread": threading.current_thread().name, "time": time.monotonic()}
    # A single append per event also works inside the death-pipe monitor thread.
    with (root / f"rank-{rank}.jsonl").open("a") as stream:
        stream.write(json.dumps(row) + "\n")


def timed(fn, phase, root, rank):
    @wraps(fn)
    def measure(*args, **kwargs):
        emit(root, rank, phase, "begin")
        try:
            result = fn(*args, **kwargs)
        except BaseException:
            emit(root, rank, phase, "error")
            raise
        emit(root, rank, phase, "end")
        return result

    return measure


def on_clean_exit(shutdown, notified, parent, root, rank):
    """Only for disposable workers. All native teardown must complete first."""
    @wraps(shutdown)
    def finish(*args, **kwargs):
        result = shutdown(*args, **kwargs)
        if notified.is_set() and os.getppid() == parent and sys.exc_info()[0] is None:
            timed(gc.freeze, "freeze_gc", root, rank)()
        return result

    return finish


def timeline(path, exited):
    events = [json.loads(line) for line in path.read_text().splitlines()]
    if len({row["pid"] for row in events}) != 1:
        raise ValueError("Worker 进程标识缺失或变化")
    start = {}
    spans = []
    for row in events:
        key = (row["phase"], row["thread"])
        if row["edge"] == "begin":
            start[key] = row["time"]
        else:
            spans.append({"phase": key[0], "thread": key[1], "edge": row["edge"],
                          "duration_s": row["time"] - start.pop(key)})
    end = next((r["time"] for r in events if r["phase"] == "worker" and r["edge"] == "end"), None)
    result = {"pid": events[0]["pid"], "spans": spans, "unfinished": list(start),
              "exit_after_cleanup_s": exited - end if end is not None and exited is not None else None}
    runtime = [r for r in events if r["phase"] in RUNTIME_PHASES]
    if runtime and end is not None and exited is not None:
        edges = [(name, edge) for name in RUNTIME_PHASES for edge in ("begin", "end")]
        times = [end, *(r["time"] for r in runtime), exited]
        if ([(r["phase"], r["edge"]) for r in runtime] == edges
                and all(a <= b for a, b in pairwise(times))):
            result["runtime_start_after_cleanup_s"] = times[1] - end
            result["exit_after_npu_shutdown_s"] = exited - times[-2]
    return result


def validate_exit(report, *, freeze, runtime=False):
    if (set(report["ranks"]) != {"0", "1"} or "worker_kill" in report["signals"]
            or report["shutdown_s"] is None):
        raise ValueError("缺少完整退出证据或 Worker 被强制结束")
    for row in report["ranks"].values():
        stages = [s["phase"] for s in row["spans"] if s["edge"] == "end"]
        required = {"queue", "npu_worker", "model_parallel", "distributed", "worker"}
        if (row["unfinished"] or not required.issubset(stages)
                or any(s["edge"] != "end" for s in row["spans"])
                or row["exit_after_cleanup_s"] is None or row["exit_after_cleanup_s"] < 0):
            raise ValueError("Worker 清理不完整")
        if runtime and "exit_after_npu_shutdown_s" not in row:
            raise ValueError("缺少完整且有序的 torch_npu 退出计时")
        if stages.count("freeze_gc") != int(freeze) or (
            freeze and stages.index("freeze_gc") < stages.index("worker")
        ):
            raise ValueError("未按计划在清理结束后冻结 GC")


def _watch(root, stop, result):
    # Linux pidfds signal actual exit, independently of Python's atexit and PID reuse.
    pending = {0, 1}
    watching = {}
    try:
        while not stop.is_set() and (pending or watching):
            for rank in list(pending):
                path = root / f"rank-{rank}.jsonl"
                if path.exists() and (line := path.read_text().partition("\n"))[1]:
                    pid = json.loads(line[0])["pid"]
                    watching[os.pidfd_open(pid)] = rank
                    pending.remove(rank)
            ready, _, _ = select.select(list(watching), [], [], 0.1)
            for fd in ready:
                result[watching.pop(fd)] = time.monotonic()
                os.close(fd)
    except (OSError, ValueError) as exc:
        result["error"] = str(exc)
    finally:
        for fd, rank in watching.items():
            if select.select([fd], [], [], 0)[0]:
                result[rank] = time.monotonic()
            os.close(fd)


def shm():
    return {p.name for p in Path("/dev/shm").iterdir()}


@contextmanager
def watch(folder):
    import lab

    if "RSI_EXIT_TRACE" in os.environ or not hasattr(os, "pidfd_open"):
        raise ValueError("退出诊断需要 Linux pidfd 和独立的诊断目录")
    root = folder / "exit"
    root.mkdir()
    before = shm()
    exits = {}
    stop = threading.Event()
    observer = threading.Thread(target=_watch, args=(root, stop, exits), daemon=True)
    observer.start()
    os.environ["RSI_EXIT_TRACE"] = str(root)
    try:
        yield
    finally:
        del os.environ["RSI_EXIT_TRACE"]
        stop.set()
        observer.join()
        # Keep the device lease through the post-run sample, including on failures.
        recovery = {"new_shm_count": len(shm() - before), "worker_exit": exits}
        try:
            proc = subprocess.run(["npu-smi", "info"], capture_output=True, text=True, timeout=45, check=True)
            recovery["hbm_after_mib"] = hbm(proc.stdout)
        except (OSError, subprocess.SubprocessError) as exc:
            recovery["sample_error"] = str(exc)
        lab.save(root / "recovery.json", recovery)
    log = folder / "R0.log"
    samples = inspect(log)
    recovery["hbm_before_mib"] = hbm(log.read_text(errors="replace"))
    if set(exits) != {0, 1} or not recovery.get("hbm_after_mib") or (
        recovery["hbm_before_mib"].keys() != recovery["hbm_after_mib"].keys()
    ):
        raise ValueError("退出诊断缺少双卡退出或显存采样证据")
    samples["resources"] = recovery
    samples["ranks"] = {r: timeline(root / f"rank-{r}.jsonl", exits[r]) for r in (0, 1)}
    lab.save(folder / "shutdown.json", samples)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("logs", type=Path, nargs="+")
    args = parser.parse_args()
    print(json.dumps({str(log): inspect(log) for log in args.logs}, indent=2))
