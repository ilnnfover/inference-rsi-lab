"""Test whether fresh processes can read the same tiny BF16 NPU allocation twice."""

import argparse
import gc
import importlib.metadata
import json
import multiprocessing
import os
import time
from contextlib import contextmanager

import lab


def runtime(rank):
    import torch
    import torch_npu  # noqa: F401  registers torch.npu and multiprocessing reducers

    torch.npu.set_device(rank)
    return torch


def reader(rank, pipe, abort):
    with pipe:
        runtime(rank)
        pipe.send("ready")
        tensor = pipe.recv()
        if tensor.device.type != "npu" or tensor.device.index != rank:
            raise ValueError("收到的张量不在预期逻辑卡上")
        pipe.send(tensor[0].item())
        # Owner changes the tensor only after the initial read has completed.
        pipe.recv()
        pipe.send(tensor[0].item())
        if abort:
            os._exit(23)
        del tensor
        gc.collect()


def receive(pipe, timeout):
    if not pipe.poll(timeout):
        raise TimeoutError("等待读取进程超时")
    return pipe.recv()


@contextmanager
def child(rank, abort, timeout):
    ctx = multiprocessing.get_context("spawn")
    parent, remote = ctx.Pipe()
    process = ctx.Process(target=reader, args=(rank, remote, abort))
    process.start()
    remote.close()
    try:
        with parent:
            if receive(parent, timeout) != "ready":
                raise RuntimeError("读取进程未就绪")
            yield parent
        process.join(timeout)
        if process.exitcode != (23 if abort else 0):
            raise RuntimeError(f"读取进程退出异常 {process.exitcode}")
    finally:
        if process.is_alive():
            process.terminate()
            process.join(5)
        if process.is_alive():
            process.kill()
            process.join()
        process.close()


def check_rank(rank, abort_first, timeout):
    torch = runtime(rank)
    npu = torch.npu
    before = npu.mem_get_info()[0]
    tensor = torch.empty(4096, dtype=torch.bfloat16, device=f"npu:{rank}")
    times = []
    try:
        for attempt in range(2):
            value = rank * 10 + attempt * 2
            tensor.fill_(value)
            npu.synchronize()
            start = time.monotonic()
            with child(rank, abort_first and not attempt, timeout) as pipe:
                pipe.send(tensor)
                if receive(pipe, timeout) != value:
                    raise ValueError("初始值不匹配")
                tensor.fill_(value + 1)
                npu.synchronize()
                pipe.send("updated")
                if receive(pipe, timeout) != value + 1:
                    raise ValueError("新进程未看到持有者的修改，无法确认共享")
            times.append(time.monotonic() - start)
    finally:
        del tensor
        gc.collect()
        npu.synchronize()
        npu.empty_cache()
    return {"rank": rank, "reader_process_s": times, "free_before": before,
            "free_after": npu.mem_get_info()[0]}


def check_release(rank, timeout):
    """Observe both reader exit modes before the same holder exits."""
    npu = runtime(rank).npu

    def snapshot():
        npu.synchronize()
        return {"allocated": npu.memory_allocated(rank), "reserved": npu.memory_reserved(rank)}

    def collect():
        gc.collect()
        npu.ipc_collect()
        npu.empty_cache()
        return snapshot()

    records = []
    for abort in (False, True):
        before = collect()
        npu.reset_peak_memory_stats()
        result = check_rank(rank, abort, timeout)
        after = snapshot()
        peak = npu.max_memory_allocated(rank)
        cleaned = collect()
        time.sleep(2)
        later = collect()
        records.append(dict(result, abort=abort, before=before, peak=peak, after=after,
                            ipc_collect=cleaned, after_2s=later,
                            allocated_delta_bytes=later["allocated"] - before["allocated"]))
    return {"rank": rank, "records": records}


def holder(devices, abort_first, timeout, audit_release=False):
    # The lock holder never initializes an NPU. Wait for this process to exit
    # before unlocking so even an IPC failure tears down the owner context.
    os.environ["ASCEND_RT_VISIBLE_DEVICES"] = devices
    for rank in range(2):
        result = check_release(rank, timeout) if audit_release else check_rank(rank, abort_first, timeout)
        print(json.dumps(result), flush=True)


def probe(devices, abort_first, timeout, *, audit_release=False):
    ids = lab._parse_tp2_devices(devices)
    if abort_first and audit_release:
        raise ValueError("回收对照已经包含异常退出")
    if not 1 <= timeout <= 600:
        raise ValueError("每步等待时间应为 1 至 600 秒")
    cfg = lab.NODE_CFG
    owner = {"run": "hbm-probe", "stage": "ipc", "node_id": cfg["node_id"], "agent_id": cfg["agent_id"]}
    with lab.node.acquire_devices(ids, owner, cfg["locks_dir"]):
        versions = {p: importlib.metadata.version(p) for p in ("torch", "torch-npu")}
        info = {"versions": versions, "devices": ids, "abort_first": abort_first}
        if audit_release:
            info["audit_release"] = True
        print(json.dumps(info), flush=True)
        process = multiprocessing.get_context("spawn").Process(
            target=holder, args=(devices, abort_first, timeout, audit_release))
        process.start()
        try:
            process.join()
            if process.exitcode != 0:
                raise RuntimeError("共享探测失败，请核查上方异常和设备上的剩余进程")
        finally:
            if process.is_alive():
                process.terminate()
                process.join()
            process.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--devices", required=True, help="two Ascend logical devices, e.g. 0,1")
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--abort-first", action="store_true", help="simulate an abrupt first reader exit")
    modes.add_argument("--audit-release", action="store_true",
                       help="compare normal and abrupt reader exits with two explicit IPC collections")
    parser.add_argument("--timeout", type=int, default=90, help="seconds per reader response or join")
    args = parser.parse_args()
    probe(args.devices, args.abort_first, args.timeout, audit_release=args.audit_release)
