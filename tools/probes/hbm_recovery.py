"""Bounded TP2 weight reuse with a disposable NPU owner and a CPU-only supervisor."""

import argparse
import gc
import hashlib
import multiprocessing as mp
import os
import re
import signal
import subprocess
import tempfile
import time
from contextlib import ExitStack, contextmanager
from pathlib import Path

import lab
from tools.probes.hbm_probe import runtime

KEY = "model.language_model.layers.3.self_attn.o_proj.weight"
RANKS = (0, 1)
CTX = mp.get_context("spawn")


def checkpoint(model):
    """Pin the specific input and its identity without scanning or copying the full model."""
    index = model / "model.safetensors.index.json"
    shard = (model / lab.read(index)["weight_map"][KEY]).resolve(strict=True)
    if not shard.is_relative_to(model.resolve()) or not shard.is_file():
        raise ValueError("权重文件不在模型目录内")
    stat = shard.stat()
    return shard, (lab.digest(index), stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns)


def load(torch, rank, source):
    if source is None:
        return (torch.arange(4096).reshape(64, 64) % 31 + rank).bfloat16().contiguous()
    from safetensors import safe_open

    model, expected = source
    path, stamp = checkpoint(model)
    if stamp != expected:
        raise ValueError("模型分片已变化")
    with safe_open(str(path), framework="pt", device="cpu") as weights:
        view = weights.get_slice(KEY)
        if view.get_shape() != [2048, 4096] or view.get_dtype() != "BF16":
            raise ValueError("需要固定 Qwen3.5 BF16 输出投影")
        # Row-parallel linear splits the input dimension, not the output dimension.
        part = view[:, rank * 2048:(rank + 1) * 2048].contiguous()
    if checkpoint(model)[1] != expected:
        raise ValueError("读取时模型分片已变化")
    return part


def digest(tensor):
    import torch

    return hashlib.sha256(tensor.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes()).hexdigest()


def materialize(torch, rank, source):
    start = time.monotonic()
    cpu = load(torch, rank, source)
    staged = time.monotonic()
    weight = cpu.to(f"npu:{rank}")
    torch.npu.synchronize()
    finished = time.monotonic()
    if digest(weight) != digest(cpu):
        raise ValueError("分片传输后内容不匹配")
    return weight, {"read_s": staged - start, "upload_s": finished - staged}


def bind(torch, weight, rank, width):
    if (weight.device.type != "npu" or weight.device.index != rank or weight.dtype != torch.bfloat16
            or tuple(weight.shape) != (width, width) or weight.stride() != (width, 1)
            or weight.storage_offset() != 0 or weight.requires_grad):
        raise ValueError("共享分片设备、布局或类型不符")
    layer = torch.nn.Linear(width, width, bias=False, device="meta", dtype=torch.bfloat16)
    layer.weight = torch.nn.Parameter(weight, requires_grad=False)
    if layer.weight.data_ptr() != weight.data_ptr():
        raise ValueError("绑定参数时发生了复制")
    return layer


def owner(devices, source, control, writers):
    os.environ["ASCEND_RT_VISIBLE_DEVICES"] = devices
    weights, info = [], []
    for rank in RANKS:
        torch = runtime(rank)
        weight, timing = materialize(torch, rank, source)
        weights.append(weight)
        info.append(dict(timing, sha256=digest(weight), allocated=torch.npu.memory_allocated(rank),
                         free_bytes=torch.npu.mem_get_info()[0]))
    del weight
    control.send(info)
    while True:
        request = control.recv()
        if request == "release":
            break
        if request == "check":
            for rank in RANKS:
                torch.npu.set_device(rank)
                if digest(weights[rank]) != info[rank]["sha256"]:
                    raise ValueError("读取期间常驻权重发生变化")
            control.send("unchanged")
            continue
        for rank in RANKS:
            torch.npu.set_device(rank)
            writers[rank].send((request, weights[rank]))
    weights.clear()
    gc.collect()
    remaining = []
    for rank in RANKS:
        torch.npu.set_device(rank)
        torch.npu.synchronize()
        torch.npu.ipc_collect()
        torch.npu.empty_cache()
        remaining.append(torch.npu.memory_allocated(rank))
    control.send(remaining)


def reader(devices, rank, source, channel, report, step, abort):
    os.environ["ASCEND_RT_VISIBLE_DEVICES"] = devices
    torch = runtime(rank)
    width = 2048 if source else 64
    if channel is None:
        weight, timing = materialize(torch, rank, source)
    else:
        report.send("ready")
        start = time.monotonic()
        serial, weight = channel.recv()
        if serial != step:
            raise ValueError("过期的共享分片")
        timing = {"attach_s": time.monotonic() - start}
    start = time.monotonic()
    layer = bind(torch, weight, rank, width)
    timing["bind_s"] = time.monotonic() - start
    before = digest(weight)
    indices = [0, width // 2, width - 1]
    x = torch.zeros(3, width, dtype=torch.bfloat16)
    for row, column in enumerate(indices):
        x[row, column] = 1
    with torch.no_grad():
        result = layer(x.to(weight.device)).cpu()
    if not torch.equal(result, weight.cpu()[:, indices].T) or digest(weight) != before:
        raise ValueError("投影输出不匹配或权重被修改")
    output = dict(timing, rank=rank, sha256=before, output_sha256=digest(result),
                  peak_bytes=torch.npu.max_memory_allocated(rank), free_bytes=torch.npu.mem_get_info()[0])
    if abort:
        # Fault injection deliberately skips Python finalizers with the IPC tensor still live.
        report.send(dict(output, fault_armed=True))
        os._exit(23)
    del layer, weight
    gc.collect()
    torch.npu.synchronize()
    report.send(output)


def receive(pipe, timeout):
    if not pipe.poll(timeout):
        raise TimeoutError("进程未按时响应")
    try:
        return pipe.recv()
    except EOFError as exc:
        raise RuntimeError("进程未完成交接就退出了") from exc


def reap(process):
    if process.is_alive():
        process.terminate()
        process.join(3)
    if process.is_alive():
        process.kill()
        process.join()
    process.close()


def start(stack, target, *args):
    process = CTX.Process(target=target, args=args)
    process.start()
    stack.callback(reap, process)
    return process


def join(process, timeout):
    process.join(timeout)
    if process.exitcode is None:
        raise TimeoutError("进程退出超时")
    return process.exitcode


class ReaderLost(RuntimeError):
    def __init__(self, codes, injected):
        super().__init__(f"读取进程退出异常 {codes}")
        self.codes = codes
        self.injected = injected


def read_pair(devices, source, timeout, *, pipes=None, control=None, step=0, fault=None, reference=None):
    """Keep readers direct children of the supervisor. Both are gone before releasing the owner."""
    with ExitStack() as stack:
        workers, reports = [], []
        for rank in RANKS:
            recv, send = CTX.Pipe(duplex=False)
            reports.append(stack.enter_context(recv))
            with send:
                workers.append(start(stack, reader, devices, rank, source,
                                     None if pipes is None else pipes[rank], send, step, rank == fault))
        if control is not None:
            for report in reports:
                if receive(report, timeout) != "ready":
                    raise RuntimeError("读取进程未就绪")
            control.send(step)
        # Each process returns a single small status record. A report alone never proves clean exit.
        codes = [join(worker, timeout) for worker in workers]
        if any(codes):
            injected = False
            if fault in RANKS and codes[fault] == 23 and codes[1 - fault] == 0:
                results = [receive(p, timeout) for p in reports]
                validate(results, reference)
                injected = results[fault].get("fault_armed") is True
            raise ReaderLost(codes, injected)
        result = [receive(p, timeout) for p in reports]
        if [row["rank"] for row in result] != list(RANKS):
            raise ValueError("读取进程与分片不对应")
        return result


def driver_state(text, physical):
    """An incomplete or unknown npu-smi table cannot certify that either device is idle."""
    used, current = {}, None
    idle = set(re.findall(r"No running processes found in NPU\s+(\d+)\b", text))
    for line in text.splitlines():
        if match := re.match(r"\|\s*(\d+)\s+910\w*\s+\|", line):
            current = match[1]
        elif current is not None and (match := re.search(r"\s(\d+)\s*/\s*\d+\s*\|\s*$", line)):
            used[current] = int(match[1])
            current = None
    if len(set(physical)) != 2 or not set(physical) <= used.keys():
        raise RuntimeError("无法核实两张物理卡的 HBM")
    return [used[d] for d in physical], set(physical) <= idle


def inspect(physical, *, require_idle=True, baseline=None):
    for attempt in range(10):
        text = subprocess.check_output(["npu-smi", "info"], text=True, timeout=15)
        used, idle = driver_state(text, physical)
        # Values are integer MiB. A free process table can precede driver accounting.
        restored = baseline is None or all(x <= b + 1 for x, b in zip(used, baseline, strict=True))
        if not require_idle or (idle and restored):
            return used
        if attempt < 9:
            time.sleep(1)
    raise RuntimeError(f"双卡进程或显存未恢复，禁止复用。当前 {used} MiB，基线 {baseline} MiB")


def validate(rows, reference):
    if len(rows) != 2 or len(reference) != 2:
        raise ValueError("双卡结果不完整")
    for i, (row, ref) in enumerate(zip(rows, reference, strict=True)):
        if (row["rank"] != i or ref["rank"] != i or row["sha256"] != ref["sha256"]
                or row["output_sha256"] != ref["output_sha256"]):
            raise ValueError("常驻分片或投影输出与独立加载不符")


@contextmanager
def generation(devices, source, timeout, reference, record):
    """One owner for both ranks. Once a reader fails this generation can never be reused."""
    with ExitStack() as stack:
        parent, child = CTX.Pipe()
        stack.enter_context(parent)
        stack.enter_context(child)
        pipes, writers = [], []
        for _ in RANKS:
            rx, tx = CTX.Pipe(duplex=False)
            pipes.append(stack.enter_context(rx))
            writers.append(stack.enter_context(tx))
        then = time.monotonic()
        proc = start(stack, owner, devices, source, child, writers)
        child.close()
        for tx in writers:
            tx.close()
        info = receive(parent, timeout)
        record.update(owner_pid=proc.pid, load_wall_s=time.monotonic() - then, ranks=info, reads=[])
        if [row["sha256"] for row in info] != [row["sha256"] for row in reference]:
            raise ValueError("持有者分片与独立加载不符")
        healthy = True

        def attach(fault=None):
            nonlocal healthy
            if not healthy or not proc.is_alive():
                raise RuntimeError("权重持有者已失效")
            healthy = False
            start_time = time.monotonic()
            step = len(record["reads"])
            rows = read_pair(devices, source, timeout, pipes=pipes, control=parent, step=step, fault=fault,
                             reference=reference)
            validate(rows, reference)
            parent.send("check")
            if receive(parent, timeout) != "unchanged":
                raise RuntimeError("持有者未确认权重完整")
            record["reads"].append({"wall_s": time.monotonic() - start_time, "ranks": rows})
            healthy = True

        try:
            yield attach
        finally:
            record["invalidated"] = not healthy
            if proc.is_alive():
                parent.send("release")
                record["before_owner_exit_bytes"] = receive(parent, timeout)
            if join(proc, timeout) != 0 or "before_owner_exit_bytes" not in record:
                raise RuntimeError("持有者异常退出")
            if healthy and any(record["before_owner_exit_bytes"]):
                raise RuntimeError("正常释放后持有者仍有分配残留")


def exercise(devices, source, physical, timeout, fault, report):
    report["before_mib"] = inspect(physical)
    then = time.monotonic()
    reference = read_pair(devices, source, timeout)
    report["independent"] = {"wall_s": time.monotonic() - then, "ranks": reference}
    report["after_independent_mib"] = inspect(physical, baseline=report["before_mib"])
    for attempt in range(2):
        record = {}
        report["generations"].append(record)
        try:
            with generation(devices, source, timeout, reference, record) as attach:
                attach()
                record["resident_mib"] = inspect(physical, require_idle=False)
                inject = fault if attempt == 0 else None
                attach(inject)
                if inject is not None:
                    raise RuntimeError("未复现预期的读取进程异常")
        except ReaderLost as exc:
            record["reader_exit_codes"] = exc.codes
            record["injected"] = exc.injected
            if attempt or (fault is not None and not exc.injected):
                raise
            # Discard this request. One new owner may serve subsequent requests.
            # Never convert a Python validation error into a successful recovery.
            if not exc.injected and 1 in exc.codes:
                raise
        else:
            report["status"] = "recovered" if attempt else "reused"
            return
        finally:
            record["after_owner_exit_mib"] = inspect(physical, baseline=report["before_mib"])
    raise RuntimeError("未完成恢复验证")


def run(devices, *, projection=False, timeout=90, fault=None):
    ids = lab._parse_tp2_devices(devices)
    if not 1 <= timeout <= 600 or fault not in (None, 0, 1):
        raise ValueError("恢复探测参数错误")
    mapping = lab.device_map()
    if not set(ids) <= mapping.keys():
        raise ValueError("逻辑设备不在节点可见卡组内")
    physical = [mapping[d] for d in ids]
    if len(set(physical)) != 2:
        raise ValueError("需要两张不同的物理卡")
    source = None
    if projection:
        engine = lab.engine_config()
        if engine["tensor_parallel_size"] != 2 or engine["dtype"] != "bfloat16":
            raise ValueError("只支持 BF16 TP2")
        model = Path(engine["model"])
        source = (model, checkpoint(model)[1])
    root = lab.RUNS / ".hbm-probe"
    root.mkdir(parents=True, exist_ok=True)
    out = Path(tempfile.mkdtemp(prefix="recovery-", dir=root))
    print(out, flush=True)
    report = {"scope": "hbm_recovery", "acceptance_passed": None, "generations": [],
              "script_sha256": lab.digest(Path(__file__)), "devices": devices,
              "weight": KEY if projection else "synthetic", "fault_rank": fault}
    cfg = lab.NODE_CFG
    lease = dict(lab.node.identity(cfg), run=out.name, stage="hbm-recovery", scope="experiment")
    with lab.record_failure(out, "hbm-recovery"), lab.node.acquire_devices(ids, lease, cfg["locks_dir"]):
        then = time.monotonic()
        try:
            exercise(devices, source, physical, timeout, fault, report)
        finally:
            try:
                report["end_mib"] = inspect(physical, baseline=report.get("before_mib"))
            finally:
                locked = time.monotonic() - then
                lab.save(out / "cost.json", {"locked_s": locked, "card_minutes": locked / 30})
                lab.save(out / "attempt.json", report)
        if lab.digest(Path(__file__)) != report["script_sha256"] or (projection and checkpoint(model)[1] != source[1]):
            raise ValueError("脚本或权重在本轮发生变化")
    lab.save(out / "summary.json", report)
    return report


def interrupted(signum, frame):
    raise KeyboardInterrupt


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--devices", required=True)
    parser.add_argument("--projection", action="store_true", help="read the pinned attention output projection")
    parser.add_argument("--fault-rank", type=int, choices=RANKS, help="abort the second reader on this rank")
    parser.add_argument("--timeout", type=int, default=90, help="seconds per response or join")
    args = parser.parse_args()
    signal.signal(signal.SIGTERM, interrupted)
    run(args.devices, projection=args.projection, timeout=args.timeout, fault=args.fault_rank)
