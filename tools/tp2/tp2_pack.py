"""Build sealed CPU shards, then audit the bytes actually read by safetensors."""

import json
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from pathlib import Path

import lab
from tools.tp2 import tp2_cache, tp2_cpu

SHARED = {
    "experts._gate.weight": ("experts.gate.weight", "gate.weight"),
    "experts._shared_experts._layer.expert_gate.weight": (
        "shared_expert.expert_gate.weight", "shared_expert_gate.weight",
    ),
    "experts._shared_experts._layer.gate_up_proj.weight": ("shared_expert.gate_up_proj.weight",),
    "experts._shared_experts._layer.down_proj.weight": ("shared_expert.down_proj.weight",),
}
DTYPE = {"torch.bfloat16": "BF16", "torch.float32": "F32"}


def wait_for_shards(status, timeout=180):
    deadline = time.monotonic() + timeout
    while not status.exists():
        if time.monotonic() >= deadline:
            raise TimeoutError("CPU 分片未在规定时间内完成，停止本轮")
        time.sleep(0.05)
    decision = json.loads(status.read_text())
    if decision == {"fallback": True}:
        return None
    root = Path(decision["root"])
    if not root.is_absolute() or not root.is_dir():
        raise ValueError("CPU 分片路径无效")
    return root


def aliases(key):
    prefix, _, suffix = key.partition(".mlp.")
    return sorted([key, *(prefix + ".mlp." + name for name in SHARED.get(suffix, ()))])


def verify_reference(reference, rank):
    if reference["rank"] != rank or not reference["complete"] or not reference["tensors"]:
        raise ValueError("需要完整的双卡原生张量记录")
    for key, rec in reference["tensors"].items():
        if (not rec["exact_aliases"] or rec["aliases"] != aliases(key)
                or rec["dtype"] not in DTYPE or len(rec["sha256"]) != 64):
            raise ValueError(f"原生参数类型、别名或摘要不符 {key}")


def native_records(root):
    summary = lab.read(root / "summary.json")
    row, = summary["arms"]
    if (summary["scope"] != "startup_probe" or row["variant"] != "native"
            or row["status"] != "complete" or summary["acceptance_passed"] is not None):
        raise ValueError("需要独立且完整的原生权重校验")
    result = []
    for rank in (0, 1):
        file = root / "native" / f"rank-{rank}.json"
        lab.validate_files(file.parent, {file.name: row["manifest"][str(rank)]})
        ref = lab.read(file)
        verify_reference(ref, rank)
        result.append(ref)
    if result[0]["tensors"].keys() != result[1]["tensors"].keys():
        raise ValueError("双卡原生参数集合不一致")
    return result


def write_rank(shards, items, rank, reference, max_bytes=tp2_cache.GIB):
    import torch

    part = 0
    size = 0
    batch = {}
    pending = dict(reference["tensors"])

    def flush(index):
        path = shards.root / tp2_cache.PART.format(rank=rank, part=index)
        fd = shards.files[path]
        # The loader visits sorted keys. Keep the physical offsets in that same order.
        tp2_cache.write_safetensors(fd, {k: batch[k] for k in sorted(batch)})
        batch.clear()

    for key, value in items:
        row = pending.pop(key, None)
        if (not row or value.device.type != "cpu" or str(value.dtype) != row["dtype"]
                or list(value.shape) != row["shape"]):
            raise ValueError(f"分片名、维度或类型与原生加载器不一致 {key}")
        if batch and size + value.nbytes > max_bytes:
            flush(part)
            part += 1
            size = 0
        data = value.detach().contiguous().reshape(-1).view(torch.uint8).numpy()
        batch[key] = DTYPE[row["dtype"]], value.shape, memoryview(data)
        size += value.nbytes
    if pending or not batch:
        raise ValueError("缺少原生参数")
    flush(part)
    return part + 1


def read_part(path):
    from safetensors import safe_open

    with safe_open(path, framework="pt", device="cpu") as f:
        names = list(f.keys())
        if names != f.offset_keys():
            raise ValueError("分片物理顺序与访问顺序不同")
        return {k: tp2_cpu.describe(f.get_tensor(k)) for k in names}


def verify_parts(shards, counts, records, workers):
    shards.check()
    checks = []
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for rank, ref in enumerate(records):
            paths = [shards.root / tp2_cache.PART.format(rank=rank, part=i) for i in range(counts[rank])]
            actual = {}
            for part in pool.map(read_part, paths):
                if actual.keys() & part.keys():
                    raise ValueError("跨分片参数重复")
                actual.update(part)
            if actual.keys() != ref["tensors"].keys():
                raise ValueError("原生键集合不匹配")
            comparison = tp2_cpu.compare(actual, ref)
            if comparison["differences"]:
                raise ValueError(f"分片内容不符 rank={rank} {comparison['differences'][:3]}")
            checks.append(comparison)
    shards.check()
    return checks


def pack(shards, model, records, workers=4):
    if len(records) != 2 or not 1 <= workers <= 8:
        raise ValueError("需要双卡原始张量摘要和 1 到 8 个校验线程")
    then = time.monotonic()
    checkpoint = tp2_cpu.Checkpoint(Path(model))
    for rank, reference in enumerate(records):
        verify_reference(reference, rank)

    def build(rank):
        items = tp2_cpu.reconstruct(checkpoint, rank)
        return write_rank(shards, items, rank, records[rank])

    with ThreadPoolExecutor(max_workers=2) as pool:
        counts = dict(enumerate(pool.map(build, (0, 1))))
    layout = shards.seal_parts(counts)
    sealed = time.monotonic()
    checks = verify_parts(shards, counts, records, workers)
    return {**layout, "counts": counts, "checks": checks, "workers": workers,
            "write_s": sealed - then, "verify_s": time.monotonic() - sealed}


@contextmanager
def prepared(engine, records, workers):
    with tp2_cache.temporary_shards(engine) as shards:
        metrics = pack(shards, engine["model"], records, workers)
        yield shards, metrics
        shards.check()
