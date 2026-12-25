"""Reconstruct a pinned, text-only Qwen3.5 TP2 checkpoint on the CPU for comparison."""

import argparse
import hashlib
import json
import os
import resource
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from pathlib import Path

from tools.tp2.tp2_slices import divided, merged

PREFIX = "language_model.model."
SOURCE = "model.language_model."
ENV = "RSI_TP2_AUDIT"


@contextmanager
def capture_directory(root):
    if ENV in os.environ or not root.is_dir():
        raise ValueError("需要独立的双卡张量校验目录")
    os.environ[ENV] = str(root.resolve())
    try:
        yield
    finally:
        del os.environ[ENV]


class Checkpoint:
    """Resolve only this fixed HF layout, one mapped tensor at a time."""

    def __init__(self, root):
        self.root = root.resolve(strict=True)
        self.index = json.loads((self.root / "model.safetensors.index.json").read_text())["weight_map"]
        cfg = json.loads((self.root / "config.json").read_text())
        text = cfg.get("text_config", {})
        self.layers = text.get("layer_types", [])
        if (cfg.get("architectures") != ["Qwen3_5MoeForConditionalGeneration"] or cfg.get("tie_word_embeddings")
                or not self.layers or len(self.layers) != text.get("num_hidden_layers")
                or text.get("model_type") != "qwen3_5_moe_text"):
            raise ValueError("仅支持未绑定输出权重的 Qwen3.5 MoE")
        key = text["linear_num_key_heads"] * text["linear_key_head_dim"]
        value = text["linear_num_value_heads"] * text["linear_value_head_dim"]
        self.projections = (key, key, value)

    def read(self, name):
        from safetensors import safe_open

        filename = self.index[name]
        path = self.root / filename
        if path.name != filename or path.suffix != ".safetensors" or path.is_symlink():
            raise ValueError(f"模型分片名无效 {name}")
        with safe_open(path, framework="pt", device="cpu") as reader:
            return reader.get_tensor(name)


def reconstruct(checkpoint, rank):
    """Unpack GDN, attention, MoE and shared experts on their own split dimensions."""
    import torch

    def read(key):
        return checkpoint.read(SOURCE + key)

    yield PREFIX + "embed_tokens.weight", divided(read("embed_tokens.weight"), rank)
    for index, kind in enumerate(checkpoint.layers):
        base = f"layers.{index}."
        out = PREFIX + base

        def layer(key, base=base):
            return read(base + key)

        for name in ("input_layernorm.weight", "post_attention_layernorm.weight"):
            yield out + name, layer(name)
        # Match the native loader's lexicographically first aliases for the shared modules.
        yield out + "mlp.experts._gate.weight", layer("mlp.gate.weight")
        dest = out + "mlp.experts._shared_experts._layer."
        yield dest + "expert_gate.weight", layer("mlp.shared_expert_gate.weight")
        gate_up = layer("mlp.experts.gate_up_proj")
        yield out + "mlp.experts.routed_experts.w13_weight", merged(gate_up.chunk(2, dim=1), rank, dim=1)
        del gate_up
        yield out + "mlp.experts.routed_experts.w2_weight", divided(layer("mlp.experts.down_proj"), rank, 2)
        shared = "mlp.shared_expert."
        parts = [layer(shared + p + "_proj.weight") for p in ("gate", "up")]
        yield dest + "gate_up_proj.weight", merged(parts, rank)
        yield dest + "down_proj.weight", divided(layer(shared + "down_proj.weight"), rank, 1)
        if kind == "full_attention":
            attn = "self_attn."
            for name in ("q_norm.weight", "k_norm.weight"):
                yield out + attn + name, layer(attn + name)
            qkv = [layer(attn + p + "_proj.weight") for p in ("q", "k", "v")]
            yield out + attn + "qkv_proj.weight", merged(qkv, rank)
            yield out + attn + "o_proj.weight", divided(layer(attn + "o_proj.weight"), rank, 1)
            # vLLM set_default_quant_scales registers four scalar buffers outside the HF index.
            for scale in ("k", "v", "q", "prob"):
                yield out + attn + f"attn._{scale}_scale", torch.tensor(1.0, dtype=torch.float32)
        elif kind == "linear_attention":
            attn = "linear_attn."
            for name in ("A_log", "dt_bias"):
                yield out + attn + name, divided(layer(attn + name), rank)
            yield out + attn + "norm.weight", layer(attn + "norm.weight").to(torch.bfloat16)
            conv = layer(attn + "conv1d.weight").split(checkpoint.projections, dim=0)
            yield out + attn + "conv1d.weight", merged(conv, rank)
            qkv = layer(attn + "in_proj_qkv.weight").split(checkpoint.projections, dim=0)
            z = layer(attn + "in_proj_z.weight")
            yield out + attn + "in_proj_qkvz.weight", merged([*qkv, z], rank)
            ba = [layer(attn + "in_proj_" + p + ".weight") for p in ("b", "a")]
            yield out + attn + "in_proj_ba.weight", merged(ba, rank)
            yield out + attn + "out_proj.weight", divided(layer(attn + "out_proj.weight"), rank, 1)
        else:
            raise ValueError(f"未知层类型 {kind}")
    yield PREFIX + "norm.weight", read("norm.weight")
    yield "language_model.lm_head.weight", divided(checkpoint.read("lm_head.weight"), rank)


def describe(tensor):
    import torch

    if tensor.device.type != "cpu" or tensor.dtype not in (torch.bfloat16, torch.float32):
        raise ValueError("仅接受 CPU BF16 / F32 张量")
    data = tensor.contiguous().reshape(-1).view(torch.uint8).numpy()
    return {"shape": list(tensor.shape), "dtype": str(tensor.dtype), "sha256": hashlib.sha256(data).hexdigest()}


def compare(records, native):
    if not native.get("complete") or not native["tensors"]:
        raise ValueError("原生加载器未提供完整布局")
    actual = native["tensors"]
    canonical = {}
    for key, row in actual.items():
        if not row["exact_aliases"] or key not in row["aliases"]:
            raise ValueError(f"非等价张量别名 {key}")
        for alias in row["aliases"]:
            if alias in canonical:
                raise ValueError(f"重复的原始别名 {alias}")
            canonical[alias] = key
    seen, errors = set(), []
    for name, value in records.items():
        key = canonical.get(name)
        if key is None:
            errors.append([name, "extra"])
            continue
        if key in seen:
            raise ValueError(f"同一物理参数被构造多次 {key}")
        seen.add(key)
        for k in ("dtype", "shape", "sha256"):
            if actual[key][k] != value[k]:
                errors.append([key, k])
    errors.extend([key, "missing"] for key in actual.keys() - seen)
    return {"checked": len(seen), "native": len(actual), "aliases": len(canonical) - len(actual),
            "differences": sorted(errors)}


def fingerprint(items, workers=1):
    """Keep device copies on the caller thread and bound the outstanding CPU buffers."""
    if not 1 <= workers <= 8:
        raise ValueError("摘要并发数必须为 1 到 8")
    tensors = {}
    size = 0
    pending = deque()

    def drain():
        name, task = pending.popleft()
        if name in tensors:
            raise ValueError(f"重复的参数 {name}")
        tensors[name] = task.result()

    with ThreadPoolExecutor(workers) as pool:
        for key, tensor in items:
            cpu = tensor.detach().cpu().contiguous()
            size += cpu.nbytes
            pending.append((key, pool.submit(describe, cpu)))
            del cpu
            if len(pending) >= workers:
                drain()
        while pending:
            drain()
    return tensors, size


def measure(checkpoint, rank, workers=1):
    start = time.monotonic()
    tensors, size = fingerprint(reconstruct(checkpoint, rank), workers)
    return {"rank": rank, "tensors": tensors, "bytes": size, "elapsed_s": time.monotonic() - start}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--native", type=Path)
    parser.add_argument("--workers", type=int, default=1, choices=range(1, 9))
    args = parser.parse_args()
    args.output.mkdir()
    data = Checkpoint(args.model)
    start = time.monotonic()
    audit = {}
    for rank in (0, 1):
        row = measure(data, rank, args.workers)
        name = f"rank-{rank}.json"
        with (args.output / name).open("x") as f:
            json.dump(row, f)
        audit[str(rank)] = {"bytes": row["bytes"], "seconds": row["elapsed_s"], "keys": len(row["tensors"])}
        if args.native:
            reference = json.loads((args.native / name).read_text())
            if reference["rank"] != rank:
                raise ValueError("对照 rank 不一致")
            audit[str(rank)].update(compare(row["tensors"], reference))
    summary = {"elapsed_s": time.monotonic() - start, "ranks": audit, "workers": args.workers, "acceptance_passed": None,
               "peak_rss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss}
    with (args.output / "audit.json").open("x") as f:
        json.dump(summary, f, indent=2)
    print(json.dumps(summary, indent=2))
    if any(r.get("differences") for r in audit.values()):
        raise SystemExit(1)
