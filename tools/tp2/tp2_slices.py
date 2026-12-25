"""Representative Qwen3.5 BF16 TP2 checkpoint slices, never used as model inputs."""

import argparse
import hashlib
import json
import resource
import time
from pathlib import Path

PREFIX = "language_model.model.layers."
QKV = PREFIX + "3.self_attn.qkv_proj.weight"
GDN = PREFIX + "0.linear_attn.in_proj_qkvz.weight"
BA = PREFIX + "0.linear_attn.in_proj_ba.weight"
GATE = PREFIX + "0.mlp.experts.routed_experts.w13_weight"
DOWN = PREFIX + "0.mlp.experts.routed_experts.w2_weight"
NAMES = (QKV, GDN, BA, GATE, DOWN)
MARKER = "RSI_TP2_SAMPLE "


def describe(tensor):
    import torch

    if tensor.dtype != torch.bfloat16 or tensor.device.type != "cpu":
        raise ValueError("需要 CPU BF16 张量")
    view = tensor.detach().contiguous().view(torch.uint8).numpy()
    return {"dtype": "BF16", "shape": list(tensor.shape), "sha256": hashlib.sha256(view).hexdigest()}


def divided(tensor, rank, dim=0):
    if rank not in (0, 1) or not tensor.size(dim) or tensor.size(dim) % 2:
        raise ValueError("TP2 分片需要可均分的维度")
    return tensor.chunk(2, dim=dim)[rank]


def merged(parts, rank, dim=0):
    import torch

    return torch.cat([divided(t, rank, dim) for t in parts], dim=dim)


def samples(model, rank):
    """Split each projection independently before combining its rank-local pieces."""
    from safetensors import safe_open

    index = json.loads((model / "model.safetensors.index.json").read_text())["weight_map"]
    config = json.loads((model / "config.json").read_text())["text_config"]
    k = config["linear_num_key_heads"] * config["linear_key_head_dim"]
    v = config["linear_num_value_heads"] * config["linear_value_head_dim"]

    def tensor(suffix):
        key = "model.language_model.layers." + suffix
        filename = index[key]
        if Path(filename).name != filename or not filename.endswith(".safetensors"):
            raise ValueError("无效的分片文件名")
        with safe_open(model / filename, framework="pt", device="cpu") as f:
            return f.get_tensor(key)

    attention = [tensor(f"3.self_attn.{p}_proj.weight") for p in ("q", "k", "v")]
    yield QKV, merged(attention, rank)
    qkv = tensor("0.linear_attn.in_proj_qkv.weight").split([k, k, v], dim=0)
    yield GDN, merged([*qkv, tensor("0.linear_attn.in_proj_z.weight")], rank)
    yield BA, merged([tensor(f"0.linear_attn.in_proj_{p}.weight") for p in ("b", "a")], rank)
    # With expert parallelism disabled, each rank holds every expert.
    gate_up = tensor("0.mlp.experts.gate_up_proj")
    if gate_up.shape[1] != 2 * config["moe_intermediate_size"]:
        raise ValueError("MoE 中间维不一致")
    yield GATE, merged(gate_up.chunk(2, dim=1), rank, dim=1)
    yield DOWN, divided(tensor("0.mlp.experts.down_proj"), rank, 2)


def aliases(state):
    # Inspect before the native loader filters shared storage. Never export addresses.
    storage = {k: (t.device, t.untyped_storage().data_ptr()) for k, t in state.items() if t.numel()}
    return {k: sorted(name for name, ptr in storage.items() if name != k and ptr == storage[k])
            for k in NAMES if k in storage}


def generate(model):
    import torch

    start = time.monotonic()
    ranks = {}
    for rank in (0, 1):
        ranks[str(rank)] = {name: {**describe(t), "aliases": []} for name, t in samples(model, rank)}
    return {"scope": "representative_tp2_slices", "ranks": ranks,
            "threads": torch.get_num_threads(), "elapsed_s": time.monotonic() - start,
            "peak_rss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
            "acceptance_passed": None}


def compare(expected, log):
    actual = {}
    for line in log.read_text(errors="replace").splitlines():
        if MARKER not in line:
            continue
        row = json.loads(line.split(MARKER, 1)[1])
        rank = str(row["rank"])
        if rank in actual:
            raise ValueError("重复的 rank 记录")
        actual[rank] = row["samples"]
    if set(actual) != {"0", "1"} or set(expected["ranks"]) != set(actual):
        raise ValueError("需要双卡实际张量摘要")
    differences = []
    for rank, tensors in expected["ranks"].items():
        if set(tensors) != set(NAMES):
            raise ValueError("CPU 对照缺少代表性张量")
        for name in NAMES:
            if actual[rank].get(name) != tensors[name]:
                differences.append([rank, name])
    return {"checked": 2 * len(NAMES), "differences": differences, "acceptance_passed": None}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("--export-log", type=Path)
    args = parser.parse_args()
    result = generate(args.model)
    if args.export_log:
        result["comparison"] = compare(result, args.export_log)
    print(json.dumps(result, indent=2))
    if args.export_log and result["comparison"]["differences"]:
        raise SystemExit(1)
