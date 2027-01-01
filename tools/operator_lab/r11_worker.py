"""Isolated R11 runtime process, launched by operator_lab after evidence checks."""

import itertools
import json
import statistics
import sys
from pathlib import Path
from unittest.mock import patch


def check(path, rank, rows, timed_cycles):
    import rsi_gdn
    import torch
    from betterscale.models.qwen35 import preprocess
    from betterscale.models.qwen35.decode_kv import fused_recurrent_gated_delta_rule_fwd as attend
    from rsi_gdn import kernel
    from safetensors import safe_open

    with safe_open(path, framework="pt", device="cpu") as f:
        meta = f.metadata()
        data = {k: f.get_tensor(k) for k in f.keys()}
    strides = json.loads(meta["strides"])
    args = []
    for key, shape in dict(
        x=(rows, 4096), a=(rows, 16), b=(rows, 16), log=(16,), bias=(16,)
    ).items():
        x = data[key]
        if x.shape != shape or strides[key][-1] != 1 or not 0 < strides[key][0] <= 16384:
            raise ValueError("不支持的 GDN 输入布局")
        args.append(torch.empty_strided(shape, strides[key], device="npu", dtype=x.dtype).copy_(x))
    slots, cu, accepted = (data[k] for k in ("slots", "cu", "accepted"))
    if (
        slots.ndim != 2
        or slots.shape[1] != 3
        or len(cu) != len(slots) + 1
        or len(accepted) != len(slots)
        or cu[0] != 0
        or not 0 < cu[-1] <= rows
        or not ((cu.diff() >= 0) & (cu.diff() <= 3)).all()
        or (slots >= int(meta["pool"])).any()
    ):
        raise ValueError("非法递归状态索引")
    # Preserve slot aliasing and negative padding while compacting the full KV pool.
    indices = {}
    take = []
    compact = torch.full_like(slots, -1)
    for i, slot in enumerate(slots.flatten().tolist()):
        if slot >= 0:
            if slot not in indices:
                indices[slot] = len(take)
                take.append(i)
            compact.view(-1)[i] = indices[slot]
    for i in range(len(accepted)):
        if cu[i + 1] > cu[i] and slots[i, 0] >= 0:
            if not 1 <= accepted[i] <= 3 or slots[i, accepted[i] - 1] < 0:
                raise ValueError("非法 MTP 接受数或初始槽位")
    initial = data["state"][take].npu()
    state = initial.clone()
    kwargs = dict(
        cu_seqlens=cu.npu(), ssm_state_indices=compact.npu(), num_accepted_tokens=accepted.npu()
    )
    native = rsi_gdn._original
    candidate = preprocess.preprocess

    def call(fn):
        outputs = fn(*args)
        h, _ = attend(*outputs, float(meta["scale"]), state, **kwargs)
        return (*outputs, h)

    ref = call(native)
    end_state = state.clone()
    live = int(cu[-1])
    torch.testing.assert_close(ref[-1][0, :live].cpu(), data["output"][0, :live], atol=0, rtol=0)
    graphs = []
    for fn in (native, candidate, native):
        state.copy_(initial)
        call(fn)
        graph = torch.npu.NPUGraph()
        real = kernel.rsi_gdn_four_rows_kernel
        with patch.object(kernel, "rsi_gdn_four_rows_kernel") as probe:
            probe.__getitem__.side_effect = real.__getitem__
            with torch.npu.graph(graph):
                result = call(fn)
            if probe.__getitem__.call_count != int(fn is candidate and rows == 24):
                raise ValueError("实际分派不符")
        state.copy_(initial)
        graph.replay()
        torch.npu.synchronize()
        for x, y in zip(result, ref, strict=True):
            torch.testing.assert_close(x, y, atol=0, rtol=0, equal_nan=True)
        torch.testing.assert_close(state, end_state, atol=0, rtol=0, equal_nan=True)
        graphs.append((graph, result))
    # Queue events together so host synchronization cannot dominate one short graph.
    events = []
    orders = list(itertools.permutations(range(3)))
    for i in range((timed_cycles + 1) * len(orders)):
        for j in orders[i % len(orders)]:
            begin, end = [torch.npu.Event(enable_timing=True) for _ in range(2)]
            state.copy_(initial)
            begin.record()
            graphs[j][0].replay()
            end.record()
            events.append((i, j, begin, end))
    torch.npu.synchronize()
    samples = [[], [], []]
    for i, j, begin, end in events:
        if i >= len(orders):
            samples[j].append(begin.elapsed_time(end) * 1000)
    return dict(
        rank=rank,
        rows=rows,
        live=live,
        branch="candidate" if rows == 24 else "fallback",
        strides=strides,
        median_us=list(map(statistics.median, samples)),
        samples_us=samples,
        order_cycle=orders,
    )


if __name__ == "__main__":
    import rsi_gdn
    import torch

    rank = int(sys.argv[2])
    torch.npu.set_device(rank)
    rsi_gdn.register()
    if rsi_gdn._original is None:
        raise RuntimeError("未启用候选")
    samples = []
    for rows in (24, 3):
        path = Path(sys.argv[1]) / f"rank{rank}-{rows}.safetensors"
        samples.append(check(path, rank, rows, int(sys.argv[3])))
    print(json.dumps(samples))
