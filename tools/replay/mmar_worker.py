"""TP2-only MM + AllReduce replay. Invoked by tools.operator_replay in an isolated checkout."""

import json
import os
import sys
import time
from datetime import timedelta
from pathlib import Path
from unittest.mock import patch

import torch
import torch.distributed as dist
import torch.nn.functional as F
import torch_npu
import vllm
from vllm_ascend.ops import linear


def build_layer(weight, comm, rank):
    # Exercise the submitted forward method without constructing the full model.
    cls = linear.AscendRowParallelLinear
    layer = cls.__new__(cls)
    torch.nn.Module.__init__(layer)
    layer.custom_op = None
    layer.tp_rank = rank
    layer.tp_size = 2
    layer.reduce_results = True
    layer.input_is_parallel = True
    layer.skip_bias_add = layer.return_bias = False
    layer.out_dtype = layer.bias = None
    layer.quant_method = linear.AscendUnquantizedLinearMethod()
    layer.weight = torch.nn.Parameter(weight, requires_grad=False)
    layer._mm_ar_hcomm_name = comm
    layer._mm_ar_weight_nd = int(torch_npu.get_npu_format(weight)) == 2
    if not layer._mm_ar_weight_nd or not comm:
        raise ValueError("回放要求 ND 权重和有效的 HCCL 通信域")
    return layer


def reduce_sum(y):
    dist.all_reduce(y)
    return y


def validate(layer, x, reference):
    expected = reference()
    op = torch.ops.vllm.unquantized_mm_all_reduce
    # The standalone process uses WORLD for the real TP collective. Only
    # instrument dispatch during validation, never during measurement.
    with (
        patch("vllm.model_executor.layers.linear.tensor_model_parallel_all_reduce", wraps=reduce_sum) as fallback,
        patch.object(torch.ops.vllm, "unquantized_mm_all_reduce", wraps=op) as fused,
    ):
        actual = layer(x)
        if fused.call_count != 1 or fallback.call_count:
            raise ValueError("未命中已提交的 MM-AllReduce 路径")
        layer._mm_ar_weight_nd = False
        guarded = layer(x)
        layer._mm_ar_weight_nd = True
        if fused.call_count != 1 or fallback.call_count != 1:
            raise ValueError("布局保护未回退到普通 AllReduce")
    # The submitted BF16 parity test uses these tolerances.
    torch.testing.assert_close(guarded, expected, atol=0, rtol=0)
    torch.testing.assert_close(actual, expected, atol=1e-2, rtol=1.6e-2)
    if not torch.isfinite(actual).all().item():
        raise ValueError("融合路径输出含非有限值")
    return (actual.float() - expected.float()).abs().max().item()


def measure(fn, repeats):
    dist.barrier()
    torch.npu.synchronize()
    start = time.perf_counter()
    for _ in range(repeats):
        fn()
    torch.npu.synchronize()
    return (time.perf_counter() - start) * 1e6 / repeats


def capture(fn):
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph):
        output = fn()
    return graph, output


@torch.inference_mode()
def replay(rows, comm, rank, plan):
    torch.manual_seed(plan["seed"] + rank)
    w = (torch.randn((2048, 2048), device="npu", dtype=torch.float32) * 0.02).bfloat16()
    x = (torch.randn((rows, 2048), device="npu", dtype=torch.float32) * 0.5).bfloat16()
    layer = build_layer(w, comm, rank)

    def reference():
        return reduce_sum(F.linear(x, w))

    def candidate():
        return layer(x)

    error = validate(layer, x, reference)
    for _ in range(3):
        reference()
        candidate()
    torch.npu.synchronize()
    base_graph, base_output = capture(reference)
    fused_graph, fused_output = capture(candidate)
    # Captured ops must use the current input, not just match the capture run.
    x.mul_(0.5)
    x[0].zero_()
    x[-1].fill_(1)
    base_graph.replay()
    fused_graph.replay()
    torch.npu.synchronize()
    torch.testing.assert_close(base_output, reference(), atol=0, rtol=0)
    torch.testing.assert_close(fused_output, candidate(), atol=0, rtol=0)
    torch.testing.assert_close(fused_output, base_output, atol=1e-2, rtol=1.6e-2)
    error = max(error, (base_output.float() - fused_output.float()).abs().max().item())
    samples = {"baseline": [], "candidate": []}
    methods = [("baseline", base_graph.replay), ("candidate", fused_graph.replay)]
    for i in range(plan["rounds"]):
        for name, fn in (methods if i % 2 == 0 else reversed(methods)):
            samples[name].append(measure(fn, plan["repeats"]))
    return {"rows": rows, "max_abs_error": error, "hit": True, "fallback": True,
            "graph_replayed": True, "x_stride": list(x.stride()),
            "weight_stride": list(w.stride()), "samples_us": samples}


def main(folder, rank):
    if os.environ["VLLM_CACHE_ROOT"] != os.environ["RSI_REPLAY_CACHE"]:
        raise RuntimeError("回放缓存未隔离")
    for module, key in [(linear, "ASCEND_QWEN_SOURCE"), (vllm, "ASCEND_VLLM_HOST")]:
        if not Path(module.__file__).resolve().is_relative_to(Path(os.environ[key]).resolve()):
            raise RuntimeError(f"回放未加载指定源码 {key}")
    plan = json.loads((folder / "replay.json").read_text())
    torch.npu.set_device(rank)
    dist.init_process_group(backend="hccl", rank=rank, world_size=2, timeout=timedelta(seconds=90),
                            init_method=(folder / "rendezvous").as_uri())
    try:
        comm = dist.group.WORLD._get_backend(torch.device("npu")).get_hccl_comm_name(rank)
        results = [replay(rows, comm, rank, plan) for rows in plan["shapes"]]
        with (folder / f"rank-{rank}.json").open("x") as out:
            json.dump({"rank": rank, "results": results}, out, allow_nan=False)
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main(Path(sys.argv[1]), int(sys.argv[2]))
