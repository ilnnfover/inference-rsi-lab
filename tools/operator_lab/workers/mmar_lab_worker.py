"""TP2 HCCL MM-AllReduce worker emitting operator_lab v1 samples (A2)."""

from __future__ import annotations

import json
import os
import sys
import time
from datetime import timedelta
from pathlib import Path
from unittest.mock import patch


def _write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = [json.dumps(r, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False) for r in rows]
    tmp = path.with_suffix(".jsonl.tmp")
    tmp.write_text(("\n".join(lines) + "\n") if lines else "", encoding="utf-8", newline="\n")
    tmp.replace(path)


def plan_mmar_case_targets(route_key_id: str, fused_variants: list[dict], selected_only: dict[str, str] | None) -> tuple[str, list[dict]]:
    """Decide whether to measure baseline fallback or candidate variants for one route key."""
    if selected_only is not None:
        target_vid = selected_only.get(route_key_id, "baseline")
        if target_vid == "baseline":
            return "fallback", []
        return "candidate", [v for v in fused_variants if v["variant_id"] == target_vid]
    return "candidate", list(fused_variants)


def main(folder: Path, rank: int) -> None:
    import torch
    import torch.distributed as dist
    import torch.nn.functional as F
    import torch_npu
    import vllm
    from vllm_ascend.ops import linear

    if os.environ.get("VLLM_CACHE_ROOT") != os.environ.get("RSI_REPLAY_CACHE"):
        raise RuntimeError("回放缓存未隔离")
    for module, key in ((linear, "ASCEND_QWEN_SOURCE"), (vllm, "ASCEND_VLLM_HOST")):
        if not Path(module.__file__).resolve().is_relative_to(Path(os.environ[key]).resolve()):
            raise RuntimeError(f"回放未加载指定源码 {key}")

    batch_plan = json.loads((folder / "batch_plan.json").read_text(encoding="utf-8"))
    batch_id = batch_plan["batch_id"]
    stage = batch_plan["stage"]
    rounds = int(batch_plan["rounds"])
    warmups = int(batch_plan["warmups"])
    repeats = int(batch_plan["repeats"])
    use_graph = bool(batch_plan.get("use_graph", True))
    seed_base = int(batch_plan["seed"])
    selected_only = batch_plan.get("selected_variants_only")
    fused_variants = [v for v in batch_plan["variants"] if v["variant_id"] not in ("baseline", "__aa__")]

    torch.npu.set_device(rank)
    dist.init_process_group(
        backend="hccl",
        rank=rank,
        world_size=2,
        timeout=timedelta(seconds=90),
        init_method=(folder / "rendezvous").as_uri(),
    )
    rows: list[dict] = []
    try:
        comm = dist.group.WORLD._get_backend(torch.device("npu")).get_hccl_comm_name(rank)

        def build_layer(weight):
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

        def time_fn(fn) -> float:
            dist.barrier()
            torch.npu.synchronize()
            t0 = time.perf_counter()
            for _ in range(repeats):
                fn()
            torch.npu.synchronize()
            return (time.perf_counter() - t0) * 1e6

        with torch.inference_mode():
            for idx, wl in enumerate(batch_plan["workloads"]):
                m = int(wl["op_rows"])
                case_id = wl["case_id"]
                rk_id = wl["route_key_id"]
                src_sha = wl.get("occurrences", [{}])[0].get("inputs_sha256", "unknown")
                mode, target_variants = plan_mmar_case_targets(rk_id, fused_variants, selected_only)

                torch.manual_seed(seed_base + rank + idx * 100)
                w = (torch.randn((2048, 2048), device="npu", dtype=torch.float32) * 0.02).bfloat16()
                x = (torch.randn((m, 2048), device="npu", dtype=torch.float32) * 0.5).bfloat16()
                layer = build_layer(w)
                if list(x.stride()) != [2048, 1] or list(w.stride()) != [2048, 1]:
                    raise ValueError("MM-AllReduce 输入或权重步长不是 [2048, 1]")

                def reference(_x=x, _w=w):
                    return reduce_sum(F.linear(_x, _w))

                def candidate(_layer=layer, _x=x):
                    return _layer(_x)

                expected = reference()
                if mode == "candidate":
                    op = torch.ops.vllm.unquantized_mm_all_reduce
                    with (
                        patch("vllm.model_executor.layers.linear.tensor_model_parallel_all_reduce", wraps=reduce_sum) as fb,
                        patch.object(torch.ops.vllm, "unquantized_mm_all_reduce", wraps=op) as fused,
                    ):
                        actual = candidate()
                        if fused.call_count != 1 or fb.call_count:
                            raise ValueError("未命中已提交的 MM-AllReduce 路径")
                        layer._mm_ar_weight_nd = False
                        guarded = candidate()
                        layer._mm_ar_weight_nd = True
                        if fused.call_count != 1 or fb.call_count != 1:
                            raise ValueError("布局保护未回退到普通 AllReduce")
                    torch.testing.assert_close(guarded, expected, atol=0, rtol=0)
                    torch.testing.assert_close(actual, expected, atol=1e-2, rtol=1.6e-2)

                for _ in range(max(3, warmups)):
                    reference()
                    if mode == "candidate":
                        candidate()
                torch.npu.synchronize()

                if use_graph:
                    base_g = torch.npu.NPUGraph()
                    with torch.npu.graph(base_g):
                        base_out = reference()
                    run_base = base_g.replay
                    if mode == "candidate":
                        fused_g = torch.npu.NPUGraph()
                        with torch.npu.graph(fused_g):
                            fused_out = candidate()
                        x.mul_(0.5)
                        x[0].zero_()
                        x[-1].fill_(1)
                        base_g.replay()
                        fused_g.replay()
                        torch.npu.synchronize()
                        torch.testing.assert_close(fused_out, base_out, atol=1e-2, rtol=1.6e-2)
                        run_cand = fused_g.replay
                    else:
                        run_cand = run_base
                else:
                    run_base = reference
                    run_cand = candidate if mode == "candidate" else reference

                for pair_id in range(rounds):
                    order = "AB" if pair_id % 2 == 0 else "BA"
                    arms = [("a0", run_base), ("a1", run_base)]
                    if order == "BA":
                        arms.reverse()
                    for arm_name, fn in arms:
                        rows.append(
                            {
                                "batch_id": batch_id,
                                "stage": stage,
                                "case_id": case_id,
                                "variant_id": "__aa__",
                                "rank": rank,
                                "pair_id": pair_id,
                                "arm": arm_name,
                                "order": order,
                                "seed": seed_base + idx * 100 + pair_id,
                                "repeats": repeats,
                                "elapsed_us": time_fn(fn),
                                "hit": False,
                                "numerical_status": "ok",
                                "source_sha256": src_sha,
                            }
                        )

                if mode == "fallback":
                    for pair_id in range(rounds):
                        order = "AB" if pair_id % 2 == 0 else "BA"
                        arms = [("baseline", run_base), ("fallback", run_base)]
                        if order == "BA":
                            arms.reverse()
                        for arm_name, fn in arms:
                            rows.append(
                                {
                                    "batch_id": batch_id,
                                    "stage": stage,
                                    "case_id": case_id,
                                    "variant_id": "baseline",
                                    "rank": rank,
                                    "pair_id": pair_id,
                                    "arm": arm_name,
                                    "order": order,
                                    "seed": seed_base + idx * 100 + pair_id,
                                    "repeats": repeats,
                                    "elapsed_us": time_fn(fn),
                                    "hit": False,
                                    "numerical_status": "ok",
                                    "source_sha256": src_sha,
                                }
                            )
                    continue

                for var in target_variants:
                    vid = var["variant_id"]
                    for pair_id in range(rounds):
                        order = "AB" if pair_id % 2 == 0 else "BA"
                        arms = [("baseline", run_base), ("candidate", run_cand)]
                        if order == "BA":
                            arms.reverse()
                        for arm_name, fn in arms:
                            rows.append(
                                {
                                    "batch_id": batch_id,
                                    "stage": stage,
                                    "case_id": case_id,
                                    "variant_id": vid,
                                    "rank": rank,
                                    "pair_id": pair_id,
                                    "arm": arm_name,
                                    "order": order,
                                    "seed": seed_base + idx * 100 + pair_id,
                                    "repeats": repeats,
                                    "elapsed_us": time_fn(fn),
                                    "hit": arm_name == "candidate",
                                    "numerical_status": "ok",
                                    "source_sha256": src_sha,
                                }
                            )
    finally:
        dist.destroy_process_group()

    _write_jsonl(folder / "samples" / f"rank-{rank}.jsonl", rows)


if __name__ == "__main__":
    main(Path(sys.argv[1]), int(sys.argv[2]))
