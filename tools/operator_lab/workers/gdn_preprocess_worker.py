"""Isolated TP2 worker for gdn_decode_preprocess (lazy NPU/Triton/vLLM imports)."""

from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path


def _write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = [json.dumps(r, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False) for r in rows]
    tmp = path.with_suffix(".jsonl.tmp")
    tmp.write_text(("\n".join(lines) + "\n") if lines else "", encoding="utf-8", newline="\n")
    tmp.replace(path)


def _check_five_tuple(torch, actual, expected, *, atol: float = 3e-3, rtol: float = 5e-3) -> None:
    if not isinstance(actual, tuple) or len(actual) != 5 or len(expected) != 5:
        raise ValueError("GDN 预处理必须返回 5 元组 (query, key, value, g, beta)")
    for idx, (a, b) in enumerate(zip(actual, expected, strict=True)):
        if a.shape != b.shape or a.dtype != b.dtype:
            raise ValueError(f"输出 {idx} shape/dtype 不符: {a.shape}/{a.dtype} vs {b.shape}/{b.dtype}")
        if not torch.isfinite(a).all().item() or not torch.isfinite(b).all().item():
            raise ValueError(f"输出 {idx} 含非有限值")
        torch.testing.assert_close(a, b, atol=atol, rtol=rtol)


def build_decode_seq_lengths(torch, valid_tokens: int, total_rows: int, device):
    """Build per-sequence decode lengths matching gdn_attn_builder.py:128-142.

    Format: [0] + [1] * valid_tokens + [0] * (total_rows - valid_tokens) (int32).
    """
    if valid_tokens < 0 or total_rows <= 0 or valid_tokens > total_rows:
        raise ValueError(f"非法 decode 长度参数: valid_tokens={valid_tokens}, total_rows={total_rows}")
    data = [0] + [1] * valid_tokens + [0] * (total_rows - valid_tokens)
    seq_lens = torch.tensor(data, dtype=torch.int32, device=device)
    if int(seq_lens[0].item()) != 0 or int(seq_lens[1:].sum().item()) != valid_tokens:
        raise ValueError("actual_seq_lengths 总和与 valid_tokens 不一致")
    return seq_lens


def resolve_torch_dtype(torch, dtype_name: str | None):
    norm = str(dtype_name or "bfloat16").strip().lower()
    mapping = {
        "bfloat16": getattr(torch, "bfloat16", "bfloat16"),
        "bf16": getattr(torch, "bfloat16", "bfloat16"),
        "dt_bf16": getattr(torch, "bfloat16", "bfloat16"),
        "float16": getattr(torch, "float16", "float16"),
        "fp16": getattr(torch, "float16", "float16"),
        "dt_float16": getattr(torch, "float16", "float16"),
        "float32": getattr(torch, "float32", "float32"),
        "fp32": getattr(torch, "float32", "float32"),
        "dt_float": getattr(torch, "float32", "float32"),
    }
    if norm not in mapping:
        raise ValueError(f"不支持的 GDN workload dtype: {dtype_name!r}")
    return mapping[norm], (
        "bfloat16" if norm in ("bfloat16", "bf16", "dt_bf16")
        else "float16" if norm in ("float16", "fp16", "dt_float16")
        else "float32"
    )


def check_gdn_native_guard(wl: dict, packed, a, b, *, supported_fn) -> bool:
    """Validate ALL native guard predicates including workload flags, dtype, and head_dim."""
    if wl.get("in_native_guard", True) is not True:
        return False
    tokens = int(wl["op_rows"])
    key_heads = int(wl.get("key_heads", 8))
    value_heads = int(wl.get("value_heads", 16))
    dim = int(wl.get("head_dim", 128))
    raw_dtype = str(wl.get("dtype") or "bfloat16").strip().lower()
    if raw_dtype not in ("bfloat16", "bf16", "dt_bf16"):
        return False
    if dim != 128 or not (0 < tokens <= 128) or value_heads != 2 * key_heads:
        return False
    if not bool(supported_fn(key_heads, value_heads)):
        return False
    return packed.stride(-1) == 1 and a.stride(-1) == 1 and b.stride(-1) == 1


def allocate_gdn_inputs(
    torch,
    *,
    tokens: int,
    key_heads: int,
    value_heads: int,
    dim: int,
    packed_stride: list[int] | tuple[int, int] | None,
    a_stride: list[int] | tuple[int, int] | None,
    b_stride: list[int] | tuple[int, int] | None,
    device: str,
    dtype_name: str = "bfloat16",
):
    """Allocate packed, a, b matching the EXACT declared dtype and strides in workload."""
    dtype_obj, _ = resolve_torch_dtype(torch, dtype_name)
    packed_width = (2 * key_heads + value_heads) * dim
    ps = list(packed_stride) if packed_stride is not None else [packed_width, 1]
    as_ = list(a_stride) if a_stride is not None else [value_heads, 1]
    bs = list(b_stride) if b_stride is not None else [value_heads, 1]

    if ps[1] != 1 or as_[1] != 1 or bs[1] != 1:
        raise ValueError("GDN 预处理要求末维 stride == 1")
    if ps[0] < packed_width or as_[0] < value_heads or bs[0] < value_heads:
        raise ValueError("声明的行步长小于有效宽度")

    packed_buf = torch.randn((tokens, ps[0]), dtype=dtype_obj, device=device)
    packed = packed_buf[:, :packed_width]
    a_buf = torch.randn((tokens, as_[0]), dtype=dtype_obj, device=device)
    a = a_buf[:, :value_heads]
    b_buf = torch.randn((tokens, bs[0]), dtype=dtype_obj, device=device)
    b = b_buf[:, :value_heads]

    if list(packed.stride()) != ps:
        raise ValueError(f"packed 实际步长 {list(packed.stride())} 与声明 {ps} 不符")
    if list(a.stride()) != as_:
        raise ValueError(f"a 实际步长 {list(a.stride())} 与声明 {as_} 不符")
    if list(b.stride()) != bs:
        raise ValueError(f"b 实际步长 {list(b.stride())} 与声明 {bs} 不符")
    return packed, a, b


def _time_fn(torch, fn, repeats: int) -> float:
    torch.npu.synchronize()
    t0 = time.perf_counter()
    for _ in range(repeats):
        fn()
    torch.npu.synchronize()
    return (time.perf_counter() - t0) * 1e6


def main(folder: Path, rank: int) -> None:
    import torch
    import torch_npu  # noqa: F401

    if os.environ.get("VLLM_CACHE_ROOT") != os.environ.get("RSI_REPLAY_CACHE"):
        raise RuntimeError("回放缓存未隔离")

    # Initialize the NPU device context BEFORE importing Triton/FLA ops,
    # because flash_linear_attention.ops.utils queries rtGetSocVersion at import time.
    torch.npu.set_device(rank)

    from vllm_ascend.ops.triton.triton_utils import init_device_properties_triton

    init_device_properties_triton()

    from vllm.third_party.flash_linear_attention.ops.l2norm import l2norm_fwd
    from vllm_ascend.ops.triton.fused_gdn_gating import fused_gdn_gating_patch
    from vllm_ascend.ops.triton.gdn_decode_preprocess import (
        fused_gdn_decode_preprocess,
        fused_gdn_decode_preprocess_supported,
    )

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

    rows: list[dict] = []

    with torch.inference_mode():
        for case_idx, wl in enumerate(batch_plan["workloads"]):
            case_id = wl["case_id"]
            rk_id = wl["route_key_id"]
            tokens = int(wl["op_rows"])
            key_heads = int(wl.get("key_heads", 8))
            value_heads = int(wl.get("value_heads", 16))
            dim = int(wl.get("head_dim", 128))
            packed_width = (2 * key_heads + value_heads) * dim
            src_sha = wl.get("occurrences", [{}])[0].get("inputs_sha256", "unknown")

            dtype_obj, dtype_norm = resolve_torch_dtype(torch, wl.get("dtype", "bfloat16"))
            torch.manual_seed(seed_base + case_idx * 100 + rank)
            # Allocate timed inputs with the EXACT declared dtype and layout/strides from workload.
            packed, a, b = allocate_gdn_inputs(
                torch,
                tokens=tokens,
                key_heads=key_heads,
                value_heads=value_heads,
                dim=dim,
                packed_stride=wl.get("packed_stride"),
                a_stride=wl.get("a_stride"),
                b_stride=wl.get("b_stride"),
                device="npu",
                dtype_name=dtype_norm,
            )
            a_log = torch.randn(value_heads, dtype=torch.float32, device="npu")
            dt_bias = torch.randn(value_heads, dtype=dtype_obj, device="npu")

            packed_snap = packed.clone()
            a_snap = a.clone()
            b_snap = b.clone()

            def baseline_fn():
                q, k, v = packed.split((key_heads * dim, key_heads * dim, value_heads * dim), dim=1)
                q = l2norm_fwd(q.contiguous().view(tokens, key_heads, dim))
                k = l2norm_fwd(k.contiguous().view(tokens, key_heads, dim))
                g, beta = fused_gdn_gating_patch(a_log, a.contiguous(), b.contiguous(), dt_bias)
                return q, k, v.contiguous().view(tokens, value_heads, dim), g.squeeze(0), beta.squeeze(0)

            def candidate_fn():
                return fused_gdn_decode_preprocess(packed, a, b, a_log, dt_bias, key_heads)

            in_guard = check_gdn_native_guard(
                wl,
                packed,
                a,
                b,
                supported_fn=fused_gdn_decode_preprocess_supported,
            )

            numerical_status = "ok"
            if in_guard:
                try:
                    # 1. Exact declared-layout parity check.
                    expected = baseline_fn()
                    actual_eager = candidate_fn()
                    _check_five_tuple(torch, actual_eager, expected)
                    if not (torch.equal(packed, packed_snap) and torch.equal(a, a_snap) and torch.equal(b, b_snap)):
                        raise ValueError("预处理修改了受保护输入张量")

                    # 2. Separate non-contiguous view correctness check (outside timed tensors).
                    nc_packed, nc_a, nc_b = allocate_gdn_inputs(
                        torch,
                        tokens=tokens,
                        key_heads=key_heads,
                        value_heads=value_heads,
                        dim=dim,
                        packed_stride=[packed_width + dim, 1],
                        a_stride=[2 * value_heads, 1],
                        b_stride=[2 * value_heads, 1],
                        device="npu",
                    )
                    nc_q, nc_k, nc_v = nc_packed.split((key_heads * dim, key_heads * dim, value_heads * dim), dim=1)
                    nc_ref = (
                        l2norm_fwd(nc_q.contiguous().view(tokens, key_heads, dim)),
                        l2norm_fwd(nc_k.contiguous().view(tokens, key_heads, dim)),
                        nc_v.contiguous().view(tokens, value_heads, dim),
                        *tuple(x.squeeze(0) for x in fused_gdn_gating_patch(a_log, nc_a.contiguous(), nc_b.contiguous(), dt_bias)),
                    )
                    nc_act = fused_gdn_decode_preprocess(nc_packed, nc_a, nc_b, a_log, dt_bias, key_heads)
                    _check_five_tuple(torch, nc_act, nc_ref)

                    # 3. NPUGraph capture + mutated replay check (test_qwen35_gdn_decode_preprocess parity).
                    if use_graph:
                        base_g = torch.npu.NPUGraph()
                        with torch.npu.graph(base_g):
                            base_out = baseline_fn()
                        cand_g = torch.npu.NPUGraph()
                        with torch.npu.graph(cand_g):
                            cand_out = candidate_fn()
                        base_g.replay()
                        cand_g.replay()
                        _check_five_tuple(torch, cand_out, base_out)
                        packed.mul_(0.5)
                        a.mul_(0.5)
                        b.mul_(0.5)
                        base_g.replay()
                        cand_g.replay()
                        torch.npu.synchronize()
                        _check_five_tuple(torch, cand_out, base_out)
                        packed.copy_(packed_snap)
                        a.copy_(a_snap)
                        b.copy_(b_snap)
                        run_base = base_g.replay
                        run_cand = cand_g.replay
                    else:
                        run_base = baseline_fn
                        run_cand = candidate_fn

                    # 4. Consumption-chain check using engine per-segment actual_seq_lengths format
                    # and validating BOTH active updated state slots AND untouched padding slots.
                    if hasattr(torch.ops._C_ascend, "npu_recurrent_gated_delta_rule"):
                        valid_tokens = max(1, tokens - 1) if tokens > 1 else tokens
                        seq_lens = build_decode_seq_lengths(torch, valid_tokens, tokens, device="npu")
                        indices = torch.arange(tokens, dtype=torch.int32, device="npu")
                        if int(indices[:valid_tokens].max().item()) >= tokens:
                            raise ValueError("ssm_state_indices 越界")
                        state_ref = torch.randn((tokens + 1, value_heads, dim, dim), dtype=torch.float32, device="npu") * 0.05
                        state_cand = state_ref.clone()
                        untouched_before = state_ref[valid_tokens:].clone()
                        q_r, k_r, v_r, g_r, b_r = baseline_fn()
                        q_c, k_c, v_c, g_c, b_c = candidate_fn()
                        out_r = torch.ops._C_ascend.npu_recurrent_gated_delta_rule(
                            query=q_r, key=k_r, value=v_r, g=g_r, beta=b_r,
                            state=state_ref, scale=dim ** -0.5,
                            actual_seq_lengths=seq_lens, ssm_state_indices=indices,
                        )
                        out_c = torch.ops._C_ascend.npu_recurrent_gated_delta_rule(
                            query=q_c, key=k_c, value=v_c, g=g_c, beta=b_c,
                            state=state_cand, scale=dim ** -0.5,
                            actual_seq_lengths=seq_lens, ssm_state_indices=indices,
                        )
                        torch.npu.synchronize()
                        if not torch.equal(state_cand[valid_tokens:], untouched_before):
                            raise ValueError("未触碰或 padding 状态槽被改写")
                        torch.testing.assert_close(out_c[:valid_tokens], out_r[:valid_tokens], atol=1.6e-2, rtol=1.6e-2)
                        torch.testing.assert_close(state_cand[:valid_tokens], state_ref[:valid_tokens], atol=1.6e-2, rtol=1.6e-2)
                except Exception as exc:
                    numerical_status = "failed"
                    (folder / f"rank-{rank}.numerical").write_text(str(exc) + "\n", encoding="utf-8")
                    run_base = baseline_fn
                    run_cand = baseline_fn
            else:
                if use_graph:
                    base_g = torch.npu.NPUGraph()
                    with torch.npu.graph(base_g):
                        _ = baseline_fn()
                    run_base = base_g.replay
                else:
                    run_base = baseline_fn
                run_cand = run_base

            for _ in range(max(3, warmups)):
                run_base()
                if in_guard and numerical_status == "ok":
                    run_cand()
            torch.npu.synchronize()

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
                            "seed": seed_base + case_idx * 100 + pair_id,
                            "repeats": repeats,
                            "elapsed_us": _time_fn(torch, fn, repeats),
                            "hit": False,
                            "numerical_status": "ok",
                            "source_sha256": src_sha,
                        }
                    )

            if selected_only is not None:
                target_vid = selected_only.get(rk_id, "baseline")
                if target_vid == "baseline":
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
                                    "seed": seed_base + case_idx * 100 + pair_id,
                                    "repeats": repeats,
                                    "elapsed_us": _time_fn(torch, fn, repeats),
                                    "hit": False,
                                    "numerical_status": "ok",
                                    "source_sha256": src_sha,
                                }
                            )
                    continue
                target_variants = [v for v in fused_variants if v["variant_id"] == target_vid]
            else:
                target_variants = fused_variants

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
                                "seed": seed_base + case_idx * 100 + pair_id,
                                "repeats": repeats,
                                "elapsed_us": _time_fn(torch, fn, repeats),
                                "hit": bool(arm_name == "candidate" and in_guard and numerical_status == "ok"),
                                "numerical_status": numerical_status if arm_name == "candidate" else "ok",
                                "source_sha256": src_sha,
                            }
                        )

    _write_jsonl(folder / "samples" / f"rank-{rank}.jsonl", rows)


if __name__ == "__main__":
    main(Path(sys.argv[1]), int(sys.argv[2]))
