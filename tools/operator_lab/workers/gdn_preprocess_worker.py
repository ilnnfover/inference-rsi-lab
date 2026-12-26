"""Isolated TP2 worker for gdn_decode_preprocess (lazy NPU/Triton/vLLM imports)."""

from __future__ import annotations

import json
import os
import sys
import time
from collections.abc import Callable
from functools import partial
from pathlib import Path
from typing import NamedTuple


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


class _Arms(NamedTuple):
    baseline: Callable
    candidate: Callable
    hit: bool
    status: str = "ok"
    # NPUGraph holds device addresses. Keep both the captured inputs and outputs alive.
    buffers: tuple = ()


def _check_inputs(torch, inputs, snapshots):
    if any(not torch.equal(x, saved) for x, saved in zip(inputs, snapshots, strict=True)):
        raise ValueError("预处理修改了受保护输入张量")


def _check_eager(torch, reference, kernels, args):
    snapshots = [x.clone() for x in args[:-1]]
    expected = reference(*args)
    for kernel in kernels:
        _check_five_tuple(torch, kernel(*args), expected)
        _check_inputs(torch, args[:-1], snapshots)


def _graph_pair(torch, reference, baseline, candidate, args):
    # Retain graph output buffers until timing completes, including mutated-input replay.
    inputs = args[:-1]
    snapshots = [x.clone() for x in inputs]
    graphs, outputs = [], []
    for fn in (baseline, candidate):
        graph = torch.npu.NPUGraph()
        with torch.npu.graph(graph):
            outputs.append(fn(*args))
        graphs.append(graph)
        _check_inputs(torch, inputs, snapshots)
    for mutate in (False, True):
        if mutate:
            for x in inputs[:3]:
                x.mul_(0.5)
        saved = [x.clone() for x in inputs] if mutate else snapshots
        expected = reference(*args) if baseline is not reference else outputs[0]
        for graph, output in zip(graphs, outputs, strict=True):
            graph.replay()
            _check_inputs(torch, inputs, saved)
            if output is not expected:
                _check_five_tuple(torch, output, expected)
    for x, original in zip(inputs[:3], snapshots[:3], strict=True):
        x.copy_(original)
    return _Arms(graphs[0].replay, graphs[1].replay, True, buffers=(args, outputs))


def _check_recurrent(torch, expected, actual, wl, *, valid):
    tokens, value_heads, dim = wl["op_rows"], wl["value_heads"], wl["head_dim"]
    lengths = build_decode_seq_lengths(torch, valid, tokens, device="npu")
    indices = torch.arange(tokens, dtype=torch.int32, device="npu")
    if int(indices[:valid].max().item()) >= tokens:
        raise ValueError("ssm_state_indices 越界")
    state = torch.randn((tokens + 1, value_heads, dim, dim), dtype=torch.float32, device="npu") * 0.05
    other = state.clone()
    untouched = state[valid:].clone()

    def consume(outputs, slots):
        q, k, v, g, beta = outputs
        return torch.ops._C_ascend.npu_recurrent_gated_delta_rule(
            query=q, key=k, value=v, g=g, beta=beta, state=slots, scale=dim ** -0.5,
            actual_seq_lengths=lengths, ssm_state_indices=indices,
        )

    ref, out = consume(expected, state), consume(actual, other)
    torch.npu.synchronize()
    if not torch.equal(other[valid:], untouched):
        raise ValueError("未触碰或 padding 状态槽被改写")
    torch.testing.assert_close(out[:valid], ref[:valid], atol=1.6e-2, rtol=1.6e-2)
    torch.testing.assert_close(other[:valid], state[:valid], atol=1.6e-2, rtol=1.6e-2)


def _check_states(torch, wl, kernels, args, run_ref, *, check_trial):
    rows = wl["op_rows"]
    if not hasattr(torch.ops._C_ascend, "npu_recurrent_gated_delta_rule"):
        if check_trial:
            print(f"rows={rows} recurrent=skipped: npu_recurrent_gated_delta_rule unavailable")
        return

    # Legacy R/F and F-only holdout keep the original single padding check.
    counts = {max(1, rows - 1)}
    if check_trial:
        counts.add(rows)
        counts.update(wl.get("observed_logical_tokens") or [wl.get("logical_tokens", rows)])
    for valid in sorted(counts):
        try:
            for kernel in kernels:
                _check_recurrent(torch, run_ref(), kernel(*args), wl, valid=valid)
        except Exception as exc:
            raise ValueError(f"valid={valid}: {exc}") from exc
    if check_trial:
        print(f"rows={rows} recurrent=passed valid={sorted(counts)}")


def _check_trial_rows(wl, allocate, eager, params, supported):
    for rows in (1, 33, 128, 129):
        try:
            inputs = allocate(tokens=rows, packed_stride=None, a_stride=None, b_stride=None)
            if rows <= 128:
                eager((*inputs, *params))
            elif check_gdn_native_guard(dict(wl, op_rows=rows), *inputs, supported_fn=supported):
                raise ValueError("GDN 试验未拒绝越界输入")
        except Exception as exc:
            check = "guard" if rows == 129 else "eager"
            raise ValueError(f"{check} rows={rows}: {exc}") from exc


def _prepare_case(torch, wl, *, use_graph, trial, fallback, diagnostic, checked):
    from vllm.third_party.flash_linear_attention.ops.l2norm import l2norm_fwd
    from vllm_ascend.ops.triton.fused_gdn_gating import fused_gdn_gating_patch
    from vllm_ascend.ops.triton.gdn_decode_preprocess import fused_gdn_decode_preprocess as fused
    from vllm_ascend.ops.triton.gdn_decode_preprocess import (
        fused_gdn_decode_preprocess_supported as supported,
    )

    tokens, kh, vh, dim = wl["op_rows"], wl["key_heads"], wl["value_heads"], wl["head_dim"]
    dtype, norm = resolve_torch_dtype(torch, wl.get("dtype", "bfloat16"))
    allocate = partial(allocate_gdn_inputs, torch, tokens=tokens, key_heads=kh, value_heads=vh,
                       dim=dim, device="npu", dtype_name=norm)
    packed, a, b = allocate(packed_stride=wl.get("packed_stride"), a_stride=wl.get("a_stride"),
                            b_stride=wl.get("b_stride"))
    a_log = torch.randn(vh, dtype=torch.float32, device="npu")
    dt_bias = torch.randn(vh, dtype=dtype, device="npu")
    params = (a_log, dt_bias, kh)
    args = (packed, a, b, *params)

    def reference(packed, a, b, a_log, dt_bias, key_heads):
        rows = packed.shape[0]
        q, k, v = packed.split((key_heads * dim, key_heads * dim, vh * dim), dim=1)
        q = l2norm_fwd(q.contiguous().view(rows, key_heads, dim))
        k = l2norm_fwd(k.contiguous().view(rows, key_heads, dim))
        g, beta = fused_gdn_gating_patch(a_log, a.contiguous(), b.contiguous(), dt_bias)
        return q, k, v.contiguous().view(rows, vh, dim), g.squeeze(0), beta.squeeze(0)

    run_ref = partial(reference, *args)
    if not check_gdn_native_guard(wl, packed, a, b, supported_fn=supported):
        if trial:
            message = f"guard rows={tokens}: GDN 试验超出 F 支持范围"
            diagnostic.write_text(message + "\n", encoding="utf-8")
            raise ValueError(message)
        if use_graph:
            graph = torch.npu.NPUGraph()
            with torch.npu.graph(graph):
                output = run_ref()
            return _Arms(graph.replay, graph.replay, False, buffers=(args, output))
        return _Arms(run_ref, run_ref, False)

    # Legacy R/F timing stays separate from trial F/V. Held-out fallback measures F/F only.
    check_trial = bool(trial) and not fallback
    baseline = fused if trial else reference
    kernels = (fused, trial) if check_trial else (fused,)
    candidate = kernels[-1]
    eager = partial(_check_eager, torch, reference, kernels)
    check = f"eager rows={tokens}"
    try:
        eager(args)
        check = f"noncontiguous rows={tokens}"
        nc = allocate(packed_stride=[(2 * kh + vh + 1) * dim, 1], a_stride=[2 * vh, 1], b_stride=[2 * vh, 1])
        eager((*nc, *params))
        if use_graph:
            check = f"graph rows={tokens}"
            arms = _graph_pair(torch, reference, baseline, candidate, args)
        else:
            arms = _Arms(partial(baseline, *args), partial(candidate, *args), True)
        # Draw synthetic inputs only after the seeded case and its graph are ready.
        key = (kh, vh, dim, norm)
        if check_trial and key not in checked:
            check = "boundary"
            _check_trial_rows(wl, allocate, eager, params, supported)
            checked.add(key)
        check = f"recurrent rows={tokens}"
        _check_states(torch, wl, kernels, args, run_ref, check_trial=check_trial)
    except Exception as exc:
        diagnostic.write_text(f"{check}: {exc}\n", encoding="utf-8")
        if trial:
            raise
        return _Arms(run_ref, run_ref, False, status="failed")
    return arms


def _pairs(torch, batch, common, variant, arms, runs):
    repeats = batch["repeats"]
    for pid in range(batch["rounds"]):
        order = "AB" if pid % 2 == 0 else "BA"
        for arm, fn in (arms if order == "AB" else reversed(arms)):
            yield {
                **common, "variant_id": variant, "pair_id": pid, "arm": arm, "order": order,
                "seed": common["seed"] + pid, "repeats": repeats, "elapsed_us": _time_fn(torch, fn, repeats),
                "hit": arm == "candidate" and runs.hit,
                "numerical_status": runs.status if arm == "candidate" else "ok",
            }


def main(folder: Path, rank: int) -> None:
    """Run one isolated rank. Trial errors leave diagnostics and abort before sample publication."""
    import torch
    import torch_npu  # noqa: F401

    if os.environ.get("VLLM_CACHE_ROOT") != os.environ.get("RSI_REPLAY_CACHE"):
        raise RuntimeError("回放缓存未隔离")
    # Triton and FLA query the device at import time.
    torch.npu.set_device(rank)
    from vllm_ascend.ops.triton.triton_utils import init_device_properties_triton

    init_device_properties_triton()
    batch = json.loads((folder / "batch_plan.json").read_text(encoding="utf-8"))
    trial = None
    if batch["variants"][0].get("role") == "F":
        from vllm_ascend.ops.triton import gdn_decode_preprocess_trial as module

        trial = module.trial_gdn_decode_preprocess
        path = Path(os.environ["ASCEND_QWEN_SOURCE"]) / "vllm_ascend/ops/triton/gdn_decode_preprocess_trial.py"
        if Path(module.__file__).resolve() != path or trial.__module__ != module.__name__:
            raise ValueError("GDN 试验入口必须由隔离补丁定义")
    selected = batch.get("selected_variants_only")
    rows = []
    checked = set()
    with torch.inference_mode():
        for index, wl in enumerate(batch["workloads"]):
            seed = batch["seed"] + index * 100
            torch.manual_seed(seed + rank)
            target = selected.get(wl["route_key_id"], "baseline") if selected is not None else None
            fallback = target == "baseline"
            runs = _prepare_case(torch, wl, use_graph=batch["use_graph"], trial=trial, fallback=fallback,
                                 diagnostic=folder / f"rank-{rank}.numerical", checked=checked)
            for _ in range(max(3, batch["warmups"])):
                runs.baseline()
                if runs.hit:
                    runs.candidate()
            torch.npu.synchronize()
            common = dict(batch_id=batch["batch_id"], stage=batch["stage"], rank=rank, seed=seed,
                          case_id=wl["case_id"], source_sha256=wl["occurrences"][0]["inputs_sha256"])
            aa = (("a0", runs.baseline), ("a1", runs.baseline))
            rows.extend(_pairs(torch, batch, common, "__aa__", aa, runs))
            targets = [target] if selected is not None else [v["variant_id"] for v in batch["variants"]
                                                           if v["variant_id"] not in ("baseline", "__aa__")]
            alt = ("fallback", runs.baseline) if fallback else ("candidate", runs.candidate)
            for vid in targets:
                rows.extend(_pairs(torch, batch, common, vid, (("baseline", runs.baseline), alt), runs))
    _write_jsonl(folder / "samples" / f"rank-{rank}.jsonl", rows)


if __name__ == "__main__":
    main(Path(sys.argv[1]), int(sys.argv[2]))
