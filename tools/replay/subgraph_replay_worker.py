"""Single-rank eager NPU diagnostics. No model, profiler, or distributed group."""
import copy
import itertools
import json
import math
import runpy
import sys
import time
from pathlib import Path


def inputs(case):
    n = case["rows"]
    op = case["op"]

    def rand(*dims, dtype=torch.bfloat16):
        return torch.randn(*dims, device="npu", dtype=dtype)

    def integers(data):
        return torch.tensor(data, dtype=torch.int32, device="npu")

    if op == "rmsnorm":
        return dict(x=rand(n, 2048), residual=rand(n, 2048), gamma=rand(2048))
    if op == "moe_router":
        return dict(logits=rand(n, 256, dtype=torch.float32))
    if op == "rope":
        angle = rand(n, 1, 1, 32, dtype=torch.float32).repeat(1, 1, 1, 2)
        return dict(q=rand(n, 1, 8, 64), cos=angle.cos().bfloat16(), sin=angle.sin().bfloat16())
    if op == "gdn":
        decode = case["phase"] == "decode"
        data = dict(q=torch.nn.functional.normalize(rand(n, 8, 128), dim=-1),
                    k=torch.nn.functional.normalize(rand(n, 8, 128), dim=-1),
                    v=rand(n, 16, 128), g=-rand(n, 16, dtype=torch.float32).abs(),
                    beta=rand(n, 16).sigmoid(), lengths=integers(([0] if decode else []) + case["lengths"]),
                    state=rand(case["state_rows"], 16, 128, 128, dtype=torch.float32 if decode else torch.bfloat16))
        if decode:
            data["indices"] = integers(range(n))
        return data
    if op != "attention":
        raise ValueError(f"不支持的回放算子 {op!r}")
    lengths = case["lengths"]
    table = None
    if case["paged"]:
        kv = [a + b for a, b in zip(lengths, case["kv_lengths"], strict=True)]
        rows, start = [], 0
        for count in kv:
            blocks = math.ceil(count / 128)
            rows.append(list(range(start, start + blocks)) + [0] * (64 - blocks))
            start += blocks
        if start != case["compact_blocks"]:
            raise ValueError(f"compact_blocks 与实际块数不符，预计 {case['compact_blocks']}，实际 {start}")
        table = integers(rows)
        dims = (start, 128, 256)
    else:
        kv = list(itertools.accumulate(lengths))
        dims = (n, 1, 256)
    mask = torch.ones((2048, 2048), dtype=torch.bool, device="npu").triu(1)
    return dict(q=rand(n, 8, 256), k=rand(*dims), v=rand(*dims), mask=mask, table=table,
                q_lengths=list(itertools.accumulate(lengths)), kv_lengths=kv)


def reference(case, x):
    op = case["op"]
    if op == "rmsnorm":
        return torch_npu.npu_add_rms_norm(x["x"], x["residual"], x["gamma"], epsilon=1e-6)
    if op == "rope":
        return (torch_npu.npu_rotary_mul(x["q"], x["cos"], x["sin"]),)
    if op == "moe_router":
        weights, ids, _ = torch.ops._C_ascend.moe_gating_top_k(
            x["logits"], k=8, k_group=1, group_count=1, group_select_mode=1, renorm=1, norm_type=0,
            out_flag=False, routed_scaling_factor=1.0, eps=1e-20, bias_opt=None)
        return weights, ids
    if op == "gdn":
        options = dict(beta=x["beta"], g=x["g"], actual_seq_lengths=x["lengths"], scale=128 ** -0.5)
        if case["phase"] == "prefill":
            return torch_npu.npu_chunk_gated_delta_rule(x["q"], x["k"], x["v"], initial_state=x["state"], **options)
        out = torch.ops._C_ascend.npu_recurrent_gated_delta_rule(
            x["q"], x["k"], x["v"], x["state"], ssm_state_indices=x["indices"], **options)
        return out, x["state"]
    if op != "attention":
        raise ValueError(f"不支持的回放算子 {op!r}")
    out, _ = torch_npu.npu_fused_infer_attention_score(
        x["q"], x["k"], x["v"], atten_mask=x["mask"], block_table=x["table"],
        actual_seq_lengths=x["q_lengths"], actual_seq_lengths_kv=x["kv_lengths"], input_layout="TND",
        num_heads=8, num_key_value_heads=1, scale=256 ** -0.5, sparse_mode=3, block_size=128)
    return (out,)


class NumericalError(ValueError):
    pass


def validate(actual, expected):
    if not isinstance(actual, tuple) or len(actual) != len(expected):
        raise NumericalError("需要返回与基线一致的完整输出元组")
    for a, b in zip(actual, expected, strict=True):
        if not torch.isfinite(a).all().item() or not torch.isfinite(b).all().item():
            raise NumericalError("输出含非有限值")
        tol = 0.016 if b.dtype == torch.bfloat16 else 1e-5 if b.is_floating_point() else 0
        try:
            torch.testing.assert_close(a, b, atol=tol, rtol=tol)
        except AssertionError as exc:
            raise NumericalError("回放输出与基线不一致") from exc


def bench(case, plan, candidate):
    print("Replaying", case["op"], flush=True)
    data = inputs(case)
    functions = {"reference": reference}
    if candidate:
        functions["candidate"] = candidate
    result = dict(op=case["op"], **{name: [] for name in functions})
    args = {"reference": (case, data)}
    if candidate:
        args["candidate"] = copy.deepcopy((case, data))
    state = data.get("state") if case["phase"] == "decode" else None
    initial = state.clone() if state is not None else None

    def prepare(name):
        if initial is not None:
            args[name][1]["state"].copy_(initial)

    expected = tuple(t.clone() for t in reference(case, data))
    for name, fn in functions.items():
        prepare(name)
        actual = fn(*args[name])
        validate(actual, expected)
        for _ in range(plan["warmups"]):
            prepare(name)
            fn(*args[name])
    result["validated"] = True
    for i in range(plan["rounds"]):
        for name in (reversed(functions) if i % 2 else functions):
            prepare(name)
            torch.npu.synchronize()
            start = time.perf_counter_ns()
            actual = functions[name](*args[name])
            torch.npu.synchronize()
            result[name].append((time.perf_counter_ns() - start) / 1000)
            validate(actual, expected)
    return result


if __name__ == "__main__":
    import torch
    import torch_npu  # noqa: F401  # registers torch.npu
    import vllm_ascend.vllm_ascend_C  # noqa: F401  # registers Ascend custom ops

    folder, rank = Path(sys.argv[1]), int(sys.argv[2])
    plan = json.loads((folder / "replay.json").read_text())
    torch.npu.set_device(rank)
    torch.manual_seed(plan["seed"] + rank)
    runner = runpy.run_path(str(folder / "candidate.py"))["run"] if plan["candidate_sha256"] else None
    try:
        with torch.inference_mode():
            results = [bench(case, plan, runner) for case in plan["cases"]]
    except NumericalError:
        (folder / f"rank-{rank}.numerical").touch()
        raise
    with (folder / f"rank-{rank}.json").open("x") as f:
        json.dump(dict(rank=rank, results=results), f, allow_nan=False)
