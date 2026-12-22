"""One eager rank for paired RMSNorm diagnostics. Imported on CPU without torch."""

from __future__ import annotations

import copy
import hashlib
import json
import os
import sys
import time
from pathlib import Path
from typing import Any, Callable
from weakref import WeakKeyDictionary

# Same atol and rtol as subgraph_replay_worker.validate, in legacy output order.
TOLERANCES = (0.016, 1e-5, 0.016)
REFERENCE = Path(__file__).resolve().parents[2] / "subgraph_replay_worker.py"


def _load(path, sha256, **bindings):
    # Execute the bytes we checked, never a path supplied by the experiment plan.
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != sha256:
        raise ValueError("RMSNorm 参考或候选摘要不匹配")
    scope = dict(bindings, __name__="<run_path>", __file__=str(path))
    exec(compile(data, str(path), "exec"), scope)
    return scope


def _layout(tensor):
    return tuple(tensor.shape), tensor.dtype, tensor.device, tuple(tensor.stride())


def _storage(tensor):
    return tensor.untyped_storage().data_ptr()


def _check_inputs(torch, inputs, original, snapshot):
    if inputs.keys() != original.keys():
        raise ValueError("RMSNorm 输入字段发生变化")
    for key, (tensor, pointer, version) in original.items():
        if (
            inputs[key] is not tensor
            or _storage(tensor) != pointer
            or tensor._version != version
            or _layout(tensor) != _layout(snapshot[key])
            or not torch.equal(tensor, snapshot[key])
        ):
            raise ValueError(f"RMSNorm 输入被修改: {key}")


def _check_outputs(torch, outputs, inputs):
    if not isinstance(outputs, tuple) or len(outputs) != 3:
        raise ValueError("RMSNorm 必须返回三元组 (y, rstd, residual_sum)")
    x = inputs["x"]
    rows = x.shape[0]
    spec = (
        _layout(x),
        ((rows, 1), torch.float32, x.device, (1, 1)),
        _layout(x),
    )
    storage = {_storage(t) for t in inputs.values()}
    for i, (out, layout) in enumerate(zip(outputs, spec, strict=True)):
        if not torch.is_tensor(out) or _layout(out) != layout:
            raise ValueError(f"RMSNorm 输出 {i} 的 shape/dtype/device/stride 不符")
        if _storage(out) in storage:
            raise ValueError(f"RMSNorm 输出 {i} 存在别名")
        storage.add(_storage(out))
        if not torch.isfinite(out).all().item():
            raise ValueError(f"RMSNorm 输出 {i} 含非有限值")


# A downstream layer may still hold all three outputs when this callable runs again.
# Each rank owns its cache. Release retained tensors as soon as the callable goes away.
_PREVIOUS: WeakKeyDictionary = WeakKeyDictionary()


def _check_retained(torch, fn, outputs):
    pointers = {_storage(out) for out in outputs}
    for tensor, version, snapshot in _PREVIOUS.get(fn, ()):
        if (
            _storage(tensor) in pointers
            or tensor._version != version
            or _layout(tensor) != _layout(snapshot)
            or not torch.equal(tensor, snapshot)
        ):
            raise ValueError("RMSNorm 修改或复用了前次调用输出")
    _PREVIOUS[fn] = tuple((out, out._version, out.clone()) for out in outputs)


def checked_call(
    torch: Any,
    fn: Callable,
    case: dict,
    data: dict,
    *,
    expected: tuple | None = None,
) -> tuple[tuple, dict]:
    """Time one call in µs. Verify each arm outside timing, including warmups."""
    arg = copy.deepcopy(case)
    inputs = {k: t.clone() for k, t in data.items()}
    original = {k: (t, _storage(t), t._version) for k, t in inputs.items()}
    torch.npu.synchronize()
    start = time.perf_counter_ns()
    outputs = fn(arg, inputs)
    torch.npu.synchronize()
    elapsed = (time.perf_counter_ns() - start) / 1000
    if arg != case:
        raise ValueError("RMSNorm 候选修改了 case")
    _check_inputs(torch, inputs, original, data)
    _check_outputs(torch, outputs, inputs)
    _check_retained(torch, fn, outputs)
    if expected is None:
        return outputs, {}
    absolute, ratios = [], []
    for actual, ref, tol in zip(outputs, expected, TOLERANCES, strict=True):
        difference = (actual.float() - ref.float()).abs()
        absolute.append(difference.max().item())
        ratios.append((difference / (tol + ref.float().abs() * tol)).max().item())
    return outputs, {
        "elapsed_us": elapsed,
        "max_abs_error": absolute,
        "max_scaled_error": ratios,
        "reference_max_abs": [ref.float().abs().max().item() for ref in expected],
        "numerical_status": "ok" if max(ratios) <= 1 else "failed",
    }


def _prepare(torch, legacy, case, *, seed, candidate, warmups):
    torch.manual_seed(seed)
    data = legacy["inputs"](case)
    expected, _ = checked_call(torch, legacy["reference"], case, data)
    for _ in range(warmups):
        for fn in (legacy["reference"], candidate or legacy["reference"]):
            _, result = checked_call(torch, fn, case, data, expected=expected)
            if result["numerical_status"] != "ok":
                raise ValueError(f"RMSNorm 预热对拍失败: {result}")
    return data, expected


def _measure(torch, batch, wl, *, rank, index, legacy, candidate):
    case = wl["legacy_case"]
    ref = legacy["reference"]
    variant = batch["variants"][1]["variant_id"] if candidate else "baseline"
    arms = (
        (("a0", ref), ("a1", ref)),
        (("baseline", ref), ("candidate", candidate) if candidate else ("fallback", ref)),
    )
    for pid in range(batch["rounds"]):
        seed = batch["seed"] + index * batch["rounds"] + pid
        data, expected = _prepare(
            torch,
            legacy,
            case,
            seed=seed,
            candidate=candidate,
            warmups=batch["warmups"] if pid == 0 else 0,
        )
        for vid, pair in zip(("__aa__", variant), arms, strict=True):
            for name, fn in pair if pid % 2 == 0 else reversed(pair):
                _, result = checked_call(torch, fn, case, data, expected=expected)
                yield {
                    **result,
                    "batch_id": batch["batch_id"],
                    "stage": batch["stage"],
                    "case_id": wl["case_id"],
                    "variant_id": vid,
                    "arm": name,
                    "rank": rank,
                    "pair_id": pid,
                    "order": "AB" if pid % 2 == 0 else "BA",
                    "seed": seed,
                    "repeats": 1,
                    "hit": name == "candidate",
                    "source_sha256": wl["occurrences"][0]["inputs_sha256"],
                }


def main(folder: Path, rank: int) -> None:
    """Execute a checked TP2 batch. Contract errors leave an unpublished attempt and log."""
    import torch
    import torch_npu

    if os.environ.get("VLLM_CACHE_ROOT") != os.environ.get("RSI_REPLAY_CACHE"):
        raise RuntimeError("RMSNorm 回放缓存未隔离")
    batch = json.loads((folder / "batch_plan.json").read_text(encoding="utf-8"))
    if batch["adapter_id"] != "rmsnorm" or batch["use_graph"] or batch["repeats"] != 1:
        raise ValueError("仅允许 RMSNorm eager 单次调用")
    torch.npu.set_device(rank)
    runtime = {
        "device": torch.npu.current_device(),
        "visible_devices": os.environ["ASCEND_RT_VISIBLE_DEVICES"],
        "torch": str(torch.__version__),
        "torch_npu": str(torch_npu.__version__),
    }
    if runtime["device"] != rank or runtime["visible_devices"] != batch["devices"]:
        raise ValueError("RMSNorm 执行设备与批次计划不匹配")
    baseline, trial = batch["variants"]
    legacy = _load(REFERENCE, baseline["reference_sha256"], torch=torch, torch_npu=torch_npu)
    candidate = None
    if batch["stage"] == "discovery":
        candidate = _load(folder / "candidate.py", trial["candidate_sha256"])["run"]
        if not callable(candidate):
            raise ValueError("缺少可调用的 run(case, inputs)")
    elif set(batch["selected_variants_only"].values()) != {"baseline"}:
        raise ValueError("合成激活只允许留出复核基线回退")
    output = folder / "samples" / f"rank-{rank}.jsonl"
    # no_grad keeps tensor version counters available to detect in-place writes.
    with torch.no_grad(), output.open("x", encoding="utf-8") as stream:
        for index, wl in enumerate(batch["workloads"]):
            rows = _measure(
                torch, batch, wl, rank=rank, index=index, legacy=legacy, candidate=candidate
            )
            for row in rows:
                row["rmsnorm_runtime"] = runtime
                stream.write(json.dumps(row, allow_nan=False) + "\n")


if __name__ == "__main__":
    main(Path(sys.argv[1]), int(sys.argv[2]))
