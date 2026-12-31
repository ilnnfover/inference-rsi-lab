"""R11 Qwen3.5 four-row experiment. Opt in before graph capture."""

import hashlib
import os
from pathlib import Path

_HOST = "45d217d8404a8c223f933b507f9d1bb70933e16f093193040f545b71a5ec4dd2"
_original = None


def eligible(x, a, b, log, bias, token_map, q_head_major, cores):
    t = x.shape[0]
    return (
        token_map is None
        and not q_head_major
        and cores == 48
        and 16 <= t <= 64
        and x.shape == (t, 4096)
        and a.shape == b.shape == (t, 16)
        and log.shape == bias.shape == (16,)
        and x.device.type == "npu"
        and all(v.device == x.device and v.stride(-1) == 1 for v in (x, a, b, log, bias))
        and all(str(v.dtype) == "torch.bfloat16" for v in (x, a, b))
    )


def _preprocess(x, a, b, log, bias, token_map=None, *, q_head_major=False):
    import torch

    try:
        _cores = torch.npu.get_device_properties(x.device).vector_core_num
    except (AttributeError, RuntimeError, TypeError):
        _cores = 0
    if not eligible(x, a, b, log, bias, token_map, q_head_major, _cores):
        return _original(x, a, b, log, bias, token_map, q_head_major=q_head_major)
    from .kernel import rsi_gdn_four_rows_kernel

    t = x.shape[0]
    q = x.new_empty((1, t, 8, 128))
    k = torch.empty_like(q)
    v = x.new_empty((1, t, 16, 128))
    g = x.new_empty((1, t, 16), dtype=torch.float32)
    beta = x.new_empty((1, t, 16))
    rsi_gdn_four_rows_kernel[((t + 3) // 4,)](
        x, a, b, log, bias, q, k, v, g, beta, t, x.stride(0), a.stride(0), b.stride(0), num_warps=4
    )
    return q, k, v, g, beta


def register():
    global _original
    if os.getenv("VLLM_HUST_RSI_GDN") != "1" or os.getenv("VLLM_HUST_RSI_GDN_KILL") == "1":
        return
    from betterscale.models.qwen35 import preprocess as module

    original = module.preprocess
    if original is _preprocess:
        return
    if (
        _original is not None
        or original.__module__ != module.__name__
        or original.__code__.co_filename != module.__file__
        or hashlib.sha256(Path(module.__file__).read_bytes()).hexdigest() != _HOST
    ):
        raise RuntimeError("R11 BetterScale preprocess has changed or is already replaced")
    _original = original
    module.preprocess = _preprocess
