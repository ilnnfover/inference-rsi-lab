"""BF16 residual addition followed by a separate RMSNorm kernel."""

from __future__ import annotations

from typing import Any


def run(case: dict, inputs: dict[str, Any]) -> tuple[Any, Any, Any]:
    """Preserve the BF16 sum and return (normalized, FP32 rstd, residual_sum)."""
    if case["op"] != "rmsnorm" or case["kernel"] != "AddRmsNormBias":
        raise ValueError("仅支持 AddRmsNormBias")
    import torch_npu

    residual = inputs["x"] + inputs["residual"]
    normalized, rstd = torch_npu.npu_rms_norm(residual, inputs["gamma"], epsilon=1e-6)
    return normalized, rstd, residual
