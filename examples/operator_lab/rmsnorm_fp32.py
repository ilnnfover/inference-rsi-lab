"""Unfused FP32 arithmetic for the BF16 AddRmsNormBias diagnostic."""

from __future__ import annotations

from typing import Any


def run(case: dict, inputs: dict[str, Any]) -> tuple[Any, Any, Any]:
    """Return normalized values, FP32 reciprocal RMS and a fresh BF16 residual sum."""
    if case["op"] != "rmsnorm" or case["kernel"] != "AddRmsNormBias":
        raise ValueError("仅支持 AddRmsNormBias")
    residual = inputs["x"].float() + inputs["residual"].float()
    rstd = (residual.square().mean(dim=-1, keepdim=True) + 1e-6).rsqrt()
    normalized = residual * rstd * inputs["gamma"].float()
    return normalized.bfloat16(), rstd, residual.bfloat16()
