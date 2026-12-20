"""Operator adapters converting real aligned TP2 profiles into operator_lab workloads."""

from .base import ExtractionResult, OperatorAdapter
from .gdn_decode_preprocess import GdnDecodePreprocessAdapter
from .mm_allreduce import MmAllReduceAdapter

_ADAPTERS: dict[str, OperatorAdapter] = {
    "gdn_decode_preprocess": GdnDecodePreprocessAdapter(),
    "mm_allreduce": MmAllReduceAdapter(),
}


def get_s2_adapter(adapter_id: str) -> OperatorAdapter:
    if adapter_id not in _ADAPTERS:
        raise ValueError(f"适配器 {adapter_id!r} 尚未实现 S2 提取与回放（支持: {', '.join(sorted(_ADAPTERS))}）")
    return _ADAPTERS[adapter_id]


__all__ = [
    "ExtractionResult",
    "GdnDecodePreprocessAdapter",
    "MmAllReduceAdapter",
    "OperatorAdapter",
    "get_s2_adapter",
]
