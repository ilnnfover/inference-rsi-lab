"""Operator adapters converting real aligned TP2 profiles into operator_lab workloads."""

from .base import ExtractionResult, OperatorAdapter
from .gdn_decode_preprocess import GdnDecodePreprocessAdapter
from .mm_allreduce import MmAllReduceAdapter
from .subgraphs import SUBGRAPH_ADAPTER_IDS, SUBGRAPH_SPECS, SubgraphAdapter

_ADAPTERS: dict[str, OperatorAdapter] = {
    "gdn_decode_preprocess": GdnDecodePreprocessAdapter(),
    "mm_allreduce": MmAllReduceAdapter(),
    **{aid: SubgraphAdapter(aid) for aid in SUBGRAPH_ADAPTER_IDS},
}


def get_adapter(adapter_id: str) -> OperatorAdapter:
    if adapter_id not in _ADAPTERS:
        raise ValueError(f"适配器 {adapter_id!r} 未实现提取与回放（支持: {', '.join(sorted(_ADAPTERS))}）")
    return _ADAPTERS[adapter_id]


def get_s2_adapter(adapter_id: str) -> OperatorAdapter:
    """Backward-compatible alias kept for existing callers."""
    return get_adapter(adapter_id)


__all__ = [
    "ExtractionResult",
    "GdnDecodePreprocessAdapter",
    "MmAllReduceAdapter",
    "OperatorAdapter",
    "SUBGRAPH_ADAPTER_IDS",
    "SUBGRAPH_SPECS",
    "SubgraphAdapter",
    "get_adapter",
    "get_s2_adapter",
]
