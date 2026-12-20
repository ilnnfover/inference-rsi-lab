"""Read-only compatibility decoders for legacy Operator Replay and Subgraph Replay formats."""

from .legacy import (
    compare_history_direction,
    recompute_legacy_mmar,
    recompute_legacy_subgraph,
)

__all__ = [
    "compare_history_direction",
    "recompute_legacy_mmar",
    "recompute_legacy_subgraph",
]
