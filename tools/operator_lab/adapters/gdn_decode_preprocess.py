"""GDN Decode Preprocess adapter for aligned Conv1d to recurrent windows."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from ..contracts import BASELINE_VARIANT_ID, make_variant_id
from ..gdn_workloads import (
    ENV_ALIAS,
    FLAG,
    MAX_FUSED_DECODE_TOKENS,
    extract_workloads,
    scan_gdn_decode_rank,
)
from ..sources import LoadedProfile
from .base import ExtractionResult

__all__ = [
    "ENV_ALIAS",
    "FLAG",
    "MAX_FUSED_DECODE_TOKENS",
    "GdnDecodePreprocessAdapter",
    "scan_gdn_decode_rank",
]


class GdnDecodePreprocessAdapter:
    adapter_id = "gdn_decode_preprocess"
    adapter_version = "1.0"
    backend = "tp2_independent"
    capabilities = ("extract", "replay", "graph_replay", "pipeline_replay", "dispatch")

    def extract_workloads(
        self,
        profiles: list[LoadedProfile],
        *,
        context_id: str,
        allow_derived_layout: bool = False,
    ) -> ExtractionResult:
        """Group matching TP2 windows by operator inputs, retaining logical padding boundaries."""
        return extract_workloads(
            profiles,
            context_id=context_id,
            allow_derived_layout=allow_derived_layout,
            scan_rank=scan_gdn_decode_rank,
        )

    def default_variants(
        self, context: dict[str, Any], *, patch_sha256: str | None = None
    ) -> list[dict[str, Any]]:
        empty_patch = "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
        effective_patch = patch_sha256 or empty_patch
        fused_id = make_variant_id(
            name="gdn_preprocess_fused",
            code_sha256=context.get("engine_commit", ""),
            build_id="upstream-triton",
            abi="fused_gdn_decode_preprocess_5tuple",
            effective_switches={FLAG: True},
            patch_sha256=effective_patch,
        )
        return [
            {"variant_id": BASELINE_VARIANT_ID, "name": "baseline"},
            {
                "variant_id": fused_id,
                "name": "gdn_preprocess_fused",
                "flag": FLAG,
                "patch_sha256": effective_patch,
            },
        ]

    def worker_path(self) -> Path:
        return Path(__file__).resolve().parents[1] / "workers" / "gdn_preprocess_worker.py"
