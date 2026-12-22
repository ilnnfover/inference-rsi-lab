"""Minimal adapter contract for S2 extraction and replay."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Protocol

from ..sources import ExtractionResult, LoadedProfile

__all__ = ["ExtractionResult", "OperatorAdapter"]


class OperatorAdapter(Protocol):
    adapter_id: str
    adapter_version: str
    backend: str
    capabilities: tuple[str, ...]

    def extract_workloads(
        self,
        profiles: list[LoadedProfile],
        *,
        context_id: str,
        allow_derived_layout: bool = False,
    ) -> ExtractionResult: ...

    def default_variants(self, context: dict[str, Any], *, patch_sha256: str | None = None) -> list[dict[str, Any]]: ...

    def worker_path(self) -> Path: ...
