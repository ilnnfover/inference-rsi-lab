"""Minimal adapter contract for S2 extraction and replay."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

from ..sources import LoadedProfile


@dataclass(frozen=True)
class ExtractionResult:
    workloads: list[dict[str, Any]]
    route_envelopes: dict[str, dict[str, Any]]
    missing_fields_report: list[dict[str, Any]]
    source_kind: str  # "observed" | "derived" | "unknown"
    diagnostics: dict[str, Any]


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
