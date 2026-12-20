"""Adapters wrapping the 5 legacy synthetic subgraph ops (A3 / S4) without altering legacy ABI."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from tools import subgraph_replay

from ..contracts import BASELINE_VARIANT_ID, make_case_id, make_route_key, make_variant_id
from ..sources import LoadedProfile
from .base import ExtractionResult

SUBGRAPH_SPECS: dict[str, dict[str, Any]] = {
    "gdn_chunk": {
        "legacy_op": "gdn",
        "phases": ("prefill",),
        "callsite": "ops/gdn.py:ChunkGatedDeltaRule",
    },
    "gdn_recurrent": {
        "legacy_op": "gdn",
        "phases": ("decode",),
        "callsite": "ops/gdn.py:RecurrentGatedDeltaRule",
    },
    "moe_router": {
        "legacy_op": "moe_router",
        "phases": ("prefill", "decode"),
        "callsite": "ops/fused_moe/router.py:MoeGatingTopK",
    },
    "rmsnorm": {
        "legacy_op": "rmsnorm",
        "phases": ("prefill", "decode"),
        "callsite": "ops/layernorm.py:AddRmsNormBias",
    },
    "rope": {
        "legacy_op": "rope",
        "phases": ("prefill", "decode"),
        "callsite": "ops/rotary_embedding.py:split_qkv_rmsnorm_mrope_kernel",
    },
    "attention": {
        "legacy_op": "attention",
        "phases": ("prefill", "decode"),
        "callsite": "ops/attention.py:FusedInferAttentionScore",
    },
}

SUBGRAPH_ADAPTER_IDS: tuple[str, ...] = tuple(SUBGRAPH_SPECS.keys())
EMPTY_SHA256 = "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"


class SubgraphAdapter:
    """Thin adapter delegating extraction and validation to tools.subgraph_replay."""

    adapter_version = "1.0"
    backend = "tp2_synthetic"
    capabilities = ("extract", "replay")

    def __init__(self, adapter_id: str) -> None:
        if adapter_id not in SUBGRAPH_SPECS:
            raise ValueError(f"未知的旧子图适配器: {adapter_id!r}")
        spec = SUBGRAPH_SPECS[adapter_id]
        self.adapter_id = adapter_id
        self.legacy_op: str = spec["legacy_op"]
        self.allowed_phases: tuple[str, ...] = spec["phases"]
        self.callsite: str = spec["callsite"]

    def extract_workloads(
        self,
        profiles: list[LoadedProfile],
        *,
        context_id: str,
        allow_derived_layout: bool = False,
        step: int = 1,
    ) -> ExtractionResult:
        if not profiles:
            raise ValueError(f"{self.adapter_id} 至少需要一个已校验采集目录")
        workloads: list[dict[str, Any]] = []
        route_envelopes: dict[str, dict[str, Any]] = {}
        legacy_plans: list[dict[str, Any]] = []
        missing_report: list[dict[str, Any]] = []
        seen_cases: set[str] = set()

        for prof in profiles:
            phase = prof.plan.get("phase")
            if phase not in self.allowed_phases:
                raise ValueError(
                    f"适配器 {self.adapter_id!r} 仅支持阶段 {'/'.join(self.allowed_phases)}，"
                    f"与采集 {prof.name} 的阶段 {phase!r} 不匹配"
                )
            legacy_plan = subgraph_replay.extract(prof.path, [self.legacy_op], step)
            legacy_plans.append(legacy_plan)
            case = legacy_plan["cases"][0]
            rows = int(case["rows"])
            logical_tokens = int(sum(case["lengths"]))
            rk_id, rk_payload = make_route_key(
                runtime_mode="UNKNOWN",
                graph_key=None,
                static_features={
                    "op": self.adapter_id,
                    "legacy_op": self.legacy_op,
                    "kernel": case["kernel"],
                    "phase": case["phase"],
                    "rows": rows,
                },
            )
            cid = make_case_id(
                context_id=context_id,
                operator_id=self.adapter_id,
                callsite=self.callsite,
                phase=case["phase"],
                inputs={
                    "legacy_case": case,
                    "step": step,
                    "logical_step": legacy_plan["logical_step"],
                },
                logical_tokens=logical_tokens,
                op_rows=rows,
                graph_desc={"configured_graph_mode": prof.graph.get("cudagraph_mode")},
                extra={"profile": prof.name, "source_kind": "synthetic"},
            )
            if cid in seen_cases:
                continue
            seen_cases.add(cid)
            kernel_calls = int(legacy_plan["kernels"][case["kernel"]]["calls"])
            entry: dict[str, Any] = {
                "case_id": cid,
                "context_id": context_id,
                "operator_id": self.adapter_id,
                "legacy_op": self.legacy_op,
                "legacy_case": case,
                "route_key_id": rk_id,
                "route_key": rk_payload,
                "phase": case["phase"],
                "op_rows": rows,
                "logical_tokens": logical_tokens,
                "weight": kernel_calls,
                "source_kind": "synthetic",
                "replay_only": True,
                "missing_fields": ["real_tensor_values", "runtime_mode", "graph_key"],
                "occurrences": [
                    {
                        "profile": prof.name,
                        "inputs_sha256": prof.inputs_sha256,
                        "step": step,
                        "logical_step": legacy_plan["logical_step"],
                        "calls": kernel_calls,
                    }
                ],
            }
            workloads.append(entry)
            missing_report.append(
                {
                    "case_id": cid,
                    "profile": prof.name,
                    "missing_fields": list(entry["missing_fields"]),
                    "reason": "synthetic_subgraph_replay_only",
                }
            )
            env = route_envelopes.setdefault(
                rk_id,
                {
                    "envelope_closed": False,
                    "reason": "replay_only_synthetic",
                    "class_coverage": {},
                    "required_cases": [],
                },
            )
            env["required_cases"].append(cid)
            env["class_coverage"][f"{self.adapter_id}_{case['phase']}_{rows}"] = "synthetic"

        for env in route_envelopes.values():
            env["required_cases"].sort()

        return ExtractionResult(
            workloads=workloads,
            route_envelopes=route_envelopes,
            missing_fields_report=missing_report,
            source_kind="synthetic",
            diagnostics={
                "replay_only": True,
                "legacy_op": self.legacy_op,
                "step": step,
                "profiles": len(profiles),
                "legacy_plans": legacy_plans,
            },
        )

    def default_variants(
        self,
        context: dict[str, Any],
        *,
        patch_sha256: str | None = None,
        candidate_sha256: str | None = None,
    ) -> list[dict[str, Any]]:
        variants: list[dict[str, Any]] = [{"variant_id": BASELINE_VARIANT_ID, "name": "baseline"}]
        if candidate_sha256:
            vid = make_variant_id(
                name=f"{self.adapter_id}_candidate",
                code_sha256=candidate_sha256,
                build_id=context.get("engine_commit", "synthetic"),
                abi="legacy_subgraph_run_case_inputs",
                effective_switches={},
                patch_sha256=patch_sha256 or EMPTY_SHA256,
            )
            variants.append(
                {
                    "variant_id": vid,
                    "name": f"{self.adapter_id}_candidate",
                    "candidate_sha256": candidate_sha256,
                }
            )
        return variants

    def worker_path(self) -> Path:
        return Path(subgraph_replay.WORKER).resolve()


__all__ = ["SUBGRAPH_ADAPTER_IDS", "SUBGRAPH_SPECS", "SubgraphAdapter"]
