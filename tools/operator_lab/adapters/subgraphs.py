"""Legacy subgraph adapters and the opt-in paired RMSNorm trial, sharing the original ABI."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import lab
from evidence import digest
from tools import subgraph_replay

from ..artifacts import load_jsonl, verify_manifest
from ..contracts import (
    make_case_id,
    make_route_key,
    subgraph_variants,
)
from ..rmsnorm_workloads import CALLSITE, extract_rmsnorm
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
        "callsite": CALLSITE,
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
                extra={"profile": prof.name, "inputs_sha256": prof.inputs_sha256, "source_kind": "synthetic"},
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
        """Freeze legacy variant IDs using the same rules as the read-only auditor."""
        return subgraph_variants(
            self.adapter_id,
            context,
            candidate_sha256=candidate_sha256,
            patch_sha256=patch_sha256,
        )

    def worker_path(self) -> Path:
        return Path(subgraph_replay.WORKER).resolve()


class PairedRmsNormAdapter(SubgraphAdapter):
    """Reuse the legacy candidate ABI and variant identity for opt-in eager trials."""

    adapter_version = "2.0"
    backend = "tp2_independent"
    capabilities = ("extract", "replay", "paired_eager")

    def __init__(self) -> None:
        super().__init__("rmsnorm")
        self.allowed_phases = ("decode",)

    def extract_workloads(
        self,
        profiles: list[LoadedProfile],
        *,
        context_id: str,
        allow_derived_layout: bool = False,
        step: int | str = "all",
    ) -> ExtractionResult:
        """Require all captured Decode steps, refusing configured graph substitutions."""
        if step != "all" or allow_derived_layout:
            raise ValueError("RMSNorm 多步配对不允许单步回放或图推导")
        if any(p.plan["engine"]["model"] != lab.engine_config()["model"] for p in profiles):
            raise ValueError("RMSNorm 采集与 Qwen3.5 模型路径不一致")
        return extract_rmsnorm(profiles, context_id=context_id)

    def worker_path(self) -> Path:
        """Resolve the local worker without importing hardware libraries."""
        return Path(__file__).resolve().parents[1] / "workers/rmsnorm_worker.py"


def run_subgraphs(
    root: Path,
    plan: dict[str, Any],
    *,
    devices: str,
    execute: bool,
    candidate_path: Path | None,
    timeout_s: float,
) -> dict[str, Any]:
    """Preflight every source before delegating one legacy replay per profile."""
    lab._parse_tp2_devices(devices)
    manifest = verify_manifest(root)
    if not {"plan.json", "workloads.jsonl"} <= manifest["files"].keys():
        raise ValueError("合成子图清单缺少计划或工作负载")
    candidate_sha = plan["candidate_sha256"]
    if execute and candidate_sha is not None and candidate_path is None:
        raise ValueError("执行合成子图时须通过 --candidate 显式指定构建时的可信候选")
    if candidate_path is not None and (not candidate_path.is_file() or digest(candidate_path) != candidate_sha):
        raise ValueError("候选文件缺失或摘要与构建计划不一致")

    ops = [SUBGRAPH_SPECS[aid]["legacy_op"] for aid in plan["adapter_ids"]]
    thresholds = plan["thresholds"]
    jobs = []
    for source in plan["profiles"]:
        path = Path(source["path"])
        replay = subgraph_replay.replay_plan(
            path, ops, plan["step"], devices=devices, candidate_sha256=candidate_sha,
            seed=plan["seed"], rounds=thresholds["min_rounds"], warmups=thresholds["warmups"],
        )
        if replay["sources"] != source["sources"] or replay["scripts"] != plan["replay_scripts"]:
            raise ValueError(f"合成子图采集来源或执行脚本已变化: {source['name']}")
        jobs.append((path, replay))

    workloads = load_jsonl(root / "workloads.jsonl")
    # build emits adapter-major workloads, whereas each legacy worker sees one profile.
    expected = [(job["sources"]["inputs.json"], job["cases"][i]) for i in range(len(ops)) for _, job in jobs]
    observed = [(w["occurrences"][0]["inputs_sha256"], w["legacy_case"]) for w in workloads]
    if not expected or expected != observed:
        raise ValueError("合成子图工作负载与冻结采集不一致")
    result = {
        "status": "completed" if execute else "preview",
        "adapter_id": plan["operator_id"],
        "adapter_ids": plan["adapter_ids"],
        "backend": plan["backend"],
        "replay_only": True,
        "acceptance_passed": None,
        "devices": devices,
        "cases_count": len(workloads),
        "candidate_sha256": candidate_sha,
        "rounds": thresholds["min_rounds"],
        "model_starts": 0,
        "worker": str(subgraph_replay.WORKER),
    }
    if execute:
        result["replays"] = [
            subgraph_replay.execute(path, job, candidate_path, timeout_s=timeout_s, emit=False)
            for path, job in jobs
        ]
    else:
        result.update(will_execute=False, plans=[job for _, job in jobs])
    return result


__all__ = [
    "SUBGRAPH_ADAPTER_IDS",
    "SUBGRAPH_SPECS",
    "PairedRmsNormAdapter",
    "SubgraphAdapter",
    "run_subgraphs",
]
