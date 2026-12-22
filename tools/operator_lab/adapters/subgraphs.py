"""Legacy subgraph adapters and the opt-in paired RMSNorm trial, sharing the original ABI."""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Any

import lab
from evidence import digest
from tools import subgraph_replay

from ..artifacts import load_jsonl, verify_manifest
from ..contracts import (
    BASELINE_VARIANT_ID,
    make_case_id,
    make_route_key,
    make_variant_id,
)
from ..rmsnorm_evidence import field_origins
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


_RMSNORM = "AddRmsNormBias"
_RMS_SIGNATURE = (
    "Input Shapes",
    "Input Data Types",
    "Input Formats",
    "Input Strides",
    "Output Shapes",
    "Output Data Types",
    "Output Formats",
    "Output Strides",
)


def _scan_rmsnorm(profile: LoadedProfile, rank: str) -> dict[str, dict]:
    """Read all aligned steps on one rank in a single pass, keyed by logical step."""
    steps = profile.steps[rank]
    records = {}
    with (profile.path / profile.paths[rank]).open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            step = row["Step Id"]
            if step not in steps or row["Type"] != _RMSNORM:
                continue
            if row["Device_id"] != rank:
                raise ValueError("RMSNorm 设备与 TP rank 不符")
            logical = steps[step]["logical_step"]
            sig = {key: (row.get(key) or "").strip('"') for key in _RMS_SIGNATURE}
            entry = records.setdefault(logical, {"signature": sig, "calls": 0})
            if sig != entry["signature"]:
                raise ValueError(f"同一步 RMSNorm 存在不同布局或 stride: {logical}")
            entry["calls"] += 1
    if len(records) != len(profile.pairs) or any(r["calls"] != 80 for r in records.values()):
        raise ValueError(f"RMSNorm rank {rank} 缺步或每步调用数不等于 80")
    return records


def _rmsnorm_layout(profile, pair, record):
    anchor = pair["ranks"]["0"]["anchor"]
    sizes = profile.graph["cudagraph_capture_sizes"]
    sig = record["signature"]
    if (
        len(sig["Input Shapes"].split(";")) != 4
        or len(sig["Input Data Types"].split(";")) != 4
        or len(sig["Input Formats"].split(";")) != 4
        or sig["Output Formats"] != "ND;ND;ND"
        or sig["Input Strides"] not in ("", "2048,1;2048,1;1;")
        or sig["Output Strides"] not in ("", "2048,1;1,1;2048,1")
    ):
        raise ValueError("RMSNorm 形状、格式或 stride 不符合连续布局")
    case = subgraph_replay.workload("rmsnorm", anchor, sizes, {_RMSNORM: record})
    if case["rows"] != anchor["tokens"] or type(anchor["tokens"]) is not int:
        raise ValueError("仅支持无图填充的 RMSNorm Decode")
    return case


def _rmsnorm_case(profile, pair, record, *, callsite, context_id):
    case = _rmsnorm_layout(profile, pair, record)
    sig = record["signature"]
    graph = {"configured_graph_mode": profile.graph["cudagraph_mode"]}
    n = case["rows"]
    occurrence = {
        "profile": profile.name,
        "inputs_sha256": profile.inputs_sha256,
        "logical_step": pair["logical_step"],
        "calls": record["calls"],
        "rank_steps": {r: pair["ranks"][r]["step"] for r in ("0", "1")},
    }
    cid = make_case_id(
        context_id=context_id,
        operator_id="rmsnorm",
        callsite=callsite,
        phase=case["phase"],
        inputs={"legacy_case": case, "signature": sig},
        logical_tokens=n,
        op_rows=n,
        graph_desc=graph,
        extra=occurrence,
    )
    # Configured capture sizes and GDN graph evidence cannot identify this call's graph.
    key, route = make_route_key(
        runtime_mode="UNKNOWN",
        graph_key=None,
        static_features={
            "callsite": callsite,
            "phase": case["phase"],
            "op_rows": n,
            "dtype": "bfloat16",
            "hidden_size": 2048,
        },
    )
    origins = field_origins(sig)
    return {
        "case_id": cid,
        "context_id": context_id,
        "operator_id": "rmsnorm",
        "callsite": callsite,
        "legacy_case": case,
        "phase": case["phase"],
        "layout": sig,
        "op_rows": n,
        "logical_tokens": n,
        "weight": record["calls"],
        "occurrences": [occurrence],
        "route_key_id": key,
        "route_key": route,
        "graph_desc": graph,
        "source_kind": "derived",
        "field_origins": origins,
        "required_for_dispatch": True,
        "replay_stride": {"x": [2048, 1], "residual": [2048, 1], "gamma": [1]},
        "missing_required_fields": [k for k, v in origins.items() if v in ("unknown", "synthetic")],
    }


def _rmsnorm_cases(profile, *, context_id, callsite):
    if profile.plan["phase"] != "decode" or profile.context_sig["model_type"] != "qwen3_5_moe_text":
        raise ValueError("RMSNorm 多步试点仅支持 Qwen3.5 MoE Decode")
    # Retain the legacy Qwen model, TP2, precision, switch and first-step checks verbatim.
    first = subgraph_replay.extract(profile.path, ["rmsnorm"], 1)
    if first["sources"] != profile.files:
        raise ValueError("RMSNorm 提取期间采集发生变化")
    left, right = (_scan_rmsnorm(profile, rank) for rank in ("0", "1"))
    if left != right:
        raise ValueError("RMSNorm 双卡多步布局不一致")
    cases = [
        _rmsnorm_case(
            profile, pair, left[pair["logical_step"]], callsite=callsite, context_id=context_id
        )
        for pair in profile.pairs
    ]
    lab.validate_files(profile.path, profile.files)
    identity = {"model_config_sha256": first["model_config_sha256"], "native": first["native"]}
    return cases, identity


def _extract_rmsnorm(
    profiles: list[LoadedProfile],
    *,
    context_id: str,
    callsite: str,
) -> ExtractionResult:
    """Extract every aligned Decode step, rejecting incomplete ranks or baseline drift."""
    workloads, missing = [], []
    envelopes: dict[str, dict[str, Any]] = {}
    identity = None
    for profile in profiles:
        cases, current = _rmsnorm_cases(profile, context_id=context_id, callsite=callsite)
        if identity is not None and identity != current:
            raise ValueError("不同采集的 RMSNorm 模型或原生扩展摘要不一致")
        identity = current
        workloads.extend(cases)
    if not workloads:
        raise ValueError("缺少 RMSNorm 多步采集")
    for wl in workloads:
        env = envelopes.setdefault(
            wl["route_key_id"],
            {
                "envelope_closed": False,
                "class_coverage": {"real_activations": "missing"},
                "required_cases": [],
            },
        )
        env["required_cases"].append(wl["case_id"])
        missing.append({"case_id": wl["case_id"], "missing_fields": wl["missing_required_fields"]})
    for env in envelopes.values():
        env["required_cases"].sort()
    diagnostics = {
        "input": "synthetic_contiguous",
        "kernel": _RMSNORM,
        "steps": len(workloads),
        "calls_per_rank": sum(w["weight"] for w in workloads),
        "identity": identity,
    }
    return ExtractionResult(workloads, envelopes, missing, "derived", diagnostics)


class PairedRmsNormAdapter(SubgraphAdapter):
    """Reuse the legacy candidate ABI and variant identity for opt-in eager trials."""

    adapter_version = "2.0"
    backend = "tp2_independent"
    capabilities = ("extract", "replay", "paired_eager")

    def __init__(self) -> None:
        super().__init__("rmsnorm")
        self.allowed_phases = ("decode",)

    def extract_workloads(
        self, profiles: list[LoadedProfile], *, context_id: str,
        allow_derived_layout: bool = False, step: int | str = "all",
    ) -> ExtractionResult:
        """Require all captured Decode steps, refusing configured graph substitutions."""
        if step != "all" or allow_derived_layout:
            raise ValueError("RMSNorm 多步配对不允许单步回放或图推导")
        return _extract_rmsnorm(profiles, context_id=context_id, callsite=self.callsite)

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
    "SUBGRAPH_ADAPTER_IDS", "SUBGRAPH_SPECS", "PairedRmsNormAdapter", "SubgraphAdapter", "run_subgraphs",
]
