"""Reconstruct all Decode RMSNorm cases identically at build, replay and audit."""

from __future__ import annotations

import csv
from typing import Any

import catalog
from evidence import validate_files

from .contracts import is_positive_int, make_case_id, make_route_key
from .sources import ExtractionResult, LoadedProfile

CALLSITE = "ops/layernorm.py:AddRmsNormBias"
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


def _field_origins(sig: dict) -> dict[str, str]:
    """Record which input properties were present on both ranks and which are synthetic."""
    return {
        "op_rows": "observed",
        "logical_tokens": "observed",
        "layout": "observed",
        "stride": "observed" if sig["Input Strides"] else "unknown",
        "output_stride": "observed" if sig["Output Strides"] else "unknown",
        "runtime_mode": "unknown",
        "graph_key": "unknown",
        "activations": "synthetic",
        "gamma": "synthetic",
        "replay_stride": "derived",
    }


def _rmsnorm_layout(pair, record):
    anchor = pair["ranks"]["0"]["anchor"]
    sig = record["signature"]
    rows = anchor["tokens"]
    if (
        not is_positive_int(rows)
        or rows != anchor["batch"]
        or rows > 8192
        or anchor["spec_tokens"] != 0
        or any(not 0 <= kv < 8192 for kv in anchor["kv_lengths"])
    ):
        raise ValueError("RMSNorm 仅支持无推测、未填充的 Decode")
    expected = {
        "Input Shapes": f"{rows},2048;{rows},2048;2048;",
        "Input Data Types": "DT_BF16;DT_BF16;DT_BF16;DT_UNDEFINED",
        "Input Formats": "ND;ND;ND;NULL",
        "Output Shapes": f"{rows},2048;{rows},1;{rows},2048",
        "Output Data Types": "DT_BF16;FLOAT;DT_BF16",
        "Output Formats": "ND;ND;ND",
    }
    if (
        any(sig[k] != v for k, v in expected.items())
        or sig["Input Strides"] not in ("", "2048,1;2048,1;1;")
        or sig["Output Strides"] not in ("", "2048,1;1,1;2048,1")
    ):
        raise ValueError("RMSNorm 形状、dtype、格式或 stride 不符合连续布局")
    return {
        "op": "rmsnorm",
        "phase": "decode",
        "rows": rows,
        "kernel": _RMSNORM,
        "lengths": [1] * rows,
        "kv_lengths": anchor["kv_lengths"],
    }


def _rmsnorm_case(profile, pair, record, *, callsite, context_id):
    case = _rmsnorm_layout(pair, record)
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
    origins = _field_origins(sig)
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
    plan = profile.plan
    env = plan["environment"]
    if (
        plan["phase"] != "decode"
        or profile.context_sig["model_type"] != "qwen3_5_moe_text"
        or profile.context_sig["tp"] != 2
        or profile.context_sig["dtype"] != "bfloat16"
        or plan["baseline"] != catalog.switches(registry=catalog.offline_registry(env))
    ):
        raise ValueError("RMSNorm 多步试点仅支持匹配的 Qwen3.5 MoE BF16 TP2 Decode 基线")
    left, right = (_scan_rmsnorm(profile, rank) for rank in ("0", "1"))
    if left != right:
        raise ValueError("RMSNorm 双卡多步布局不一致")
    cases = [
        _rmsnorm_case(
            profile, pair, left[pair["logical_step"]], callsite=callsite, context_id=context_id
        )
        for pair in profile.pairs
    ]
    validate_files(profile.path, profile.files)
    identity = {
        "model_config_sha256": env["model_files"]["config.json"],
        "native": {k: v for k, v in env["runtime"]["extensions"].items() if k.endswith(".so")},
    }
    return cases, identity


def extract_rmsnorm(
    profiles: list[LoadedProfile],
    *,
    context_id: str,
) -> ExtractionResult:
    """Extract every aligned Decode step, rejecting incomplete ranks or baseline drift."""
    workloads, missing = [], []
    envelopes: dict[str, dict[str, Any]] = {}
    identity = None
    for profile in profiles:
        cases, current = _rmsnorm_cases(profile, context_id=context_id, callsite=CALLSITE)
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
