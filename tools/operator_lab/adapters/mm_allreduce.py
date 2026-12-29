"""MM-AllReduce TP2 HCCL adapter preserving ops/linear.py constraints (A2)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from tools.replay.operator_replay import PROJECTIONS_PER_STEP, trace_counts

from ..contracts import BASELINE_VARIANT_ID, make_case_id, make_route_key, make_variant_id
from ..sources import LoadedProfile
from .base import ExtractionResult

FLAG = "qwen35_mm_allreduce_fused"


class MmAllReduceAdapter:
    adapter_id = "mm_allreduce"
    adapter_version = "1.0"
    backend = "tp2_hccl"
    capabilities = ("extract", "replay", "graph_replay", "pipeline_replay")

    def extract_workloads(
        self,
        profiles: list[LoadedProfile],
        *,
        context_id: str,
        allow_derived_layout: bool = False,
    ) -> ExtractionResult:
        by_case: dict[str, dict[str, Any]] = {}
        route_envelopes: dict[str, dict[str, Any]] = {}
        missing_report: list[dict[str, Any]] = []
        total_business_calls = 0

        for prof in profiles:
            sizes = prof.graph["cudagraph_capture_sizes"]
            left, right = (trace_counts(prof.path / prof.paths[r], r, prof.steps[r], plan=prof.plan) for r in ("0", "1"))
            if left != right or len(left) != len(prof.pairs) or any(len(v) != len(prof.pairs) for v in prof.steps.values()):
                raise ValueError("MM-AllReduce 形状、调用次数或逻辑步不匹配，请转整机验证")
            for pair in prof.pairs:
                key = pair["logical_step"]
                tokens = int(pair["ranks"]["0"]["anchor"]["tokens"])
                matches = [(m, n) for (logical, m), n in left.items() if logical == key]
                if len(matches) != 1:
                    raise ValueError("缺少唯一的 MM-AllReduce 执行形状")
                m, count = matches[0]
                if count != PROJECTIONS_PER_STEP:
                    raise ValueError("采集未覆盖每步 40 个投影，请转整机验证")
                if not 0 < tokens <= m <= 8192 or (tokens != m and m != min((s for s in sizes if s >= tokens), default=None)):
                    raise ValueError("调度 token 与实际执行行数不符")

                total_business_calls += count
                layout_origin = "derived" if allow_derived_layout else "unknown"
                missing_fields = [] if allow_derived_layout else ["x_stride", "weight_stride"]
                rk_id, rk_payload = make_route_key(
                    runtime_mode="UNKNOWN" if not allow_derived_layout else "FULL",
                    graph_key=f"mmar-rows-{m}" if allow_derived_layout else None,
                    static_features={"op_rows": m, "dtype": "bfloat16", "k": 2048, "n": 2048},
                )
                cid = make_case_id(
                    context_id=context_id,
                    operator_id=self.adapter_id,
                    callsite="ops/linear.py:AscendRowParallelLinear.forward",
                    phase=prof.plan["phase"],
                    inputs={
                        "x_shape": [m, 2048],
                        "weight_shape": [2048, 2048],
                        "dtype": "bfloat16",
                        "format": "ND",
                        "x_stride": [2048, 1] if allow_derived_layout else "unknown",
                        "weight_stride": [2048, 1] if allow_derived_layout else "unknown",
                    },
                    logical_tokens=None,
                    op_rows=m,
                    graph_desc={"configured_graph_mode": prof.graph.get("cudagraph_mode")},
                )
                entry = by_case.get(cid)
                if entry is None:
                    entry = {
                        "case_id": cid,
                        "context_id": context_id,
                        "operator_id": self.adapter_id,
                        "route_key_id": rk_id,
                        "route_key": rk_payload,
                        "phase": prof.plan["phase"],
                        "logical_tokens": tokens,
                        "observed_logical_tokens": [tokens],
                        "op_rows": m,
                        "x_stride": [2048, 1] if allow_derived_layout else None,
                        "weight_stride": [2048, 1] if allow_derived_layout else None,
                        "configured_graph_mode": prof.graph.get("cudagraph_mode"),
                        "runtime_mode": "UNKNOWN",
                        "role": "production",
                        "required_for_dispatch": True,
                        "weight": 0.0,
                        "source_kind": layout_origin,
                        "missing_required_fields": missing_fields,
                        "field_origins": {
                            "op_rows": "observed",
                            "logical_tokens": "observed",
                            "dtype": "observed",
                            "x_stride": layout_origin,
                            "weight_stride": layout_origin,
                        },
                        "occurrences": [],
                    }
                    by_case[cid] = entry
                    env = route_envelopes.setdefault(
                        rk_id,
                        {
                            "envelope_closed": False,
                            "required_cases": [],
                            "class_coverage": {"mmar_stride_2048_1": "missing" if missing_fields else "tested"},
                        },
                    )
                    if cid not in env["required_cases"]:
                        env["required_cases"].append(cid)
                    if missing_fields:
                        missing_report.append({"case_id": cid, "op_rows": m, "missing_fields": missing_fields})
                entry["weight"] += float(count)
                if tokens not in entry["observed_logical_tokens"]:
                    entry["observed_logical_tokens"] = sorted(entry["observed_logical_tokens"] + [tokens])
                entry["occurrences"].append(
                    {
                        "profile": prof.name,
                        "inputs_sha256": prof.inputs_sha256,
                        "logical_step": key,
                        "scheduled_tokens": tokens,
                        "calls": count,
                        "rank_counts": {"0": count, "1": count},
                    }
                )

        for env in route_envelopes.values():
            env["required_cases"].sort()

        source_kind = "derived" if allow_derived_layout else "unknown"
        return ExtractionResult(
            workloads=[by_case[k] for k in sorted(by_case)],
            route_envelopes=route_envelopes,
            missing_fields_report=missing_report,
            source_kind=source_kind,
            diagnostics={"profiles": len(profiles), "total_business_calls": total_business_calls},
        )

    def default_variants(self, context: dict[str, Any], *, patch_sha256: str | None = None) -> list[dict[str, Any]]:
        if not patch_sha256:
            raise ValueError("mm_allreduce 需要真实候选补丁摘要 (--patch PATH)")
        fused_id = make_variant_id(
            name="mmar_fused",
            code_sha256=context.get("engine_commit", ""),
            build_id="tp2-hccl",
            abi="unquantized_mm_all_reduce",
            effective_switches={FLAG: True},
            patch_sha256=patch_sha256,
        )
        return [
            {"variant_id": BASELINE_VARIANT_ID, "name": "baseline"},
            {"variant_id": fused_id, "name": "mmar_fused", "flag": FLAG, "patch_sha256": patch_sha256},
        ]

    def worker_path(self) -> Path:
        return Path(__file__).resolve().parents[1] / "workers" / "mmar_lab_worker.py"
