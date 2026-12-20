"""GDN Decode Preprocess adapter extracting real Conv1d -> Recurrent windows (no legacy gdn reuse)."""

from __future__ import annotations

import csv
import re
from pathlib import Path
from typing import Any

from ..contracts import BASELINE_VARIANT_ID, make_case_id, make_route_key, make_variant_id
from ..sources import LoadedProfile
from .base import ExtractionResult

FLAG = "qwen35_gdn_decode_preprocess"
ENV_ALIAS = "VLLM_HUST_GDN_DECODE_PREPROCESS"
MAX_FUSED_DECODE_TOKENS = 128

_CONV_OUT_RE = re.compile(r"^(\d+),(\d+)$")
_REC_IN_RE = re.compile(
    r"^(\d+),(\d+),(\d+);(\d+),(\d+),(\d+);(\d+),(\d+),(\d+);(\d+),(\d+);(\d+),(\d+),(\d+),(\d+);(\d+);(\d+);(\d+),(\d+)$"
)
_BASELINE_CHAIN_TYPES = (
    "Slice",
    "Slice",
    "Slice",
    "ConcatD",
    "fused_gdn_gating_kernel",
    "l2norm_fwd_kernel2",
    "l2norm_fwd_kernel2",
)


def _classify_chain(mid_rows: list[dict[str, str]]) -> str:
    types = tuple(r.get("Type", "") for r in mid_rows)
    if types == _BASELINE_CHAIN_TYPES:
        return "baseline_7_chain"
    if any("gdn_decode_preprocess" in (t + " " + r.get("Name", "")).casefold() for t, r in zip(types, mid_rows)):
        return "fused_preprocess"
    return "other_chain"


def scan_gdn_decode_rank(path: Path, rank: str, steps: dict[str, Any]) -> list[dict[str, Any]]:
    """Single-pass scan matching CausalConv1d -> RecurrentGatedDeltaRule on same stream/step/model.

    Intermediate Triton rows may carry Model ID 4294967295 and are collected without
    hardcoding that there are always exactly 7 intermediate kernels.
    """
    windows: list[dict[str, Any]] = []
    pending: dict[tuple[str, str], dict[str, Any]] = {}

    with path.open(encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            step = row.get("Step Id", "")
            if step not in steps or row.get("Device_id") != rank:
                continue
            stream_key = (step, row.get("Stream ID", ""))
            ktype = row.get("Type", "")
            if ktype == "CausalConv1d":
                out_shape = row.get("Output Shapes", "").strip('"')
                m = _CONV_OUT_RE.fullmatch(out_shape)
                if not m:
                    continue
                pending[stream_key] = {
                    "step": step,
                    "logical_step": steps[step]["logical_step"],
                    "stream_id": stream_key[1],
                    "model_id": row.get("Model ID", ""),
                    "conv_rows": int(m[1]),
                    "packed_width": int(m[2]),
                    "conv_dtype": row.get("Output Data Types", "").strip('"'),
                    "mid_rows": [],
                }
            elif ktype == "RecurrentGatedDeltaRule" and stream_key in pending:
                start = pending[stream_key]
                if start["model_id"] != row.get("Model ID", ""):
                    pending.pop(stream_key, None)
                    continue
                in_shape = row.get("Input Shapes", "").strip('"')
                rm = _REC_IN_RE.fullmatch(in_shape)
                if not rm:
                    raise ValueError(f"无法解析 RecurrentGatedDeltaRule 输入形状: {in_shape!r}")
                t_q, kh_q, d_q = int(rm[1]), int(rm[2]), int(rm[3])
                t_k, kh_k, d_k = int(rm[4]), int(rm[5]), int(rm[6])
                t_v, vh_v, d_v = int(rm[7]), int(rm[8]), int(rm[9])
                expected_width = (kh_q + kh_k + vh_v) * d_q
                if (
                    t_q != start["conv_rows"]
                    or t_k != t_q
                    or t_v != t_q
                    or kh_q != kh_k
                    or d_q != d_k
                    or d_q != d_v
                    or expected_width != start["packed_width"]
                ):
                    raise ValueError("CausalConv1d 与 RecurrentGatedDeltaRule 形状不一致")
                mid = start["mid_rows"]
                dur_sum = 0.0
                for mr in mid:
                    try:
                        dur_sum += float(mr.get("Duration(us)", 0.0) or 0.0)
                    except ValueError:
                        pass
                windows.append(
                    {
                        "logical_step": start["logical_step"],
                        "step": step,
                        "op_rows": t_q,
                        "packed_width": start["packed_width"],
                        "key_heads": kh_q,
                        "value_heads": vh_v,
                        "head_dim": d_q,
                        "dtype": start["conv_dtype"],
                        "chain_kind": _classify_chain(mid),
                        "mid_kernel_count": len(mid),
                        "mid_duration_us": dur_sum,
                    }
                )
                pending.pop(stream_key, None)
            elif stream_key in pending:
                pending[stream_key]["mid_rows"].append(row)
    return windows


def _pair_step_summary(windows: list[dict[str, Any]]) -> dict[str, list[tuple[int, int, int, int, int, str]]]:
    by_step: dict[str, list[tuple[int, int, int, int, int, str]]] = {}
    for w in windows:
        sig = (w["op_rows"], w["packed_width"], w["key_heads"], w["value_heads"], w["head_dim"], w["dtype"])
        by_step.setdefault(w["logical_step"], []).append(sig)
    return by_step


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
        """Extract deduplicated GDN Decode preprocess cases grouped by op_rows.

        Per v2.1 Section 5, independent stateless preprocess performance keys use op_rows
        while observed logical_tokens are retained for padding correctness boundaries.
        """
        by_case: dict[str, dict[str, Any]] = {}
        route_envelopes: dict[str, dict[str, Any]] = {}
        missing_report: list[dict[str, Any]] = []
        chain_counts: dict[str, int] = {}
        total_business_calls = 0

        for prof in profiles:
            if prof.plan.get("phase") != "decode":
                raise ValueError(f"gdn_decode_preprocess 仅支持 decode 采集，收到 {prof.name} phase={prof.plan.get('phase')!r}")
            w0 = scan_gdn_decode_rank(prof.path / prof.paths["0"], "0", prof.steps["0"])
            w1 = scan_gdn_decode_rank(prof.path / prof.paths["1"], "1", prof.steps["1"])
            if not w0 and not w1:
                raise ValueError("双卡均缺少 GDN 预处理窗口（未在对齐步中发现）")
            s0, s1 = _pair_step_summary(w0), _pair_step_summary(w1)
            if s0 != s1 or len(s0) != len(prof.pairs):
                raise ValueError(f"双卡 GDN 预处理窗口数量或形状不一致: {prof.name}")

            for w in w0:
                ck = w["chain_kind"]
                chain_counts[ck] = chain_counts.get(ck, 0) + 1

            for pair in prof.pairs:
                logical_step = pair["logical_step"]
                scheduled_tokens = int(pair["ranks"]["0"]["anchor"]["tokens"])
                sigs = s0[logical_step]
                # Group identical signatures within a step (typically 30 layers).
                counts: dict[tuple[int, int, int, int, int, str], int] = {}
                for sig in sigs:
                    counts[sig] = counts.get(sig, 0) + 1

                for (op_rows, packed_width, key_heads, value_heads, head_dim, raw_dtype), layer_calls in sorted(counts.items()):
                    if not 0 < scheduled_tokens <= op_rows:
                        raise ValueError(f"GDN 调度 token 数 {scheduled_tokens} 与实际执行行数 {op_rows} 不符")
                    total_business_calls += layer_calls
                    dtype_norm = "bfloat16" if raw_dtype == "DT_BF16" else raw_dtype.lower()
                    configured_mode = str(prof.graph.get("cudagraph_mode") or "UNKNOWN")
                    # Never write FULL_AND_PIECEWISE as runtime FULL without direct observation.
                    runtime_mode = "UNKNOWN"
                    layout_origin = "derived" if allow_derived_layout else "unknown"
                    missing_fields = (
                        []
                        if allow_derived_layout
                        else ["packed_stride", "a_stride", "b_stride", "runtime_mode", "graph_key"]
                    )
                    rk_id, rk_payload = make_route_key(
                        runtime_mode=runtime_mode,
                        graph_key=f"gdn-preprocess-oprows-{op_rows}" if allow_derived_layout else None,
                        static_features={
                            "op_rows": op_rows,
                            "key_heads": key_heads,
                            "value_heads": value_heads,
                            "head_dim": head_dim,
                            "dtype": dtype_norm,
                        },
                    )
                    cid = make_case_id(
                        context_id=context_id,
                        operator_id=self.adapter_id,
                        callsite="ops/gdn.py:_forward_core.decode_preprocess",
                        phase="decode",
                        inputs={
                            "packed_shape": [op_rows, packed_width],
                            "a_shape": [op_rows, value_heads],
                            "b_shape": [op_rows, value_heads],
                            "key_heads": key_heads,
                            "value_heads": value_heads,
                            "head_dim": head_dim,
                            "dtype": dtype_norm,
                            "packed_stride": [packed_width, 1] if allow_derived_layout else "unknown",
                            "a_stride": [value_heads, 1] if allow_derived_layout else "unknown",
                            "b_stride": [value_heads, 1] if allow_derived_layout else "unknown",
                        },
                        logical_tokens=None,
                        op_rows=op_rows,
                        graph_desc={
                            "configured_graph_mode": configured_mode,
                            "runtime_mode": runtime_mode,
                        },
                    )
                    entry = by_case.get(cid)
                    if entry is None:
                        in_native_guard = (
                            0 < op_rows <= MAX_FUSED_DECODE_TOKENS
                            and dtype_norm == "bfloat16"
                            and head_dim == 128
                            and value_heads == 2 * key_heads
                        )
                        entry = {
                            "case_id": cid,
                            "context_id": context_id,
                            "operator_id": self.adapter_id,
                            "route_key_id": rk_id,
                            "route_key": rk_payload,
                            "phase": "decode",
                            "logical_tokens": scheduled_tokens,
                            "observed_logical_tokens": [scheduled_tokens],
                            "op_rows": op_rows,
                            "packed_stride": [packed_width, 1] if allow_derived_layout else None,
                            "a_stride": [value_heads, 1] if allow_derived_layout else None,
                            "b_stride": [value_heads, 1] if allow_derived_layout else None,
                            "packed_width": packed_width,
                            "key_heads": key_heads,
                            "value_heads": value_heads,
                            "head_dim": head_dim,
                            "dtype": dtype_norm,
                            "configured_graph_mode": configured_mode,
                            "runtime_mode": runtime_mode,
                            "in_native_guard": in_native_guard,
                            "role": "production",
                            "required_for_dispatch": True,
                            "weight": 0.0,
                            "source_kind": layout_origin,
                            "missing_required_fields": missing_fields,
                            "field_origins": {
                                "op_rows": "observed",
                                "logical_tokens": "observed",
                                "packed_width": "observed",
                                "key_heads": "observed",
                                "value_heads": "observed",
                                "head_dim": "observed",
                                "dtype": "observed",
                                "packed_stride": layout_origin,
                                "a_stride": layout_origin,
                                "b_stride": layout_origin,
                                "runtime_mode": "unknown",
                                "graph_key": layout_origin,
                            },
                            "occurrences": [],
                        }
                        by_case[cid] = entry
                        env = route_envelopes.setdefault(
                            rk_id,
                            {
                                "envelope_closed": False,
                                "required_cases": [],
                                "class_coverage": {
                                    "min_valid_row_padding": "missing",
                                    "full_row": "missing",
                                    "runtime_layout_observed": "missing",
                                },
                            },
                        )
                        if cid not in env["required_cases"]:
                            env["required_cases"].append(cid)
                        if missing_fields:
                            missing_report.append(
                                {
                                    "case_id": cid,
                                    "op_rows": op_rows,
                                    "missing_fields": missing_fields,
                                    "note": "CSV 无法直接恢复动态 stride 与运行时图键；探索性独立回放可使用 --allow-derived-layout",
                                }
                            )
                    entry["weight"] += float(layer_calls)
                    if scheduled_tokens not in entry["observed_logical_tokens"]:
                        entry["observed_logical_tokens"] = sorted(entry["observed_logical_tokens"] + [scheduled_tokens])
                    entry["occurrences"].append(
                        {
                            "profile": prof.name,
                            "inputs_sha256": prof.inputs_sha256,
                            "logical_step": logical_step,
                            "scheduled_tokens": scheduled_tokens,
                            "calls": layer_calls,
                            "rank_counts": {"0": layer_calls, "1": layer_calls},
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
            diagnostics={
                "profiles": len(profiles),
                "total_business_calls": total_business_calls,
                "chain_counts": chain_counts,
            },
        )

    def default_variants(self, context: dict[str, Any], *, patch_sha256: str | None = None) -> list[dict[str, Any]]:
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
            {"variant_id": fused_id, "name": "gdn_preprocess_fused", "flag": FLAG, "patch_sha256": effective_patch},
        ]

    def worker_path(self) -> Path:
        return Path(__file__).resolve().parents[1] / "workers" / "gdn_preprocess_worker.py"
