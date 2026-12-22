"""GDN Decode Preprocess adapter extracting real Conv1d -> Recurrent windows (no legacy gdn reuse)."""

from __future__ import annotations

import csv
import re
from collections import Counter
from pathlib import Path
from typing import Any

import catalog
from hub_records import canonical_sha256

from ..contracts import (
    BASELINE_VARIANT_ID,
    make_case_id,
    make_route_key,
    make_variant_id,
)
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
_CHAIN_BRANCH = {"baseline_7_chain": "unfused", "fused_preprocess": "fused"}
_WindowSignature = tuple[int, int, int, int, int, str, str]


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


def _pair_step_summary(windows: list[dict[str, Any]]) -> dict[str, list[_WindowSignature]]:
    by_step: dict[str, list[_WindowSignature]] = {}
    for w in windows:
        sig = (
            w["op_rows"], w["packed_width"], w["key_heads"], w["value_heads"],
            w["head_dim"], w["dtype"], w["chain_kind"],
        )
        by_step.setdefault(w["logical_step"], []).append(sig)
    return by_step


def _matching_record(profile, step, rows):
    if profile.gdn_meta is None:
        return None
    direct = [r for r in profile.gdn_meta if r["logical_step"] == step]
    if direct and "event" in direct[0]:
        # v2 is already joined by wrapper instance and descriptor, never by row count.
        if direct[0]["event"] == "unknown" or "op_rows" not in direct[0]:
            return None
        if direct[0]["op_rows"] != rows:
            raise ValueError("GDN 图与窗口执行行数不符")
        return direct[0]
    return _legacy_record(profile, direct, step, rows)


def _legacy_record(profile, direct, step, rows):
    # Legacy capture-only layouts support replay diagnostics but supply no graph key.
    records = direct or [r for r in profile.gdn_meta if r["logical_step"] is None
                         and r["runtime_mode"] == "FULL" and r["uniform"] is True]
    matches = [r for r in records if r["op_rows"] == rows]
    if not matches or any(r != matches[0] for r in matches):
        raise ValueError(f"GDN 元数据缺失或布局不唯一: {profile.name}/{step}/{rows}")
    return matches[0]


def _layout(profile, step, static, width, derive):
    rows, heads = static["op_rows"], static["value_heads"]
    record = _matching_record(profile, step, rows)
    if record is None:
        strides = {k: [n, 1] if derive else None
                   for k, n in (("packed_stride", width), ("a_stride", heads), ("b_stride", heads))}
        return strides, {}, "derived" if derive else "unknown"
    strides = {}
    for key, size in (("mixed_qkv_non_spec", width), ("a", heads), ("b", heads)):
        data = record[key]
        if data["shape"] != [rows, size] or data["dtype"] != static["dtype"]:
            raise ValueError(f"GDN {key} shape/dtype 与算子窗口不符")
        name = "packed" if key == "mixed_qkv_non_spec" else key
        strides[f"{name}_stride"] = data["stride"]
    replay = record.get("event") == "replay"
    source = "capture" if replay or record["logical_step"] is None else "step"
    info = dict(branch=record["branch"], layout_source=source,
                observed_mode=record["runtime_mode"], uniform=record["uniform"])
    for key in ("event", "descriptor", "expected_descriptor", "graph_instance", "dispatch_tokens",
                "reachable_tokens"):
        if key in record:
            info[key] = record[key]
    return strides, info, "observed"


def _graph_fields(profile, info, derive):
    replay = info.get("event") == "replay"
    mode = info.get("observed_mode") if info.get("layout_source") == "step" or replay else None
    runtime = mode if replay or mode in ("NONE", "PIECEWISE") else "UNKNOWN"
    key = canonical_sha256({"mode": runtime, "descriptor": info["descriptor"]}) if replay else None
    graph = dict(configured_graph_mode=profile.graph.get("cudagraph_mode") or "UNKNOWN",
                 runtime_mode=runtime, graph_key=key)
    origins = dict(runtime_mode="observed" if runtime != "UNKNOWN" else "unknown",
                   graph_key="observed" if replay else "derived" if derive else "unknown")
    missing = [] if derive else [key for key, origin in origins.items() if origin == "unknown"]
    if replay and not info["reachable_tokens"]:
        missing.append("dispatch_map")
    return graph, origins, missing


def _native_guard(profile, static, strides):
    ctx = profile.context_sig
    keys = static["key_heads"]
    return (
        0 < static["op_rows"] <= MAX_FUSED_DECODE_TOKENS
        and static["dtype"] == "bfloat16" and static["head_dim"] == 128
        and keys > 0 and keys & (keys - 1) == 0 and static["value_heads"] == 2 * keys
        and ctx["tp"] == 2 and ctx["pcp"] == 1 and ctx["model_type"] == "qwen3_5_moe_text"
        and all(stride is None or stride[-1] == 1 for stride in strides.values())
    )


def _branch_gaps(profile, info, chain_kind):
    if info.get("event") not in ("replay", "direct"):
        return []
    gaps = [] if chain_kind in _CHAIN_BRANCH else ["branch"]
    if info["branch"] != "fused":
        return gaps
    # The profile reader verified the pin, settings and registry of this launch.
    registry = profile.plan["environment"]["registry_files"]
    known = any(
        row.get("target") == "ops/gdn.py"
        and row.get("method") == "pack-norm-gates"
        and set(row.get("flags", ())) == {FLAG, ENV_ALIAS}
        for row in catalog.read("upstream", registry)
    )
    if not known:
        return [*gaps, "fusion_switches"]
    settings = profile.plan["baseline"]
    configured = settings["additional_config"].get(FLAG, False)
    alias = settings["env"].get(ENV_ALIAS, "0")
    if type(configured) is not bool or alias not in ("0", "1"):
        raise ValueError("GDN 融合开关类型或取值无效")
    if not configured and alias != "1":
        raise ValueError("GDN 实测融合分支与采集时两个开关均关闭的配置冲突")
    return gaps


def _decode_case(profile, step, sig, context_id, allow_derived_layout, tokens):
    rows, width, kh, vh, dim, raw_dtype, chain_kind = sig
    dtype = "bfloat16" if raw_dtype == "DT_BF16" else raw_dtype.lower()
    static = dict(op_rows=rows, key_heads=kh, value_heads=vh, head_dim=dim, dtype=dtype)
    strides, info, origin = _layout(profile, step, static, width, allow_derived_layout)
    if info and info["branch"] != _CHAIN_BRANCH.get(chain_kind, info["branch"]):
        raise ValueError(f"GDN 元数据分支 {info['branch']} 与执行链 {chain_kind} 不符: {profile.name}/{step}/{rows}")
    graph, origins, missing = _graph_fields(profile, info, allow_derived_layout)
    rk, route = make_route_key(
        runtime_mode=graph["runtime_mode"], graph_key=graph["graph_key"], static_features=static,
    )
    inputs = dict(packed_shape=[rows, width], a_shape=[rows, vh], b_shape=[rows, vh],
                  key_heads=kh, value_heads=vh, head_dim=dim, dtype=dtype)
    inputs.update({k: v or "unknown" for k, v in strides.items()})
    cid = make_case_id(
        context_id=context_id, operator_id="gdn_decode_preprocess",
        callsite="ops/gdn.py:_forward_core.decode_preprocess", phase="decode", inputs=inputs,
        logical_tokens=tokens if graph["graph_key"] else None, op_rows=rows, graph_desc=graph,
        extra={"layout_origin": origin} if info else None,
    )
    if origin == "unknown":
        missing = [*strides, *missing]
    missing.extend(_branch_gaps(profile, info, chain_kind))
    origins.update(dict.fromkeys((*static, "logical_tokens", "packed_width"), "observed"))
    origins.update(dict.fromkeys(strides, origin))
    observed = graph["graph_key"] and not missing
    return {
        "case_id": cid, "context_id": context_id, "operator_id": "gdn_decode_preprocess",
        "route_key_id": rk, "route_key": route, "phase": "decode", "packed_width": width,
        **static, **strides, **graph, "observed_logical_tokens": [],
        "padding_class": "full" if tokens == rows else "padding",
        "in_native_guard": _native_guard(profile, static, strides),
        "role": "production", "required_for_dispatch": True, "weight": 0.0,
        "source_kind": "derived" if allow_derived_layout else "observed" if observed else "unknown",
        "missing_required_fields": missing, "field_origins": origins, "occurrences": [],
    }, info


def _route_envelope(group):
    rows = group[0]["op_rows"]
    occurrences = [occ for case in group for occ in case["occurrences"]]
    reference = occurrences[0]
    reachable = reference.get("reachable_tokens")
    if reachable and any(occ.get("branch") != reference["branch"] for occ in occurrences):
        raise ValueError("同一 GDN 图键的预处理分支冲突")
    if any(occ.get("reachable_tokens") != reachable for occ in occurrences):
        raise ValueError("同一 GDN 图键的有效行调度映射冲突")
    coverage = _row_coverage(group, rows, reachable)
    observed = all(c["source_kind"] == "observed" for c in group)
    native = all(c["in_native_guard"] for c in group)
    coverage["runtime_layout_observed"] = "tested" if observed else "missing"
    coverage["native_guard"] = "tested" if native else "missing"
    return dict(envelope_closed=all(v in ("tested", "proven_unreachable") for v in coverage.values()),
                required_cases=[case["case_id"] for case in group], class_coverage=coverage)


def _row_coverage(group, rows, reachable):
    coverage = {}
    tested = {case["logical_tokens"] for case in group if case["source_kind"] == "observed"}
    if reachable:
        for n in range(1, rows + 1):
            label = f"valid_{n}_{'full' if n == rows else 'padding'}"
            coverage[label] = ("proven_unreachable" if n not in reachable
                               else "tested" if n in tested else "missing")
    else:
        coverage["dispatch_map"] = "missing"
    return coverage


def _route_reports(workloads):
    groups = {}
    missing = []
    for case in workloads:
        groups.setdefault(case["route_key_id"], []).append(case)
        if case["missing_required_fields"]:
            missing.append({
                "case_id": case["case_id"], "op_rows": case["op_rows"],
                "missing_fields": case["missing_required_fields"],
                "note": "使用 --gdn-meta 重新采集双卡布局、图选择与重放边界",
            })
    envelopes = {key: _route_envelope(group) for key, group in groups.items()}
    for key, env in envelopes.items():
        absent = [k for k, v in env["class_coverage"].items() if v == "missing" and k.startswith("valid_")]
        if absent:
            missing.append(dict(route_key_id=key, missing_classes=absent,
                                note="按有效 token 数使用 --gdn-meta 补采同一图键的双卡窗口"))
    return envelopes, missing


def _profile_windows(prof, chain_counts):
    if prof.plan.get("phase") != "decode":
        raise ValueError(f"gdn_decode_preprocess 仅支持 decode 采集，收到 {prof.name} phase={prof.plan.get('phase')!r}")
    w0, w1 = [scan_gdn_decode_rank(prof.path / prof.paths[r], r, prof.steps[r]) for r in ("0", "1")]
    if not w0 and not w1:
        raise ValueError("双卡均缺少 GDN 预处理窗口（未在对齐步中发现）")
    s0 = _pair_step_summary(w0)
    if s0 != _pair_step_summary(w1) or len(s0) != len(prof.pairs):
        raise ValueError(f"双卡 GDN 预处理窗口数量、形状或执行链不一致: {prof.name}")
    chain_counts.update(w["chain_kind"] for w in w0)
    counts = {r["logical_step"]: r["calls"] for r in prof.gdn_meta or [] if "calls" in r}
    for pair in prof.pairs:
        step = pair["logical_step"]
        step_calls = len(s0[step])
        if counts.get(step, step_calls) != step_calls:
            raise ValueError(f"GDN 捕获次数与双卡窗口调用总数冲突: {prof.name}/{step}")
        tokens = int(pair["ranks"]["0"]["anchor"]["tokens"])
        for sig, calls in sorted(Counter(s0[step]).items()):
            if not 0 < tokens <= sig[0]:
                raise ValueError(f"GDN 调度 token 数 {tokens} 与实际执行行数 {sig[0]} 不符")
            yield step, tokens, sig, calls


def _merge_case(entry, case):
    # A second profile cannot repair a missing branch in the first (or vice versa).
    if entry["source_kind"] != case["source_kind"]:
        entry["source_kind"] = "unknown"
    entry["missing_required_fields"] = sorted(
        set(entry["missing_required_fields"]) | set(case["missing_required_fields"])
    )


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
        by_case = {}
        chain_counts = Counter()
        for prof in profiles:
            for step, tokens, sig, calls in _profile_windows(prof, chain_counts):
                case, info = _decode_case(prof, step, sig, context_id, allow_derived_layout, tokens)
                entry = by_case.setdefault(case["case_id"], case)
                if entry is not case:
                    _merge_case(entry, case)
                entry.setdefault("logical_tokens", tokens)
                entry["weight"] += float(calls)
                if tokens not in entry["observed_logical_tokens"]:
                    entry["observed_logical_tokens"].append(tokens)
                    entry["observed_logical_tokens"].sort()
                entry["occurrences"].append({
                    "profile": prof.name, "inputs_sha256": prof.inputs_sha256, "logical_step": step,
                    "scheduled_tokens": tokens, "calls": calls, "rank_counts": {"0": calls, "1": calls},
                    "chain_kind": sig[-1], **info,
                })

        workloads = [by_case[k] for k in sorted(by_case)]
        route_envelopes, missing_report = _route_reports(workloads)
        observed = all(c["source_kind"] == "observed" for c in workloads)
        return ExtractionResult(
            workloads=workloads, route_envelopes=route_envelopes, missing_fields_report=missing_report,
            source_kind="derived" if allow_derived_layout else "observed" if observed else "unknown",
            diagnostics={"profiles": len(profiles), "total_business_calls": chain_counts.total(),
                         "chain_counts": dict(chain_counts)},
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
