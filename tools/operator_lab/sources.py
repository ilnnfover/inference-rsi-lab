"""Shared profile validation, multi-profile loading, and deduplication (A1)."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import alignment
import profile_reuse
from evidence import digest, validate_files
from hub_records import canonical_sha256
from profile_reuse import GDN_CONTEXT_FILES


@dataclass(frozen=True)
class LoadedProfile:
    path: Path
    name: str
    inputs_sha256: str
    files: dict[str, str]
    paths: dict[str, str]
    plan: dict[str, Any]
    graph: dict[str, Any]
    steps: dict[str, dict[str, Any]]
    pairs: list[dict[str, Any]]
    context_sig: dict[str, Any]
    gdn_meta: list[dict[str, Any]] | None = None


@dataclass(frozen=True)
class ExtractionResult:
    workloads: list[dict[str, Any]]
    route_envelopes: dict[str, dict[str, Any]]
    missing_fields_report: list[dict[str, Any]]
    source_kind: str  # "observed" | "derived" | "unknown"
    diagnostics: dict[str, Any]


def _rank_paths(manifest):
    paths: dict[str, str] = {}
    for name in manifest:
        if name.endswith("/kernel_details.csv"):
            match = re.search(r"_tp([01])_.*_rank([01])_", name)
            if not match or match[1] != match[2] or match[1] in paths:
                raise ValueError("无法唯一确定 TP2 采集来源")
            paths[match[1]] = name
    if paths.keys() != {"0", "1"}:
        raise ValueError("缺少两卡 kernel_details.csv，请转整机验证")
    return paths


def _metadata(profile, manifest, plan, pairs):
    if plan.get("gdn_meta") is True:
        return profile_reuse.load_gdn_meta(profile, manifest, pairs)
    if any(name in manifest for name in profile_reuse.GDN_FILES):
        raise ValueError("GDN 元数据与采集计划不符")
    return None


def _gdn_sources(manifest):
    if not any(name in manifest for name in profile_reuse.GDN_FILES):
        return {}
    names = (*profile_reuse.GDN_FILES, *GDN_CONTEXT_FILES)
    return {name: manifest[name] for name in names if name in manifest}


def profile_inputs(profile: Path) -> tuple[dict, dict, dict, dict, dict, list]:
    """Validate and load one TP2 aligned profile directory.

    Preserves the exact contract and error messages originally in operator_replay.py.
    """
    profile = Path(profile)
    manifest_sha = digest(profile / "inputs.json")
    manifest = json.loads((profile / "inputs.json").read_text())
    paths = _rank_paths(manifest)
    files = {k: manifest[k] for k in ("plan.json", "alignment.json", *paths.values())}
    if "profile.graph.json" in manifest:
        files["profile.graph.json"] = manifest["profile.graph.json"]
    files.update(_gdn_sources(manifest))
    files["inputs.json"] = manifest_sha
    validate_files(profile, files)
    plan = json.loads((profile / "plan.json").read_text())
    aligned = json.loads((profile / "alignment.json").read_text())
    graph = (
        json.loads((profile / "profile.graph.json").read_text())
        if "profile.graph.json" in files
        else plan["engine"]["compilation_config"]
    )
    sizes = graph.get("cudagraph_capture_sizes")
    if not isinstance(sizes, list) or not sizes or any(type(s) is not int or s <= 0 for s in sizes):
        raise ValueError("缺少有效的采集图档位，需重新采集")
    pairs = aligned["pairs"]
    if (
        aligned["status"] != "anchored"
        or not pairs
        or aligned["matched_steps"] != len(pairs)
        or aligned["excluded"]
        or any(aligned["unmatched"].values())
    ):
        raise ValueError("双卡采集窗口缺失或未对齐，请转整机验证")
    steps = {r: {pair["ranks"][r]["step"]: pair["ranks"][r]["anchor"] for pair in pairs} for r in paths}
    alignment.validate_capture(plan, steps)
    for pair in pairs:
        a, b = (dict(pair["ranks"][r]["anchor"]) for r in ("0", "1"))
        for anchor in (a, b):
            for field in ("start_us", "end_us"):
                anchor.pop(field, None)
        if (
            a != b
            or a["logical_step"] != pair["logical_step"]
            or not a["request_hash"]
            or a["graph"] != graph["cudagraph_mode"]
        ):
            raise ValueError("双卡调度上下文不一致")
    return files, paths, plan, graph, steps, pairs


def extract_context_signature(plan: dict[str, Any]) -> dict[str, Any]:
    env = plan.get("environment") or {}
    eng = plan.get("engine") or {}
    node_info = plan.get("node") or {}
    return {
        "engine_commit": env.get("commit") or "",
        "host_commit": env.get("host_commit") or "",
        "model_type": eng.get("model_type") or "qwen3_5_moe_text",
        "hardware_tag": node_info.get("hardware_tag") or "unknown",
        "dtype": eng.get("dtype") or "",
        "tp": eng.get("tensor_parallel_size"),
        "ep": bool(eng.get("enable_expert_parallel", False)),
        "pcp": int(eng.get("prefill_context_parallel_size", 1)),
        "baseline": plan.get("baseline") or {},
    }


def load_profiles(profile_paths: list[Path]) -> tuple[list[LoadedProfile], list[dict[str, Any]]]:
    """Load, deduplicate, and context-verify multiple TP2 aligned profiles.

    Duplicate paths, symlink aliases, and reused identical profiles are counted once.
    Cross-commit, cross-hardware, or cross-baseline mixes raise ValueError.
    Dynamic M1/M2 profiles are rejected as paired B1 sources.
    """
    if not profile_paths:
        raise ValueError("至少需要一个 --profile 目录")
    loaded: list[LoadedProfile] = []
    dedup_report: list[dict[str, Any]] = []
    seen_ids: dict[str, str] = {}
    base_ctx: dict[str, Any] | None = None

    for raw_path in profile_paths:
        resolved = Path(raw_path).resolve()
        if not resolved.is_dir():
            raise ValueError(f"采集目录不存在: {raw_path}")
        files, paths, plan, graph, steps, pairs = profile_inputs(resolved)
        if plan.get("dynamic") or plan.get("workload_kind") == "dynamic" or plan.get("mode") not in ("live",):
            raise ValueError(f"动态或非固定采集不能作为配对回放源: {raw_path}")
        meta = _metadata(resolved, files, plan, pairs)
        inputs_sha = files["inputs.json"]
        identity = canonical_sha256({"inputs_sha256": inputs_sha, "files": files})
        if identity in seen_ids:
            dedup_report.append(
                {
                    "profile": str(raw_path),
                    "resolved": str(resolved),
                    "duplicate_of": seen_ids[identity],
                    "reason": "identical_inputs_digest",
                }
            )
            continue
        ctx_sig = extract_context_signature(plan)
        if base_ctx is None:
            base_ctx = ctx_sig
        elif ctx_sig != base_ctx:
            raise ValueError(
                f"跨上下文采集不可拼接配对数据: {resolved.name} ({ctx_sig}) != {loaded[0].name} ({base_ctx})"
            )
        seen_ids[identity] = str(resolved)
        loaded.append(
            LoadedProfile(
                path=resolved,
                name=resolved.name,
                inputs_sha256=inputs_sha,
                files=files,
                paths=paths,
                plan=plan,
                graph=graph,
                steps=steps,
                pairs=pairs,
                context_sig=ctx_sig,
                gdn_meta=meta,
            )
        )
    return loaded, dedup_report
