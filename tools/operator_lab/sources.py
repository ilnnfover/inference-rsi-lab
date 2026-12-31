"""Shared profile validation, multi-profile loading, and deduplication (A1)."""

from __future__ import annotations

import csv
import re
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any, TextIO

import lab
from rsi_lab.core import alignment, profile_reuse
from rsi_lab.core.evidence import digest, validate_files
from rsi_lab.core.workload import canonical_sha256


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


def kernel_rows(stream: TextIO, rank: str, plan: dict | None) -> Iterator[dict[str, str]]:
    """The profiler reports the logical device selected by ASCEND_RT_VISIBLE_DEVICES."""
    # Legacy captures without a device order only support their original rank == device.
    plan = plan or {}
    order = plan.get("devices", "0,1")
    if rank not in ("0", "1") or not isinstance(order, str):
        raise ValueError("TP2 采集卡号无效")
    devices = lab._parse_tp2_devices(order)
    mapping = plan.get("environment", {}).get("runtime", {}).get("logical_to_physical")
    if mapping is not None:
        physical = [mapping.get(d) for d in devices]
        if not all(isinstance(d, str) and d.isdecimal() for d in physical) or len(set(physical)) != 2:
            raise ValueError("TP2 采集卡号与物理映射不符")
    expected = devices[int(rank)]
    reader = csv.DictReader(stream)
    if (reader.fieldnames or []).count("Device_id") != 1:
        raise ValueError("采集缺少唯一的 Device_id 列")
    for row in reader:
        if row.get("Device_id") != expected:
            raise ValueError(f"TP2 rank {rank} 第 {reader.line_num} 行 Device_id 与采集逻辑卡 {expected} 不符")
        yield row


def capture_plan(profile: Path, files: dict[str, str]) -> dict:
    """Read a manifest-validated plan and cross-check the recorded launch if available."""
    plan = lab.read(profile / "plan.json")
    if "profile.command.json" in files:
        command = lab.read(profile / "profile.command.json")
        if command.get("exit_code") != 0 or not plan.get("devices") or command.get("devices") != plan["devices"]:
            raise ValueError("TP2 采集启动记录与计划设备顺序不一致")
    return plan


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


def profile_inputs(profile: Path) -> tuple[dict, dict, dict, dict, dict, list]:
    """Validate and load one TP2 aligned profile directory.

    Preserves the exact contract and error messages originally in operator_replay.py.
    """
    profile = Path(profile)
    manifest_sha = digest(profile / "inputs.json")
    manifest = lab.read(profile / "inputs.json")
    paths = _rank_paths(manifest)
    files = {k: manifest[k] for k in ("plan.json", "alignment.json", *paths.values())}
    for name in ("profile.graph.json", "profile.command.json"):
        if name in manifest:
            files[name] = manifest[name]
    files.update({name: manifest[name] for name in profile_reuse.GDN_FILES if name in manifest})
    files["inputs.json"] = manifest_sha
    validate_files(profile, files)
    plan = capture_plan(profile, files)
    aligned = lab.read(profile / "alignment.json")
    graph = (
        lab.read(profile / "profile.graph.json")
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
