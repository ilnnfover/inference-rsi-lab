"""Shared CPU service layer for tools.operator_lab (demo, build, run, fit, explain, audit, render)."""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any

from hub_records import canonical_sha256
from tools import subgraph_replay

from .adapters import SUBGRAPH_ADAPTER_IDS, get_adapter
from .adapters.subgraphs import PairedRmsNormAdapter, run_subgraphs
from .analysis import compare_trials, fit_experiment
from .artifacts import (
    check_version_header,
    code_digests,
    load_json,
    save_json,
    save_jsonl,
    write_manifest,
)
from .contracts import (
    BASELINE_VARIANT_ID,
    SCHEMA_VERSION,
    SCOPE,
    STATS_VERSION,
    GdnTrial,
    gdn_trial_variants,
    make_context_id,
    make_route_key,
    make_variant_id,
)
from .dispatch.audit import audit_experiment
from .dispatch.render import render_policy
from .registry import resolve as resolve_adapter
from .replay_inputs import gdn_build_digest, requires_gdn_binding
from .report import explain_case
from .rmsnorm_evidence import bind_rmsnorm, trusted_worker
from .runner import run_batch
from .sources import load_profiles

_DEMO_SPEC = (
    (1, 1, 92.0, 96.0),
    (2, 2, 99.0, 101.0),
    (3, 4, 96.0, 91.0),
    (4, 4, 93.0, 95.0),
    (5, 8, 104.0, 96.0),
    (6, 8, 96.0, 96.0),
    (7, 8, 95.0, 95.0),
    (8, 8, 90.0, 105.0),
)
_DEMO_REF_US = 100.0
_DEMO_ROUNDS = 8
_DEMO_FROZEN_WINNER_FOR_HELDOUT_FIXTURE = {
    1: "v1",
    2: BASELINE_VARIANT_ID,
    4: "v2",
    8: BASELINE_VARIANT_ID,
}


def _emit_pair_samples(
    rows_by_rank: dict[int, list[dict[str, Any]]],
    *,
    batch_id: str,
    stage: str,
    case_id: str,
    variant_id: str,
    ref_arm: str,
    alt_arm: str,
    ref_val: float,
    alt_val: float,
    rounds: int,
    seed_base: int,
) -> None:
    for pair_id in range(rounds):
        order = "AB" if pair_id % 2 == 0 else "BA"
        for rank in (0, 1):
            offset = 0.0 if rank == 0 else -1.0
            for arm_name, base_us in ((ref_arm, ref_val), (alt_arm, alt_val)):
                rows_by_rank[rank].append(
                    {
                        "batch_id": batch_id,
                        "stage": stage,
                        "case_id": case_id,
                        "variant_id": variant_id,
                        "rank": rank,
                        "pair_id": pair_id,
                        "arm": arm_name,
                        "order": order,
                        "seed": seed_base + pair_id,
                        "repeats": 1,
                        "elapsed_us": base_us + offset,
                        "hit": arm_name == "candidate",
                        "numerical_status": "ok",
                        "source_sha256": "fixture-demo-10.1",
                    }
                )


def _write_batch(batch_dir: Path, *, batch_id: str, stage: str, rows_by_rank: dict[int, list[dict[str, Any]]]) -> None:
    batch_dir.mkdir(parents=True, exist_ok=True)
    for rank in (0, 1):
        save_jsonl(batch_dir / "samples" / f"rank-{rank}.jsonl", rows_by_rank[rank])
    save_json(
        batch_dir / "cost.json",
        {
            "batch_id": batch_id,
            "stage": stage,
            "locked_s": 0.0,
            "card_minutes": 0.0,
            "model_starts": 0,
            "rank_exit_codes": {"0": 0, "1": 0},
        },
    )
    manifest = write_manifest(
        batch_dir,
        ["samples/rank-0.jsonl", "samples/rank-1.jsonl", "cost.json"],
        kind="operator_lab_batch",
    )
    manifest["batch"] = {"batch_id": batch_id, "stage": stage, "fixture_only": True}
    save_json(batch_dir / "manifest.json", manifest)


def create_demo(out_root: Path) -> dict[str, Any]:
    """Materialize the Section 10.1 deterministic CPU fixture."""
    root = out_root.resolve()
    root.mkdir(parents=True, exist_ok=True)

    context = {
        "engine_commit": "432430529560260f942b880c609c590fe2ba7752",
        "host_commit": "f18cf803c5f63625e2c71253ddaf8b0bad0bad1a",
        "model_type": "qwen3_5_moe_text",
        "hardware_tag": "Ascend910B2-fixture",
        "dtype": "bfloat16",
        "tp": 2,
        "ep": False,
        "pcp": 1,
    }
    context_id = make_context_id(context)
    v1_id = make_variant_id(
        name="v1",
        code_sha256="fixture-v1-code",
        build_id="fixture",
        abi="demo-v1",
        effective_switches={"qwen35_demo_v1": True},
        patch_sha256="fixture-v1-patch",
    )
    v2_id = make_variant_id(
        name="v2",
        code_sha256="fixture-v2-code",
        build_id="fixture",
        abi="demo-v2",
        effective_switches={"qwen35_demo_v2": True},
        patch_sha256="fixture-v2-patch",
    )
    vid_map = {"v1": v1_id, "v2": v2_id, BASELINE_VARIANT_ID: BASELINE_VARIANT_ID}

    workloads: list[dict[str, Any]] = []
    route_envelopes: dict[str, dict[str, Any]] = {}
    disc_rows: dict[int, list[dict[str, Any]]] = {0: [], 1: []}
    held_rows: dict[int, list[dict[str, Any]]] = {0: [], 1: []}

    for logical, graph_bucket, v1_us, v2_us in _DEMO_SPEC:
        case_id = f"demo-{logical}"
        rk_id, rk_payload = make_route_key(
            runtime_mode="FULL",
            graph_key=f"demo-graph-{graph_bucket}",
            static_features={"bucket": graph_bucket, "dtype": "bfloat16"},
        )
        env = route_envelopes.setdefault(rk_id, {"envelope_closed": True, "class_coverage": {}, "required_cases": []})
        env["class_coverage"][f"logical_{logical}"] = "tested"
        env["required_cases"].append(case_id)
        workloads.append(
            {
                "case_id": case_id,
                "context_id": context_id,
                "operator_id": "gdn_decode_preprocess",
                "route_key_id": rk_id,
                "route_key": rk_payload,
                "logical_tokens": logical,
                "op_rows": graph_bucket,
                "role": "production",
                "required_for_dispatch": True,
                "weight": 1.0,
                "source_kind": "synthetic",
                "field_origins": {"logical_tokens": "synthetic", "op_rows": "synthetic", "stride": "synthetic"},
            }
        )
        _emit_pair_samples(
            disc_rows, batch_id="batch-discovery", stage="discovery", case_id=case_id,
            variant_id="__aa__", ref_arm="a0", alt_arm="a1",
            ref_val=_DEMO_REF_US, alt_val=_DEMO_REF_US, rounds=_DEMO_ROUNDS, seed_base=1000 + logical * 100,
        )
        for vname, v_us in (("v1", v1_us), ("v2", v2_us)):
            _emit_pair_samples(
                disc_rows, batch_id="batch-discovery", stage="discovery", case_id=case_id,
                variant_id=vid_map[vname], ref_arm=BASELINE_VARIANT_ID, alt_arm="candidate",
                ref_val=_DEMO_REF_US, alt_val=v_us, rounds=_DEMO_ROUNDS, seed_base=2000 + logical * 100,
            )
        _emit_pair_samples(
            held_rows, batch_id="batch-heldout", stage="heldout", case_id=case_id,
            variant_id="__aa__", ref_arm="a0", alt_arm="a1",
            ref_val=_DEMO_REF_US, alt_val=_DEMO_REF_US, rounds=_DEMO_ROUNDS, seed_base=5000 + logical * 100,
        )
        frozen_name = _DEMO_FROZEN_WINNER_FOR_HELDOUT_FIXTURE[graph_bucket]
        if frozen_name == BASELINE_VARIANT_ID:
            _emit_pair_samples(
                held_rows, batch_id="batch-heldout", stage="heldout", case_id=case_id,
                variant_id=BASELINE_VARIANT_ID, ref_arm=BASELINE_VARIANT_ID, alt_arm="fallback",
                ref_val=_DEMO_REF_US, alt_val=_DEMO_REF_US, rounds=_DEMO_ROUNDS, seed_base=6000 + logical * 100,
            )
        else:
            win_us = v1_us if frozen_name == "v1" else v2_us
            _emit_pair_samples(
                held_rows, batch_id="batch-heldout", stage="heldout", case_id=case_id,
                variant_id=vid_map[frozen_name], ref_arm=BASELINE_VARIANT_ID, alt_arm="candidate",
                ref_val=_DEMO_REF_US, alt_val=win_us, rounds=_DEMO_ROUNDS, seed_base=6000 + logical * 100,
            )

    plan = {
        "scope": SCOPE,
        "schema_version": SCHEMA_VERSION,
        "stats_version": STATS_VERSION,
        "acceptance_passed": None,
        "fixture_only": True,
        "source_kind": "synthetic",
        "context_id": context_id,
        "context": context,
        "operator_id": "gdn_decode_preprocess",
        "thresholds": {"min_rounds": _DEMO_ROUNDS, "min_noise_floor": 0.01, "min_abs_saved_us": 0.0},
        "variants": [
            {"variant_id": BASELINE_VARIANT_ID, "name": "baseline"},
            {"variant_id": v1_id, "name": "v1"},
            {"variant_id": v2_id, "name": "v2"},
        ],
        "route_envelopes": route_envelopes,
        "alerts": [],
        "code_digests": code_digests(),
    }
    save_json(root / "plan.json", plan)
    save_jsonl(root / "workloads.jsonl", workloads)
    _write_batch(root / "batches" / "batch-discovery", batch_id="batch-discovery", stage="discovery", rows_by_rank=disc_rows)
    _write_batch(root / "batches" / "batch-heldout", batch_id="batch-heldout", stage="heldout", rows_by_rank=held_rows)
    return {
        "status": "created",
        "root": str(root),
        "context_id": context_id,
        "cases": len(workloads),
        "variants": {"v1": v1_id, "v2": v2_id},
        "fixture_only": True,
    }


def _patch_variants(adapter, context, patch, *, candidate_sha=None):
    if candidate_sha is not None:
        return None, None, adapter.default_variants(context, candidate_sha256=candidate_sha)
    trial = isinstance(patch, GdnTrial)
    if trial and adapter.adapter_id != "gdn_decode_preprocess":
        raise ValueError("--gdn-trial 仅用于 gdn_decode_preprocess")
    if patch is None:
        if adapter.adapter_id == "mm_allreduce":
            raise ValueError("mm_allreduce 必须通过 --patch 提供真实非空候选补丁")
        return None, None, adapter.default_variants(context, patch_sha256=None)
    path = Path(patch.patch_path if trial else patch).resolve()
    if not path.is_file():
        raise ValueError(f"候选补丁文件不存在: {path}")
    data = path.read_bytes()
    if not data.strip():
        raise ValueError(f"候选补丁文件为空: {path}")
    sha = hashlib.sha256(data).hexdigest()
    variants = (gdn_trial_variants(context["engine_commit"], sha) if trial
                else adapter.default_variants(context, patch_sha256=sha))
    return data, {"file": "candidate.patch", "sha256": sha}, variants


def _bind_build_sources(plan, workloads, loaded, is_synthetic):
    bind_gdn = requires_gdn_binding(plan, workloads)
    if is_synthetic:
        plan["replay_scripts"] = subgraph_replay.script_digests()
    if is_synthetic or bind_gdn:
        for source, profile in zip(plan["profiles"], loaded, strict=True):
            source["path"] = str(profile.path)
    if "rmsnorm" in plan:
        return {"rmsnorm_inputs_sha256": canonical_sha256({"plan": plan, "workloads": workloads})}
    return {"gdn_inputs_sha256": gdn_build_digest(plan, workloads)} if bind_gdn else {}


def _resolve_adapters(op_list, resolved_phase, step):
    adapters = []
    paired = step == "all"
    if paired and len(op_list) != 1:
        raise ValueError("--step all 仅用于独立 RMSNorm 多步配对")
    caps = ["extract", "replay", "paired_eager"] if paired else ["extract", "replay"]
    for raw_op in op_list:
        req_phase = resolved_phase if resolved_phase in ("prefill", "decode") else "both"
        resolution = resolve_adapter(
            {"operator_id": raw_op, "phase": req_phase, "required_capabilities": caps}
        )
        if resolution.status != "resolved" or resolution.adapter_id is None:
            raise ValueError(f"无法解析算子 {raw_op!r}: {','.join(resolution.reason_codes)}")
        adapter_id = resolution.adapter_id
        adapters.append(PairedRmsNormAdapter() if paired else get_adapter(adapter_id))

    if len({a.adapter_id for a in adapters}) != len(adapters):
        raise ValueError("解析后的算子适配器存在重复项")

    is_multi = len(adapters) > 1
    if is_multi and any(a.adapter_id not in SUBGRAPH_ADAPTER_IDS for a in adapters):
        raise ValueError("多算子联合 build 仅支持旧五类合成子图适配器")

    return adapters


def _check_candidate_mode(step, patch_path, candidate_path, is_synthetic):
    if step == "all":
        if patch_path is not None or candidate_path is None:
            raise ValueError("RMSNorm 多步配对需要 --candidate，不接受 --patch")
    elif not is_synthetic and candidate_path is not None:
        raise ValueError("--candidate 仅支持合成子图")


def build_experiment(
    *,
    op: str | list[str] | tuple[str, ...],
    profiles: list[Path],
    out_root: Path,
    devices: str = "0,1",
    rounds: int = 8,
    repeats: int = 1,
    warmups: int = 3,
    min_noise_floor: float = 0.01,
    min_abs_saved_us: float = 0.0,
    allow_derived_layout: bool = False,
    use_graph: bool = True,
    seed: int = 42,
    patch_path: Path | GdnTrial | None = None,
    step: int | str = 1,
    candidate_path: Path | None = None,
) -> dict[str, Any]:
    """Freeze aligned TP2 profiles without executing candidates. Step 'all' opts into RMSNorm."""
    from evidence import digest as file_digest

    op_list = [op] if isinstance(op, str) else list(op)
    if not op_list:
        raise ValueError("必须至少指定一个算子")
    if len(set(op_list)) != len(op_list):
        raise ValueError("算子列表存在重复项")

    loaded, dedup_report = load_profiles(profiles)
    ctx_sig = loaded[0].context_sig
    context = {k: v for k, v in ctx_sig.items() if k != "baseline"}
    context_id = make_context_id(context)
    profile_phases = {p.plan.get("phase") for p in loaded}
    resolved_phase = next(iter(profile_phases)) if len(profile_phases) == 1 else "both"

    adapters = _resolve_adapters(op_list, resolved_phase, step)
    is_multi = len(adapters) > 1
    is_synthetic = all(a.backend == "tp2_synthetic" for a in adapters)
    _check_candidate_mode(step, patch_path, candidate_path, is_synthetic)
    if is_synthetic and (patch_path is not None or repeats != 1 or rounds < 1 or warmups < 0):
        raise ValueError("合成子图不使用 --patch，要求 repeats=1、rounds>=1 且 warmups>=0")
    candidate_sha: str | None = None
    if candidate_path is not None:
        cp = Path(candidate_path).resolve()
        if not cp.is_file():
            raise ValueError(f"候选文件不存在: {candidate_path}")
        # Read-only SHA-256 digest only — NEVER import or execute candidate code during build.
        candidate_sha = file_digest(cp)

    primary = adapters[0]
    if is_synthetic:
        workloads: list[dict[str, Any]] = []
        route_envelopes: dict[str, dict[str, Any]] = {}
        missing_fields_report: list[dict[str, Any]] = []
        combined_legacy_cases: list[dict[str, Any]] = []
        combined_kernels: dict[str, Any] = {}
        per_adapter_diag: dict[str, Any] = {}
        for ad in adapters:
            ext = ad.extract_workloads(
                loaded,
                context_id=context_id,
                allow_derived_layout=allow_derived_layout,
                step=step,
            )
            workloads.extend(ext.workloads)
            for rk, env in ext.route_envelopes.items():
                target_env = route_envelopes.setdefault(
                    rk,
                    {
                        "envelope_closed": False,
                        "reason": "replay_only_synthetic",
                        "class_coverage": {},
                        "required_cases": [],
                    },
                )
                target_env["class_coverage"].update(env["class_coverage"])
                target_env["required_cases"] = sorted(set(target_env["required_cases"]) | set(env["required_cases"]))
            missing_fields_report.extend(ext.missing_fields_report)
            per_adapter_diag[ad.adapter_id] = ext.diagnostics
            for lp in ext.diagnostics.get("legacy_plans", []):
                combined_legacy_cases.extend(lp["cases"])
                combined_kernels.update(lp["kernels"])
        source_kind = "synthetic"
        diagnostics: dict[str, Any] = {
            "replay_only": True,
            "step": step,
            "profiles": len(loaded),
            "adapters": [a.adapter_id for a in adapters],
            "cases": combined_legacy_cases,
            "kernels": combined_kernels,
            "per_adapter": per_adapter_diag,
        }
        if candidate_sha is not None:
            diagnostics["candidate_sha256"] = candidate_sha
        variants = primary.default_variants(context, candidate_sha256=candidate_sha)
        candidate_patch_meta = None
        patch_bytes = None
        operator_id_field = primary.adapter_id if not is_multi else "subgraph_bundle"
    else:
        ext = primary.extract_workloads(
            loaded,
            context_id=context_id,
            allow_derived_layout=allow_derived_layout,
        )
        workloads = ext.workloads
        route_envelopes = ext.route_envelopes
        missing_fields_report = ext.missing_fields_report
        source_kind = ext.source_kind
        diagnostics = ext.diagnostics
        patch_bytes, candidate_patch_meta, variants = _patch_variants(
            primary,
            context,
            patch_path,
            candidate_sha=candidate_sha,
        )
        operator_id_field = primary.adapter_id

    root = out_root.resolve()
    if (root / "plan.json").exists():
        raise ValueError(f"目标实验目录已存在冻结计划 plan.json，拒绝覆盖: {root}")
    if patch_bytes is not None:
        root.mkdir(parents=True, exist_ok=True)
        (root / "candidate.patch").write_bytes(patch_bytes)

    plan = {
        "scope": SCOPE,
        "schema_version": SCHEMA_VERSION,
        "stats_version": STATS_VERSION,
        "acceptance_passed": None,
        "fixture_only": False,
        "source_kind": source_kind,
        "replay_only": bool(is_synthetic),
        "context_id": context_id,
        "context": ctx_sig,
        "operator_id": operator_id_field,
        "adapter_ids": [a.adapter_id for a in adapters],
        "adapter_version": primary.adapter_version,
        "backend": primary.backend,
        "devices": devices,
        "seed": int(seed),
        "use_graph": bool(use_graph),
        "allow_derived_layout": bool(allow_derived_layout),
        "candidate_patch": candidate_patch_meta,
        "candidate_sha256": candidate_sha,
        "step": int(step) if is_synthetic else None,
        "profiles": [
            {"name": p.name, "inputs_sha256": p.inputs_sha256, "sources": p.files}
            for p in loaded
        ],
        "dedup_report": dedup_report,
        "thresholds": {
            "min_rounds": int(rounds),
            "warmups": int(warmups),
            "repeats": int(repeats),
            "min_noise_floor": float(min_noise_floor),
            "min_abs_saved_us": float(min_abs_saved_us),
        },
        "variants": variants,
        "route_envelopes": route_envelopes,
        "alerts": [],
        "code_digests": code_digests(),
    }
    if step == "all":
        bind_rmsnorm(plan, diagnostics["identity"], steps=len(workloads))
        diagnostics["candidate_sha256"] = candidate_sha
    receipt = _bind_build_sources(plan, workloads, loaded, is_synthetic or step == "all")
    save_json(root / "plan.json", plan)
    save_jsonl(root / "workloads.jsonl", workloads)
    save_json(
        root / "build_report.json",
        {
            "scope": SCOPE,
            "schema_version": SCHEMA_VERSION,
            "adapter_id": operator_id_field,
            "adapter_ids": [a.adapter_id for a in adapters],
            "source_kind": source_kind,
            "replay_only": bool(is_synthetic),
            "dedup_report": dedup_report,
            "missing_fields_report": missing_fields_report,
            "diagnostics": diagnostics,
            **receipt,
        },
    )
    if is_synthetic or step == "all":
        files = ["plan.json", "workloads.jsonl"]
        if step == "all":
            files.append("build_report.json")
        write_manifest(root, files, kind="operator_lab_subgraphs")
    return {
        "status": "built",
        "root": str(root),
        "adapter_id": operator_id_field,
        "adapter_ids": [a.adapter_id for a in adapters],
        "context_id": context_id,
        "source_kind": source_kind,
        "replay_only": bool(is_synthetic),
        "profiles_loaded": len(loaded),
        "duplicates_skipped": len(dedup_report),
        "cases": len(workloads),
        "missing_fields_cases": len(missing_fields_report),
        "diagnostics": diagnostics,
    }


def run_experiment(
    root: Path,
    *,
    devices: str | None = None,
    stage: str = "discovery",
    execute: bool = False,
    timeout_s: float = 240.0,
    engine_override: Path | None = None,
    candidate_path: Path | None = None,
) -> dict[str, Any]:
    plan = load_json(root / "plan.json")
    check_version_header(plan)
    if devices is None:
        devices = plan["devices"]
    elif devices != plan["devices"]:
        raise ValueError("回放设备与冻结计划不一致，请在新目录重新构建")
    if plan.get("backend") == "tp2_synthetic":
        if stage != "discovery" or engine_override is not None:
            raise ValueError("合成子图仅支持独立回放，不接受留出阶段或覆盖引擎")
        return run_subgraphs(
            root.resolve(), plan, devices=devices, execute=execute,
            timeout_s=timeout_s, candidate_path=candidate_path,
        )
    worker = None
    if plan["operator_id"] == "rmsnorm":
        worker = trusted_worker(plan, candidate_path, execute=execute)
    elif candidate_path is not None:
        raise ValueError("--candidate 仅支持合成子图或 RMSNorm 配对")
    return run_batch(
        root,
        devices=devices,
        stage=stage,
        execute=execute,
        timeout_s=timeout_s,
        engine_override=engine_override,
        worker_override=worker,
    )


__all__ = [
    "audit_experiment",
    "build_experiment",
    "compare_trials",
    "create_demo",
    "explain_case",
    "fit_experiment",
    "render_policy",
    "run_experiment",
]
