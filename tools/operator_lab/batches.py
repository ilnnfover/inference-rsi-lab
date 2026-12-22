"""Inputs and sample coverage shared by TP2 execution and offline replay."""

from __future__ import annotations

from itertools import product
from pathlib import Path
from typing import Any

from hub_records import canonical_sha256

from .artifacts import load_json
from .contracts import BASELINE_VARIANT_ID, is_positive_int, sample_key
from .rmsnorm_evidence import requires_rmsnorm_binding, verify_samples


def batch_inputs(plan: dict[str, Any], workloads: list[dict[str, Any]], stage: str) -> dict[str, Any]:
    """The plan digest covers even fields that are not passed through to workers."""
    thresholds = plan["thresholds"]
    if not workloads:
        raise ValueError("批次缺少工作负载")
    if not is_positive_int(thresholds["min_rounds"]) or not is_positive_int(thresholds["repeats"]):
        raise ValueError("rounds 和 repeats 必须为正整数")
    return {
        "scope": plan["scope"],
        "schema_version": plan["schema_version"],
        "plan_sha256": canonical_sha256(plan),
        "stage": stage,
        "adapter_id": plan["operator_id"],
        "context_id": plan["context_id"],
        "fixture_only": plan["fixture_only"],
        "source_kind": plan["source_kind"],
        "devices": plan["devices"],
        "seed": plan["seed"] + (10000 if stage == "heldout" else 0),
        "warmups": thresholds["warmups"],
        "rounds": thresholds["min_rounds"],
        "repeats": thresholds["repeats"],
        "use_graph": plan["use_graph"],
        "variants": plan["variants"],
        "workloads": workloads,
    }


def selected_variants(selection: dict[str, Any]) -> dict[str, str]:
    return {rk: dec["frozen_winner"] for rk, dec in selection["decisions"].items()}


def _verify_coverage(batch: dict[str, Any], samples: list[dict[str, Any]]) -> None:
    """Require all planned arms. A complete failed numerical result remains evidence."""
    remaining = {sample_key(s) for s in samples}
    candidates = [
        v["variant_id"] for v in batch["variants"] if v["variant_id"] not in (BASELINE_VARIANT_ID, "__aa__")
    ]
    if not candidates:
        raise ValueError("批次缺少候选实现")
    selected = batch["selected_variants_only"]
    for workload in batch["workloads"]:
        targets = candidates if selected is None else [selected[workload["route_key_id"]]]
        arms = {"__aa__": ("a0", "a1")}
        for vid in targets:
            arms[vid] = ("baseline", "fallback" if vid == BASELINE_VARIANT_ID else "candidate")
        for vid, pair in arms.items():
            for rank, pid, arm in product((0, 1), range(batch["rounds"]), pair):
                key = (batch["batch_id"], batch["stage"], workload["case_id"], vid, rank, pid, arm)
                if key not in remaining:
                    raise ValueError(f"批次缺少计划中的配对样本: {key}")
                remaining.remove(key)
    if remaining:
        raise ValueError(f"批次存在计划外样本: {min(remaining)}")
    for row in samples:
        order = "AB" if row["pair_id"] % 2 == 0 else "BA"
        if row["order"] != order or row["repeats"] != batch["repeats"]:
            raise ValueError(f"样本顺序或重复次数与批次计划不符: {sample_key(row)}")


def verify_batch_inputs(
    folder: Path,
    manifest: dict[str, Any],
    samples: list[dict[str, Any]],
    plan: dict[str, Any],
    workloads: list[dict[str, Any]],
) -> None:
    meta = manifest["batch"]
    if "batch_plan.json" not in manifest["files"]:
        if "backend" not in plan and not (folder / "batch_plan.json").exists():
            # S1 demo batches are written directly, without an execution backend.
            return
        raise ValueError("批次清单缺少 batch_plan.json")
    batch = load_json(folder / "batch_plan.json")
    if not batch.get("plan_sha256"):
        raise ValueError(
            f"批次 {folder.name} 缺少 plan_sha256，无法核实原始计划，请在新目录重新构建并执行回放"
        )
    expected = batch_inputs(plan, workloads, meta["stage"])
    expected["batch_id"] = folder.name
    if meta["batch_id"] != folder.name or meta["fixture_only"] != plan["fixture_only"]:
        raise ValueError("批次清单与目录或计划不一致")
    if meta["stage"] == "heldout":
        selection = load_json(folder.parent.parent / "selection.json")
        expected["selected_variants_only"] = selected_variants(selection)
    else:
        expected["selected_variants_only"] = None
    for field, value in expected.items():
        if field not in batch or batch[field] != value:
            raise ValueError(f"批次计划与冻结计划或工作负载不一致: {folder.name}/{field}")
    _verify_coverage(batch, samples)
    if (
        requires_rmsnorm_binding(plan, workloads)
        or "candidate.py" in manifest["files"]
        or any("rmsnorm_runtime" in row for row in samples)
    ):
        verify_samples(folder, manifest["files"], batch, samples)
