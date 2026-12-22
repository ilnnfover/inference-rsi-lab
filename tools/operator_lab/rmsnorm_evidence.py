"""RMSNorm plan, worker and per-output evidence checks. Never import a candidate here."""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass
from pathlib import Path

from evidence import digest, validate_files
from hub_records import canonical_sha256

from .artifacts import load_json, verify_manifest
from .contracts import (
    STATS_VERSION,
    is_finite_number,
    is_positive_finite,
    is_positive_int,
    make_context_id,
    subgraph_variants,
)
from .rmsnorm_workloads import CALLSITE, extract_rmsnorm
from .sources import LoadedProfile
from .workers.rmsnorm_worker import REFERENCE, TOLERANCES


@dataclass(frozen=True)
class RmsNormWorker:
    """A trusted, explicitly supplied file. Disk plans alone cannot authorize execution."""

    candidate: bytes


def bind_rmsnorm(plan: dict, identity: dict, *, steps: int) -> None:
    """Freeze eager-only RMSNorm metadata before writing a new experiment."""
    _check_parameters(plan)
    thresholds = plan["thresholds"]
    rounds = thresholds["min_rounds"]
    if (
        plan["use_graph"]
        or plan["allow_derived_layout"]
        or plan["candidate_patch"]
        or thresholds["repeats"] != 1
        or thresholds["warmups"] < 0
        or not is_positive_int(rounds)
        or rounds % 2
    ):
        raise ValueError("RMSNorm 需 --no-graph、偶数轮次和 repeats=1，不接受补丁或图推导")
    if rounds * steps > 10000:
        raise ValueError("RMSNorm 单阶段采样超出留出种子偏移范围")
    if not re.fullmatch("[0-9a-f]{64}", identity.get("model_config_sha256") or ""):
        raise ValueError("RMSNorm 缺少模型配置摘要")
    if not any(name.startswith("vllm_ascend_C.") for name in identity["native"]):
        raise ValueError("RMSNorm 缺少采集时的原生扩展摘要")
    plan["step"] = "all"
    plan["rmsnorm"] = {**identity, "activations": "synthetic", "mode": "eager"}
    plan["variants"][0].update(
        name="npu_add_rms_norm",
        reference_sha256=digest(REFERENCE),
        epsilon=1e-6,
        atol=list(TOLERANCES),
        rtol=list(TOLERANCES),
    )


def trusted_worker(
    plan: dict,
    candidate_path: Path | None,
    *,
    execute: bool,
) -> RmsNormWorker | None:
    """Read trusted bytes on explicit request. Never use an archive path as executable code."""
    if candidate_path is None:
        if execute:
            raise ValueError("执行 RMSNorm 多步配对需显式提供 --candidate")
        return None
    data = candidate_path.read_bytes()
    if not data.strip() or hashlib.sha256(data).hexdigest() != plan["candidate_sha256"]:
        raise ValueError("RMSNorm 候选摘要不符")
    return RmsNormWorker(data)


def _rms_name(value):
    return isinstance(value, str) and value.strip().casefold() == "rmsnorm"


def _rms_case(case):
    legacy = case.get("legacy_case") or {}
    return (
        _rms_name(case.get("operator_id"))
        or _rms_name(legacy.get("op"))
        or legacy.get("kernel") == "AddRmsNormBias"
        or case.get("callsite") == CALLSITE
    )


def requires_rmsnorm_binding(plan: dict, workloads: list[dict]) -> bool:
    """Recognize conflicting identity clues even if an operator label has been replaced."""
    return (
        "rmsnorm" in plan
        or _rms_name(plan.get("operator_id"))
        or any(_rms_name(name) for name in plan.get("adapter_ids") or [])
        or any(
            v.get("name") in ("npu_add_rms_norm", "rmsnorm_candidate")
            for v in plan.get("variants") or []
        )
        or any(_rms_case(case) for case in workloads)
    )


def _check_receipt(root, plan, workloads, extracted):
    files = verify_manifest(root)["files"]
    if not {"plan.json", "workloads.jsonl", "build_report.json"} <= files.keys():
        raise ValueError("RMSNorm 根清单缺少计划或工作负载")
    path = root / "build_report.json"
    if path.is_symlink() or not path.is_file():
        raise ValueError("RMSNorm 缺少多步构建回执")
    report = load_json(path)
    expected = canonical_sha256({"plan": plan, "workloads": workloads})
    diagnostics = dict(extracted.diagnostics, candidate_sha256=plan["candidate_sha256"])
    if (
        report.get("rmsnorm_inputs_sha256") != expected
        or report.get("adapter_id") != "rmsnorm"
        or report.get("adapter_ids") != ["rmsnorm"]
        or report.get("replay_only") is not False
        or report.get("source_kind") != "derived"
        or report.get("diagnostics") != diagnostics
    ):
        raise ValueError("RMSNorm 构建回执与原采集或计划不一致")


def _check_parameters(plan):
    thresholds = plan["thresholds"]
    if (
        type(plan["seed"]) is not int
        or type(thresholds["warmups"]) is not int
        or thresholds["warmups"] < 0
        or not is_positive_int(thresholds["repeats"])
        or thresholds["repeats"] != 1
        or not all(
            is_finite_number(thresholds[k]) and thresholds[k] >= 0
            for k in ("min_noise_floor", "min_abs_saved_us")
        )
        or not re.fullmatch("[0-9a-f]{64}", plan.get("candidate_sha256") or "")
    ):
        raise ValueError("RMSNorm 采样参数或候选摘要无效")


def _rebuild_plan(plan, loaded):
    context = loaded[0].context_sig
    context_id = make_context_id({k: v for k, v in context.items() if k != "baseline"})
    extracted = extract_rmsnorm(loaded, context_id=context_id)
    expected = dict(
        plan,
        context=context,
        context_id=context_id,
        operator_id="rmsnorm",
        adapter_ids=["rmsnorm"],
        adapter_version="2.0",
        backend="tp2_independent",
        fixture_only=False,
        replay_only=False,
        stats_version=STATS_VERSION,
        acceptance_passed=None,
        alerts=[],
        source_kind=extracted.source_kind,
        route_envelopes=extracted.route_envelopes,
        use_graph=False,
        allow_derived_layout=False,
        candidate_patch=None,
        variants=subgraph_variants("rmsnorm", context, candidate_sha256=plan["candidate_sha256"]),
    )
    bind_rmsnorm(expected, extracted.diagnostics["identity"], steps=len(extracted.workloads))
    return expected, extracted


def verify_inputs(
    root: Path, plan: dict, workloads: list[dict], loaded: list[LoadedProfile]
) -> None:
    """Rebuild every case and variant on CPU and check the original build receipt."""
    expected, extracted = _rebuild_plan(plan, loaded)
    if (
        canonical_sha256(plan) != canonical_sha256(expected)
        or canonical_sha256(workloads) != canonical_sha256(extracted.workloads)
        or plan["replay_scripts"][REFERENCE.name] != digest(REFERENCE)
        or plan["code_digests"]["workers/rmsnorm_worker.py"] != digest(
            Path(__file__).parent / "workers/rmsnorm_worker.py"
        )
    ):
        raise ValueError("RMSNorm 计划、候选、逐步工作负载或图声明与原件不符")
    _check_receipt(root, plan, workloads, extracted)


def check_runtime(plan: dict, *, engine: Path, worker: Path, model: Path) -> None:
    """Match the actual worker, legacy reference, model and native files before launch."""
    identity = plan["rmsnorm"]
    if digest(worker) != plan["code_digests"]["workers/rmsnorm_worker.py"]:
        raise ValueError("RMSNorm worker 与构建版本不符")
    if digest(REFERENCE) != plan["variants"][0]["reference_sha256"]:
        raise ValueError("RMSNorm 参考实现与构建版本不符")
    validate_files(model, {"config.json": identity["model_config_sha256"]})
    validate_files(engine / "vllm_ascend", identity["native"])


def _errors(row, field):
    values = row.get(field)
    if (
        not isinstance(values, list)
        or len(values) != 3
        or not all(is_finite_number(value) and value >= 0 for value in values)
    ):
        raise ValueError(f"RMSNorm 三输出误差缺失或无效: {field}")
    return values


def _check_completion(folder, files, batch):
    if (
        batch["adapter_id"] != "rmsnorm"
        or batch["source_kind"] != "derived"
        or files.get("candidate.py") != batch["variants"][1]["candidate_sha256"]
        or "cost.json" not in files
    ):
        raise ValueError("RMSNorm 批次缺少候选或成本绑定")
    cost = load_json(folder / "cost.json")
    _check_cost(cost, batch)


def _check_cost(cost, batch):
    if (
        cost["status"] != "completed"
        or cost.get("batch_id") != batch["batch_id"]
        or cost.get("stage") != batch["stage"]
        or type(cost.get("model_starts")) is not int
        or cost["model_starts"] != 0
        or cost["rank_exit_codes"] != {"0": 0, "1": 0}
        or any(type(code) is not int for code in cost["rank_exit_codes"].values())
        or not is_positive_finite(cost["locked_s"])
        or not is_positive_finite(cost["card_minutes"])
        or cost["card_minutes"] != cost["locked_s"] / 30
    ):
        raise ValueError("RMSNorm 双卡批次未完成")


def _numerical_status(row):
    absolute = _errors(row, "max_abs_error")
    scaled = _errors(row, "max_scaled_error")
    reference = _errors(row, "reference_max_abs")
    for err, ratio, peak, tol in zip(absolute, scaled, reference, TOLERANCES, strict=True):
        # The maxima may come from different elements. A roundoff allowance on the
        # bounds does not affect the original pass criterion, max(scaled) <= 1.
        lower = err / (tol + peak * tol)
        upper = err / tol
        if (err == 0) != (ratio == 0) or not lower * (1 - 1e-6) <= ratio <= upper * (1 + 1e-6):
            raise ValueError("RMSNorm 绝对误差与归一化误差矛盾")
    return "ok" if max(scaled) <= 1 else "failed"


def _check_runtime_samples(batch, samples):
    versions = set()
    for row in samples:
        runtime = row.get("rmsnorm_runtime") or {}
        if (
            type(runtime.get("device")) is not int
            or runtime["device"] != row["rank"]
            or runtime.get("visible_devices") != batch["devices"]
            or not all(
                isinstance(runtime.get(k), str) and runtime[k] for k in ("torch", "torch_npu")
            )
        ):
            raise ValueError("RMSNorm 缺少匹配的逐卡运行环境")
        versions.add((runtime["torch"], runtime["torch_npu"]))
    if len(versions) != 1:
        raise ValueError("RMSNorm 双卡运行版本不一致")


def verify_samples(folder: Path, files: dict, batch: dict, samples: list[dict]) -> None:
    """Require candidate identity, successful dual-rank completion and per-arm error evidence."""
    _check_completion(folder, files, batch)
    _check_runtime_samples(batch, samples)
    cases = {case["case_id"]: (i, case) for i, case in enumerate(batch["workloads"])}
    for row in samples:
        index, case = cases[row["case_id"]]
        if (
            row.get("numerical_status") != _numerical_status(row)
            or row.get("hit") is not (row["arm"] == "candidate")
            or row.get("source_sha256") != case["occurrences"][0]["inputs_sha256"]
            or type(row["seed"]) is not int
            or row["seed"] != batch["seed"] + index * batch["rounds"] + row["pair_id"]
            or not is_positive_finite(row["elapsed_us"])
        ):
            raise ValueError("RMSNorm 样本与数值、命中、来源或配对计划不一致")
