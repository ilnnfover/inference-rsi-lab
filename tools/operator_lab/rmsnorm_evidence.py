"""RMSNorm plan, worker and per-output evidence checks. Never import a candidate here."""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass
from pathlib import Path

from evidence import digest, validate_files

from .artifacts import load_json, verify_manifest
from .contracts import is_finite_number, is_positive_finite, is_positive_int
from .workers.rmsnorm_worker import REFERENCE, TOLERANCES


@dataclass(frozen=True)
class RmsNormWorker:
    """A trusted, explicitly supplied file. Disk plans alone cannot authorize execution."""

    candidate: bytes


def field_origins(sig: dict) -> dict[str, str]:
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


def bind_rmsnorm(plan: dict, identity: dict, *, steps: int) -> None:
    """Freeze eager-only RMSNorm metadata before writing a new experiment."""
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


def _verify_plan(root, plan):
    files = verify_manifest(root)["files"]
    if not {"plan.json", "workloads.jsonl"} <= files.keys():
        raise ValueError("RMSNorm 根清单缺少计划或工作负载")
    if (
        plan["backend"] != "tp2_independent"
        or plan["adapter_version"] != "2.0"
        or plan["source_kind"] != "derived"
        or plan["rmsnorm"]["activations"] != "synthetic"
        or plan["candidate_sha256"] != plan["variants"][1]["candidate_sha256"]
        or plan["variants"][0]["reference_sha256"] != plan["replay_scripts"][REFERENCE.name]
        or plan["variants"][0]["epsilon"] != 1e-6
        or plan["use_graph"] is not False
        or plan["variants"][0]["atol"] != list(TOLERANCES)
        or plan["variants"][0]["rtol"] != list(TOLERANCES)
    ):
        raise ValueError("RMSNorm 版本、来源或候选绑定不符")


def _original_source(source, identity):
    path = Path(source["path"])
    files = source["sources"]
    validate_files(path, files)
    manifest = load_json(path / "inputs.json")
    kernels = [name for name in manifest if name.endswith("/kernel_details.csv")]
    if (
        len(kernels) != 2
        or files.get("inputs.json") != source["inputs_sha256"]
        or any(
            files.get(name) != manifest[name] for name in ("plan.json", "alignment.json", *kernels)
        )
    ):
        raise ValueError("RMSNorm 来源摘要不一致")
    env = load_json(path / "plan.json")["environment"]
    native = {k: v for k, v in env["runtime"]["extensions"].items() if k.endswith(".so")}
    if (
        identity["native"] != native
        or identity["model_config_sha256"] != env["model_files"]["config.json"]
    ):
        raise ValueError("RMSNorm 权重配置或原生扩展与采集不符")
    return source["inputs_sha256"]


def verify_inputs(root: Path, plan: dict, workloads: list[dict]) -> None:
    """Reject missing original sources, relabeled activations, or changed plan bytes."""
    _verify_plan(root, plan)
    sources = {_original_source(source, plan["rmsnorm"]) for source in plan["profiles"]}
    for case in workloads:
        (occurrence,) = case["occurrences"]
        if (
            occurrence["inputs_sha256"] not in sources
            or case["field_origins"] != field_origins(case["layout"])
            or case["source_kind"] != "derived"
            or plan["route_envelopes"][case["route_key_id"]]["envelope_closed"] is not False
        ):
            raise ValueError("RMSNorm 工作负载缺少真实采集绑定或错误声明了实值与图来源")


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
        files.get("candidate.py") != batch["variants"][1]["candidate_sha256"]
        or "cost.json" not in files
    ):
        raise ValueError("RMSNorm 批次缺少候选或成本绑定")
    cost = load_json(folder / "cost.json")
    if (
        cost["status"] != "completed"
        or cost["rank_exit_codes"] != {"0": 0, "1": 0}
        or not is_positive_finite(cost["locked_s"])
        or cost["card_minutes"] != cost["locked_s"] / 30
    ):
        raise ValueError("RMSNorm 双卡批次未完成")


def verify_samples(folder: Path, files: dict, batch: dict, samples: list[dict]) -> None:
    """Require candidate identity, successful dual-rank completion and per-arm error evidence."""
    _check_completion(folder, files, batch)
    cases = {case["case_id"]: (i, case) for i, case in enumerate(batch["workloads"])}
    for row in samples:
        index, case = cases[row["case_id"]]
        _errors(row, "max_abs_error")
        passed = max(_errors(row, "max_scaled_error")) <= 1
        if (
            row.get("numerical_status") != ("ok" if passed else "failed")
            or row.get("hit") is not (row["arm"] == "candidate")
            or row.get("source_sha256") != case["occurrences"][0]["inputs_sha256"]
            or type(row["seed"]) is not int
            or row["seed"] != batch["seed"] + index * batch["rounds"] + row["pair_id"]
            or not is_positive_finite(row["elapsed_us"])
        ):
            raise ValueError("RMSNorm 样本与数值、命中、来源或配对计划不一致")
