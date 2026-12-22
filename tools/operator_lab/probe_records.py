"""补测调度与导出共用的本地批次完整性检查。"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

from evidence import digest
from hub_records import canonical_sha256

from .artifacts import check_version_header, load_json, save_json, verify_manifest
from .contracts import SCHEMA_VERSION, SCOPE, is_finite_number

_INDEX = "probe-attempts.json"


@dataclass(frozen=True)
class ProbeLaunch:
    """由持有父实验锁的 probe 传入，限定单轮计划、运行环境和剩余双卡秒数。"""

    plan_sha256: str
    workloads_sha256: str
    environment: dict[str, Any]
    remaining_s: float


def _index(root):
    path = root / _INDEX
    if path.is_symlink():
        raise ValueError("补测索引不允许符号链接")
    if not path.exists():
        return {}
    index = load_json(path)
    check_version_header(index)
    return index["attempts"]


def record_attempt(attempt: Path) -> None:
    """占卡前在父实验登记不可重复的批次身份，缺失原件时禁止重启。调用方持有父锁。"""
    child = attempt.parent.parent
    root = child.parent.parent
    key = f"{child.name}/{attempt.name}"
    attempts = _index(root)
    if key in attempts:
        raise ValueError("补测批次已登记")
    attempts[key] = digest(attempt / "batch_plan.json")
    save_json(root / _INDEX, dict(scope=SCOPE, schema_version=SCHEMA_VERSION, attempts=attempts))


def card_minutes(cost: dict[str, Any]) -> float:
    """从锁内秒数复核双卡成本，包含进程启动与清理。"""
    minutes, seconds = cost["card_minutes"], cost["locked_s"]
    if (
        not is_finite_number(minutes)
        or not is_finite_number(seconds)
        or minutes < 0
        or minutes != seconds / 30
    ):
        raise ValueError("双卡成本缺失或与占用秒数不符")
    return minutes


def _check_attempt(folder, *, status, plan_sha):
    if not (folder / "cost.json").is_file():
        raise ValueError(f"{folder.name} 中断，成本未知，请先核实现场")
    manifest = verify_manifest(folder)
    if not {"batch_plan.json", "cost.json"} <= manifest["files"].keys():
        raise ValueError("补测批次清单缺少计划或成本")
    batch = load_json(folder / "batch_plan.json")
    cost = load_json(folder / "cost.json")
    if batch["plan_sha256"] != plan_sha or cost["status"] != status:
        raise ValueError("补测父摘要或批次状态不一致")
    if any(
        item["batch_id"] != folder.name or item["stage"] != "discovery" for item in (batch, cost)
    ):
        raise ValueError("补测批次身份错误或出现计划外留出")
    card_minutes(cost)
    return manifest["files"]["batch_plan.json"]


def probe_rounds(root: Path) -> list[Path]:
    """复核完整轮次、登记索引、成功与失败原件的摘要。异常时拒绝继续调度或导出。"""
    branch = root / "probes"
    if branch.is_symlink() or any(p.is_symlink() for p in branch.rglob("*")):
        raise ValueError("补测目录拒绝符号链接")
    children = sorted(branch.iterdir()) if branch.exists() else []
    found = {}
    for index, child in enumerate(children, start=1):
        if not child.is_dir() or child.name != f"round-{index:04d}":
            raise ValueError("补测轮次不连续或目录包含未知产物")
        plan_sha = canonical_sha256(load_json(child / "plan.json"))
        for name, status in (("attempts", "failed"), ("batches", "completed")):
            for folder in sorted((child / name).glob("*")):
                key = f"{child.name}/{folder.name}"
                if key in found:
                    raise ValueError("补测批次重复")
                found[key] = _check_attempt(folder, status=status, plan_sha=plan_sha)
    if found != _index(root):
        raise ValueError("补测索引与实际批次不一致，禁止重试或导出")
    return children


def unverified_cases(*stages: dict) -> list[str]:
    """返回任一阶段数值未验证或证据不完整的 case。"""
    return sorted(
        {
            cid
            for stage in stages
            for (cid, _), result in stage.items()
            if result["status"] in ("invalid", "missing_evidence")
        }
    )


def numerical_diagnostic(root: Path) -> bool:
    """检查未发布的数值与状态反例。"""
    return any((root / "attempts").glob("*/rank-*.numerical"))
