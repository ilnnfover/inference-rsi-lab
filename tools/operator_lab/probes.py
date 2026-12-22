"""有界 GDN 探索。每轮一个不可覆盖的子实验，恢复时从原始双卡证据重建进度。"""

from __future__ import annotations

import fcntl
import os
import shutil
import tempfile
from contextlib import contextmanager, nullcontext
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from evidence import digest

from . import service
from .analysis import ProbeEvidence, read_probe_evidence
from .artifacts import (
    check_version_header,
    code_digests,
    load_json,
    load_jsonl,
    save_json,
    save_jsonl,
)
from .contracts import (
    STATS_VERSION,
    is_finite_number,
    is_positive_finite,
    is_positive_int,
)
from .dispatch.audit import probe_parent_sha256
from .probe_planner import Point, next_cases


@dataclass(frozen=True)
class Budget:
    """整条补测链的轮数、不同测点数和双卡占用上限，重试计入卡分钟。"""

    max_rounds: int
    max_points: int
    max_card_minutes: float

    def __post_init__(self):
        if not is_positive_int(self.max_rounds) or not is_positive_int(self.max_points):
            raise ValueError("最大轮数、测点数必须为正整数")
        if not is_positive_finite(self.max_card_minutes):
            raise ValueError("卡分钟上限必须为有限正数")


@dataclass
class _Progress:
    budget: Budget
    points: list[Point] = field(default_factory=list)
    rounds: list[dict] = field(default_factory=list)
    failures: list[dict] = field(default_factory=list)
    manual: list[dict] = field(default_factory=list)
    recapture: list[dict] = field(default_factory=list)
    parent_sha256: str = ""
    card_minutes: float = 0.0
    estimate: float = 0.0
    measured: int = 0


def _cost(cost):
    minutes = cost["card_minutes"]
    if not is_finite_number(minutes) or minutes < 0 or minutes != cost["locked_s"] / 30:
        raise ValueError("双卡成本缺失或与占用秒数不符")
    return minutes


def _requests(workloads, evidence):
    capture, review = {}, {}
    for item in evidence.requests:
        key = (item["case_id"], item["reason"])
        if item["reason"].startswith(("correctness", "heldout_correctness")):
            continue
        if item["reason"].startswith(("unresolved_alert", "discovery_invalid", "heldout_")):
            review.setdefault(key, item)
        else:
            capture.setdefault(key, item)
    for case in workloads:
        missing = [
            k
            for k in ("graph_key", "runtime_mode", "packed_stride", "a_stride", "b_stride")
            if case["field_origins"].get(k) != "observed"
        ]
        if missing:
            cid = case["case_id"]
            capture[cid, "metadata"] = dict(
                case_id=cid,
                reason="gdn_meta_required",
                missing_fields=missing,
                priority=1,
                value_score=0,
            )
    return sorted(
        capture.values(), key=lambda r: (r["priority"], -r["value_score"], r["case_id"])
    ), list(review.values())


def _record(progress: _Progress, plan: dict, workloads: list, evidence: ProbeEvidence):
    progress.parent_sha256 = probe_parent_sha256(plan, workloads, evidence.selection)
    progress.manual.extend(
        {"case_id": cid, "reason": "numerical_or_state_failure"} for cid in evidence.incorrect
    )
    progress.estimate = max(1 / 30, _cost(evidence.cost))
    variant = plan["variants"][1]["variant_id"]
    results = []
    for case in workloads:
        row = evidence.discovery[case["case_id"], variant]
        metrics = row["metrics"] or {}
        score = case["weight"] * metrics.get("median_ref_us", 0)
        progress.points.append(Point(case, row, score))
        results.append(
            {
                "case_id": case["case_id"],
                "op_rows": case["op_rows"],
                "status": row["status"],
                "reason_codes": row["reason_codes"],
                "gain": metrics.get("median_gain"),
                "noise_floor": metrics.get("delta"),
                "baseline_us": metrics.get("median_ref_us"),
            }
        )
    if "probe" not in plan:
        return
    progress.card_minutes += _cost(evidence.cost)
    progress.measured += len(workloads)
    progress.rounds.append(
        {
            **plan["probe"],
            "batch_id": evidence.cost["batch_id"],
            "card_minutes": _cost(evidence.cost),
            "discovery_digest": evidence.selection["discovery_digest"],
            "results": results,
        }
    )


def _source(root, progress):
    plan = load_json(root / "plan.json")
    check_version_header(plan)
    if (
        plan["operator_id"] != "gdn_decode_preprocess"
        or plan.get("backend") != "tp2_independent"
        or plan.get("fixture_only") is not False
        or len(plan["variants"]) != 2
        or "probe" in plan
    ):
        raise ValueError("补测仅接受 GDN 独立回放的原始实验目录")
    if plan["stats_version"] != STATS_VERSION:
        raise ValueError("统计版本不一致")
    if plan["candidate_patch"]:
        patch = root / "candidate.patch"
        if patch.is_symlink() or digest(patch) != plan["candidate_patch"]["sha256"]:
            raise ValueError("原实验补丁摘要不一致")
    workloads = load_jsonl(root / "workloads.jsonl")
    evidence = read_probe_evidence(root, plan, workloads)
    progress.recapture, progress.manual = _requests(workloads, evidence)
    _record(progress, plan, workloads, evidence)
    if list((root / "attempts").glob("*/rank-*.numerical")):
        progress.manual.append({"reason": "numerical_diagnostic"})
    return plan, evidence.cost.get("trial_environment")


def _child_plan(plan, progress, cases):
    index = len(progress.rounds) + 1
    probe = {
        "round": index,
        "parent_sha256": progress.parent_sha256,
        "budget": asdict(progress.budget),
        "reasons": [{k: v for k, v in case.items() if k != "workload"} for case in cases],
    }
    return dict(
        plan,
        probe=probe,
        seed=plan["seed"] + 1_000_000 * index,
        profiles=[],
        dedup_report=[],
        route_envelopes={},
        source_kind="derived",
    )


def _publish_plan(root, child, plan, workloads):
    child.parent.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(dir=child.parent) as tmp:
        staging = Path(tmp)
        save_json(staging / "plan.json", plan)
        save_jsonl(staging / "workloads.jsonl", workloads)
        if plan["candidate_patch"]:
            shutil.copyfile(root / "candidate.patch", staging / "candidate.patch")
        staging.rename(child)


def _previous_attempts(child, progress):
    attempts = sorted((child / "attempts").glob("*"))
    for attempt in attempts:
        if not (attempt / "cost.json").is_file():
            raise ValueError(f"{attempt.name} 中断，成本未知，请先核实现场")
        cost = load_json(attempt / "cost.json")
        if cost["status"] != "failed" or cost["batch_id"] != attempt.name:
            raise ValueError("发现未发布或未完成的补测，请核实原始批次")
        progress.card_minutes += _cost(cost)
        progress.failures.append({"batch_id": attempt.name, "card_minutes": _cost(cost)})
        if list(attempt.glob("rank-*.numerical")):
            progress.manual.append({"batch_id": attempt.name, "reason": "numerical_diagnostic"})
    return bool(attempts)


def _load_round(child, plan, workloads, progress):
    if load_json(child / "plan.json") != plan or load_jsonl(child / "workloads.jsonl") != workloads:
        raise ValueError(f"{child.name} 计划、预算、父摘要或测点不一致，拒绝覆盖")
    if (
        plan["candidate_patch"]
        and digest(child / "candidate.patch") != plan["candidate_patch"]["sha256"]
    ):
        raise ValueError("补测补丁摘要不一致")
    failed = _previous_attempts(child, progress)
    published = any((child / "batches").glob("*"))
    if (child / "selection.json").exists() and not published:
        raise ValueError("已冻结的补测缺少原始批次")
    return published, failed


def _stop(progress, cases):
    if progress.manual:
        return "manual_review"
    if len(progress.rounds) >= progress.budget.max_rounds:
        return "max_rounds"
    if progress.measured >= progress.budget.max_points:
        return "max_points"
    if not cases:
        return "no_new_points"
    if progress.card_minutes + progress.estimate > progress.budget.max_card_minutes:
        return "max_card_minutes"
    return None


def _report(progress, reason, cases):
    return {
        "status": "stopped" if reason else "preview",
        "stop_reason": reason,
        "acceptance_passed": None,
        "export_allowed": False,
        "default_variant": "baseline",
        "budget": asdict(progress.budget),
        "rounds": progress.rounds,
        "failed_attempts": progress.failures,
        "measured_points": progress.measured,
        "attempted_batches": len(progress.rounds) + len(progress.failures),
        "card_minutes": progress.card_minutes,
        "model_starts": 0,
        "estimated_rank_starts": 2 if not reason else 0,
        "estimated_card_minutes": progress.estimate if cases else 0,
        "next_cases": cases,
        "parent_sha256": progress.parent_sha256,
        "recapture": progress.recapture,
        "manual_review": progress.manual,
    }


@contextmanager
def _exclusive(root):
    # 同一实验只允许一个写入者。复查后才进入 runner 的设备锁，恢复成品不占卡。
    fd = os.open(root, os.O_RDONLY | os.O_DIRECTORY)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield
    finally:
        os.close(fd)


def _resume_or_launch(child, plan, workloads, progress, *, execute, retry_failed):
    failed = False
    if child.exists():
        published, failed = _load_round(child, plan, workloads, progress)
        if published:
            return True, None
    reason = _stop(progress, workloads)
    if failed and not retry_failed:
        reason = reason or "failed_attempt"
    if reason or not execute:
        return False, reason
    if plan["code_digests"] != code_digests():
        raise ValueError("回放代码与冻结计划不一致，请用当前版本新建实验")
    if not child.exists():
        _publish_plan(child.parent.parent, child, plan, workloads)
    remaining_s = (progress.budget.max_card_minutes - progress.card_minutes) * 30
    service.run_experiment(child, execute=True, timeout_s=min(240.0, remaining_s - 0.5))
    return True, None


def _existing_rounds(branch):
    if branch.is_symlink() or any(p.is_symlink() for p in branch.rglob("*")):
        raise ValueError("补测目录拒绝符号链接")
    existing = sorted(branch.glob("round-*"))
    for index, child in enumerate(existing, start=1):
        if not child.is_dir() or child.name != f"round-{index:04d}":
            raise ValueError("补测轮次不连续")
    return len(existing)


def _iterate(root, progress, execute, retry_failed):
    plan, environment = _source(root, progress)
    branch = root / "probes"
    existing = _existing_rounds(branch)
    while True:
        cases = next_cases(progress.points)[: progress.budget.max_points - progress.measured]
        reason = _stop(progress, cases)
        index = len(progress.rounds) + 1
        child = branch / f"round-{index:04d}"
        if reason:
            if index <= existing and not progress.manual:
                raise ValueError("已有批次超出冻结预算或缺少父批次")
            return _report(progress, reason, cases if reason == "max_card_minutes" else [])
        child_plan = _child_plan(plan, progress, cases)
        workloads = [c["workload"] for c in cases]
        published, reason = _resume_or_launch(
            child, child_plan, workloads, progress, execute=execute, retry_failed=retry_failed
        )
        if not published:
            return _report(progress, reason, cases)
        evidence = read_probe_evidence(child, child_plan, workloads)
        if evidence.cost.get("trial_environment") != environment:
            raise ValueError("补测与发现集运行环境不一致")
        if execute and not (child / "selection.json").exists():
            service.fit_experiment(child)
        _record(progress, child_plan, workloads, evidence)


def probe_experiment(
    root: Path, *, budget: Budget, execute: bool = False, retry_failed: bool = False
) -> dict[str, Any]:
    """预览或显式补测已完成发现集的 GDN 实验，按原预算复用已发布批次。

    输出本链卡分钟及后续建议。冲突或成本未知抛出 ValueError，执行错误保留在 attempts。
    """
    root = root.resolve()
    with _exclusive(root) if execute else nullcontext():
        return _iterate(root, _Progress(budget), execute, retry_failed)
