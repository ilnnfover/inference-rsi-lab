"""Local development pipeline. Screening never produces a submission or a formal verdict."""

import argparse
import fcntl as fcntl
import hashlib
import json as json
import os
import re as re
import statistics as statistics
import sys as _sys
import tempfile as tempfile
import time as time
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass
from pathlib import Path
from types import MethodType as _MethodType

if __name__ == "__main__" and not __package__:
    # Direct script execution needs the repository root for lab and tools imports.
    _sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import catalog
import experience as experience
import hub
import lab
import node
from evidence import (
    digest,
    evidence_files,
    formal_protocol,
    matching_graphs,
    validate_files,
)
from evidence import positive as positive
from evidence import save as save
from rsi_lab.pipeline import coverage
from rsi_lab.pipeline import operators as _operators
from rsi_lab.pipeline import screening as _screening
from tools import pipeline_matrix as matrix
from tools import quick_graphs, quick_value
from tools import quick_submissions as quick
from tools import startup as startup

# Keep the original module attributes available to callers and test doubles.
replay = _operators.replay
op_artifacts = _operators.op_artifacts
op_compat = _operators.op_compat
op_registry = _operators.op_registry
op_service = _operators.op_service
op_audit = _operators.op_audit
op_selector = _operators.op_selector
B1 = "00-0-B1"

# Resolve workspace and stage callbacks on the live facade.
_pipeline = _sys.modules[__name__]
_INTEGRITY_ERROR_MARKERS = _operators._INTEGRITY_ERROR_MARKERS
_MISSING_COVERAGE_MARKERS = _operators._MISSING_COVERAGE_MARKERS
_is_missing_coverage_error = _MethodType(_operators._is_missing_coverage_error, _pipeline)
_resolve_entry_adapter_id = _operators._resolve_entry_adapter_id
_replay_binding = _operators._replay_binding
_check_replay_binding = _MethodType(_operators._check_replay_binding, _pipeline)
run_replay = _MethodType(_operators.run_replay, _pipeline)
_replay_result_v1 = _MethodType(_operators._replay_result_v1, _pipeline)
replay_result = _MethodType(_operators.replay_result, _pipeline)
_pipeline_replay_cmd = _MethodType(_operators._pipeline_replay_cmd, _pipeline)
_replay_in_workspace = _MethodType(_operators._replay_in_workspace, _pipeline)

prepare_local = _MethodType(_screening.prepare_local, _pipeline)
validate_candidate = _MethodType(_screening.validate_candidate, _pipeline)
measure_batch = _MethodType(_screening.measure_batch, _pipeline)
_attempt_lock = _screening._attempt_lock
_attempts = _screening._attempts
_register_attempt = _MethodType(_screening._register_attempt, _pipeline)
latest_attempt = _MethodType(_screening.latest_attempt, _pipeline)
publishing_handoff = _MethodType(_screening.publishing_handoff, _pipeline)
screen = _MethodType(_screening.screen, _pipeline)

_request_latency = _MethodType(_screening._request_latency, _pipeline)
recommend = _MethodType(_screening.recommend, _pipeline)
recompute = _MethodType(_screening.recompute, _pipeline)
load_trial = _MethodType(_screening.load_trial, _pipeline)
report = _MethodType(_screening.report, _pipeline)


@contextmanager
def workspace(name, *, preview=False):
    previous = lab.ENGINE, catalog.REGISTRY
    try:
        with ExitStack() as stack:
            if name:
                lab._select_workspace(name, preview_stack=stack if preview else None)
            yield
    finally:
        lab.ENGINE, catalog.REGISTRY = previous


@dataclass(frozen=True)
class Candidate:
    """A run may pin different Operator Lab archives from other candidates in its shared batch."""

    name: str
    evidence_roots: tuple[Path, ...] = ()


def _candidates(names, roots):
    chosen = {name: [] for name in names}
    for root in roots or ():
        name, separator, path = root.partition("=")
        if not separator:
            for values in chosen.values():
                values.append(Path(root))
        elif name in chosen and path:
            chosen[name].append(Path(path))
        else:
            raise ValueError("--evidence-root 应为目录或本批次的实验编号=目录")
    return [Candidate(name, tuple(chosen[name])) for name in names]


def _distinct_candidates(names):
    candidates = [Candidate(n) if isinstance(n, str) else n for n in names]
    if not names or len(names) != len({c.name for c in candidates}):
        raise ValueError("需要不重复的实验编号")
    return candidates


def _select_candidate(candidate, cases, limit, overlap):
    run = lab.RUNS / node.sanitize_id(candidate.name, "run")
    plan = lab.read(run / "plan.json")
    if run.is_symlink() or lab.progress._review_parent(run, plan) != lab.NODE_CFG.get(
        "local_parent"
    ):
        raise ValueError("请在原采集的父工作区运行")
    if overlap and (
        plan["engine"].get("worker_cls")
        or "cudagraph_capture_sizes" in plan["engine"].get("compilation_config", {})
    ):
        raise ValueError("开发预筛并行检查需要默认图配置与快速启动")
    info = matrix.candidate(run, plan)
    adapter_id = info["replay_adapter"]["adapter_id"]
    adapter = op_service.get_adapter(adapter_id) if adapter_id else None
    evidence = coverage.collect(
        run, plan, adapter, planner=matrix.op_planner, roots=candidate.evidence_roots
    )
    entry = matrix.select(run, plan, cases, limit, evidence_map=evidence.mapping, info=info)
    if evidence.mapping:
        entry["evidence_summary"]["sources"] = evidence.sources
    entry["skipped_evidence"] = evidence.skipped
    entry["plan_sha256"] = digest(run / "plan.json")
    return entry, plan


def plan_batch(
    names: list[str | Candidate],
    *,
    cases: list[str] | None = None,
    limit: int = 3,
    fast_start: bool = False,
    skip_replay: bool = False,
    overlap_model_info: bool = False,
    compact_graphs: bool = False,
    min_e2e_gain: float | None = None,
) -> dict:
    """Freeze a read-only Quick selection. Invalid named archives fail before trial registration."""
    candidates = _distinct_candidates(names)
    if overlap_model_info and not fast_start:
        raise ValueError("--overlap-model-info 需要 --fast-start")
    if compact_graphs and not fast_start:
        raise ValueError("--compact-graphs 需要 --fast-start")
    entries = []
    for candidate in candidates:
        entry, plan = _select_candidate(candidate, cases, limit, overlap_model_info)
        if min_e2e_gain is not None:
            entry["min_e2e_gain"] = hub.quick_e2e_floor(min_e2e_gain)
        lab._parse_tp2_devices(plan["devices"])
        env = plan["environment"]
        identity = hub.canonical_sha256([
            plan["devices"], plan["engine"], plan["baseline"], {k: v for k, v in env.items() if k != "source"},
        ])
        if entries and (
            entries[0]["environment_sha256"] != identity or entries[0]["workloads"][0]["phase"] != plan["phase"]
        ):
            raise ValueError("共享预筛要求相同阶段、环境、基线、设备与引擎配置")
        entry.update(environment_sha256=identity)
        entries.append(entry)
    workloads = matrix.combine(entries)
    shared = len(entries) > 1
    batch = {
        "scope": "pipeline_screen", "acceptance_passed": None, "candidates": entries,
        "workloads": workloads, "fast_start": fast_start, "skip_replay": skip_replay,
        **({"overlap_model_info": True} if overlap_model_info else {}),
        "shared_baseline": shared, "quick_starts": len(entries) + 1 + int(shared),
        "stages": ["check", "optional_replay", "quick", "submit --from-quick", "confirm", "attest"],
    }
    if compact_graphs:
        # All candidates share the same engine. Plan once over the *union* of
        # measured shapes, including controls selected for other candidates.
        engine = quick_graphs.compact_engine(dict(plan["engine"], language_model_only=True), workloads)
        batch["compact_graphs"] = engine["compilation_config"]["cudagraph_capture_sizes"]
    batch["selection_scripts"] = {
        name: digest(lab.ROOT / name)
        for name in (
            "tools/pipeline.py",
            "tools/pipeline_matrix.py",
            "tools/profile_matrix.py",
            "tools/operator_lab/planner.py",
            "rsi_lab/pipeline/coverage.py",
            "tools/quick_graphs.py",
        )
    }
    batch["selection_sha256"] = coverage.selection_digest(batch)
    return batch


def preview_budget(batch):
    """Count one shared screen, then each separate formal schedule if all candidates advance."""
    formal = {}
    development = 0
    for entry in batch["candidates"]:
        run = lab.RUNS / entry["run"]
        plan = lab.read(run / "plan.json")
        validate_files(run, {"plan.json": entry["plan_sha256"]})
        settings = None
        if plan.get("task_id"):
            task = hub.get_task(plan["task_id"])
            hub.assert_workload_matches(task, plan, context="预算")
            settings = task.get("confirmation")
        workload = hub.confirmation(plan, settings)
        action = lab.read(run / "change.json")["action"]
        formal[entry["run"]] = len(lab.schedule(workload["blocks"], formal_protocol(action)))
        development += len(entry["optional_development_order"])
    count = sum(formal.values())
    return {
        "quick_starts": batch["quick_starts"], "handoff_starts": 0, "optional_development_starts": development,
        "formal_starts_by_run": formal, "formal_starts_if_all_advance": count,
        "total_starts_if_all_advance": batch["quick_starts"] + count,
        "break_even_fraction_of_formal_starts": batch["quick_starts"] / count,
    }


def _profile_name(batch):
    # The worker compares profile.graph.json to each arm in its directory.
    # A full-grid source profile is separate evidence, never a compact arm.
    return "source-profile.json" if "compact_graphs" in batch else "profile.graph.json"


def _compact_options(batch):
    if "compact_graphs" not in batch:
        return {}
    if batch.get("fast_start") is not True:
        raise ValueError("--compact-graphs 需要 --fast-start")
    return {"compact_graphs": batch["compact_graphs"]}


def _inspection_options(batch):
    # Keep the old serialized report and handoff format when the option is absent.
    if "overlap_model_info" not in batch:
        return {}
    if batch["overlap_model_info"] is not True or batch.get("fast_start") is not True:
        raise ValueError("--overlap-model-info 需要 --fast-start")
    return {"overlap_model_info": True}


def admitted(name, trial=None, *, audit=False):
    dest, entry, result = load_trial(name, trial)
    row = next(c for c in result["candidates"] if c["run"] == name)
    action = row["recommendation"]
    if action == "blocked":
        raise ValueError("预筛不可比，请检查输出、顺序和基线漂移")
    if action != "verify" and not audit:
        raise ValueError(f"预筛建议 {action}，抽检请使用 pipeline verify {name} --audit")
    plan = lab.read(dest / "plan.json")
    if digest(Path(lab.NODE_CFG["runtime_env"])) != plan["runtime_env_sha256"]:
        raise ValueError("运行环境已变化，请重新预筛")
    return dest, entry, result, row


def handoff(name):
    """Only the latest comparable, positive screen can replace a developer ABBA run."""
    dest, entry, result, row = admitted(name)
    run = lab.RUNS / name
    plan, review, patch, frozen = lab.checked_candidate(run)
    binding = dict(frozen, patch_sha256=hashlib.sha256(patch).hexdigest())
    if (binding != entry["binding"] or plan.get("workspace") != entry["workspace"]
            or review["flag"] != entry["flag"] or plan["baseline"] != catalog.switches()):
        raise ValueError("候选已变化，请重新预筛")
    quick_value.check_switches(dest, entry["flag"], plan["baseline"])
    index = entry["workloads"][0]["index"]
    source = row["cases"][index]
    if (source["selected_as"] != "source"
            or hub.workload_sha256(result["workloads"][index]) != hub.workload_sha256(plan)):
        raise ValueError("预筛与提交的原始负载不一致")
    return patch, dict(
        **({"mean_e2e": row["mean_e2e"]} if "mean_e2e" in row else {}),
        trial=result["trial"], attempt=lab.read(dest.parent / "pipeline.json")["attempt"],
        manifest_sha256=digest(dest.parent / "manifest.json"),
        candidate_sha256=hub.canonical_sha256(binding), fast_start=result["fast_start"],
        primary=plan["primary"], gain_vs_R0=source["gain_vs_R0"], noise_floor=source["noise_floor"],
        cases=len(row["cases"]), acceptance_passed=None, **_inspection_options(result), **_compact_options(result),
    )


def verify(name, trial=None, *, audit=False):
    dest, entry, _, _ = admitted(name, trial, audit=audit)
    run = lab.RUNS / name
    with workspace(entry["workspace"]):
        plan = lab.read(dest / "plan.json")
        quick_value.check_switches(dest, entry["flag"], plan["baseline"])
        with lab.record_failure(run, "verify"):
            lab.verify(run, expected=entry["binding"])
        return lab.validate_result(run)


def _confirmation_row(root, sid, devices, *, hub_root=None):
    """Recompute the specified submission only after validating its whole Quick batch."""
    if not (root / "quick.json").is_file():
        raise ValueError("请指定已完成的提交预筛批次目录")
    frozen = evidence_files(root)
    batch = quick_value.load_batch(root, hub_root=hub_root)
    summary = lab.read(root / "quick.json")
    shared = summary.get("shared_baseline", False)
    plan = lab.read((root / "baseline" if shared else root) / "plan.json")
    rows = [row for row in batch["rows"] if row["submission_id"] == sid]
    if len(rows) != 1:
        raise ValueError(f"预筛批次 {root.name} 未包含提交 {sid}")
    row = rows[0]
    saved = next(w for w in summary["workloads"] if w["submission_id"] == sid)
    if saved["next"] != row["next"] or saved["gain_vs_R0"] != row["gain"]:
        raise ValueError("预筛摘要与逐请求复算结果不一致")

    # Reconstruct only supported Quick overrides. Never forward them to the formal run.
    engine = lab.engine_config()
    if summary.get("text_only"):
        engine["language_model_only"] = True
    if summary.get("safetensors_load_strategy") == "lazy":
        engine["safetensors_load_strategy"] = "lazy"
    if "compact_graphs" in plan:
        validate_files(Path(quick.__file__).parent, plan["compact_graphs"])
        engine = quick_graphs.compact_engine(engine, plan["screen_workloads"])
    if summary.get("tp2_shards", {}).get("used"):
        quick_value.check_tp2_pair(root, plan, summary)
        engine["worker_cls"] = plan["engine"]["worker_cls"]
    if (plan["devices"] != devices or plan["engine"] != engine or plan["baseline"] != catalog.switches()
            or plan.get("screen_script_sha256") != digest(Path(quick.__file__))
            or plan.get("runtime_env_sha256") != digest(Path(lab.NODE_CFG["runtime_env"]))):
        raise ValueError("预筛设备、引擎、基线或脚本与当前配置不一致")
    if plan.get("profile_runtime") != lab.profile_reuse.runtime_settings(lab.NODE_CFG):
        raise ValueError("预筛运行环境摘要缺失或插件、继承开关已变化，请重新预筛")
    # The temporary checkout was removed after screening. Everything else must still match.
    current = lab.snapshot(plan)
    if current != dict(plan["environment"], source=current["source"]):
        raise ValueError("预筛环境已变化，请重新预筛")
    for path in root.rglob("*.command.json"):
        command = lab.read(path)
        kind = "candidate" if path.name == f"{B1}.command.json" else "clean"
        if command.get("source_kind") != kind or command.get("commit") != current["commit"]:
            raise ValueError(f"预筛源码或基线提交不匹配 {path.name}")
    if not shared and not matching_graphs(root / "R0.graph.json", root / f"{B1}.graph.json"):
        row = dict(row, next="incomparable_graph", gain=None)
    validate_files(root, frozen)
    return dict(row, trial=root.name, batch_id=batch["batch_id"], batch_starts=batch["starts"],
                batch_card_minutes=batch["card_minutes"])


def confirmation_rows(sid, batches, devices, *, hub_root=None):
    rows = [_confirmation_row(path.resolve(), sid, devices, hub_root=hub_root) for path in batches]
    if not rows or len({row["batch_id"] for row in rows}) != len(rows):
        raise ValueError("请提供非空且启动记录不重复的预筛批次")
    return rows


def confirmation_plan(sid, batches, devices, *, run_name=None, audit=False):
    """Preview the same budget used before and after acquiring the verification lease."""
    inputs, status = lab._verification_plan(sid, run_name=run_name, devices=devices, batches=batches, audit=audit)
    sub, _, _, _, workload, _, verify_id, _ = inputs
    # One charge per distinct batch, even when a baseline covers several submissions.
    rows = status["observations"]
    status["stage_eligible"] = status.pop("eligible")
    return {
        "scope": "confirmation_plan", "acceptance_passed": None, "submission_id": sid, "devices": devices,
        "observed_batch_starts": sum(r["batch_starts"] for r in rows),
        "observed_batch_card_minutes": sum(r["batch_card_minutes"] for r in rows),
        "verify_id": verify_id, "flag": sub["flag"], "patch_sha256": sub["patch_sha256"],
        "formal_workload": workload, "screen_workload_sha256": sub["workload_sha256"], **status,
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="lab.py pipeline", description="研发候选分级验证")
    stages = parser.add_subparsers(dest="stage", required=True)
    for stage in ("plan", "screen"):
        cmd = stages.add_parser(stage, help="预览矩阵和预算" if stage == "plan" else "可选算子回放与批量 Quick")
        cmd.add_argument("runs", nargs="+")
        cmd.add_argument("--min-e2e-gain", type=float, help="原场景平均整请求耗时降幅须严格超过该比例，如 0.03")
        choice = cmd.add_mutually_exclusive_group()
        choice.add_argument("--limit", type=int, default=3, help="每个候选的自动场景上限，含原实验")
        choice.add_argument("--cases", nargs="+", help="在原实验外指定固定场景")
        cmd.add_argument(
            "--evidence-root",
            action="append",
            metavar="[RUN=]DIR",
            help="只读指定 Operator Lab 归档，可重复。默认自动发现兼容的已分析批次",
        )
        if stage == "screen":
            cmd.add_argument(
                "--expect-selection-sha256", help="校验 plan 输出的选点摘要，漂移时在登记前停止"
            )
        cmd.add_argument("--skip-replay", action="store_true")
        cmd.add_argument("--compact-graphs", action="store_true", help="按整批固定负载精简图捕获，需 --fast-start")
        cmd.add_argument("--fast-start", action="store_true", help="仅为本次 Quick 启用快速启动")
        cmd.add_argument("--overlap-model-info", action="store_true",
                         help="在干净 R0 导入前端时并行检查模型描述，需 --fast-start")
    for stage in ("report", "verify"):
        cmd = stages.add_parser(stage, help="复算预筛证据" if stage == "report" else "在原实验上完整验证")
        cmd.add_argument("run")
        cmd.add_argument("--trial", help="指定批次，默认最近一次尝试")
        if stage == "verify":
            cmd.add_argument("--audit", action="store_true", help="抽检弱信号或有权衡的候选")
    p_rep = stages.add_parser("replay", help="复用候选绑定生成或执行 Operator Lab 回放（默认预览）")
    p_rep.add_argument("run")
    p_rep.add_argument("--out", type=Path, required=True)
    p_rep.add_argument("--devices")
    p_rep.add_argument("--stage", choices=("discovery", "heldout"), default="discovery", dest="replay_stage")
    # Omitted options inherit the frozen plan on reuse or the builder defaults on first use.
    p_rep.add_argument("--rounds", type=int)
    p_rep.add_argument("--repeats", type=int)
    p_rep.add_argument("--allow-derived-layout", action="store_true", default=None)
    p_rep.add_argument("--execute", action="store_true", help="获取设备锁并实际执行双卡回放")
    p_ana = stages.add_parser("analyze", help="转发 operator_lab fit 离线复算")
    p_ana.add_argument("root", type=Path)
    p_disp = stages.add_parser("dispatch", help="转发 operator_lab audit + render")
    p_disp.add_argument("root", type=Path)
    dmode = p_disp.add_mutually_exclusive_group(required=True)
    dmode.add_argument("--test-only", action="store_true")
    dmode.add_argument("--experiment", action="store_true")
    cmd = stages.add_parser("confirm", help="通过现有 verify-submission 独立复验已提交候选")
    cmd.add_argument("submission_id")
    cmd.add_argument("--devices")
    cmd.add_argument("--run")
    cmd.add_argument("--workspace")
    cmd.add_argument("--keep-workspace", action="store_true", help="保留复验工作区供 L4 归因")
    cmd.add_argument("--quick-batch", type=Path, action="append", help="复算本机提交预筛目录，可重复指定")
    cmd.add_argument("--audit", action="store_true", help="抽检预筛建议暂缓的提交，仍须完整复验")
    lease = cmd.add_mutually_exclusive_group(required=True)
    lease.add_argument("--preview", action="store_true", help="检查当前复验阶段、可选预筛证据与启动预算")
    lease.add_argument("--claim", action="store_true", help="通过 Git 认领复验")
    lease.add_argument("--local-only", action="store_true", help="离线复验，手动同步")
    return parser


def main(argv: list[str]) -> None:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.stage == "confirm":
        if lab.NODE_CFG.get("local_parent") and args.claim:
            raise ValueError("本机父工作区仅支持 --local-only")
        if args.preview:
            devices = args.devices or os.environ.get("ASCEND_RT_VISIBLE_DEVICES", "0,1")
            with workspace(args.workspace, preview=True):
                plan = confirmation_plan(args.submission_id, args.quick_batch, devices,
                                         run_name=args.run, audit=args.audit)
            return lab._print_json(plan)
        return lab._dispatch_hub(["verify-submission", *argv[1:]])
    if args.stage == "replay":
        return lab._print_json(_pipeline_replay_cmd(args))
    if args.stage == "analyze":
        return lab._print_json(op_service.fit_experiment(args.root))
    if args.stage == "dispatch":
        op_service.audit_experiment(args.root, require_experiment_eligible=args.experiment)
        mode = "test-only" if args.test_only else "experiment"
        return lab._print_json(op_service.render_policy(args.root, mode=mode))
    if args.stage in ("plan", "screen"):
        batch = plan_batch(
            _candidates(args.runs, args.evidence_root),
            cases=args.cases,
            limit=args.limit,
            min_e2e_gain=args.min_e2e_gain,
            fast_start=args.fast_start,
            skip_replay=args.skip_replay,
            overlap_model_info=args.overlap_model_info,
            compact_graphs=args.compact_graphs,
        )
        if args.stage == "screen" and args.expect_selection_sha256 not in (
            None,
            batch["selection_sha256"],
        ):
            raise ValueError("选点摘要已变化，请重新预览并核对证据和场景")
        # Keep cost projections out of the frozen Quick protocol and historical replay.
        output = (dict(batch, budget=preview_budget(batch)) if args.stage == "plan"
                  else lab.read(screen(batch) / "report.json"))
    elif args.stage == "report":
        output = report(args.run, args.trial)
    else:
        output = verify(args.run, args.trial, audit=args.audit)
    lab._print_json(output)


if __name__ == "__main__":
    _sys.modules.setdefault("tools.pipeline", _pipeline)
    main(_sys.argv[1:])
