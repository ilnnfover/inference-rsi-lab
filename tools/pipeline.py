"""Local development pipeline. Screening never produces a submission or a formal verdict."""

import argparse
import hashlib
import os
import sys as _sys
from contextlib import ExitStack, contextmanager
from pathlib import Path

if __name__ == "__main__" and not __package__:
    # Direct script execution needs the repository root for lab and tools imports.
    _sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

_sys.modules.setdefault("tools.pipeline", _sys.modules[__name__])

import lab
from rsi_lab import hub
from rsi_lab.core import catalog, node
from rsi_lab.core.evidence import (
    digest,
    evidence_files,
    formal_protocol,
    matching_graphs,
    validate_files,
)
from rsi_lab.core.evidence import positive as positive
from rsi_lab.core.evidence import save as save
from rsi_lab.pipeline.operators import _INTEGRITY_ERROR_MARKERS as _INTEGRITY_ERROR_MARKERS
from rsi_lab.pipeline.operators import _MISSING_COVERAGE_MARKERS as _MISSING_COVERAGE_MARKERS
from rsi_lab.pipeline.operators import _check_replay_binding as _check_replay_binding
from rsi_lab.pipeline.operators import _is_missing_coverage_error as _is_missing_coverage_error
from rsi_lab.pipeline.operators import _pipeline_replay_cmd
from rsi_lab.pipeline.operators import _replay_binding as _replay_binding
from rsi_lab.pipeline.operators import _replay_in_workspace as _replay_in_workspace
from rsi_lab.pipeline.operators import _replay_result_v1 as _replay_result_v1
from rsi_lab.pipeline.operators import _resolve_entry_adapter_id as _resolve_entry_adapter_id
from rsi_lab.pipeline.operators import op_artifacts as op_artifacts
from rsi_lab.pipeline.operators import op_audit as op_audit
from rsi_lab.pipeline.operators import op_compat as op_compat
from rsi_lab.pipeline.operators import op_registry as op_registry
from rsi_lab.pipeline.operators import op_selector as op_selector
from rsi_lab.pipeline.operators import op_service as op_service
from rsi_lab.pipeline.operators import replay as replay
from rsi_lab.pipeline.operators import replay_result as replay_result
from rsi_lab.pipeline.operators import run_replay as run_replay
from rsi_lab.pipeline.screening import _attempt_lock as _attempt_lock
from rsi_lab.pipeline.screening import _attempts as _attempts
from rsi_lab.pipeline.screening import _register_attempt as _register_attempt
from rsi_lab.pipeline.screening import _request_latency as _request_latency
from rsi_lab.pipeline.screening import latest_attempt as latest_attempt
from rsi_lab.pipeline.screening import (
    load_trial,
    report,
    screen,
)
from rsi_lab.pipeline.screening import measure_batch as measure_batch
from rsi_lab.pipeline.screening import prepare_local as prepare_local
from rsi_lab.pipeline.screening import publishing_handoff as publishing_handoff
from rsi_lab.pipeline.screening import recommend as recommend
from rsi_lab.pipeline.screening import recompute as recompute
from rsi_lab.pipeline.screening import validate_candidate as validate_candidate
from tools.matrix import pipeline_matrix as matrix
from tools.probes import startup as startup
from tools.quick import quick_graphs, quick_value, serving_smoke
from tools.quick import quick_submissions as quick

B1 = "00-0-B1"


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


def plan_batch(names, *, cases=None, limit=3, fast_start=False, skip_replay=False,
               overlap_model_info=False, compact_graphs=False, min_e2e_gain=None):
    if not names or len(names) != len(set(names)):
        raise ValueError("需要不重复的实验编号")
    if overlap_model_info and not fast_start:
        raise ValueError("--overlap-model-info 需要 --fast-start")
    if compact_graphs and not fast_start:
        raise ValueError("--compact-graphs 需要 --fast-start")
    entries = []
    for name in names:
        run = lab.RUNS / node.sanitize_id(name, "run")
        plan = lab.read(run / "plan.json")
        if run.is_symlink() or lab.progress._review_parent(run, plan) != lab.NODE_CFG.get("local_parent"):
            raise ValueError("请在原采集的父工作区运行")
        if overlap_model_info and (plan["engine"].get("worker_cls")
                                   or "cudagraph_capture_sizes" in plan["engine"].get("compilation_config", {})):
            raise ValueError("开发预筛并行检查需要默认图配置与快速启动")
        entry = matrix.select(run, plan, cases, limit)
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
        entry.update(environment_sha256=identity, plan_sha256=digest(run / "plan.json"))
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


def build_parser():
    parser = argparse.ArgumentParser(prog="lab.py pipeline", description="研发候选分级验证")
    stages = parser.add_subparsers(dest="stage", required=True)
    for stage in ("plan", "screen"):
        cmd = stages.add_parser(stage, help="预览矩阵和预算" if stage == "plan" else "可选算子回放与批量 Quick")
        cmd.add_argument("runs", nargs="+")
        cmd.add_argument("--min-e2e-gain", type=float, help="原场景平均整请求耗时降幅须严格超过该比例，如 0.03")
        choice = cmd.add_mutually_exclusive_group()
        choice.add_argument("--limit", type=int, default=3, help="每个候选的自动场景上限，含原实验")
        choice.add_argument("--cases", nargs="+", help="在原实验外指定固定场景")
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
    mode = cmd.add_mutually_exclusive_group(required=True)
    mode.add_argument("--preview", action="store_true", help="检查当前复验阶段、可选预筛证据与启动预算")
    mode.add_argument("--execute", action="store_true", help="执行独立复验")
    p_smoke = stages.add_parser("smoke", help="混合负载 + 确定性 QA Serving Smoke 检查（默认预览）")
    serving_smoke.add_arguments(p_smoke)
    return parser


def main(argv):
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.stage == "confirm":
        if args.preview:
            devices = args.devices or os.environ.get("ASCEND_RT_VISIBLE_DEVICES", "0,1")
            with workspace(args.workspace, preview=True):
                plan = confirmation_plan(args.submission_id, args.quick_batch, devices,
                                         run_name=args.run, audit=args.audit)
            return lab._print_json(plan)
        return lab._dispatch_hub(["verify-submission", *[a for a in argv[1:] if a != "--execute"]])
    if args.stage == "replay":
        return lab._print_json(_pipeline_replay_cmd(args))
    if args.stage == "analyze":
        return lab._print_json(op_service.fit_experiment(args.root))
    if args.stage == "dispatch":
        op_service.audit_experiment(args.root, require_experiment_eligible=args.experiment)
        mode = "test-only" if args.test_only else "experiment"
        return lab._print_json(op_service.render_policy(args.root, mode=mode))
    if args.stage == "smoke":
        return lab._print_json(serving_smoke.run_smoke(
            submission_id=args.submission,
            verify_id=args.verify_id,
            flag=args.flag,
            workspace=args.workspace,
            devices=args.devices,
            batch=args.batch,
            max_regression=args.max_regression,
            long_input_threshold=args.long_input_threshold,
            execute=args.execute,
        ))
    if args.stage in ("plan", "screen"):
        batch = plan_batch(args.runs, cases=args.cases, limit=args.limit, min_e2e_gain=args.min_e2e_gain,
                           fast_start=args.fast_start, skip_replay=args.skip_replay,
                           overlap_model_info=args.overlap_model_info, compact_graphs=args.compact_graphs)
        # Keep cost projections out of the frozen Quick protocol and historical replay.
        output = (dict(batch, budget=preview_budget(batch)) if args.stage == "plan"
                  else lab.read(screen(batch) / "report.json"))
    elif args.stage == "report":
        output = report(args.run, args.trial)
    else:
        output = verify(args.run, args.trial, audit=args.audit)
    lab._print_json(output)


if __name__ == "__main__":
    main(_sys.argv[1:])
