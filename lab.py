"""Local and multi-server orchestrator for msAgent, Coding Agent, and paired NPU experiments."""

import argparse
import datetime as dt
import hashlib as hashlib
import json
import os
import re
import shutil as shutil
import subprocess
import sys
import tempfile as tempfile
import time as time
from contextlib import ExitStack, contextmanager, nullcontext
from pathlib import Path
from types import MethodType, ModuleType

import analyst
import catalog
import experience
import hub
import node
import profile_reuse as profile_reuse
import progress
import report as _report
import split_batch as split_batch
from alignment import validate_capture as validate_capture
from evidence import (
    SCREEN_BLOCKS as SCREEN_BLOCKS,
    analyze as analyze,
    assess_attribution as assess_attribution,
    baseline_check as baseline_check,
    candidate as candidate,
    compare as compare,
    confirmation_signal as confirmation_signal,
    digest as digest,
    evaluate as evaluate,
    evidence_files as evidence_files,
    gain as gain,
    save,
    schedule as schedule,
    validate_files as validate_files,
)
from lab_cli import HUB_COMMANDS, baseline_args, experiment_parser, history_parser
from lab_cli import hub_parser as hub_parser, workload_from_args as workload_from_args
from rsi_lab.lab import baseline as _baseline
from rsi_lab.lab import commands as _commands
from rsi_lab.lab import execution as _execution
from rsi_lab.lab import submissions as _submissions
from rsi_lab.lab import workspace as _workspace

report_mod = _report
ROOT = Path(__file__).resolve().parent
NODE_CFG = node.load_config()
RUNS = Path(NODE_CFG["runs_dir"])
SKILL = ROOT / ".agents/skills/ascend-inference-loop"
EXAMPLE = ROOT / "examples/prefill"
HOST = Path(NODE_CFG["host_vllm"])
ENGINE = Path(os.environ.get("ASCEND_QWEN_SOURCE", ROOT / "engine")).resolve()
DEFAULT_MCP = Path(NODE_CFG["mcp_python"])
MCP = node.resolve_mcp_python(NODE_CFG, ROOT)


# Bind the live module so workspace changes and patched entry points apply to every call.
_lab = sys.modules[__name__]
device_map = _execution.device_map
doctor = MethodType(_execution.doctor, _lab)
snapshot = MethodType(_execution.snapshot, _lab)
reference_source = MethodType(_execution.reference_source, _lab)
_parse_tp2_devices = _execution._parse_tp2_devices
runtime_env = MethodType(_execution.runtime_env, _lab)
execute = MethodType(_execution.execute, _lab)
align_profile = MethodType(_execution.align_profile, _lab)
handoff = MethodType(_execution.handoff, _lab)
engine_config = MethodType(_execution.engine_config, _lab)
_profile_plan = MethodType(_execution._profile_plan, _lab)
_plan_profile_request = MethodType(_execution._plan_profile_request, _lab)
start = MethodType(_execution.start, _lab)
complete_profile = MethodType(_execution.complete_profile, _lab)
proposal = MethodType(_execution.proposal, _lab)
preflight = MethodType(_execution.preflight, _lab)
quick_screen = MethodType(_execution.quick_screen, _lab)
checked_candidate = MethodType(_execution.checked_candidate, _lab)
verify = MethodType(_execution.verify, _lab)
_screen_pair = MethodType(_execution._screen_pair, _lab)
finish = MethodType(_execution.finish, _lab)
summarize = MethodType(_execution.summarize, _lab)
validate_result = MethodType(_execution.validate_result, _lab)
learn = MethodType(_execution.learn, _lab)

_combination = MethodType(_workspace._combination, _lab)
_apply_combination = MethodType(_workspace._apply_combination, _lab)
combine = MethodType(_workspace.combine, _lab)
advance_baseline = MethodType(_workspace.advance_baseline, _lab)
current_execution = MethodType(_workspace.current_execution, _lab)
bound_verification = MethodType(_workspace.bound_verification, _lab)
checked_originals = MethodType(_workspace.checked_originals, _lab)
check_private_directory = _workspace.check_private_directory
_version_path = _workspace._version_path
_read_version = MethodType(_workspace._read_version, _lab)
checkout_baseline = MethodType(_workspace.checkout_baseline, _lab)
_install_layer = MethodType(_workspace._install_layer, _lab)
_materialize = MethodType(_workspace._materialize, _lab)
local_parent = MethodType(_workspace.local_parent, _lab)
_select_workspace = MethodType(_workspace._select_workspace, _lab)

_apply_patch = MethodType(_submissions._apply_patch, _lab)
_measure_candidate = MethodType(_submissions._measure_candidate, _lab)
_verification_plan = MethodType(_submissions._verification_plan, _lab)
_preflight_verification = MethodType(_submissions._preflight_verification, _lab)
verify_submission = MethodType(_submissions.verify_submission, _lab)
_attribution_verdict = MethodType(_submissions._attribution_verdict, _lab)
attest = MethodType(_submissions.attest, _lab)
submit_run = MethodType(_submissions.submit_run, _lab)
_dispatch_hub = MethodType(_commands._dispatch_hub, _lab)


def _pipeline() -> ModuleType:
    from tools import pipeline

    return pipeline


def read(path):
    return json.loads(path.read_text())


def now():
    return dt.datetime.now(dt.timezone.utc).isoformat()


def git(repo, *args):
    return subprocess.check_output(["git", "-C", repo, *args])


def _create_run(run):
    # Snapshotting the environment can fail before plan.json exists.
    run.mkdir(parents=True, exist_ok=False)
    save(run / "scope.json", {"local_parent": NODE_CFG.get("local_parent")})


def _print_json(data):
    print(json.dumps(data, ensure_ascii=False, indent=2))


def _ident_from_args(args):
    return node.identity(
        NODE_CFG,
        agent=getattr(args, "agent", None),
        model_provider=getattr(args, "model_provider", None),
        model_name=getattr(args, "model_name", None),
        agent_harness=getattr(args, "agent_harness", None),
    )


def main() -> None:
    """Dispatch one CLI request, restoring the private context on success or failure."""
    argv = sys.argv[1:]
    if argv[:1] == ["baseline"]:
        _print_json(_baseline.command(_lab, baseline_args(argv[1:])))
        return
    if argv[:1] == ["current"]:
        argv = ["local", _baseline.current_workspace(_lab), *argv[1:]]
    if argv[:1] == ["local"]:
        if len(argv) < 3 or argv[2] not in (
            "task",
            "submit",
            "verify-submission",
            "combine",
            "advance-baseline",
            "board",
            "explore",
            "profile",
            "diagnose",
            "check",
            "verify",
            "attest",
            "inventory",
            "doctor",
            "capabilities",
            "report",
            "next",
            "learn",
            "evidence",
            "pipeline",
            "history",
            "agent",
            "review",
        ):
            raise ValueError("用法：lab.py local <本机父工作区> <实验命令>，不支持远端操作")
        with local_parent(argv[1]):
            result = _main(argv[2:])
    else:
        result = _main(argv)
    if isinstance(result, list):
        _print_json(result)


def _main(argv, *, capture_only=False, preview_retry=None):
    if argv[:1] == ["agent"]:
        import coding
        _print_json(coding.command(argv[1:], RUNS, NODE_CFG, SKILL / "references"))
        return
    if argv[:1] == ["history"]:
        import history
        parser = history_parser()
        args = parser.parse_args(argv[1:])
        run = RUNS / node.sanitize_id(args.run, "run")
        plan = read(run / "plan.json")
        if run.is_symlink() or progress._review_parent(run, plan) != NODE_CFG.get("local_parent"):
            raise ValueError("请在原采集的父工作区查询")
        if args.task:
            plan["task_id"] = node.sanitize_id(args.task, "task_id")
        if not 1 <= args.limit <= 100:
            parser.error("--limit 应为 1 到 100")
        _print_json(history.for_run(run, plan, SKILL / "references", limit=args.limit))
        return
    if argv[:1] == ["pipeline"]:
        return _pipeline().main(argv[1:])
    if argv and argv[0] in HUB_COMMANDS:
        _dispatch_hub(argv)
        return

    parser = experiment_parser(__doc__)
    args = parser.parse_args(argv)
    # A matrix can preview the exact unfinished directory it will archive on resume.
    args.preview_retry = preview_retry if args.preview else None
    if any((args.reuse_profile is not None, args.preview, args.gdn_meta)) and args.cmd != "profile":
        parser.error("--reuse-profile、--preview 和 --gdn-meta 仅用于 profile")
    if args.reuse_profile == "":
        parser.error("请指定采集编号或 auto")
    if args.quick and args.cmd != "verify":
        parser.error("--quick 仅适用于 verify")
    if args.draft:
        if args.cmd != "learn" or args.save_review or args.share_note or args.rule or not args.name:
            parser.error("本机复盘草稿仅使用 learn <编号> --draft")
        print(progress.draft_lesson(RUNS / node.sanitize_id(args.name, "run")))
        return
    if args.save_review:
        if args.cmd != "learn" or args.share_note or args.rule or not args.name:
            parser.error("保存复盘请单独使用 learn <编号> --save-review")
        run = RUNS / node.sanitize_id(args.name, "run")
        print(progress.save_review(run, node.identity(NODE_CFG, agent=args.agent), NODE_CFG.get("local_parent")))
        return
    if args.cmd == "next":
        _print_json(progress.next_runs(RUNS, args.name, NODE_CFG["locks_dir"], hub.list_verifications(), cfg=NODE_CFG))
        return
    if args.preview and args.workspace:
        global ENGINE
        previous = ENGINE, catalog.REGISTRY
        try:
            with ExitStack() as stack:
                _select_workspace(args.workspace, preview_stack=stack)
                return _run_command(parser, args, capture_only)
        finally:
            ENGINE, catalog.REGISTRY = previous
    if args.workspace:
        _select_workspace(args.workspace)
    return _run_command(parser, args, capture_only)


def _run_command(parser, args, capture_only):
    if args.cmd in ("doctor", "inventory"):
        _print_json(doctor() if args.cmd == "doctor" else catalog.audit(ENGINE, HOST))
        return
    if not args.name:
        parser.error("缺少轮次编号")
    if (args.msagent or args.discover) and args.cmd not in ("profile", "analyze"):
        parser.error("--msagent 和 --discover 仅用于 profile 或 analyze")
    if not re.fullmatch("[a-zA-Z0-9][a-zA-Z0-9_-]*", args.name):
        parser.error("无效实验编号")
    if args.cmd == "profile":
        if args.claim_id and not args.task:
            parser.error("--claim-id 需要配合 --task 使用")
        if args.task:
            task = hub.get_task(args.task)
            hub.check_baseline(task)
            hub.check_task_owner(task, node.identity(NODE_CFG, agent=args.agent), claim_id=args.claim_id)
            if not args.use_task_workload:
                hub.check_phase(task["phase"], args.phase, "profile")
        if args.use_task_workload:
            if not args.task:
                parser.error("--use-task-workload 需要配合 --task 使用")
            wl = task["workload"]
            args.phase = wl["phase"]
            args.batch = wl["batch"]
            args.output_len = wl["output_len"]
            args.rounds = wl["rounds"]
            args.blocks = wl["blocks"]
            args.noise_floor = wl["noise_floor"]
            args.primary = wl["primary"]
            if wl["phase"] == "decode":
                args.kv_lens = [wl["input_len"]]
                args.input_len = None
                args.decode_steps = wl["decode_steps"]
            else:
                args.input_len = wl["input_len"]
                args.kv_lens = None
                args.decode_steps = None
        if args.phase == "decode":
            if args.profile_rounds is not None:
                parser.error("Decode 使用单批连续窗口，请用 --decode-steps")
            if args.input_len is not None and args.kv_lens is not None:
                parser.error("Decode 不可同时指定 --input-len 和 --kv-lens")
            output_len = 64 if args.output_len is None else args.output_len
            if output_len < 2:
                parser.error("Decode output_len 必须 >= 2")
            args.output_len = output_len
            args.decode_steps = min(32, output_len - 1) if args.decode_steps is None else args.decode_steps
            args.profile_rounds = 1
            lengths = (
                [args.input_len]
                if args.input_len is not None
                else (args.kv_lens or [128, 1024, 4096])
            )
            limit = engine_config()["max_model_len"] - output_len
            if (
                len(set(lengths)) != len(lengths)
                or any(n < 1 or n > limit for n in lengths)
                or not 1 <= args.decode_steps < output_len
            ):
                parser.error(f"KV 长度必须唯一且在 1 到 {limit} 之间，采集步数为 1 到 {output_len - 1}")
            runs = [(args.name if len(lengths) == 1 else f"{args.name}-kv{n}", n) for n in lengths]
            if any((RUNS / name).exists() and RUNS / name != args.preview_retry for name, _ in runs):
                parser.error("已有该编号，请使用新编号")
            sweep_devices = args.devices or os.environ.get("ASCEND_RT_VISIBLE_DEVICES", "0,1")
            sweep_owner = {
                "node_id": NODE_CFG["node_id"],
                "agent_id": args.agent or NODE_CFG["agent_id"],
                "sweep": args.name,
                "scope": "experiment_sweep",
                "stage": "profile",
            }
            if len(runs) > 1 and args.reuse_profile not in (None, "auto"):
                parser.error("指定采集编号时只能选择一个 KV 长度，多档请用 --reuse-profile auto")
            captured = []
            errors = []
            singles = [argparse.Namespace(**(vars(args) | {"input_len": n, "name": name, "sweep": args.name}))
                       for name, n in runs]
            prepared = [_plan_profile_request(s) for s in singles] if args.reuse_profile or args.preview else []
            if args.preview:
                return [row for _, row in prepared]
            needs_devices = not prepared or any(row["planned_engine_starts"] for _, row in prepared)
            lease = (node.acquire_devices(_parse_tp2_devices(sweep_devices), sweep_owner, NODE_CFG["locks_dir"])
                     if needs_devices else nullcontext())
            with node.workspace_guard(ENGINE, NODE_CFG), lease:
                for i, single in enumerate(singles):
                    run = RUNS / single.name
                    _create_run(run)
                    print(run, flush=True)
                    with record_failure(run, "profile", errors):
                        start(run, single, capture_only=True, prepared=prepared[i][0] if prepared else None)
                        captured.append(run)
                    if errors:
                        break
            # Complete successful captures even if a later length or model call failed.
            if capture_only:
                if errors:
                    raise errors[0]
                return
            for run in captured:
                with record_failure(run, "profile", errors):
                    complete_profile(run, args.csv)
                    run_analysis_agents(run, args)
            if errors:
                raise errors[0]
            return
        args.input_len = 1024 if args.input_len is None else args.input_len
        args.output_len = 1 if args.output_len is None else args.output_len
        if args.profile_rounds is None:
            args.profile_rounds = 1 if args.output_len > 1 else 5
        if args.output_len > 1 and args.profile_rounds > 1:
            parser.error("多 token 输出会在批次间进入 Decode，纯 Prefill 采集请使用 --profile-rounds 1")
    if args.kv_lens is not None or args.decode_steps is not None:
        parser.error("KV 长度和 Decode 采集步数仅适用于 profile --phase decode")
    if args.preview or args.reuse_profile:
        if (RUNS / args.name).exists() and RUNS / args.name != args.preview_retry:
            parser.error("已有该编号，请使用新编号")
        plan, preview = _plan_profile_request(args)
        if args.preview:
            return [preview]
        return dispatch(parser, args, capture_only=capture_only, prepared=plan)
    dispatch(parser, args, capture_only=capture_only)


def dispatch(parser, args, *, capture_only=False, prepared=None):
    run = RUNS / args.name
    if args.cmd == "learn":
        learn(
            run,
            args.rule,
            share_note=args.share_note,
            task_id=args.task or "",
            agent=args.agent,
        )
        return
    if args.cmd == "diagnose" and not (run / "ask-msagent.md").exists():
        parser.error("diagnose 需要已有采集")
    if args.cmd == "attest":
        if not args.evidence:
            parser.error("缺少 --evidence")
        attest(run, args.evidence)
        return
    if args.cmd in ("verify", "check"):
        if not (run / "inputs.json").exists():
            parser.error("check 和 verify 需要 profile 产生的实机轮次")
    elif args.cmd != "diagnose":
        if args.cmd == "analyze" and not args.raw:
            parser.error("analyze 需要 --raw")
        if run.exists():
            parser.error("已有该编号，请使用新编号以保留原始记录")
        _create_run(run)
    print(run, flush=True)
    if args.quick:
        return quick_screen(run)
    with record_failure(run, args.cmd):
        if args.cmd == "diagnose":
            analyst.diagnose(run, ENGINE)
        elif args.cmd == "analyze":
            handoff(run, args.raw, args.csv)
        elif args.cmd == "check":
            preflight(run)
        elif args.cmd == "verify":
            verify(run)
        else:
            start(run, args, capture_only=capture_only, prepared=prepared)
        if capture_only:
            return
        run_analysis_agents(run, args)


def run_analysis_agents(run, args):
    if args.msagent:
        analyst.diagnose(run, ENGINE)
    if args.discover:
        analyst.discover(run, ENGINE)


@contextmanager
def record_failure(run, stage, errors=None):
    try:
        yield
    except Exception as e:
        log = "post-failures.jsonl" if (run / "manifest.json").exists() else "failures.jsonl"
        with (run / log).open("a") as out:
            print(
                json.dumps(
                    {"time": now(), "stage": stage, "error": str(e), "status": "invalid_experiment",
                     "category": progress.failure_category(e, stage)},
                    ensure_ascii=False,
                ),
                file=out,
            )
        if log == "failures.jsonl":
            experience.remember(run, failure=(stage, progress.failure_category(e, stage), e),
                                parent=NODE_CFG.get("local_parent"))
        if errors is None:
            raise
        errors.append(e)


if __name__ == "__main__":
    # Tools importing lab must see the selected workspace and local Hub.
    sys.modules.setdefault("lab", sys.modules[__name__])
    main()
