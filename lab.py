"""Local and multi-server orchestrator for msAgent, Coding Agent, and paired NPU experiments."""

import argparse
import datetime as dt
import json
import os
import re
import subprocess
import sys
from contextlib import contextmanager, nullcontext
from pathlib import Path
from types import ModuleType

# Tools importing lab must see the selected workspace and local Hub.
sys.modules.setdefault("lab", sys.modules[__name__])

from rsi_lab import hub
from rsi_lab.agent import analyst, experience, progress
from rsi_lab.core import catalog, node
from rsi_lab.core import profile_reuse as profile_reuse
from rsi_lab.core.alignment import validate_capture as validate_capture
from rsi_lab.core.evidence import SCREEN_BLOCKS as SCREEN_BLOCKS
from rsi_lab.core.evidence import analyze as analyze
from rsi_lab.core.evidence import assess_attribution as assess_attribution
from rsi_lab.core.evidence import baseline_check as baseline_check
from rsi_lab.core.evidence import candidate as candidate
from rsi_lab.core.evidence import compare as compare
from rsi_lab.core.evidence import confirmation_signal as confirmation_signal
from rsi_lab.core.evidence import digest as digest
from rsi_lab.core.evidence import evaluate as evaluate
from rsi_lab.core.evidence import evidence_files as evidence_files
from rsi_lab.core.evidence import gain as gain
from rsi_lab.core.evidence import save
from rsi_lab.core.evidence import schedule as schedule
from rsi_lab.core.evidence import validate_files as validate_files
from rsi_lab.delivery import split_batch as split_batch
from rsi_lab.hub import report as report_mod  # noqa: F401
from rsi_lab.lab.cli import (
    HUB_COMMANDS,
    experiment_parser,
    history_parser,
)
from rsi_lab.lab.cli import hub_parser as hub_parser
from rsi_lab.lab.cli import workload_from_args as workload_from_args
from rsi_lab.lab.commands import _dispatch_hub
from rsi_lab.lab.execution import (
    _parse_tp2_devices,
    _plan_profile_request,
    complete_profile,
    doctor,
    engine_config,
    handoff,
    learn,
    preflight,
    quick_screen,
    start,
    verify,
)
from rsi_lab.lab.execution import _profile_plan as _profile_plan
from rsi_lab.lab.execution import _screen_pair as _screen_pair
from rsi_lab.lab.execution import align_profile as align_profile
from rsi_lab.lab.execution import checked_candidate as checked_candidate
from rsi_lab.lab.execution import device_map as device_map
from rsi_lab.lab.execution import execute as execute
from rsi_lab.lab.execution import finish as finish
from rsi_lab.lab.execution import proposal as proposal
from rsi_lab.lab.execution import reference_source as reference_source
from rsi_lab.lab.execution import runtime_env as runtime_env
from rsi_lab.lab.execution import snapshot as snapshot
from rsi_lab.lab.execution import summarize as summarize
from rsi_lab.lab.execution import validate_result as validate_result
from rsi_lab.lab.submissions import _apply_patch as _apply_patch
from rsi_lab.lab.submissions import _attribution_verdict as _attribution_verdict
from rsi_lab.lab.submissions import _measure_candidate as _measure_candidate
from rsi_lab.lab.submissions import _preflight_verification as _preflight_verification
from rsi_lab.lab.submissions import _verification_plan as _verification_plan
from rsi_lab.lab.submissions import attest
from rsi_lab.lab.submissions import submit_run as submit_run
from rsi_lab.lab.submissions import verify_submission as verify_submission
from rsi_lab.lab.workspace import _apply_combination as _apply_combination
from rsi_lab.lab.workspace import _combination as _combination
from rsi_lab.lab.workspace import _install_layer as _install_layer
from rsi_lab.lab.workspace import _materialize as _materialize
from rsi_lab.lab.workspace import _read_version as _read_version
from rsi_lab.lab.workspace import (
    _select_workspace,
    local_parent,
    profile_parent,
)
from rsi_lab.lab.workspace import _version_path as _version_path
from rsi_lab.lab.workspace import advance_baseline as advance_baseline
from rsi_lab.lab.workspace import captured_parent as captured_parent
from rsi_lab.lab.workspace import checkout_baseline as checkout_baseline
from rsi_lab.lab.workspace import combine as combine

ROOT = Path(__file__).resolve().parent
NODE_CFG = node.load_config()
RUNS = Path(NODE_CFG["runs_dir"])
SKILL = ROOT / ".agents/skills/ascend-inference-loop"
EXAMPLE = ROOT / "examples/prefill"
HOST = Path(NODE_CFG["host_vllm"])
ENGINE = Path(os.environ.get("ASCEND_QWEN_SOURCE", ROOT / "engine")).resolve()
DEFAULT_MCP = Path(NODE_CFG["mcp_python"])
MCP = node.resolve_mcp_python(NODE_CFG, ROOT)


def _pipeline() -> ModuleType:
    from tools import pipeline

    return pipeline


def _region_alerts(runs_dir: Path | None, submissions: list[dict]) -> dict:
    # Quick queue callers use the current Lab workspace, even with an external Hub.
    runs = Path(runs_dir) if runs_dir is not None else RUNS
    if not (runs / ".regions").is_dir():
        return {}
    from tools.quick.region_report import pending

    return pending(runs, submissions)


hub.register_region_alerts(_region_alerts)


def read(path):
    return json.loads(path.read_text())


def now():
    return dt.datetime.now(dt.UTC).isoformat()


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


def main():
    argv = sys.argv[1:]
    if argv[:1] == ["local"]:
        if len(argv) < 3 or argv[2] not in (
            "task", "submit", "verify-submission", "combine", "advance-baseline", "board", "explore",
            "profile", "diagnose", "check", "verify", "attest", "inventory", "doctor", "report",
            "next", "learn", "evidence", "pipeline", "history", "agent",
        ):
            raise ValueError("用法：lab.py local <本机父工作区> <实验命令>，不支持远端操作")
        with local_parent(argv[1]):
            result = _main(argv[2:])
    else:
        result = _main(argv)
    if isinstance(result, list):
        _print_json(result)


def _main(argv, *, capture_only=False, preview_retry=None, matrix_parent=None):
    if argv[:1] == ["agent"]:
        from rsi_lab.agent import coding
        _print_json(coding.command(argv[1:], RUNS, NODE_CFG, SKILL / "references"))
        return
    if argv[:1] == ["history"]:
        from rsi_lab.agent import history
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
    if argv[:1] == ["r11"]:
        from rsi_lab.lab.r11_run import main as run_r11

        return _print_json(run_r11(argv[1:]))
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
        print(progress.draft_lesson(RUNS / node.sanitize_id(args.name, "run"), NODE_CFG.get("local_parent")))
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
    if args.cmd == "profile" or (args.cmd == "analyze" and args.discover):
        # Fixed matrix rows already hold their parent lock for the whole matrix.
        scope = nullcontext(matrix_parent) if matrix_parent else profile_parent(args.workspace, discover=args.discover)
        with scope as parent:
            if args.cmd == "profile" and "r11" in parent:
                from rsi_lab.core import r11

                if args.reuse_profile not in (None, "auto"):
                    raise ValueError("R11 不能引用开发版采集")
                plan = r11.preview(parent, not args.preview, phase=args.phase, batch=args.batch,
                                   input_len=args.input_len, output_len=args.output_len,
                                   kv_lens=args.kv_lens, devices=args.devices)
                return [plan]
            if args.cmd == "analyze":
                captured_parent({}, parent)  # Imported data is not bound to a selected parent.
                return _run_command(parser, args, capture_only)
            args.workspace = parent["workspace"]
            args.parent = parent
            if not (matrix_parent or args.preview or args.reuse_profile):
                print(json.dumps({"parent": parent}), flush=True)
            return _run_command(parser, args, capture_only)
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
        if args.push:
            if NODE_CFG.get("local_parent"):
                raise ValueError("本机私有基线不能推送状态仓")
            hub.require_clean_state_repo()
        attest(run, args.evidence)
        if args.push:
            plan = read(run / "plan.json")
            sid = plan.get("verification_of")
            if sid:
                verifs = [v for v in hub.list_verifications(submission_id=sid) if v.get("run_id") == run.name]
                paths = [
                    *(f"verifications/{sid}__{v['verify_id']}.json" for v in verifs),
                    f"submissions/{sid}/report.json",
                    f"submissions/{sid}/REPORT.md",
                ]
                hub.sync_state(push=True, message=f"attest({sid}): {run.name}", paths=paths)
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
    main()
