"""Route parsed Hub commands using the current Lab workspace and node configuration."""

import subprocess
from contextlib import nullcontext

from rsi_lab.agent import analyst
from rsi_lab.core import catalog
from rsi_lab import hub
from rsi_lab.core import node
from rsi_lab.hub import report as report_mod
from rsi_lab.delivery import split_batch


def _local_options(args):
    if args.cmd == "evidence" and args.action not in ("lookup", "export", "check"):
        raise ValueError("本机父工作区仅支持离线证据操作")
    if args.cmd == "task" and args.action not in (
        "create", "claim", "list", "show", "renew", "release", "compare", "promote"
    ):
        raise ValueError("本机父工作区不支持该任务操作")
    if args.cmd == "verify-submission" or (args.cmd == "task" and args.action == "claim"):
        args.local_only = True
    if getattr(args, "share", None) or getattr(args, "merged", False):
        raise ValueError("本机私有基线不能发布共享版本或标记已合入")


def _dispatch_hub(lab, argv):
    args = lab.hub_parser().parse_args(argv)
    if lab.NODE_CFG.get("local_parent"):
        _local_options(args)
    if args.cmd == "submit" and args.from_quick:
        run = lab.RUNS / node.sanitize_id(args.run_name, "run")
        original = lab.read(run / "plan.json").get("workspace")
        if args.workspace and args.workspace != original:
            raise ValueError("轻量提交需使用原实验工作区")
        args.workspace = original
    if args.cmd == "advance-baseline" and args.from_workspace:
        lab._select_workspace(args.from_workspace)
    elif args.cmd in ("task", "opp", "verify-submission", "submit", "combine") and getattr(
        args, "workspace", None
    ):
        lab._select_workspace(args.workspace)
    _COMMANDS[args.cmd](lab, args)


def _node(lab, args):
    if args.action == "init":
        updates = {k: v for k, v in vars(args).items() if k in node.DEFAULTS and v is not None}
        lab._print_json(node.save_config(updates))
    elif args.action == "show":
        lab._print_json(node.load_config())
    elif args.action == "slots":
        lab._print_json({
            "node": node.identity(lab.NODE_CFG),
            "configured_slots": lab.NODE_CFG.get("npu_slots", []),
            "logical_to_physical": lab.device_map(),
            "active_locks": node.inspect_locks(lab.NODE_CFG["locks_dir"]),
        })


def _workspace(lab, args):
    if args.action == "create":
        engine = node.prepare_workspace(
            args.name, catalog.read("baseline"), cfg=lab.NODE_CFG,
            seed_repo=lab.ENGINE if (lab.ENGINE / ".git").exists() else None, replace=args.replace,
        )
        lab._print_json({"workspace": args.name, "engine": str(engine)})
    elif args.action == "list":
        lab._print_json(node.list_workspaces(lab.NODE_CFG))
    elif args.action == "remove":
        node.remove_workspace(args.name, lab.NODE_CFG, force=args.force)
        lab._print_json({"removed": args.name})


def _claim(lab, args):
    options = dict(
        author=node.identity(lab.NODE_CFG, agent=args.agent),
        approach=args.approach, claim_id=args.claim_id,
        workspace=args.workspace, devices=args.devices, lease_hours=args.lease_hours,
    )
    if args.cmd == "opp":
        options.update(task_id=args.task_id, mode=args.mode)
        key = args.opportunity_id
        local, atomic = hub.claim_opportunity, hub.atomic_claim_opportunity_git
    else:
        key, local, atomic = args.task_id, hub.claim_task, hub.atomic_claim_git
    if args.local_only:
        lab._print_json(local(key, **options))
    else:
        lab._print_json(atomic(
            hub.git_root(), key, remote=args.remote, branch=args.branch, hub_root=hub.HUB, **options
        ))


def _discover(lab, args):
    engine = node.workspace_engine(args.workspace, lab.NODE_CFG) if args.workspace else lab.ENGINE
    if args.model_name or args.agent_harness:
        author = lab._ident_from_args(args)
    else:
        author = analyst.msagent_identity(
            lab.NODE_CFG, agent=args.agent,
            model_provider=args.model_provider, model_name=args.model_name,
        )
    lab._print_json(analyst.discover(
        lab.RUNS / args.run_name, engine, max_opportunities=args.max_opps,
        publish=not args.no_publish, author=author,
    ))


def _opportunity(lab, args):
    match args.action:
        case "add":
            lab._print_json(hub.create_opportunity(
                args.opportunity_id, title=args.title, phase=args.phase, target=args.target,
                observation=args.observation, hypothesis=args.hypothesis, falsifier=args.falsifier,
                method=args.method, priority=args.priority, ops=args.ops,
                expected_impact=args.expected_impact, recommended_mode=args.mode,
                workload=lab.workload_from_args(args) or None, tags=args.tags,
                run_dir=lab.RUNS / args.run if args.run else None,
                author=lab._ident_from_args(args),
            ))
        case "publish-batch":
            lab._print_json(hub.publish_opportunities_batch(
                lab.read(args.file), run_dir=lab.RUNS / args.run if args.run else None,
                author=lab._ident_from_args(args),
            ))
        case "discover":
            _discover(lab, args)
        case "list":
            lab._print_json(hub.list_opportunities(
                status=args.status, phase=args.phase, priority=args.priority,
                target=args.target, op=args.op, query=args.query,
            ))
        case "show":
            opp = hub.get_opportunity(args.opportunity_id)
            linked = hub.get_task(opp["linked_task_id"]) if opp.get("linked_task_id") else None
            lab._print_json({"opportunity": opp, "linked_task": linked})
        case "claim":
            _claim(lab, args)
        case "dismiss":
            lab._print_json(hub.dismiss_opportunity(
                args.opportunity_id, reason=args.reason, record_dead_end=args.dead_end,
                author=node.identity(lab.NODE_CFG, agent=args.agent),
            ))


def _transfer(lab, args):
    options = dict(
        from_claim_id=args.from_claim, to_claim_id=args.to_claim,
        to_owner={
            "node_id": args.to_node, "agent_id": args.to_agent, "hardware_tag": args.to_hardware,
        },
        workspace=args.workspace, devices=args.devices, approach=args.approach,
        lease_hours=args.lease_hours, note=args.note,
    )
    if args.local_only:
        lab._print_json(hub.transfer_claim(args.task_id, **options))
    else:
        lab._print_json(hub.atomic_transfer_git(
            hub.git_root(), args.task_id, remote=args.remote, branch=args.branch, hub_root=hub.HUB, **options,
        ))


def _task(lab, args):
    match args.action:
        case "create":
            lab._print_json(hub.create_task(
                args.task_id, title=args.title, mode=args.mode, phase=args.phase,
                target=args.target, method=args.method, hypothesis=args.hypothesis,
                workload=lab.workload_from_args(args), lock_workload=args.lock_workload,
                acceptance=args.acceptance, tags=args.tags,
                author=node.identity(lab.NODE_CFG, agent=args.agent),
                confirm_settings={
                    k: getattr(args, "confirm_" + k) for k in ("blocks", "rounds", "noise_floor")
                    if getattr(args, "confirm_" + k) is not None
                },
            ))
        case "list":
            lab._print_json(hub.list_tasks(status=args.status, mode=args.mode, phase=args.phase))
        case "show":
            lab._print_json({
                "task": hub.get_task(args.task_id),
                "lock": hub.get_task_lock(args.task_id),
                "claims": hub.list_claims(args.task_id),
                "submissions": hub.list_submissions(args.task_id),
                "verifications": hub.list_verifications(task_id=args.task_id),
            })
        case "claim":
            _claim(lab, args)
        case "transfer":
            _transfer(lab, args)
        case "renew":
            lab._print_json(hub.renew_claim(
                args.task_id, args.claim_id, lease_hours=args.lease_hours,
            ))
        case "release":
            lab._print_json(hub.update_claim(
                args.task_id, args.claim_id, status=args.status, note=args.note,
                author=node.identity(lab.NODE_CFG, agent=args.agent),
            ))
        case "conflicts":
            lab._print_json(hub.detect_claim_conflicts())
        case "compare":
            lab._print_json(hub.compare_task(args.task_id))
        case "counterexample":
            lab._print_json(hub.record_counterexample(args.submission_id, args.note))
        case "promote":
            lab._print_json(hub.promote_submission(
                args.submission_id, allow_self=args.allow_self, runs_dir=lab.RUNS, guard=args.guard,
                reject_others=args.reject_others, reason=args.reason, merged=args.merged,
            ))


def _submit(lab, args):
    engine = node.workspace_engine(args.workspace, lab.NODE_CFG) if args.workspace else lab.ENGINE
    failed = list(args.failed or [])
    if args.failed_file:
        failed.extend(lab.read(args.failed_file))
    contribs = {}
    if args.designer_agent or args.designer_model:
        contribs["solution_design"] = node.identity(
            dict(lab.NODE_CFG, node_id=args.designer_node or lab.NODE_CFG["node_id"]),
            agent=args.designer_agent or args.agent or lab.NODE_CFG["agent_id"],
            model_provider=args.designer_provider or "", model_name=args.designer_model or "",
            agent_harness=args.designer_harness or "",
        )
    lab._print_json(lab.submit_run(
        args.run_name, task_id=args.task, submission_id=args.submission_id, approach=args.approach,
        claim_id=args.claim_id, agent=args.agent, model_provider=args.model_provider,
        model_name=args.model_name, agent_harness=args.agent_harness, contributors=contribs or None,
        engine=engine, pre_verify=args.pre_verify, from_quick=args.from_quick,
        failed_attempts=failed,
        design_notes=args.design_notes, takeaways=args.takeaways, limitations=args.limitations,
    ))


def _verify_submission(lab, args):
    original = lab.NODE_CFG
    cfg = dict(original)
    if args.agent:
        cfg["agent_id"] = args.agent
    for key in ("model_provider", "model_name", "agent_harness"):
        if getattr(args, key):
            cfg[key] = getattr(args, key)
    try:
        lab.NODE_CFG = cfg
        options = dict(
            run_name=args.run_name, devices=args.devices, blocks=args.blocks, rounds=args.rounds,
            agent=args.agent, parallel=args.parallel, recheck_reason=args.recheck_reason,
            batches=args.quick_batch, audit=args.audit,
        )
        lease = nullcontext({})
        if not (args.local_only or args.parallel):
            decision = lab._preflight_verification(args.submission_id, **options)[-1]
            if decision["recommendation"] == "reuse":
                return lab._print_json(decision)
            lease = hub.verification_lease(
                args.submission_id, node.identity(cfg, agent=args.agent), hours=args.lease_hours,
            )
        # Recheck the evidence inside the lease immediately before creating the run.
        with lease as result:
            record = lab.verify_submission(
                args.submission_id, **options,
                keep_workspace=args.keep_workspace, lease_id=result.get("lease_id"),
            )
            if "verify_id" in record:
                result["verify_id"] = record["verify_id"]
        lab._print_json(record)
    finally:
        lab.NODE_CFG = original


def _advance(lab, args):
    run = lab.RUNS / node.sanitize_id(args.run, "run")
    lab._print_json(lab.advance_baseline(
        run, args.workspace, args.evidence, confirm=args.confirm, share=args.share,
    ))


def _review(lab, args):
    if args.action == "add":
        author = lab._ident_from_args(args)
        rid = args.review_id or f"{author['node_id']}-{author['agent_id']}"
        lab._print_json(hub.add_review(
            args.submission_id, review_id=rid, verdict=args.verdict, summary=args.summary,
            findings=args.finding, correctness_risk=args.risk, guard_check=args.guard_check,
            reviewer=author,
        ))
    elif args.action == "list":
        lab._print_json(hub.list_reviews(submission_id=args.submission, task_id=args.task))


def _report(lab, args):
    match args.action:
        case "show":
            _, patch_path = hub.load_submission(args.submission_id)
            if args.as_json:
                lab._print_json(lab.read(patch_path.parent / "report.json"))
            else:
                print((patch_path.parent / "REPORT.md").read_text(), end="")
        case "list":
            lab._print_json(report_mod.list_reports(
                task_id=args.task, phase=args.phase, verdict=args.verdict,
            ))
        case "refresh":
            lab._print_json(report_mod.refresh_report(args.submission_id))
        case "verify":
            lab._print_json(report_mod.verify_report(args.submission_id))


def _note(lab, args):
    if args.action == "add":
        lab._print_json(hub.add_note(
            args.note_id, kind=args.kind, title=args.title, body=args.body, phase=args.phase,
            target=args.target, task_id=args.task, run_id=args.run, tags=args.tags,
            evidence_refs=args.evidence, author=node.identity(lab.NODE_CFG, agent=args.agent),
        ))
    elif args.action == "list":
        lab._print_json(hub.list_notes(
            kind=args.kind, phase=args.phase, target=args.target, query=args.query,
        ))


def _explore(lab, args):
    filters = {"phase": args.phase, "target": args.target, "query": args.query}
    data = hub.explore(skill_dir=lab.SKILL, runs_dir=lab.RUNS, **filters)
    if lab.NODE_CFG.get("evidence_dir"):
        data["split_batch"] = split_batch.lookup(*split_batch.checkout(lab.NODE_CFG), **filters)
    lab._print_json(data)


def _split_batch(lab, args):
    if args.cmd == "evidence" and args.action == "lookup" and args.case:
        engine = lab.engine_config()
        wl, = lab._pipeline().matrix.workloads([args.case], engine)
        wl = hub.confirmation(wl)
        data = split_batch.lookup(*split_batch.checkout(lab.NODE_CFG), args.key, phase=wl["phase"])
        if not args.key or len(data["operators"]) != 1:
            raise ValueError("请指定与该场景匹配的单个宿主算子或开关")
        op, = data["operators"]
        flag = args.key if args.key in op["flags"] else op["flags"][0]
        match = split_batch.reusable_history(lab.NODE_CFG, flag, wl, engine, data=data)
        implementation = op["numerical_passed"] is True and op["activation_passed"] is True
        action = "reuse" if match else "reuse_implementation" if implementation else "inspect"
        return lab._print_json(dict(data, workload=wl, history_match=match, recommendation=action,
                                    flag=flag, acceptance_passed=None))
    lab._print_json(split_batch.dispatch(
        args, lab.NODE_CFG, lab.RUNS, lab.validate_result, lab.ENGINE,
    ))


def _sync(lab, args):
    lab._wire_hub_providers()
    hub_repo = hub.git_root()
    separate_state = hub_repo.resolve() != lab.ROOT.resolve() and (hub_repo / ".git").exists()
    target_repo = hub_repo if separate_state else lab.ROOT
    if not args.no_fetch:
        subprocess.run(["git", "-C", target_repo, "fetch", "origin"], check=True)
    if args.pull:
        if lab.git(target_repo, "status", "--porcelain").strip():
            raise ValueError("当前协作仓存在未提交改动，请先提交或暂存后再 --pull")
        subprocess.run(["git", "-C", target_repo, "pull", "--rebase"], check=True)
    status = lab.git(lab.ROOT, "status", "-sb").decode().splitlines()
    overview = hub.board(runs_dir=lab.RUNS)
    payload = {
        "git_status": status,
        "board": overview["summary"],
        "claim_conflicts": overview["claim_conflicts"],
    }
    if separate_state:
        payload["hub_repo"] = str(hub_repo)
        payload["hub_git_status"] = lab.git(hub_repo, "status", "-sb").decode().splitlines()
    lab._print_json(payload)


_COMMANDS = {
    "node": _node,
    "workspace": _workspace,
    "opp": _opportunity,
    "task": _task,
    "submit": _submit,
    "combine": lambda lab, a: lab._print_json(lab.combine(a.ids, a.run, a.devices, remeasure=a.remeasure)),
    "advance-baseline": _advance,
    "checkout-baseline": lambda lab, a: lab._print_json(
        lab.checkout_baseline(a.version, a.workspace)
    ),
    "verify-submission": _verify_submission,
    "review": _review,
    "capabilities": lambda lab, a: (
        lab._wire_hub_providers(),
        lab._print_json(hub.agent_capability_profiles(model=a.model, agent=a.agent, runs_dir=lab.RUNS)),
    ),
    "report": _report,
    "note": _note,
    "board": lambda lab, a: (
        lab._wire_hub_providers(),
        lab._print_json(hub.board(runs_dir=lab.RUNS)),
    ),
    "explore": _explore,
    "evidence": _split_batch,
    "host": _split_batch,
    "delivery": _split_batch,
    "sync": _sync,
}
