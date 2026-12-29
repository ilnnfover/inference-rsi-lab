"""Route parsed Hub commands using the current Lab workspace and node configuration."""

import sys

from rsi_lab import hub
from rsi_lab.agent import analyst
from rsi_lab.core import catalog, node
from rsi_lab.delivery import split_batch
from rsi_lab.hub import report as report_mod


def _lab():
    return sys.modules['lab']


def _local_options(args):
    if args.cmd == "evidence" and args.action not in ("lookup", "export", "check"):
        raise ValueError("本机父工作区仅支持离线证据操作")
    if args.cmd == "task" and args.action not in (
        "create", "claim", "list", "show", "release", "compare", "promote"
    ):
        raise ValueError("本机父工作区不支持该任务操作")
    if getattr(args, "share", None) or getattr(args, "merged", False) or getattr(args, "push", False):
        raise ValueError("本机私有基线不能发布共享版本、标记已合入或推送状态仓")


def _dispatch_hub(argv):
    lab = _lab()
    args = lab.hub_parser().parse_args(argv)
    if lab.NODE_CFG.get("local_parent"):
        _local_options(args)
    if args.cmd == "opp" and args.action == "discover":
        with lab.profile_parent(args.workspace, discover=True) as parent:
            return _discover(lab, args, parent)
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
    if args.cmd != "sync" and getattr(args, "push", False):
        hub.require_clean_state_repo()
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
    elif args.action == "select":
        with lab.profile_parent(args.name, select=True) as parent:
            lab._print_json(parent)
    elif args.action == "list":
        lab._print_json(node.list_workspaces(lab.NODE_CFG))
    elif args.action == "remove":
        node.remove_workspace(args.name, lab.NODE_CFG, force=args.force)
        lab._print_json({"removed": args.name})


def _validate_claim_after_rebase(task_id, claim_id, author, approach, opportunity_id):
    task = hub.get_task(task_id)
    if task["status"] in ("closed", "promoted"):
        raise ValueError(f"任务 {task_id} 已结束，撤销本次认领")
    if opportunity_id:
        opp = hub.get_opportunity(opportunity_id)
        if opp["status"] != "claimed" or opp.get("linked_task_id") != task_id:
            raise ValueError(f"机会 {opportunity_id} 已结束或关联任务已变化，撤销本次认领")
    hub.check_task_owner(task, author, claim_id=claim_id, approach=approach)


def _validate_promote_after_rebase(submission_id, task_id, flag, patch_sha256, phase):
    task = hub.get_task(task_id)
    if task.get("status") != "promoted" or task.get("promoted_submission") != submission_id:
        raise ValueError(f"任务 {task_id} 晋升结果在同步后发生冲突（当前为 {task.get('promoted_submission')}）")
    owners = [item for item in catalog.read("local") if flag in item.get("flags", [])]
    if len(owners) != 1:
        raise ValueError(f"开关 {flag} 在动态晋升台账中存在并发冲突")
    owner = owners[0]
    by_phase = owner.get("by_phase")
    if isinstance(by_phase, dict):
        slot = by_phase.get(phase)
        if not isinstance(slot, dict) or slot.get("submission_id") != submission_id:
            raise ValueError(f"开关 {flag} 阶段 {phase} 已由其他提交占领，撤销本次晋升")
        slot_patch = slot.get("patch_sha256", owner.get("patch_sha256"))
        if slot_patch != patch_sha256:
            raise ValueError(f"开关 {flag} 阶段 {phase} 补丁摘要在动态晋升台账中存在并发冲突")
    elif owner.get("submission_id") != submission_id or owner.get("patch_sha256") != patch_sha256:
        raise ValueError(f"开关 {flag} 在动态晋升台账中存在并发冲突")


def _report_paths(submission_id):
    return [f"submissions/{submission_id}/report.json", f"submissions/{submission_id}/REPORT.md"]


def _sync_and_print(lab, args, result, *, message, paths, validate_after_rebase=None):
    if args.push:
        sync = hub.sync_state(
            push=True, message=message, paths=paths, validate_after_rebase=validate_after_rebase,
        )
        result = dict(result, sync=sync)
    lab._print_json(result)


def _claim(lab, args):
    author = node.identity(lab.NODE_CFG, agent=args.agent)
    options = dict(
        author=author,
        approach=args.approach, claim_id=args.claim_id,
        workspace=args.workspace, devices=args.devices,
    )
    if args.cmd == "opp":
        options.update(task_id=args.task_id, mode=args.mode)
        res = hub.claim_opportunity(args.opportunity_id, **options)
        tid, cid, approach = res["task"]["task_id"], res["claim"]["claim_id"], res["claim"]["approach"]
        paths = [f"opportunities/{args.opportunity_id}.json", f"tasks/{tid}.json", f"claims/{tid}__{cid}.json"]
    else:
        res = hub.claim_task(args.task_id, **options)
        tid, cid, approach = res["task_id"], res["claim_id"], res["approach"]
        paths = [f"tasks/{tid}.json", f"claims/{tid}__{cid}.json"]
    _sync_and_print(
        lab, args, res,
        message=f"claim({tid}): {author['node_id']}/{author['agent_id']} ({cid})",
        paths=paths,
        validate_after_rebase=lambda: _validate_claim_after_rebase(
            tid, cid, author, approach, getattr(args, "opportunity_id", None),
        ),
    )


def _discover(lab, args, parent):
    run = lab.RUNS / node.sanitize_id(args.run_name, "run")
    plan = lab.read(run / "plan.json") if (run / "plan.json").is_file() else {}
    bound = lab.captured_parent(plan, parent)
    scoped = bool(plan.get("environment")) or (run / "scope.json").exists()
    if run.is_symlink() or (scoped and lab.progress._review_parent(run, plan) != lab.NODE_CFG.get("local_parent")):
        raise ValueError("采集与当前父版本归属不一致")
    if bound:
        inputs = lab.read(run / "inputs.json")
        lab.validate_files(run, {name: inputs[name] for name in ("plan.json", "profile.json")})
        lab.profile_reuse.check_binding(run, plan)
    if args.model_name or args.agent_harness:
        author = lab._ident_from_args(args)
    else:
        author = analyst.msagent_identity(
            lab.NODE_CFG, agent=args.agent,
            model_provider=args.model_provider, model_name=args.model_name,
        )
    lab._print_json(analyst.discover(
        run, lab.ENGINE, max_opportunities=args.max_opps,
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
        case "list":
            lab._print_json(hub.list_opportunities(
                status=args.status, phase=args.phase, priority=args.priority,
                target=args.target, op=args.op, query=args.query,
            ))
        case "show":
            opp = hub.get_opportunity(args.opportunity_id)
            linked = hub.get_task(opp["linked_task_id"]) if opp.get("linked_task_id") else None
            claims = hub.list_claims(linked["task_id"], active_only=True) if linked else []
            lab._print_json({"opportunity": opp, "linked_task": linked, "active_claims": claims})
        case "claim":
            _claim(lab, args)
        case "dismiss":
            lab._print_json(hub.dismiss_opportunity(
                args.opportunity_id, reason=args.reason, record_dead_end=args.dead_end,
                author=node.identity(lab.NODE_CFG, agent=args.agent),
            ))


def _task(lab, args):
    match args.action:
        case "create":
            res = hub.create_task(
                args.task_id, title=args.title, mode=args.mode, phase=args.phase,
                target=args.target, method=args.method, hypothesis=args.hypothesis,
                workload=lab.workload_from_args(args), lock_workload=args.lock_workload,
                acceptance=args.acceptance, tags=args.tags,
                author=node.identity(lab.NODE_CFG, agent=args.agent),
                confirm_settings={
                    k: getattr(args, "confirm_" + k) for k in ("blocks", "rounds", "noise_floor")
                    if getattr(args, "confirm_" + k) is not None
                },
            )
            _sync_and_print(lab, args, res, message=f"create({args.task_id})", paths=[f"tasks/{args.task_id}.json"])
        case "list":
            lab._print_json(hub.list_tasks(status=args.status, mode=args.mode, phase=args.phase))
        case "show":
            lab._print_json({
                "task": hub.get_task(args.task_id),
                "claims": hub.list_claims(args.task_id),
                "submissions": hub.list_submissions(args.task_id),
                "verifications": hub.list_verifications(task_id=args.task_id),
            })
        case "claim":
            _claim(lab, args)
        case "release":
            res = hub.update_claim(
                args.task_id, args.claim_id, status=args.status, note=args.note,
                author=node.identity(lab.NODE_CFG, agent=args.agent),
            )
            _sync_and_print(
                lab, args, res,
                message=f"release({res['task_id']}): {res['claim_id']} -> {res['status']}",
                paths=[f"claims/{res['task_id']}__{res['claim_id']}.json", f"locks/{res['task_id']}.json"],
            )
        case "compare":
            lab._print_json(hub.compare_task(args.task_id))
        case "counterexample":
            lab._print_json(hub.record_counterexample(args.submission_id, args.note))
        case "promote":
            res = hub.promote_submission(
                args.submission_id, allow_self=args.allow_self, require_smoke=args.require_smoke,
                runs_dir=lab.RUNS, guard=args.guard, reject_others=args.reject_others,
                reason=args.reason, merged=args.merged,
            )
            promoted = res["promoted"]
            _sync_and_print(
                lab, args, res,
                message=f"promote({args.submission_id}): task {res['task']}",
                paths=res["written_paths"],
                validate_after_rebase=lambda: _validate_promote_after_rebase(
                    args.submission_id, res["task"], promoted["flags"][0], promoted["patch_sha256"], promoted["phase"]
                ),
            )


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
    res = lab.submit_run(
        args.run_name, task_id=args.task, submission_id=args.submission_id, approach=args.approach,
        claim_id=args.claim_id, agent=args.agent, model_provider=args.model_provider,
        model_name=args.model_name, agent_harness=args.agent_harness, contributors=contribs or None,
        engine=engine, pre_verify=args.pre_verify, from_quick=args.from_quick,
        failed_attempts=failed,
        design_notes=args.design_notes, takeaways=args.takeaways, limitations=args.limitations,
    )
    paths = [f"submissions/{res['submission_id']}"]
    if res.get("claim_id"):
        paths.extend([f"claims/{res['task_id']}__{res['claim_id']}.json", f"locks/{res['task_id']}.json"])
    _sync_and_print(
        lab, args, res,
        message=f"submit({res['submission_id']}): task {res['task_id']}",
        paths=paths,
    )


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
        record = lab.verify_submission(
            args.submission_id,
            run_name=args.run_name, devices=args.devices, blocks=args.blocks, rounds=args.rounds,
            agent=args.agent, parallel=args.parallel, recheck_reason=args.recheck_reason,
            batches=args.quick_batch, audit=args.audit,
            keep_workspace=args.keep_workspace,
        )
        if record.get("verify_id") and record.get("submission_id"):
            _sync_and_print(
                lab, args, record,
                message=f"verify({record['submission_id']}): {record['verify_id']} ({record.get('verdict', '')})",
                paths=[
                    f"verifications/{record['submission_id']}__{record['verify_id']}.json",
                    *_report_paths(record["submission_id"]),
                ],
            )
        else:
            lab._print_json(record)
    finally:
        lab.NODE_CFG = original


def _advance(lab, args):
    run = lab.RUNS / node.sanitize_id(args.run, "run")
    lab._print_json(lab.advance_baseline(
        run, args.workspace, args.evidence, confirm=args.confirm, share=args.share, trial_service=args.trial_service,
    ))


def _review(lab, args):
    if args.action == "add":
        author = lab._ident_from_args(args)
        rid = args.review_id or f"{author['node_id']}-{author['agent_id']}"
        res = hub.add_review(
            args.submission_id, review_id=rid, verdict=args.verdict, summary=args.summary,
            findings=args.finding, correctness_risk=args.risk, guard_check=args.guard_check,
            reviewer=author,
        )
        _sync_and_print(
            lab, args, res,
            message=f"review({res['submission_id']}): {res['review_id']} ({res['verdict']})",
            paths=[f"reviews/{res['submission_id']}__{res['review_id']}.json", *_report_paths(res["submission_id"])],
        )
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
        res = hub.add_note(
            args.note_id, kind=args.kind, title=args.title, body=args.body, phase=args.phase,
            target=args.target, task_id=args.task, run_id=args.run, tags=args.tags,
            evidence_refs=args.evidence, author=node.identity(lab.NODE_CFG, agent=args.agent),
        )
        _sync_and_print(
            lab, args, res,
            message=f"note({res['note_id']}): {res['kind']}",
            paths=[f"notes/{res['note_id']}.json"],
        )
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
    sync_res = hub.sync_state(
        fetch=not args.no_fetch,
        pull=args.pull,
        push=args.push,
        message=args.message,
    )
    hub_repo = hub.git_root()
    separate_state = hub.is_standalone_state_repo()
    status = lab.git(lab.ROOT, "status", "-sb").decode().splitlines()
    overview = hub.board(runs_dir=lab.RUNS)
    payload = {
        "git_status": status,
        "board": overview["summary"],
    }
    if separate_state:
        payload["hub_repo"] = str(hub_repo)
        payload["hub_git_status"] = lab.git(hub_repo, "status", "-sb").decode().splitlines()
    if args.push:
        payload["sync"] = sync_res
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
    "report": _report,
    "note": _note,
    "board": lambda lab, a: lab._print_json(hub.board(runs_dir=lab.RUNS)),
    "explore": _explore,
    "evidence": _split_batch,
    "host": _split_batch,
    "delivery": _split_batch,
    "sync": _sync,
}
