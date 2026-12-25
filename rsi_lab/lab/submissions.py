"""Publish, independently verify and attest candidate submissions."""

import hashlib
import os
import re
import subprocess
from contextlib import nullcontext
from pathlib import Path

from rsi_lab.core import catalog
from rsi_lab.agent import experience
from rsi_lab import hub
from rsi_lab.core import node
from rsi_lab.core import profile_reuse
from rsi_lab.hub import report as report_mod
from rsi_lab.core.evidence import check_formal_inputs
import sys


def _lab():
    return sys.modules['lab']


def _apply_patch(engine_dir, patch_path, expected_sha):
    lab = _lab()
    patch_bytes = Path(patch_path).read_bytes()
    if hashlib.sha256(patch_bytes).hexdigest() != expected_sha:
        raise ValueError("提交补丁哈希校验失败")
    if not patch_bytes:
        return b""
    subprocess.run(["git", "-C", engine_dir, "apply", "--check", str(patch_path)], check=True)
    subprocess.run(["git", "-C", engine_dir, "apply", str(patch_path)], check=True)
    untracked = [
        line
        for line in lab.git(engine_dir, "ls-files", "--others", "--exclude-standard").decode().splitlines()
        if line
    ]
    if untracked:
        subprocess.run(["git", "-C", engine_dir, "add", "-N", "--", *untracked], check=True)
    applied = lab.git(engine_dir, "diff", "--binary", "HEAD")
    if hashlib.sha256(applied).hexdigest() != expected_sha:
        raise ValueError("应用补丁后的工作树 diff 与提交补丁 SHA256 不一致")
    return applied


def _measure_candidate(run, plan, ws_engine, patch):
    lab = _lab()
    if "protocol" in plan:
        check_formal_inputs(run, plan, lab.schedule(plan["blocks"], plan["protocol"]))
    frozen = {
        n: lab.digest(run / n)
        for n in ["plan.json", "diagnosis.json", "change.json", "review.json", "arms.json", "candidate.patch"]
    }

    def check():
        if (
            lab.snapshot(plan, engine=ws_engine, host=lab.HOST) != plan["environment"]
            or lab.git(ws_engine, "diff", "--binary", "HEAD") != patch
            or any(lab.digest(run / n) != h for n, h in frozen.items())
        ):
            raise ValueError("独立验证期间环境或补丁发生变化，终止配对")

    exp_owner = dict(plan["node"], run=run.name, scope="experiment",
                     stage="combine" if "combination" in plan else "verify-submission",
                     submission_id=plan.get("verification_of"))
    check()
    with (
        node.acquire_devices(lab._parse_tp2_devices(plan["devices"]), exp_owner, lab.NODE_CFG["locks_dir"]),
        lab.reference_source(plan, engine=ws_engine) as clean_src,
    ):
        for label in plan["order"]:
            if label in ("R0", "R1"):
                lab.execute(run, label, plan, source=clean_src, engine=ws_engine)
            else:
                lab.execute(run, label, plan, engine=ws_engine)
            check()
            if label != "R0" and lab.compare(run / "R0.jsonl", run / f"{label}.jsonl", plan)["mismatches"]:
                break
            if label == "R1" and lab.baseline_check(run, plan)["verdict"] != "within_noise":
                break
    lab.finish(run, plan)
    return lab.validate_result(run)


def _verification_plan(
    
    submission_id,
    *,
    run_name=None,
    devices=None,
    blocks=None,
    rounds=None,
    agent=None,
    hub_root=None,
    parallel=False,
    batches=None,
    audit=False,
):
    """Read the same inputs for previews, pre-lease and post-lease checks."""
    lab = _lab()
    lab._parse_tp2_devices(devices or os.environ.get("ASCEND_RT_VISIBLE_DEVICES", "0,1"))
    sub, patch_path = hub.load_submission(submission_id, hub_root)
    task = hub.get_task(sub["task_id"], hub_root)
    pin = catalog.read("baseline")
    if sub["base_commit"] != pin["development"] or sub["host_commit"] != pin["host"]:
        raise ValueError(
            f"提交基线与当前仓库锁定基线不一致: sub=({sub['base_commit']},{sub['host_commit']})"
        )
    hub.check_baseline(task)
    wl = hub.confirmation(sub["workload"], task.get("confirmation"))
    if task.get("workload_locked"):
        hub.assert_workload_matches(task, sub["workload"], context="提交")
        if blocks is not None and blocks != wl["blocks"]:
            raise ValueError(
                f"竞争任务 {task['task_id']} 已锁定 Workload，禁止覆盖 --blocks（锁定值 {wl['blocks']}）"
            )
        if rounds is not None and rounds != wl["rounds"]:
            raise ValueError(
                f"竞争任务 {task['task_id']} 已锁定 Workload，禁止覆盖 --rounds（锁定值 {wl['rounds']}）"
            )
    # Validate actual overrides before creating a lease, run or workspace, even for solo tasks.
    wl = hub.confirmation(wl, {"blocks": blocks, "rounds": rounds})
    verifier = node.identity(lab.NODE_CFG, agent=agent)
    default = f"v-{verifier['node_id']}-{verifier['agent_id']}-{submission_id}"
    if len(default) > 64:
        default = default[:47] + "-" + hashlib.sha256(default.encode()).hexdigest()[:16]
    verify_id = node.sanitize_id(run_name or default, "verify_id")
    run = lab.RUNS / verify_id
    if run.exists() or run.is_symlink():
        raise ValueError(f"本地实验目录已存在，请用 --run 指定新编号: {run}")
    hub.available_verification_path(submission_id, verify_id, verify_id, hub_root)
    status = hub.verification_status(sub, task, verifier, runs_dir=lab.RUNS, hub_root=hub_root,
                                     parallel=parallel, formal_workload=wl)
    rows = []
    if batches is not None:
        rows = lab._pipeline().confirmation_rows(
            submission_id, batches, devices or os.environ.get("ASCEND_RT_VISIBLE_DEVICES", "0,1"),
            hub_root=hub_root,
        )
    decision = _confirmation_decision(lab, sub, wl, status, rows, audit)
    return (sub, patch_path, task, pin, wl, verifier, verify_id, run), decision


def _confirmation_decision(lab, sub, wl, status, rows, audit):
    budget = hub.confirmation_budget(status, wl, rows, audit=audit)
    if (status["stage"] == "verify" and budget["recommendation"] == "confirm" and not rows
            and not audit and sub["action"] == "reuse" and sub["patch_sha256"] == hashlib.sha256(b"").hexdigest()):
        history = lab.split_batch.reusable_history(lab.NODE_CFG, sub["flag"], wl, lab.engine_config())
        if history:
            budget.update(recommendation="reuse", planned_starts=0, quick_suggested=False, history=history)
    return dict(status, observations=rows, **budget)


def _preflight_verification(submission_id, *, recheck_reason=None, **kwargs):
    lab = _lab()
    inputs, status = lab._verification_plan(submission_id, **kwargs)
    # Only an inconclusive vote or repeated noise is open to a manual retest.
    if recheck_reason is not None and (not recheck_reason.strip() or not kwargs.get("run_name")):
        raise ValueError("人工复测须指定新的 --run 和非空 --recheck-reason")
    manual = (recheck_reason and status["stage"] in ("paused", "inspect")
              and not status["failures"] and not status["token_alerts"]
              and not status["observations"] and not status["audit"])
    if manual:
        return (*inputs, status)
    if not status["eligible"]:
        raise ValueError(f"当前复验阶段为 {status['stage']}，本次不启动，请用 pipeline confirm --preview 查看原因")
    if status["recommendation"] == "blocked":
        raise ValueError(f"预筛不可比或已有失败证据 {status['blocked_by']}，请用 pipeline confirm --preview 排查")
    if not status["planned_starts"] and status["recommendation"] != "reuse":
        raise ValueError(f"暂缓正式复验 ({status['defer_reason']})，可补充 --quick-batch 或显式抽检 --audit")
    return (*inputs, status)


def verify_submission(
    
    submission_id,
    *,
    run_name=None,
    devices=None,
    blocks=None,
    rounds=None,
    agent=None,
    keep_workspace=False,
    hub_root=None,
    parallel=False,
    recheck_reason=None,
    batches=None,
    audit=False,
):
    """Mode C: independently verify a portable submission on this server's own NPUs and clean baseline."""
    lab = _lab()
    sub, patch_path, task, pin, wl, verifier, verify_id, run, decision = lab._preflight_verification(
        submission_id,
        run_name=run_name,
        devices=devices,
        blocks=blocks,
        rounds=rounds,
        agent=agent,
        hub_root=hub_root,
        parallel=parallel,
        recheck_reason=recheck_reason,
        batches=batches,
        audit=audit,
    )
    if decision["recommendation"] == "reuse":
        return decision
    lab._create_run(run)

    with (
        lab.record_failure(run, "verify-submission"),
        node.temporary_workspace(f"verify-{verify_id[:40]}-", pin, cfg=lab.NODE_CFG,
                                 seed_repo=lab.ENGINE, keep=keep_workspace) as ws,
    ):
        ws_engine = ws.engine
        chosen_blocks = wl["blocks"]
        chosen_devices = devices or os.environ.get("ASCEND_RT_VISIBLE_DEVICES", "0,1")
        plan = {
            "mode": "live",
            **{key: value for key, value in wl.items() if value is not None},
            "profile_rounds": wl.get("profile_rounds", 1 if wl["phase"] == "decode" else 5),
            "engine": lab.engine_config(),
            "devices": chosen_devices,
            "node": verifier,
            "task_id": sub["task_id"],
            "verification_of": sub["submission_id"],
            "workspace": ws_engine.parent.name,
            "submission_patch_sha256": sub["patch_sha256"],
            "baseline": catalog.switches(),
            "protocol": decision["protocol"],
            "order": lab.schedule(chosen_blocks, decision["protocol"]),
        }
        if decision["eligible"]:
            plan["confirmation_decision"] = decision
        if recheck_reason:
            plan["recheck_reason"] = recheck_reason.strip()
        hub.assert_workload_matches(task, plan, context="独立验证", formal=True)
        lab.save(run / "inventory.json", catalog.audit(ws_engine, lab.HOST))
        plan["profile_runtime"] = profile_reuse.runtime_settings(lab.NODE_CFG)
        plan["environment"] = lab.snapshot(plan, engine=ws_engine, host=lab.HOST)
        lab.save(run / "plan.json", plan)
        lab.save(run / "diagnosis.json", sub["diagnosis"])
        lab.save(run / "change.json", sub["change"])

        already_promoted = any(
            item.get("submission_id") == sub["submission_id"]
            and item.get("patch_sha256") == sub["patch_sha256"]
            for item in catalog.promotions().values()
        )
        if already_promoted:
            review = dict(sub["review"], reverify_promoted=True)
        else:
            review = catalog.review(
                ws_engine, sub["diagnosis"], sub["change"], plan["phase"],
                verification_patch_sha256=sub["patch_sha256"] if sub.get("patch_bytes") else None,
            )
        lab.save(run / "review.json", review)

        patch = lab._apply_patch(ws_engine, patch_path, sub["patch_sha256"])
        flag = sub["flag"]
        if flag.startswith("qwen35_"):
            config = (ws_engine / "vllm_ascend/ascend_config.py").read_text()
            if not re.search(rf"^\s*{re.escape(flag)}:\s*bool\s*=\s*False\b", config, re.MULTILINE):
                raise ValueError("应用补丁后未找到默认关闭的 qwen35_* 开关")
        (run / "candidate.patch").write_bytes(patch)
        arms = {
            "reference": plan["baseline"],
            "B0": catalog.switches(flag, False),
            "B1": catalog.switches(flag, True),
        }
        lab.save(run / "arms.json", arms)
        result = lab._measure_candidate(run, plan, ws_engine, patch)
        if lab.confirmation_signal(result, chosen_blocks):
            ws.keep = True
            print("已为 L4 归因保留复验工作区", ws_engine.parent)
        manifest = lab.read(run / "manifest.json")
        ev_digests = hub.collect_evidence_digests(run, manifest=manifest)
        record = hub.record_verification(
            sub,
            verify_id=verify_id,
            run_id=run.name,
            verifier=verifier,
            plan=plan,
            result=result,
            manifest_sha256=lab.digest(run / "manifest.json"),
            result_sha256=lab.digest(run / "result.json"),
            evidence_digests=ev_digests,
            manifest_patch_sha256=manifest.get("candidate.patch"),
            hub_root=hub_root,
        )
        experience.remember(run, result=result, hub_root=hub_root, parent=lab.NODE_CFG.get("local_parent"))
        return record


def _attribution_verdict(run, file, result, record, flag):
    lab = _lab()
    verdict, _ = lab.assess_attribution(
        result, record, lab.digest(run / "manifest.json"), flag, evidence_dir=file.parent, run_dir=run
    )
    return verdict


def attest(run, file, *, hub_root=None):
    """Independent, post-measurement L4 attestation. Never change the original verdict."""
    lab = _lab()
    plan = lab.read(run / "plan.json") if (run / "plan.json").exists() else {}
    env = plan.get("environment", {})
    parent = env.get("local_parent")
    if parent != lab.NODE_CFG.get("local_parent") or (
        parent and env["commit"] != catalog.read("baseline")["development"]
    ):
        raise ValueError("归因须在原实验的本机父工作区执行")
    result = lab.validate_result(run)
    record = lab.read(file)
    change = lab.read(run / "change.json")
    if "flags" in change:
        raise ValueError("组合归因请使用 advance-baseline --evidence")
    verdict = lab._attribution_verdict(run, file, result, record, change["flag"])
    path = run / "attribution.json"
    payload = {"verdict": verdict, "evidence": record, "acceptance_passed": None}
    if path.is_symlink() or (path.exists() and lab.read(path) != payload):
        raise ValueError("已有不同的本机归因，拒绝覆盖")
    if not path.exists():
        lab.save(path, payload)
    if plan.get("verification_of"):
        hub.attach_attribution(
            plan["verification_of"], run.name, verdict, lab.digest(path), hub_root=hub_root,
            expected={
                "manifest_sha256": lab.digest(run / "manifest.json"),
                "result_sha256": lab.digest(run / "result.json"),
                "patch_sha256": lab.digest(run / "candidate.patch"),
                "verifier": plan["node"],
            },
        )
    experience.remember(run, result=result, attribution=verdict, hub_root=hub_root, parent=parent)
    print(verdict)


def submit_run(
    
    run_name,
    *,
    task_id,
    submission_id=None,
    approach="",
    claim_id=None,
    agent=None,
    model_provider=None,
    model_name=None,
    agent_harness=None,
    contributors=None,
    engine=None,
    pre_verify=False,
    from_quick=False,
    failed_attempts=None,
    design_notes="",
    takeaways="",
    limitations="",
    hub_root=None,
):
    """Publish a cryptographically bound candidate bundle + Agent Research Report."""
    lab = _lab()
    run = lab.RUNS / run_name
    active_engine = Path(engine) if engine else lab.ENGINE
    plan = lab.read(run / "plan.json")
    pin = catalog.read("baseline")
    if pin.get("version") and (lab.git(active_engine, "rev-parse", "HEAD").decode().strip() != pin["development"]
                               or plan.get("environment", {}).get("commit") != pin["development"]):
        raise ValueError("工作区与实验的共享基线不一致")
    private = lab.NODE_CFG.get("local_parent")
    if private:
        env = plan["environment"]
        if (active_engine != lab.ENGINE or env.get("local_parent") != private or env["commit"] != pin["development"]
                or env["host_commit"] != pin["host"] or plan.get("baseline") != catalog.switches()
                or Path(hub_root or hub.HUB) != lab.RUNS / ".local-hubs" / private / pin["development"]):
            raise ValueError("本机实验与父工作区或隔离 Hub 不匹配")
    private_run = plan.get("environment", {}).get("local_parent")
    private_engine = (active_engine / ".git/registry").is_dir() and not pin.get("version")
    if plan.get("combination") or (not private and (private_run or private_engine)):
        raise ValueError("组合和本机研发基线实验不能作为原始基线单项提交")
    change = lab.read(run / "change.json")
    author = node.identity(
        lab.NODE_CFG,
        agent=agent,
        model_provider=model_provider,
        model_name=model_name,
        agent_harness=agent_harness,
    )
    sid = submission_id or f"{author['node_id']}-{run_name}"
    quick_screening = None
    publication = nullcontext()
    if from_quick:
        pipeline = lab._pipeline()

        if pre_verify or active_engine != lab.ENGINE:
            raise ValueError("轻量提交需使用原实验工作区，且不可同时指定 --pre-verify")
        patch_bytes, quick_screening = pipeline.handoff(run_name)
        publication = pipeline.publishing_handoff(run_name, quick_screening)
    elif pre_verify:
        flag = change["flag"]
        if flag.startswith("qwen35_"):
            config = (active_engine / "vllm_ascend/ascend_config.py").read_text()
            if not re.search(rf"^\s*{re.escape(flag)}:\s*bool\s*=\s*False\b", config, re.MULTILINE):
                raise ValueError("要求单个默认关闭的 Qwen 开关")
        if lab.git(active_engine, "ls-files", "--others", "--exclude-standard").strip():
            raise ValueError("请先用 git add -N 标记引擎新增文件，使其进入补丁")
        patch_bytes = lab.git(active_engine, "diff", "--binary", "HEAD")
    else:
        if not (run / "candidate.patch").is_file():
            raise ValueError(
                f"提交补丁必须绑定已完成的 verify 实验结果（缺少 {run / 'candidate.patch'}）；"
                "轻量流程请用 pipeline screen 预筛，达标后为 submit 加 --from-quick，跳过开发 ABBA"
            )
        patch_bytes = (run / "candidate.patch").read_bytes()

    with publication:
        record = hub.publish_submission(
            run,
            submission_id=sid,
            task_id=task_id,
            approach=approach,
            patch_bytes=patch_bytes,
            claim_id=claim_id,
            author=author,
            contributors=contributors,
            engine_commit=plan.get("environment", {}).get("commit"),
            host_commit=plan.get("environment", {}).get("host_commit"),
            pre_verify=pre_verify or from_quick,
            quick_screening=quick_screening,
            validate_run_fn=lab.validate_result,
            hub_root=hub_root,
        )
    # Auto-load optional run-local research_notes.json if caller did not supply fields
    merged_failed = list(failed_attempts or [])
    if (run / "research_notes.json").is_file():
        notes_data = lab.read(run / "research_notes.json")
        if not merged_failed and notes_data.get("failed_attempts"):
            merged_failed = notes_data["failed_attempts"]
        design_notes = design_notes or notes_data.get("design_notes", "")
        takeaways = takeaways or notes_data.get("takeaways", "")
        limitations = limitations or notes_data.get("limitations", "")

    _, patch_path = hub.load_submission(record["submission_id"], hub_root)
    report_mod.generate_report(
        record,
        patch_path,
        run_dir=run,
        failed_attempts=merged_failed,
        design_notes=design_notes,
        takeaways=takeaways,
        limitations=limitations,
        hub_root=hub_root,
    )
    record = dict(
        record,
        report_md=f"hub/submissions/{record['submission_id']}/REPORT.md",
    )
    if claim_id:
        hub.update_claim(
            task_id, claim_id, status="submitted", author=author,
            note=f"submission={record['submission_id']}", hub_root=hub_root,
        )
    else:
        for c in hub.list_claims(task_id, hub_root, active_only=True):
            if (c["owner"]["node_id"], c["owner"]["agent_id"]) == (author["node_id"], author["agent_id"]):
                hub.update_claim(
                    task_id,
                    c["claim_id"],
                    status="submitted",
                    author=author,
                    note=f"submission={record['submission_id']}",
                    hub_root=hub_root,
                )
    return record
