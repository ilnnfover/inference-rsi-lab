"""Read-only local experiment guidance and opt-in failure notes."""

import datetime as dt
import json
import re
import shlex
from pathlib import Path

from rsi_lab import hub
from rsi_lab.agent import coding, experience, proposals
from rsi_lab.core import experiment_scope, node
from rsi_lab.core.evidence import (
    MIN_CONFIRM_BLOCKS,
    confirmation_signal,
    digest,
    local_result,
    validate_files,
)
from rsi_lab.runs import measurement_started
from rsi_lab.runs import read_record as _read
from rsi_lab.runs import review_parent as _review_parent


def failure_category(error, stage):
    """Advisory only. Never turn a failed execution into a measured verdict."""
    message = str(error).lower()
    if isinstance(error, KeyboardInterrupt):
        return "interrupted"
    if any(x in message for x in ("数值", "token", "输出", "nan", "nonfinite")):
        return "numerical"
    if any(x in message for x in ("证据", "清单", "摘要", "不一致", "变化")):
        return "integrity"
    if isinstance(error, OSError) or any(x in message for x in ("环境", "设备", "oom", "hbm", "锁", "npu 不可用")):
        return "environment"
    if stage in ("analysis", "publish"):
        return "analysis"
    return "execution"


def _last_error(run):
    path = run / "failures.jsonl"
    last = {}
    if path.is_file():
        with path.open() as log:
            for line in log:
                try:
                    row = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if isinstance(row, dict):
                    last = row
    return last


def _device_owner(plan, locks_dir):
    # Advisory snapshot only. Never create, acquire or release locks during inspection.
    for device in plan.get("devices", "").split(","):
        if not device.isdecimal():
            continue
        path = Path(locks_dir) / f"npu-{device}.lock"
        try:
            info = json.loads(path.read_text())
            if (isinstance(info, dict) and isinstance(info.get("pid"), int)
                    and Path(f"/proc/{info['pid']}").exists()):
                return info
        except (OSError, ValueError):
            continue
    return {}


def _retry_command(run, plan):
    name = run.name[:52] + "-retry"
    index = 1
    while (run.parent / name).exists():
        index += 1
        name = f"{run.name[:52]}-retry{index}"
    devices = ["--devices", plan["devices"]] if plan.get("devices") else []
    if plan.get("verification_of"):
        args = ["verify-submission", plan["verification_of"], "--run", name, *devices]
        for key in ("blocks", "rounds"):
            if plan.get(key) is not None:
                args.extend(["--" + key, str(plan[key])])
        if (plan.get("node") or {}).get("agent_id"):
            args.extend(["--agent", plan["node"]["agent_id"]])
        return args
    if plan.get("combination"):
        return ["combine", *[p["id"] for p in plan["combination"]], "--run", name, *devices]
    args = ["profile", name]
    for key in ("phase", "batch", "input_len", "output_len", "decode_steps", "primary", "rounds",
                "blocks", "noise_floor", "devices", "workspace"):
        if plan.get(key) is not None:
            args.extend(["--" + key.replace("_", "-"), str(plan[key])])
    if plan.get("phase") == "prefill" and plan.get("profile_rounds"):
        args.extend(["--profile-rounds", str(plan["profile_rounds"])])
    if plan.get("task_id"):
        args.extend(["--task", plan["task_id"]])
    if plan.get("profile_source"):
        args.extend(["--reuse-profile", node.sanitize_id(plan["profile_source"]["run"])])
    elif (run.name != "auto" and (run / "profile.command.json").is_file() and (run / "inputs.json").is_file()
          and "profile_runtime" in plan):
        args.extend(["--reuse-profile", node.sanitize_id(run.name)])
    return args


def _retry_status(run, plan, cfg):
    """Check the current submission, not just the old local run's progress."""
    sub, _ = hub.load_submission(plan["verification_of"])
    if (plan.get("submission_patch_sha256", sub["patch_sha256"]) != sub["patch_sha256"]
            or plan.get("task_id", sub["task_id"]) != sub["task_id"]):
        raise ValueError("中断实验与当前提交不匹配")
    task = hub.get_task(sub["task_id"])
    hub.check_baseline(task)
    verifier = node.identity(cfg, agent=(plan.get("node") or {}).get("agent_id"))
    status = hub.verification_status(sub, task, verifier, runs_dir=run.parent, formal_workload=plan)
    if status["eligible"]:
        hub.assert_workload_matches(task, plan, context="中断复验", formal=True)
        if hub.scenario(plan) != hub.scenario(sub["workload"]):
            raise ValueError("中断复验与提交场景不一致")
    return status


def _next(run, locks_dir, verifications, cfg):
    plan = _read(run / "plan.json")
    change = _read(run / "change.json")
    diagnosis = _read(run / "diagnosis.json")
    workspace = ["--workspace", plan["workspace"]] if plan.get("workspace") else []

    parent = (plan.get("environment") or _read(run / "scope.json")).get("local_parent")
    prefix = ["local", node.sanitize_id(parent)] if parent else []

    def step(stage, reason, args=None, npu=False):
        return {
            "run": run.name, "stage": stage, "reason": reason, "needs_npu": npu,
            "command": shlex.join(["python", "lab.py", *prefix, *args]) if args else None,
        }

    def current_stage(status):
        stage = status["stage"]
        item = step(stage, f"当前提交阶段为 {stage}，不再按旧计划重试，请查看 board")
        item.update(failures=status["failures"], token_alerts=status["token_alerts"])
        return item

    if plan.get("mode") == "replay":
        return step("done", "离线回放结束")
    if (run / "manifest.json").exists():
        manifest = _read(run / "manifest.json")
        validate_files(run, {name: manifest[name] for name in ("plan.json", "result.json")})
        result = _read(run / "result.json")
        verdict = result["verdict"]
        if verdict != "review_signal":
            item = step("done", f"已判定 {verdict}，可生成本地复盘草稿", ["learn", run.name, "--draft"])
            item["category"] = "numerical" if result.get("mismatches") or verdict in (
                "reject_tokens", "patch_tokens", "unstable_reference", "unstable_baseline") else "performance"
            return item
        record = verifications.get((plan.get("verification_of"), run.name), {})
        if record and record["manifest_sha256"] != digest(run / "manifest.json"):
            return step("inspect", "复验记录与本地证据不一致")
        attribution = _read(run / "attribution.json")
        if attribution and attribution.get("evidence", {}).get("manifest_sha256") != digest(run / "manifest.json"):
            return step("inspect", "归因记录与本地证据不一致")
        if plan.get("verification_of") and attribution:
            if not record.get("attribution_verdict"):
                return step("inspect", "归因仅在本机，先同步复验记录，再用原证据重试 attest")
            if (record["attribution_verdict"] != attribution["verdict"]
                    or record["attribution_sha256"] != digest(run / "attribution.json")):
                return step("inspect", "本机与共享归因不一致")
        if plan.get("verification_of") and plan.get("submission_patch_sha256") and record:
            if parent != (cfg or {}).get("local_parent"):
                return step("inspect", "请在原父工作区核对复验状态", ["next", run.name])
            status = _retry_status(run, plan, cfg)
            if status["stage"] not in ("attest", "attest_self"):
                return current_stage(status)
        if attribution or record.get("attribution_verdict"):
            decision = attribution.get("verdict") or record["attribution_verdict"]
            draft = ["learn", run.name, "--draft"] if decision in ("not_activated", "correctness_failed") else None
            return step("done", f"归因已完成 {decision}", draft)
        if not plan.get("verification_of") and not plan.get("combination"):
            manifest_sha = digest(run / "manifest.json")
            for sub in hub.list_submissions(task_id=plan.get("task_id")):
                if (sub.get("source_run") == run.name
                        and (sub.get("dev_result") or {}).get("manifest_sha256") == manifest_sha):
                    hub.load_submission(sub["submission_id"])
                    return step("submitted", "开发计时已交接，查看独立复验进度", ["board"])
        if plan.get("blocks", 0) < MIN_CONFIRM_BLOCKS:
            return step("retest", "一组仅供初筛。提交候选后用 verify-submission 另起至少两组 ABBA 复验")
        if not confirmation_signal(result, plan["blocks"]):
            return step("inspect", "ABBA 实测组数与计划不符")
        if plan.get("combination"):
            return step("attest", "复核各开关的双卡证据后用 advance-baseline 确认新工作区")
        return step("attest", "准备双卡归因文件后执行，已有证据可直接使用",
                    ["attest", run.name, "--evidence", str(run / "l4.json")])
    holder = _device_owner(plan, locks_dir)
    if holder.get("run") == run.name:
        return step("running", "本轮正在占用设备，等待当前进程结束")
    if plan.get("verification_of"):
        if parent != (cfg or {}).get("local_parent"):
            return step("inspect", "请在原父工作区核对复验状态", ["next", run.name])
        status = _retry_status(run, plan, cfg)
        if not status["eligible"]:
            return current_stage(status)
        previous = plan.get("confirmation_decision") or {}
        if (previous.get("recommendation") == "defer"
                or hub.confirmation_budget(status, plan)["recommendation"] == "defer"):
            return step("defer", "历史信号不足，先检查预筛或安排抽检，不能自动重试", ["board"])
    if plan.get("combination"):
        if parent != (cfg or {}).get("local_parent"):
            return step("inspect", "请在原父工作区复核组合", ["next", run.name])
        for part in plan["combination"]:
            sub, task, _, _ = hub.promotion_evidence(part["id"], hub.HUB, runs_dir=run.parent,
                                                      allow_self=len(plan["combination"]) == 1)
            if (task.get("promoted_submission") != part["id"] or sub["patch_sha256"] != part["patch_sha256"]
                    or sub["flag"] != part["flag"]):
                return step("inspect", "组合中的晋升版本或开关已变化，请核对后重新规划")
    if measurement_started(run):
        retry = _retry_command(run, plan)
        if "--reuse-profile" in retry:
            return step("interrupted", "保留中断现场，先在干净基线上复用原始采集，计时须重新完整执行", retry)
        return step("interrupted", "计时已开始但缺少完整结案记录，保留现场并使用新编号", retry, True)
    if plan.get("verification_of") or plan.get("combination"):
        return step("retry", "隔离工作区实验未进入计时，用新编号重试", _retry_command(run, plan), True)
    if not (run / "inputs.json").is_file() and plan:
        if plan.get("profile_source"):
            return step("retry", "采集复用交接中断，以原来源重新检查，不启动引擎", _retry_command(run, plan))
        return step("retry", "尚未完成采集交接，检查运行环境并保留原始数据", _retry_command(run, plan), True)
    if not plan and not (run / "ask-msagent.md").is_file():
        return step("inspect", "实验计划未生成，检查失败记录", ["learn", run.name, "--draft"])
    if not diagnosis.get("target"):
        if diagnosis.get("missing") or diagnosis.get("observation"):
            return step("diagnose", "补充缺失的诊断证据并填写目标")
        return step("diagnose", "分析采集数据，或手动填写 diagnosis.json", ["diagnose", run.name, *workspace])
    if not plan:
        return step("done", "离线分析完成")
    if not (run / "review.json").is_file():
        return step("check", "填写 change.json 的开关、动作与查重说明后检查", ["check", run.name, *workspace])
    if change.get("numerical_passed") is not True or not all(
        str(change.get(key) or "").strip() for key in ("change", "test")
    ):
        return step("implement", "完成候选实现与数值测试，记录 change、test 和 numerical_passed")
    # A positive Quick hands off to an independent verifier. Inspect only the
    # latest registered attempt, including failures, before suggesting NPU work.
    from tools import pipeline

    attempt = pipeline.latest_attempt(run.parent / ".pipeline", run.name, required=False)
    if attempt:
        if holder.get("stage") == "pipeline-quick" and holder.get("run") == attempt[0].name:
            return step("running", "本轮 Quick 正在运行，等待预筛完成")
        result = pipeline.report(run.name)
        if result.get("handoff"):
            return step("submitted", "该预筛已经交接，查看独立复验进度", ["board"])
        row = next(c for c in result["candidates"] if c["run"] == run.name)
        if row["recommendation"] != "verify":
            return step("inspect" if row["recommendation"] == "blocked" else "defer",
                        f"Quick 建议 {row['recommendation']}，先看预筛证据，暂不追加计时",
                        ["pipeline", "report", run.name])
        if not plan.get("task_id"):
            return step("submit", "Quick 已通过，核对任务和交接条件后用 submit --from-quick 提交",
                        ["pipeline", "report", run.name])
    if plan.get("task_id"):
        task = hub.get_task(plan["task_id"])
        if task["status"] in ("closed", "promoted"):
            return step("done", "任务已经结束，无需追加计时或交接", ["board"])
        try:
            hub.check_task_owner(task, node.identity())
        except ValueError as exc:
            return step("inspect", f"先核对任务状态与验收结论，暂停计时和交接。{exc}", ["board"])
    if attempt:
        return step("submit", "Quick 已通过，核对任务的验收场景后直接交接，跳过开发 ABBA",
                    ["submit", run.name, "--task", plan["task_id"], "--from-quick"])
    command = ["pipeline", "screen", run.name]
    if holder:
        return step("waiting", "设备占用记录显示其他实验仍在运行，释放后重试", command, True)
    return step("screen", "先做 Quick。若任务要求整请求收益，预筛前指定 --min-e2e-gain", command, True)


def next_runs(root, name, locks_dir, records, *, cfg=None):
    paths = [root / node.sanitize_id(name, "run")] if name else sorted(root.glob("*"))
    verifications = {(v.get("submission_id"), v["run_id"]): v for v in records if v.get("run_id")}
    rows = []
    for run in paths:
        if run.is_symlink() or not run.is_dir() or run.name.startswith("."):
            continue
        if not any((run / f).is_file() for f in ("plan.json", "ask-msagent.md", "failures.jsonl")):
            continue
        try:
            item = _next(run, locks_dir, verifications, cfg)
            if item["stage"] in ("retry", "interrupted", "inspect"):
                category = _last_error(run).get("category")
                if category:
                    item["category"] = category
            rows.append(item)
        except (OSError, ValueError, TypeError, KeyError) as exc:
            rows.append({"run": run.name, "stage": "inspect", "reason": str(exc),
                         "needs_npu": False, "command": None})
    if name and not rows:
        raise ValueError(f"未找到实验 {name}")
    return rows


def _snapshot_sources(run, filename):
    match = re.fullmatch(r"(ask-msagent(?:-opportunities)?)\.([0-9a-f]{64})\.history_refs\.json", filename)
    if not match:
        raise ValueError("历史引用文件名无效")
    stem, sha = match.groups()
    prompt = run / f"{stem}.{sha}.md"
    if not prompt.exists():
        prompt = run / f"{stem}.md"
    snapshot = run / filename
    if (prompt.is_symlink() or not prompt.is_file() or digest(prompt) != sha
            or snapshot.is_symlink() or not snapshot.is_file()):
        raise ValueError("历史引用对应的原始提示或快照缺失、已变化")
    items = json.loads(snapshot.read_text())
    if not prompt.read_text().endswith(json.dumps(items, ensure_ascii=False)):
        raise ValueError("历史引用与提示不一致")
    return [item["source"] for item in items]


def history_refs(run):
    """Select the current prompt versions only when creating the draft."""
    refs = {}
    for name in ("ask-msagent", "ask-msagent-opportunities"):
        prompt = run / f"{name}.md"
        if not prompt.is_file():
            continue
        snapshot = run / f"{name}.{digest(prompt)}.history_refs.json"
        if not snapshot.is_file():
            continue
        for source in _snapshot_sources(run, snapshot.name):
            refs.setdefault(source, []).append(snapshot.name)
    return refs


def _fields(item, *names):
    if not isinstance(item, dict) or any(not isinstance(item.get(k, ""), str) for k in names):
        raise ValueError("复盘字段需为文本")
    return {k: item.get(k, "").strip() for k in names}


def _decisions(run, draft, has_result):
    hashes = draft.get("history_sha256", {})
    if not isinstance(hashes, dict):
        raise TypeError("历史引用快照摘要无效")
    seen = set()
    snapshots = {}
    decisions = []
    for row in draft.get("history_refs", []):
        entry = _fields(row, "source", "action", "reason", "changed", "outcome")
        if not entry["action"]:
            continue
        source = entry["source"]
        prompts = row.get("prompts")
        if source in seen or entry["action"] not in ("adopted", "modified", "ignored", "retried"):
            raise ValueError("历史来源不在本轮提示中、重复或决策无效")
        if (not isinstance(prompts, list) or not prompts or not all(isinstance(p, str) for p in prompts)
                or len(prompts) != len(set(prompts))):
            raise ValueError("请保留历史来源对应的提示快照")
        for name in prompts:
            if name not in snapshots:
                snapshots[name] = _snapshot_sources(run, name)
                if "history_sha256" in draft:
                    validate_files(run, {name: hashes.get(name)})
            if source not in snapshots[name]:
                raise ValueError("历史来源不在原始提示中")
        seen.add(source)
        _review_fields(entry, has_result)
        decisions.append(dict(entry, prompts=prompts))
    return decisions


def _review_fields(entry, has_result):
    if not entry["reason"] or (entry["action"] == "retried" and not entry["changed"]):
        raise ValueError("请说明决策原因和重试条件变化")
    if entry["outcome"] not in ("", "supported", "neutral", "misleading", "inconclusive"):
        raise ValueError("经验复盘结果无效")
    if entry["outcome"] and not has_result:
        entry["outcome"] = "inconclusive"


def _agent_decisions(run, plan, draft):
    """Allow manual redaction and outcome review, retaining the actual source, stage and action."""
    if not draft.get("agent_decisions"):
        return [], []
    report = coding.report(run, plan)
    records = {r["stage"]: r for r in report["stages"]}
    choices = {(r["stage"], row["source"]): row["action"]
               for r in records.values() for row in r["decisions"]}
    decisions, refs = [], set()
    for row in draft["agent_decisions"]:
        entry = _fields(row, "stage", "record_sha256", "source", "action", "reason", "changed", "outcome")
        if not entry["action"]:
            continue
        stage = entry["stage"]
        if (choices.pop((stage, entry["source"]), None) != entry["action"]
                or records[stage]["record_sha256"] != entry["record_sha256"]):
            raise ValueError("请保留 Agent 原始阶段、来源、取舍和调用摘要")
        record = records[stage]
        refs.add(f"runs/.coding/{run.name}/{stage}/record.json#{entry['record_sha256']}")
        proofs = []
        measured = False
        for key in record["subsequent"]:
            obs = report["observations"][key]
            if obs["stage"] == "measurement":
                measured = True
            if obs["stage"] == "verification" and obs["independent"] and obs["primary_gain"] is not None:
                proofs.append(f"{key}#{obs['evidence_sha256']}")
        refs.update(proofs)
        _review_fields(entry, measured or proofs)
        decisions.append(dict(entry, identity=record["identity"], verification_refs=proofs))
    return decisions, sorted(refs)


def _context(plan):
    """Only compare fully identified live workloads. Never publish local paths."""
    env = plan.get("environment", {})
    runtime = env.get("runtime", {})
    hardware = (plan.get("node") or runtime.get("node", {})).get("hardware_tag")
    engine = dict(plan.get("engine", {}))
    engine.pop("model", None)
    if (plan.get("mode") != "live" or not hardware or not env.get("commit") or not env.get("host_commit")
            or not runtime.get("versions") or not engine or not env.get("model_files")):
        return None
    try:
        workload = hub.canonical_workload(plan)
    except (ValueError, KeyError, TypeError):
        return None
    return hub.canonical_sha256([hardware, env["commit"], env["host_commit"], runtime["versions"],
                                 env["model_files"], env.get("weights_stat"), engine, plan.get("baseline"), workload])


def _proof(run, plan):
    if plan.get("mode") != "live" or not (run / "manifest.json").is_file():
        return None
    if not (run / "result.json").is_file():
        return None
    local_result(run, plan)
    return f"runs/{run.name}/manifest.json#{digest(run / 'manifest.json')}"


def _failure_evidence(run):
    """Identify a recorded failure locally without publishing logs or test output."""
    error = _last_error(run)
    if (error.get("status") == "invalid_experiment"
            and all(isinstance(error.get(k), str) and error[k].strip() for k in ("stage", "error"))):
        return "failures.jsonl"
    change = _read(run / "change.json")
    if (change.get("numerical_passed") is False
            and isinstance(change.get("test"), str) and change["test"].strip()):
        return "change.json"
    return None


def _started(run):
    # Compare real experiment timestamps, never use a checkout's file modification time.
    for name in ("profile.command.json", "R0.command.json"):
        path = run / name
        manifest = _read(run / "manifest.json")
        if manifest and (not path.is_file() or manifest.get(name) != digest(path)):
            continue
        stamp = _read(path).get("start")
        if stamp:
            try:
                value = dt.datetime.fromisoformat(stamp)
                if value.tzinfo:
                    return value.timestamp()
            except (TypeError, ValueError):
                pass
    return None


def _improvement(run, draft, context, parent):
    raw = draft.get("improvement")
    if raw is not None and not isinstance(raw, dict):
        raise ValueError("每轮至多记录一项改进")
    if not raw or not any(raw.values()):
        return None
    item = _fields(raw, "type", "problem", "condition", "proposal", "validation", "stage", "change_ref", "test")
    if item["type"] not in ("tool", "workflow", "rule") or not all(
        item[k] for k in ("problem", "condition", "proposal", "validation")
    ):
        raise ValueError("请填写改进类型、问题、适用条件、方案与验证方法")
    stage = item["stage"]
    if stage not in ("proposed", "implemented", "tested", "pending_validation", "failed", "withdrawn"):
        raise ValueError("改进阶段无效")
    if stage in ("implemented", "tested", "pending_validation") and not item["change_ref"]:
        raise ValueError("需要代码提交或文档变更引用")
    if stage in ("tested", "pending_validation", "failed") and not item["test"]:
        raise ValueError("需要测试或检查结果")
    followups = []
    seen = {run.name}
    for row in raw.get("followups", []):
        check = _fields(row, "run", "condition", "outcome", "observation")
        name = node.sanitize_id(check["run"], "复查编号")
        other = run.parent / name
        if name in seen or other.is_symlink():
            raise ValueError("复查需要不同的真实实验编号")
        seen.add(name)
        if check["outcome"] not in ("effective", "regressed", "neutral", "inconclusive"):
            raise ValueError("复查结果无效")
        plan = _read(other / "plan.json")
        other_context = _context(plan)
        if other.exists() and _review_parent(other, plan) != parent:
            raise ValueError("复查必须在相同父工作区")
        proof = _proof(other, plan)
        start, later = _started(run), _started(other)
        comparable = bool(context and context == other_context and check["condition"] == item["condition"]
                          and start is not None and later is not None and start < later)
        followups.append(dict(check, evidence=proof, context=other_context, comparable=comparable))
    return dict(item, followups=followups)


def save_review(run, author, parent=None):
    """Explicitly publish whitelisted draft fields to the selected (possibly private) Hub."""
    draft = _read(run.parent / ".drafts" / f"{run.name}.json")
    plan = _read(run / "plan.json")
    if draft.get("run") != run.name or run.is_symlink():
        raise ValueError("请先生成并核对本轮草稿")
    if _review_parent(run, plan) != parent:
        raise ValueError("复盘须在原实验的本机父工作区执行")
    proof = _proof(run, plan)
    decisions = _decisions(run, draft, bool(proof))
    agent_decisions, agent_refs = _agent_decisions(run, plan, draft)
    context = _context(plan)
    improvement = _improvement(run, draft, context, parent)
    if not decisions and not agent_decisions and not improvement:
        raise ValueError("没有需要保存的决策或改进")
    # A change template exists as soon as profiling finishes, even before any test.
    # Other machines can see the references but cannot inspect the local files.
    manifest = _read(run / "manifest.json")
    files = {}
    refs = [proof] if proof else []
    for name in ("failures.jsonl", "change.json", "attribution.json", "plan.json"):
        path = run / name
        if path.is_symlink():
            raise ValueError(f"复盘证据不能使用符号链接 {name}")
        if name in manifest:
            files[name] = manifest[name]
        elif path.is_file():
            files[name] = digest(path)
    failure = None if manifest else _failure_evidence(run)
    validate_files(run, files)
    file_refs = {name: f"runs/{run.name}/{name}#{sha}" for name, sha in files.items()}
    refs.extend(file_refs.values())
    if not refs:
        raise ValueError("缺少原始实验证据")
    for name in sorted({name for decision in decisions for name in decision["prompts"]}):
        refs.append(f"runs/{run.name}/{name}#{digest(run / name)}")
    if improvement:
        refs.extend(row["evidence"] for row in improvement["followups"] if row["evidence"])
    payload = {"history_refs": decisions, "improvement": improvement, "context": context}
    indexing = {}
    if agent_decisions:
        meta = experience._metadata(run, plan)
        tags = sorted(set([meta["flag"], meta["method"], *meta["hot_ops"]]) - {""})
        indexing = dict(task_id=meta["task_id"], target=meta["target"], tags=tags)
        payload["agent_decisions"] = agent_decisions
        refs.extend(agent_refs)
    if failure in file_refs:
        payload["failure_evidence"] = file_refs[failure]
    key = hub.canonical_sha256([author["node_id"], run.name])[:16]
    note_id = f"rsi-{run.name[:36]}-{key}"
    path = hub.HUB / "notes" / f"{note_id}.json"
    body = improvement["problem"] if improvement else "本轮历史经验决策与复查"
    if path.exists():
        old = _read(path)
        if old.get("author") != author or old.get("run_id") != run.name or not old.get("rsi"):
            raise ValueError("不能覆盖其他 Agent 的复盘")
        current = {row["source"]: row["prompts"] for row in decisions}
        for row in old["rsi"]["history_refs"]:
            if current.get(row["source"]) != row["prompts"]:
                raise ValueError("请保留已有决策记录及原始提示")
        retained = {(r["stage"], r["source"], r["record_sha256"]) for r in agent_decisions}
        for row in old["rsi"].get("agent_decisions", []):
            if (row["stage"], row["source"], row["record_sha256"]) not in retained:
                raise ValueError("请保留已有 Agent 决策记录")
        previous = old["rsi"].get("improvement")
        if previous and (not improvement or previous["problem"] != improvement["problem"]):
            raise ValueError("已有改进请保留，放弃时标记 withdrawn")
        if previous:
            past = {row["run"] for row in previous["followups"]}
            if past.difference(row["run"] for row in improvement["followups"]):
                raise ValueError("请保留已有的复查记录")
        hub._write_atomic(path, dict(old, body=body, rsi=payload, evidence_refs=refs, updated_at=node.utc_now(),
                                     **indexing))
    else:
        hub.add_note(note_id, kind="decision", title=f"研发复盘 {run.name}", body=body,
                     phase=plan.get("phase", "both"), run_id=run.name, author=author,
                     evidence_refs=refs, rsi=payload, **indexing)
    return path


def _peers(run, plan, parent, context):
    task = plan.get("task_id")
    if not isinstance(task, str) or not task.strip():
        return
    for folder in sorted((run.parent / ".coding").glob("*")):
        peer = run.parent / folder.name
        if peer == run or folder.is_symlink() or peer.is_symlink() or (peer / "plan.json").is_symlink():
            continue
        try:
            other = _read(peer / "plan.json")
            if _review_parent(peer, other) != parent or _context(other) != context:
                continue
            path = run.parent / ".drafts" / f"{peer.name}.json"
            if path.is_symlink():
                continue
            prior = _read(path)
            if "proposal_key" in prior:
                key = prior["proposal_key"]
                if not isinstance(key, str) or not experience.SHA.fullmatch(key):
                    continue
                yield key, None
            if isinstance(other.get("task_id"), str) and other["task_id"].strip() not in ("", task.strip()):
                if records := coding.analyzed_receipts(peer, other):
                    yield None, records[-1]
        except experience.INVALID:
            # A damaged or incomplete peer is never evidence for this draft.
            continue


def draft_lesson(run, parent=None):
    """Keep one editable note outside the run's immutable manifest."""
    if run.is_symlink() or (run / "plan.json").is_symlink():
        raise ValueError("实验归属不能使用符号链接")
    plan = _read(run / "plan.json")
    # Legacy failures before plan creation had no scope marker or parent.
    marker = run / "scope.json"
    known = parent or plan.get("environment") or marker.exists() or marker.is_symlink()
    if (known or (run.parent / ".coding" / run.name).exists()) and _review_parent(run, plan) != parent:
        raise ValueError("复盘须在原实验的本机父工作区执行")
    records = coding.analyzed_receipts(run, plan)
    agent_decisions = coding.choices(records)
    lesson = experience.lesson(run, plan, records=records)
    dest = run.parent / ".drafts" / f"{run.name}.json"
    if dest.is_symlink() or dest.parent.is_symlink():
        raise ValueError("复盘草稿不能使用符号链接")
    dest.parent.mkdir(exist_ok=True)
    with node._workspace_lock(dest.parent, exclusive=True):
        existing = dest.exists()
        draft = _read(dest) if existing else _new_draft(run, plan, agent_decisions, lesson)
        rows = draft.get("agent_decisions", [])
        seen = {(row["stage"], row["source"]) for row in rows}
        additions = [row for row in agent_decisions if (row["stage"], row["source"]) not in seen]
        if additions:
            draft["agent_decisions"] = rows + additions
        suggestion = None
        if (records and isinstance(draft.get("improvement"), dict)
                and "proposal_key" not in draft and not any(draft["improvement"].values())):
            context = _context(plan)
            suggestion = proposals.suggest(records[-1], plan=plan, parent=parent, context=context,
                                           peers=_peers(run, plan, parent, context))
            if suggestion:
                draft.update(suggestion)
        if not existing or additions or suggestion:
            hub._write_atomic(dest, draft)
    return dest


def _new_draft(run, plan, agent_decisions, lesson):
    diagnosis = _read(run / "diagnosis.json")
    result = _read(run / "result.json")
    change = _read(run / "change.json")
    attribution = _read(run / "attribution.json")
    facts = []
    if result:
        facts.append({"kind": result["verdict"], "source": "result.json",
                      "mismatches": len(result.get("mismatches", [])), "arm": result.get("stopped_at")})
    if change.get("numerical_passed") is False:
        facts.append({"kind": "correctness_failed", "source": "change.json"})
    if attribution:
        facts.append({"kind": attribution["verdict"], "source": "attribution.json"})
        for rank, counts in attribution.get("evidence", {}).get("ranks", {}).items():
            if counts.get("fallback"):
                facts.append({"kind": "fallback", "rank": rank, "count": counts["fallback"],
                              "source": "attribution.json"})
    error = _last_error(run)
    if error:
        message = str(error.get("error", ""))
        if "占用" in message or "抢锁" in message:
            kind = "device_busy"
        elif "NPU 不可用" in message or "npu-smi" in message or "缺卡" in message:
            kind = "device_unavailable"
        else:
            kind = "execution_error"
        facts.append({"kind": kind, "stage": error.get("stage"), "source": "failures.jsonl"})
    sources = history_refs(run)
    if not facts and not sources and not agent_decisions and not diagnosis.get("hypothesis"):
        raise ValueError("没有可复盘的结果或失败记录")
    snapshots = {name for prompts in sources.values() for name in prompts}
    scope = experiment_scope.scope(plan)
    return {
        "run": run.name, "phase": plan.get("phase"),
        "target": experience.target_path(diagnosis.get("target", "")),
        "evidence_dir": f"runs/{run.name}", "observations": facts, "cause": "",
        "applies_when": scope, "workload": hub.scenario(plan) if scope["workload"] else None,
        "retry_when": "", **lesson,
        "history_sha256": {name: digest(run / name) for name in sorted(snapshots)},
        "history_refs": [
            {"source": src, "prompts": prompts, "action": "", "reason": "", "changed": "", "outcome": ""}
            for src, prompts in sources.items()
        ],
        "improvement": {
            "type": "", "problem": "", "condition": "", "proposal": "", "validation": "",
            "stage": "", "change_ref": "", "test": "", "followups": [],
        },
    }
