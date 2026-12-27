"""Read bound local coding evidence. Suggestions never grant execution or change a verdict."""

from rsi_lab import hub
from rsi_lab.agent import experience
from rsi_lab.core.evidence import digest, local_result, validate_files
from rsi_lab.runs import read_record

ACTIONS = {
    "omitted": ("候选未送达", "在原有引用上限内为该来源保留一席"),
    "ignored": ("已送达但未采纳", "在交接时补充一次对该来源适用条件的核对"),
    "adopted_failed": ("已采纳仍失败", "在沿用该经验前补一项针对原失败条件的数值测试"),
}


def _failure(run, plan, record):
    """Require a human-confirmed receipt link in the immutable measurement, not just timing."""
    if (not record["stage"].startswith("code") or plan.get("mode") != "live"
            or "verification_of" in plan or "combination" in plan):
        return None
    path = run / "manifest.json"
    if path.is_symlink():
        raise ValueError("复盘清单不能使用符号链接")
    manifest = read_record(path)
    required = ("candidate.patch", "change.json", "plan.json", "result.json")
    if not all(name in manifest for name in required):
        return None
    validate_files(run, {name: manifest[name] for name in required})
    change = read_record(run / "change.json")
    if (change.get("agent_record_sha256") != record["record_sha256"]
            or not (run / "candidate.patch").stat().st_size):
        return None
    result, _ = local_result(run, plan)
    if result["verdict"] != "reject_tokens" or not result["mismatches"]:
        return None
    return dict(run=run.name, record_sha256=record["record_sha256"],
                patch_sha256=manifest["candidate.patch"], manifest_sha256=digest(path))


def analyze(run, plan, records):
    """Annotate a local replay. Earlier stages never inherit the last attempt's result."""
    result = []
    for record in records:
        proof = _failure(run, plan, record) if record is records[-1] else None
        decisions = {row["source"]: row for row in record["decisions"]}
        candidates = record.get("candidate_sources")
        valid = (isinstance(candidates, list)
                 and all(isinstance(s, str) and s.strip() for s in candidates)
                 and len(set(candidates)) == len(candidates) and decisions.keys() <= set(candidates))
        conflict = "candidate_sources" in record and not valid
        analysis = []
        for source in candidates if valid else decisions:
            choice = decisions.get(source)
            category = "insufficient"
            if choice is None:
                category = "omitted"
            elif not conflict and not choice["changed"].strip():
                if choice["action"] == "ignored":
                    category = "ignored"
                elif proof and choice["action"] == "adopted":
                    category = "adopted_failed"
            analysis.append(dict(source=source, category=category))
        result.append(dict(record, failure_analysis=analysis, failure_evidence=proof))
    return result


def _issues(record):
    policy = record.get("policy_sha256")
    if (not record.get("failure_evidence") or not record.get("candidate_sources")
            or not isinstance(policy, str) or not experience.SHA.fullmatch(policy)
            or any(row["changed"].strip() for row in record["decisions"])):
        return []
    return [row for row in record["failure_analysis"] if row["category"] in ACTIONS]


def _legacy_context(plan: dict) -> str:
    """Recognize pre-#216 keys only after peers passed the full execution comparison."""
    env = plan["environment"]
    engine = {key: value for key, value in plan["engine"].items() if key != "model"}
    return hub.canonical_sha256([plan["node"]["hardware_tag"], env["commit"], env["host_commit"],
                                 env["runtime"]["versions"], env["model_files"], env["weights_stat"],
                                 engine, plan["baseline"], hub.canonical_workload(plan)])


def suggest(current, *, plan, parent, context, peers):
    """Return at most one local template across comparable runs and their prior drafts."""
    if not context or not (issues := _issues(current)):
        return None
    policy = current["policy_sha256"]
    previous = set()
    suggestion = None
    legacy_key = None
    for key, other in peers:
        if key:
            previous.add(key)
            continue
        if (suggestion or other.get("policy_sha256") != policy or not (matches := _issues(other))
                or other["failure_evidence"]["patch_sha256"] == current["failure_evidence"]["patch_sha256"]):
            continue
        for issue in issues:
            if issue not in matches:
                continue
            problem, proposal = ACTIONS[issue["category"]]
            legacy_key = hub.canonical_sha256([parent, _legacy_context(plan), policy, issue, proposal])
            suggestion = dict(
                proposal_key=hub.canonical_sha256([parent, context, policy, issue, proposal]),
                proposal_evidence=[other["failure_evidence"], current["failure_evidence"]],
                improvement=dict(
                    type="workflow", stage="proposed", change_ref="", test="", followups=[],
                    problem=f"两个任务均发生 token 分歧，历史来源 {issue['source']} {problem}，因果待查",
                    condition=(f"{plan['phase']}，batch={plan['batch']}，主指标 {plan['primary']}，"
                               f"父策略 {policy}，同工况 {context}"),
                    proposal=f"{proposal}，撤回时恢复父策略",
                    validation="同条件独立回放应减少重复失败，若未减少或误弃合法方案则否决",
                ),
            )
            break
    if suggestion and previous.isdisjoint((suggestion["proposal_key"], legacy_key)):
        return suggestion
    return None
