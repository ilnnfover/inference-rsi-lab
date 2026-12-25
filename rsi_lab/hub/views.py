"""Build the task board, verification queue and recommended actions."""

from rsi_lab.core.evidence import formal_protocol, schedule
from rsi_lab.hub.records import OPP_PRIORITIES, _parse_ts, _preferred_opportunities, confirmation, is_claim_expired, workload_sha256


def latest_submissions(submissions):
    """Select one current submission per task, breaking timestamp ties by ID."""
    return {s["task_id"]: s["submission_id"]
            for s in sorted(submissions, key=lambda s: (s["submitted_at"], s["submission_id"]))}


def inactive_reason(task, sid, latest):
    if task["status"] == "closed":
        return "closed"
    if task["status"] == "promoted":
        return None if sid == task.get("promoted_submission") else "superseded"
    if task["mode"] == "solo" and sid != latest[task["task_id"]]:
        return "superseded"
    return None


def _verification_decision(sub, task, assessment, latest, leased, alerts, verifier=None):
    """Apply scheduling rules without changing the measured verdict or promotion votes."""
    sid = sub["submission_id"]
    independent = verifier is None or any(verifier[k] != sub["author"][k] for k in ("node_id", "agent_id"))
    stage = inactive_reason(task, sid, latest) or assessment["stage"]
    if stage == "promote" and task["status"] == "promoted":
        stage = "promoted"
    if stage not in ("closed", "superseded", "revise") and not assessment["failures"]:
        if alerts:
            stage = "inspect" if any("integrity_error" in a for a in alerts) else "inspect_tokens"
        elif leased:
            stage = "verifying"
    eligible = stage in ("verify", "retest") or (
        independent and stage in ("attest_self", "promote_self", "self_verified"))
    return {"stage": stage, "protocol": formal_protocol(sub.get("action")), "independent": independent,
            "eligible": eligible and not assessment["failures"],
            "failures": assessment["failures"], "token_alerts": alerts,
            "screening": assessment["screening"],
            "latest_independent": assessment.get("latest_independent")}


def confirmation_budget(status, workload, observations=(), *, audit=False):
    """Decide whether to spend a full run. This never changes the eligibility or the measured verdict."""
    stage = status["stage"]
    screen = status["screening"]
    latest = status["latest_independent"]
    blockers = [] if status["eligible"] else [stage]
    blockers.extend(r["next"] for r in observations if r["next"] != "needs_full_verify")
    reason = None
    # Any comparable positive Quick retains the candidate. Never average across launches.
    if blockers:
        action = "blocked"
    else:
        if observations:
            if all(r["gain"] <= min(r["noise_floor"], workload["noise_floor"]) + 1e-12 for r in observations):
                reason = "quick_within_floor"
        elif (stage == "retest" and latest and latest["verdict"] == "within_noise"
              and latest["workload_sha256"] == workload_sha256(workload)):
            reason = "independent_within_noise"
        elif stage == "verify" and screen and screen["verdict"] in ("within_noise", "needs_retest"):
            reason = "development_" + screen["verdict"]
        action = "defer" if reason else "confirm"
    starts = len(schedule(workload["blocks"], status.get("protocol", "legacy")))
    admitted = action == "confirm" or (audit and action == "defer")
    return {
        "recommendation": action, "defer_reason": reason, "blocked_by": blockers,
        "audit": audit, "formal_starts": starts, "planned_starts": starts if admitted else 0,
        "quick_suggested": action == "confirm" and stage == "verify" and not screen and not observations,
    }


def build_board(snapshot, *, claims, conflicts, leases, alerts):
    opps = snapshot.opportunities
    tasks = snapshot.tasks
    subs = snapshot.submissions
    verifs = snapshot.verifications
    notes = snapshot.notes
    preferred_ids = {o["opportunity_id"] for o in _preferred_opportunities(opps).values()}
    open_opps = [o for o in opps if o["status"] == "open" and o["opportunity_id"] in preferred_ids]

    pending_independent = []
    actions = []
    stages = {}
    latest = latest_submissions(subs)
    for s in subs:
        sid = s["submission_id"]
        task = snapshot.tasks_by_id.get(s["task_id"])
        if not task or inactive_reason(task, sid, latest):
            continue
        assessment = snapshot.assess(s)
        status = _verification_decision(s, task, assessment, latest, sid in leases, alerts.get(sid, []))
        stage = status["stage"]
        if stage == "promoted":
            continue
        stages[sid] = stage
        screening = assessment["screening"]
        priority = "medium"
        if screening and screening["verdict"] != "quick_screen":
            priority = "high" if screening["verdict"] == "review_signal" else "low"
        if stage in ("retest", "paused"):
            priority = "low"
        if "invalid_evidence" in status["failures"]:
            budget = {"recommendation": "blocked", "planned_starts": 0, "formal_starts": None}
        else:
            workload = confirmation(s["workload"], task.get("confirmation"))
            budget = confirmation_budget(status, workload)
        actions.append({"task_id": s["task_id"], "submission_id": sid, "stage": stage,
                        "screening": screening, "priority": priority, "failures": status["failures"],
                        "token_alerts": status["token_alerts"], "latest_independent": status["latest_independent"],
                        **budget})
        if budget["recommendation"] == "confirm" and stage != "retest":
            pending_independent.append(
                {
                    "submission_id": sid,
                    "submission_kind": s.get("submission_kind", "verified_run"),
                    "task_id": s["task_id"],
                    "approach": s["approach"],
                    "flag": s["flag"],
                    "author": f"{s['author']['node_id']}/{s['author']['agent_id']}",
                    "stage": stage,
                    "priority": priority,
                    "screening": screening,
                    "phase": s["phase"],
                    "dev_verdict": screening["verdict"] if screening else "pre_verify",
                    **budget,
                }
            )

    for rows in (actions, pending_independent):
        rows.sort(key=lambda row: OPP_PRIORITIES.index(row["priority"]))

    releases = {}
    for claim in claims:
        if claim["status"] in ("released", "abandoned"):
            tid = claim["task_id"]
            if tid not in releases or _parse_ts(claim["updated_at"]) > _parse_ts(releases[tid]["updated_at"]):
                releases[tid] = {k: claim.get(k) for k in ("claim_id", "status", "updated_at", "note")}
    task_summaries = []
    for t in tasks:
        tid = t["task_id"]
        t_claims = [c for c in claims if c["task_id"] == tid and c["status"] == "active" and not is_claim_expired(c)]
        t_subs = [s for s in subs if s["task_id"] == tid]
        t_verifs = [v for v in verifs if v["task_id"] == tid and v["independent"]]
        stage = "develop" if t_claims else "claim"
        if t["status"] in ("promoted", "closed"):
            stage = stages.get(t.get("promoted_submission"), "done")
        elif t["mode"] == "competitive":
            stage = "compete"
        elif t_subs:
            stage = stages[latest[tid]]
        elif not t_claims and any(c["task_id"] == tid and c["status"] == "active" and is_claim_expired(c)
                                  for c in claims):
            stage = "takeover"
        task_summaries.append(
            {
                "task_id": tid,
                "title": t["title"],
                "baseline_version": t.get("baseline_version"),
                "mode": t["mode"],
                "status": t["status"],
                "stage": stage,
                "last_release": releases.get(tid) if stage in ("claim", "takeover") else None,
                "phase": t["phase"],
                "target": t["target"],
                "workload_locked": t.get("workload_locked", False),
                "workload_sha256": (t.get("workload_sha256") or "")[:12],
                "active_claims": [
                    {
                        "claim_id": c["claim_id"],
                        "owner": f"{c['owner']['node_id']}/{c['owner']['agent_id']}",
                        "approach": c["approach"],
                        "expires_at": c.get("expires_at"),
                        "transferred_from": (
                            f"{c['transferred_from']['owner']['node_id']}/{c['transferred_from']['owner']['agent_id']}"
                            if c.get("transferred_from")
                            else None
                        ),
                    }
                    for c in t_claims
                ],
                "submissions": len(t_subs),
                "independent_verifications": len(t_verifs),
                "promoted_submission": t.get("promoted_submission"),
                "verification_level": t.get("verification_level"),
            }
        )

    return {
        "summary": {
            "opportunities_open": len(open_opps),
            "opportunities_total": len(opps),
            "tasks": len(tasks),
            "active_claims": sum(
                1 for c in claims if c["status"] == "active" and not is_claim_expired(c)
            ),
            "claim_conflicts": len(conflicts),
            "submissions": len(subs),
            "verifications": len(verifs),
            "pending_independent_verification": len(pending_independent),
            "pending_formal_starts": sum(r["planned_starts"] for r in pending_independent),
            "deferred_formal_starts": sum(r["formal_starts"] for r in actions
                                          if r["recommendation"] == "defer" and r["stage"] != "retest"),
            "retest_planned_starts": sum(r["planned_starts"] for r in actions if r["stage"] == "retest"),
            "retest_deferred_starts": sum(r["formal_starts"] for r in actions
                                          if r["recommendation"] == "defer" and r["stage"] == "retest"),
            "notes": len(notes),
        },
        "claim_conflicts": conflicts,
        "open_opportunities": [
            {
                "opportunity_id": o["opportunity_id"],
                "priority": o["priority"],
                "phase": o["phase"],
                "target": o["target"],
                "ops": o["ops"],
                "title": o["title"],
                "expected_impact": o["expected_impact"],
                "recommended_mode": o["recommended_mode"],
                "author": f"{o['author']['node_id']}/{o['author']['agent_id']}",
            }
            for o in open_opps
        ],
        "tasks": task_summaries,
        "verification_claims": list(leases.values()),
        "mode_c_verification_queue": pending_independent,
        "submission_actions": actions,
        "recent_notes": [
            {
                "note_id": n["note_id"],
                "kind": n["kind"],
                "phase": n["phase"],
                "target": n["target"],
                "title": n["title"],
                "author": f"{n['author']['node_id']}/{n['author']['agent_id']}",
            }
            for n in notes[-10:]
        ],
    }


def suggested_actions(overview, task_ids, sub_ids):
    next_actions = []
    if overview["claim_conflicts"]:
        next_actions.append(
            {
                "mode": "CONFLICT",
                "action": "task release --status abandoned",
                "detail": f"检测到 {len(overview['claim_conflicts'])} 处跨服务器认领冲突，败者需先释放认领",
                "items": [c["task_id"] for c in overview["claim_conflicts"]],
            }
        )
    for stage, action, detail in (
        ("verify", "pipeline confirm --preview", "先核对正式启动预算，纯代码交接建议补 Quick，已有正向证据无需重复预筛"),
        ("defer", "pipeline confirm --preview", "暂缓正式复验，先检查噪声或顺序影响，可补可比 Quick 或显式抽检"),
        ("attest_self", "attest", "自复验信号达标，在原节点补充双卡归因"),
        ("self_verified", "verify-submission", "已有自验晋升，仅其他身份可补充独立结果"),
        ("promote_self", "task promote --allow-self", "可显式自晋升，仅计自复验，仍可独立复验"),
        ("retest", "verify-submission", "信号不足，换新 run 复测"),
        ("attest", "attest", "在复验机器补充双卡归因"),
        ("promote", "task promote", "复核后可晋升"),
        ("revise", "revise", "存在失败记录，检查后提交修订版"),
        ("inspect", "inspect", "复验证据或收益结论不一致，检查全部记录"),
        ("inspect_tokens", "inspect", "本机区域预筛有候选 token 首差，先复核同输入参考与 B0，再判断补丁影响"),
        ("paused", "inspect", "相同条件连续两次收益落在噪声内，暂停推荐复验。条件变化后可手动复测"),
    ):
        ids = [a["submission_id"] for a in overview["submission_actions"]
               if ("defer" if a["recommendation"] == "defer" else a["stage"]) == stage
               and (a["task_id"] in task_ids or a["submission_id"] in sub_ids)]
        if ids:
            screening = {a["submission_id"]: a["screening"] for a in overview["submission_actions"]
                         if a["submission_id"] in ids and a["screening"]}
            next_actions.append({"mode": "C", "stage": stage, "action": action, "detail": detail,
                                 "items": ids, "screening": screening})
    competing = [x for x in overview["tasks"] if x["mode"] == "competitive" and x["status"] in ("open", "active")]
    if competing:
        next_actions.append(
            {
                "mode": "B",
                "action": "task claim --approach ...",
                "detail": f"有 {len(competing)} 个竞争任务接受新思路实现（须遵守锁定 Workload）",
                "items": [x["task_id"] for x in competing],
            }
        )
    if overview["open_opportunities"]:
        next_actions.append(
            {
                "mode": "POOL",
                "action": "opp claim <opportunity_id>",
                "detail": f"优化机会池中有 {len(overview['open_opportunities'])} 个待认领机会",
                "items": [x["opportunity_id"] for x in overview["open_opportunities"]],
            }
        )
    unclaimed = [
        x for x in overview["tasks"] if x["stage"] in ("claim", "takeover")
    ]
    if unclaimed:
        next_actions.append(
            {
                "mode": "A",
                "action": "task claim",
                "detail": f"有 {len(unclaimed)} 个任务无人认领（默认跨机原子抢锁）",
                "items": [x["task_id"] for x in unclaimed],
                "last_releases": {x["task_id"]: x["last_release"] for x in unclaimed if x["last_release"]},
            }
        )
    return next_actions
