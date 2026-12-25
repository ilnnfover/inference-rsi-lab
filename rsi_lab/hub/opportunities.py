"""Opportunity discovery, reviews, notes and cross-task views."""

import json
from pathlib import Path

from rsi_lab.core import catalog
from rsi_lab.hub import views as hub_views
from rsi_lab.core import node

from .claims import DEFAULT_LEASE_HOURS


def _extract_run_evidence(hub, run_dir):
    """Extract verifiable profiling evidence summary & hashes from a local run directory."""
    run = Path(run_dir)
    if not run.is_dir():
        raise ValueError(f"未找到采集目录: {run}")
    ev = {"run_id": run.name}
    workload = None
    if (run / "plan.json").is_file():
        plan = hub._read_json(run / "plan.json")
        ev["plan_sha256"] = hub.digest(run / "plan.json")
        if plan.get("phase") in ("prefill", "decode"):
            workload = {
                "phase": plan["phase"],
                "batch": plan.get("batch", 32),
                "input_len": plan.get("input_len", 1024),
                "output_len": plan.get("output_len", 1 if plan["phase"] == "prefill" else 64),
                "decode_steps": plan.get("decode_steps"),
                "primary": plan.get("primary") or ("ttft_s" if plan["phase"] == "prefill" else "tpot_s"),
                "rounds": plan.get("rounds", 7),
                "blocks": plan.get("blocks", hub.SCREEN_BLOCKS),
                "noise_floor": plan.get("noise_floor", 0.01),
            }
    if (run / "profile.json").is_file():
        prof = hub._read_json(run / "profile.json")
        ev["profile_sha256"] = hub.digest(run / "profile.json")
        ev["top_ops"] = {
            r: [op.get("op_type") for op in info.get("top", [])[:5]]
            for r, info in prof.get("ranks", {}).items()
        }
    if (run / "alignment.json").is_file():
        align = hub._read_json(run / "alignment.json")
        ev["alignment_sha256"] = hub.digest(run / "alignment.json")
        ev["alignment_status"] = align.get("status")
        if align.get("groups"):
            g = align["groups"][0]
            ev["step_summary"] = {
                "samples": g.get("samples"),
                "kv_range": g.get("kv_range"),
                "p50_us": g.get("p50_us"),
                "p95_us": g.get("p95_us"),
                "worst_us": g.get("worst_us"),
            }
    if (run / "manifest.json").is_file():
        ev["manifest_sha256"] = hub.digest(run / "manifest.json")
    return ev, workload


def _check_duplicate(hub, opp, base, *, claiming=False, skipped=None):
    existing = hub._preferred_opportunities(hub.list_opportunities(base)).get(hub._opportunity_key(opp))
    if not existing:
        return False
    if skipped is not None:
        skipped[opp["opportunity_id"]] = existing["opportunity_id"]
        return True
    if not claiming or existing["opportunity_id"] != opp["opportunity_id"]:
        raise ValueError(f"重复优化机会，请查看已有机会 {existing['opportunity_id']}")


def create_opportunity(
    hub,
    opportunity_id,
    *,
    title,
    phase,
    target,
    observation,
    hypothesis,
    falsifier,
    method="",
    priority="medium",
    ops=None,
    expected_impact="",
    recommended_mode="solo",
    workload=None,
    tags=None,
    run_dir=None,
    evidence=None,
    author=None,
    hub_root=None,
    skipped=None,
):
    """Publish one lightweight optimization opportunity carrying the original workload (no raw traces)."""
    base = hub.ensure_layout(hub_root)
    oid = node.sanitize_id(opportunity_id, "opportunity_id")
    if priority not in hub.OPP_PRIORITIES:
        raise ValueError(f"优先级应为 {hub.OPP_PRIORITIES}，实际为 {priority!r}")
    if phase not in ("prefill", "decode", "both"):
        raise ValueError(f"阶段应为 prefill、decode 或 both，实际为 {phase!r}")
    if recommended_mode not in hub.TASK_MODES:
        raise ValueError(f"推荐模式应为 {hub.TASK_MODES}，实际为 {recommended_mode!r}")
    if recommended_mode == "competitive" and phase == "both":
        raise ValueError("推荐为 competitive 的机会必须指定具体阶段 prefill 或 decode")
    for label, val in (
        ("title", title),
        ("target", target),
        ("observation", observation),
        ("hypothesis", hypothesis),
        ("falsifier", falsifier),
    ):
        if not isinstance(val, str) or not val.strip():
            raise ValueError(f"发布优化机会缺少必填字段 {label}")
    path = base / "opportunities" / f"{oid}.json"
    if path.exists():
        raise ValueError(f"优化机会编号已存在: {oid}")

    norm_author = hub._normalize_identity(author or node.identity())
    ev = dict(evidence or {})
    run_wl = None
    if run_dir is not None:
        extracted, run_wl = hub._extract_run_evidence(run_dir)
        ev = dict(extracted, **ev)
    ev["observation"] = observation.strip()

    norm_wl = hub._build_workload(phase, workload, run_wl)
    pin = catalog.read("baseline")
    now_iso = node.utc_now()
    record = {
        "schema_version": 2,
        "opportunity_id": oid,
        "title": title.strip(),
        "status": "open",
        "priority": priority,
        "phase": phase,
        "target": target.strip(),
        "method": method.strip(),
        "ops": sorted({o.strip() for o in (ops or []) if o.strip()}),
        "evidence": ev,
        "hypothesis": hypothesis.strip(),
        "falsifier": falsifier.strip(),
        "expected_impact": expected_impact.strip(),
        "recommended_mode": recommended_mode,
        "workload": norm_wl,
        "workload_sha256": hub.workload_sha256(norm_wl),
        "tags": sorted({t.strip() for t in (tags or []) if t.strip()}),
        "baseline_version": pin.get("version"),
        "baseline_commit": pin["development"],
        "host_commit": pin["host"],
        "author": norm_author,
        "created_at": now_iso,
        "updated_at": now_iso,
        "linked_task_id": None,
        "claimed_by": None,
        "dismiss_reason": "",
    }
    if hub._check_duplicate(record, base, skipped=skipped):
        return None
    hub.save(path, record)
    return record


def publish_opportunities_batch(
    hub,
    items,
    *,
    run_dir=None,
    author=None,
    hub_root=None,
    skipped=None,
):
    """Let one Profiling Agent publish multiple opportunities carrying original workload atomically."""
    if not isinstance(items, list) or not items:
        raise ValueError("批量发布需要非空 JSON 列表")
    base = hub.ensure_layout(hub_root)
    seen = set()
    for item in items:
        oid = node.sanitize_id(item.get("opportunity_id", ""), "opportunity_id")
        if oid in seen:
            raise ValueError(f"批量列表中存在重复 opportunity_id: {oid}")
        if (base / "opportunities" / f"{oid}.json").exists():
            raise ValueError(f"优化机会已存在: {oid}")
        seen.add(oid)

    norm_author = hub._normalize_identity(author or node.identity())
    created = []
    try:
        for item in items:
            rec = hub.create_opportunity(
                item["opportunity_id"],
                title=item.get("title", ""),
                phase=item.get("phase", ""),
                target=item.get("target", ""),
                observation=item.get("observation", ""),
                hypothesis=item.get("hypothesis", ""),
                falsifier=item.get("falsifier", ""),
                method=item.get("method", ""),
                priority=item.get("priority", "medium"),
                ops=item.get("ops"),
                expected_impact=item.get("expected_impact", ""),
                recommended_mode=item.get("recommended_mode", "solo"),
                workload=item.get("workload"),
                tags=item.get("tags"),
                run_dir=item.get("run_dir") or run_dir,
                evidence=item.get("evidence"),
                author=norm_author,
                hub_root=base,
                skipped=skipped,
            )
            if rec is not None:
                created.append(rec)
    except Exception:
        for rec in created:
            (base / "opportunities" / f"{rec['opportunity_id']}.json").unlink(missing_ok=True)
        raise
    return created


def claim_opportunity(
    hub,
    opportunity_id,
    *,
    task_id=None,
    mode=None,
    approach="",
    claim_id=None,
    author=None,
    workspace="",
    devices="",
    lease_hours=DEFAULT_LEASE_HOURS,
    hub_root=None,
):
    """Claim an opportunity from the pool, creating or joining its linked task in one step."""
    base = hub.ensure_layout(hub_root)
    opp = hub.get_opportunity(opportunity_id, base)
    hub.check_baseline(opp)
    hub.check_phase(opp["phase"], opp["workload"]["phase"], "机会 Workload")
    if opp["status"] in ("dismissed", "completed"):
        raise ValueError(f"优化机会 {opportunity_id} 已结束（{opp['status']}），无法认领")
    author = author or node.identity()
    linked_tid = opp.get("linked_task_id")

    if not linked_tid:
        hub._check_duplicate(opp, base, claiming=True)
        chosen_mode = mode or opp.get("recommended_mode", "solo")
        chosen_phase = opp["phase"]
        if chosen_mode == "competitive" and chosen_phase == "both":
            chosen_phase = opp["workload"]["phase"]
        tid = node.sanitize_id(task_id or f"task-{opp['opportunity_id']}"[:64], "task_id")
        task = hub.create_task(
            tid,
            title=opp["title"],
            mode=chosen_mode,
            phase=chosen_phase,
            target=opp["target"],
            method=opp["method"],
            hypothesis=opp["hypothesis"],
            workload=opp["workload"],
            acceptance=opp.get("falsifier", ""),
            tags=opp.get("tags", []),
            author=author,
            opportunity_id=opp["opportunity_id"],
            hub_root=base,
        )
        linked_tid = task["task_id"]
    else:
        task = hub.get_task(linked_tid, base)
        hub.check_phase(opp["workload"]["phase"], task["workload"]["phase"], "关联任务")
        if mode and mode != task["mode"]:
            raise ValueError(f"机会已关联任务 {linked_tid}（模式 {task['mode']}），不可改为 {mode}")

    claim = hub.claim_task(
        linked_tid,
        approach=approach or (opp.get("method") if task["mode"] == "solo" else ""),
        claim_id=claim_id,
        author=author,
        workspace=workspace,
        devices=devices,
        lease_hours=lease_hours,
        hub_root=base,
    )
    opp["status"] = "claimed"
    opp["linked_task_id"] = linked_tid
    opp["claimed_by"] = {
        "claim_id": claim["claim_id"],
        "owner": claim["owner"],
        "claimed_at": claim["claimed_at"],
    }
    opp["updated_at"] = node.utc_now()
    hub._write_atomic(base / "opportunities" / f"{opp['opportunity_id']}.json", opp)
    return {"opportunity": opp, "task": hub.get_task(linked_tid, base), "claim": claim}


def atomic_claim_opportunity_git(
    hub, repo_root, opportunity_id, *, remote="origin", branch=None, hub_root=None, **kwargs
):
    """Atomic cross-server claim of an opportunity (converts to task + claim + lock in one CAS push)."""

    def mutate(base):
        res = hub.claim_opportunity(opportunity_id, hub_root=base, **kwargs)
        tid = res["task"]["task_id"]
        cid = res["claim"]["claim_id"]
        touched = [
            base / "opportunities" / f"{res['opportunity']['opportunity_id']}.json",
            base / "tasks" / f"{tid}.json",
            base / "claims" / f"{tid}__{cid}.json",
        ]
        lock_file = base / "locks" / f"{tid}.json"
        if lock_file.is_file():
            touched.append(lock_file)
        return res, touched

    return hub._git_atomic_commit_push(
        repo_root, hub_root, mutate,
        commit_message=lambda r: (
            f"Claim opportunity {r['opportunity']['opportunity_id']} -> "
            f"{r['task']['task_id']} ({r['claim']['claim_id']})"
        ),
        remote=remote, branch=branch,
    )


def dismiss_opportunity(hub, opportunity_id, *, reason, author=None, record_dead_end=False, hub_root=None):
    base = hub.ensure_layout(hub_root)
    if not reason or not reason.strip():
        raise ValueError("驳回优化机会必须说明 reason")
    opp = hub.get_opportunity(opportunity_id, base)
    if opp["status"] == "completed":
        raise ValueError(f"优化机会 {opportunity_id} 已完成晋升，不能驳回")
    opp["status"] = "dismissed"
    opp["dismiss_reason"] = reason.strip()
    opp["updated_at"] = node.utc_now()
    hub._write_atomic(base / "opportunities" / f"{opp['opportunity_id']}.json", opp)
    note = None
    if record_dead_end:
        note = hub.add_note(
            f"dismiss-{opp['opportunity_id']}"[:64],
            kind="dead_end",
            title=f"[Dismissed] {opp['title']}",
            body=reason.strip(),
            phase=opp["phase"],
            target=opp["target"],
            tags=[*opp.get("tags", []), "dismissed-opportunity"],
            author=author or node.identity(),
            hub_root=base,
        )
    return {"opportunity": opp, "note": note}


def add_review(
    hub,
    submission_id,
    *,
    review_id,
    verdict,
    summary,
    findings=None,
    correctness_risk="low",
    guard_check="pass",
    reviewer=None,
    hub_root=None,
):
    """Record a cryptographically bound code review for a submission and refresh its report."""
    base = hub.ensure_layout(hub_root)
    if verdict not in hub.REVIEW_VERDICTS:
        raise ValueError(f"审查结论应为 {hub.REVIEW_VERDICTS}，实际为 {verdict!r}")
    if correctness_risk not in ("low", "medium", "high"):
        raise ValueError("correctness_risk 应为 low、medium 或 high")
    if guard_check not in ("pass", "warn", "fail"):
        raise ValueError("guard_check 应为 pass、warn 或 fail")
    if not summary or not summary.strip():
        raise ValueError("代码审查缺少 summary")
    sub, _ = hub.load_submission(submission_id, base)
    rid = node.sanitize_id(review_id, "review_id")
    path = base / "reviews" / f"{sub['submission_id']}__{rid}.json"
    if path.exists():
        raise ValueError(f"审查记录已存在: {sub['submission_id']}__{rid}")
    rev_ident = hub._normalize_identity(reviewer or node.identity())
    impl = hub._normalize_identity((sub.get("contributors") or {}).get("code_implementation") or sub["author"])
    independent = (rev_ident["node_id"] != impl["node_id"]) or (rev_ident["agent_id"] != impl["agent_id"])
    norm_findings = [str(f).strip() for f in (findings or []) if str(f).strip()]
    record = {
        "schema_version": 1,
        "review_id": rid,
        "submission_id": sub["submission_id"],
        "task_id": sub["task_id"],
        "patch_sha256": sub["patch_sha256"],
        "reviewer": rev_ident,
        "independent": independent,
        "reviewed_at": node.utc_now(),
        "verdict": verdict,
        "summary": summary.strip(),
        "findings": norm_findings,
        "correctness_risk": correctness_risk,
        "guard_check": guard_check,
    }
    record["review_binding_sha256"] = hub.review_binding_sha256(record)
    hub.save(path, record)
    hub.refresh_existing_report(sub["submission_id"], base)
    return record


def add_note(
    hub,
    note_id,
    *,
    kind,
    title,
    body,
    phase="both",
    target="",
    task_id="",
    run_id="",
    tags=None,
    evidence_refs=None,
    author=None,
    hub_root=None,
    rsi=None,
):
    base = hub.ensure_layout(hub_root)
    nid = node.sanitize_id(note_id, "note_id")
    if kind not in hub.NOTE_KINDS:
        raise ValueError(f"经验类型应为 {hub.NOTE_KINDS}，实际为 {kind!r}")
    if phase not in ("prefill", "decode", "both"):
        raise ValueError("阶段应为 prefill、decode 或 both")
    if not title.strip() or not body.strip():
        raise ValueError("经验记录需要 title 和 body")
    path = base / "notes" / f"{nid}.json"
    if path.exists():
        raise ValueError(f"经验编号已存在: {nid}")
    record = {
        "schema_version": 1,
        "note_id": nid,
        "kind": kind,
        "phase": phase,
        "target": target.strip(),
        "task_id": task_id.strip(),
        "run_id": run_id.strip(),
        "title": title.strip(),
        "body": body.strip(),
        "tags": sorted({t.strip() for t in (tags or []) if t.strip()}),
        "evidence_refs": list(evidence_refs or []),
        "author": author or node.identity(),
        "created_at": node.utc_now(),
    }
    if rsi is not None:
        record["rsi"] = rsi
    hub.save(path, record)
    return record


def board(hub, hub_root=None, *, runs_dir=None):
    """Situational awareness across all servers, opportunities, tasks, claims, conflicts, and Mode C queue."""
    base = Path(hub_root) if hub_root else hub.HUB
    snapshot = hub._HubSnapshot(base)
    return hub_views.build_board(
        snapshot,
        claims=hub.list_claims(hub_root=base),
        conflicts=hub.detect_claim_conflicts(base),
        leases=hub.active_verifications(base),
        alerts=hub._region_alerts(runs_dir or base.parent / "runs", snapshot.submissions),
    )


def explore(hub, hub_root=None, *, skill_dir=None, phase=None, target=None, query=None, runs_dir=None):
    """Unified view of the shared optimization space to guide next agent actions."""
    base = Path(hub_root) if hub_root else hub.HUB
    q = query.casefold() if query else None
    t = target.casefold() if target else None

    def keep(obj):
        if phase and obj.get("phase") not in (None, "", "both", phase):
            return False
        if t and t not in str(obj.get("target", "")).casefold():
            return False
        return not (q and q not in json.dumps(obj, ensure_ascii=False).casefold())

    inv = [item for item in catalog.inventory() if keep(item)]
    opps = hub.list_opportunities(base, phase=phase, target=target, query=query)
    tasks = [item for item in hub.list_tasks(base) if keep(item)]
    subs = [item for item in hub.list_submissions(hub_root=base) if keep(item)]
    notes = hub.list_notes(base, phase=phase, target=target, query=query)

    refs = []
    skill_refs = (Path(skill_dir) if skill_dir else hub.ROOT / ".agents/skills/ascend-inference-loop") / "references"
    for directory in (skill_refs, base / "references"):
        for md in sorted(directory.glob("*.md")):
            text = md.read_text()
            if q and q not in text.casefold() and q not in md.name.casefold():
                continue
            heading = next((line.strip("# ").strip() for line in text.splitlines() if line.strip()), md.name)
            ref = {"file": md.name, "heading": heading}
            if directory != skill_refs:
                ref["source"] = "local"
            refs.append(ref)

    overview = hub.board(base, runs_dir=runs_dir)
    task_stages = {x["task_id"]: x["stage"] for x in overview["tasks"]}
    task_ids = {x["task_id"] for x in tasks}
    sub_ids = {x["submission_id"] for x in subs}
    overview["tasks"] = [x for x in overview["tasks"] if x["task_id"] in task_ids]
    overview["claim_conflicts"] = [x for x in overview["claim_conflicts"] if x["task_id"] in task_ids]
    opp_ids = {x["opportunity_id"] for x in opps}
    overview["open_opportunities"] = [x for x in overview["open_opportunities"] if x["opportunity_id"] in opp_ids]
    next_actions = hub_views.suggested_actions(overview, task_ids, sub_ids)

    reports = [r for r in hub.hub_reports.list_reports(base, phase=phase) if keep(r)]
    return {
        "filters": {"phase": phase, "target": target, "query": query},
        "claim_conflicts": overview["claim_conflicts"],
        "registered": {
            "upstream": [x for x in inv if x["source"] == "upstream"],
            "local": [x for x in inv if x["source"] == "local"],
            "rejected": [x for x in inv if x["source"] == "rejected"],
        },
        "dead_ends": [n for n in notes if n["kind"] == "dead_end"],
        "insights_and_bottlenecks": [n for n in notes if n["kind"] != "dead_end"],
        "opportunities": [
            {
                "opportunity_id": o["opportunity_id"],
                "status": o["status"],
                "priority": o["priority"],
                "phase": o["phase"],
                "target": o["target"],
                "ops": o["ops"],
                "title": o["title"],
                "linked_task_id": o.get("linked_task_id"),
            }
            for o in opps
        ],
        "tasks": [dict(t, stage=task_stages[t["task_id"]]) for t in tasks],
        "submissions": [
            {
                "submission_id": s["submission_id"],
                "submission_kind": s.get("submission_kind", "verified_run"),
                "task_id": s["task_id"],
                "approach": s["approach"],
                "flag": s["flag"],
                "target": s["target"],
                "method": s["method"],
                "workload_sha256": (s.get("workload_sha256") or "")[:12],
                "dev_verdict": hub.development_verdict(s.get("dev_result"), s.get("evidence_digests")),
            }
            for s in subs
        ],
        "research_reports": reports,
        "skill_references": refs,
        "suggested_next_actions": next_actions,
    }
