"""Evaluate submission evidence and commit promotion updates."""

import math
import sys
from pathlib import Path

from rsi_lab.core import catalog, experiment_scope, node
from rsi_lab.core.evidence import _above_noise


def _hub():
    return sys.modules['rsi_lab.hub']


def _measured(record, primary):
    """Include neutral, mixed and negative measurements, but never count a partial run."""
    hub = _hub()
    blocks = record["workload"]["blocks"]
    gain = (record.get("gains") or {}).get(primary)
    return (
        record["verdict"] in ("review_signal", "within_noise", "needs_retest", "regression")
        and blocks >= hub.MIN_CONFIRM_BLOCKS and len(record.get("block_gains") or []) == blocks
        and type(gain) in (int, float) and math.isfinite(gain)
        and not record.get("mismatches_count")
        and record.get("baseline_check_verdict") in (None, "within_noise")
        and record.get("attribution_verdict") not in ("not_activated", "correctness_failed")
    )


def _repeated_noise(samples, *, hub_root=None, runs_dir=None):
    """None means the last two neutral samples lack evidence to decide repetition."""
    if len(samples) < 2:
        return False
    a, b = sorted(samples, key=lambda v: (v["verified_at"], v["verify_id"]))[-2:]
    if (a["verdict"] != "within_noise" or b["verdict"] != "within_noise"
            or a["workload_sha256"] != b["workload_sha256"]):
        return False
    hub = _hub()
    base = Path(hub_root or hub.HUB)
    scopes = [hub.verification_scope(row, base, runs_dir=runs_dir) for row in (a, b)]
    comparison = experiment_scope.compare(*scopes, repeat=True)
    return None if comparison["missing"] else comparison["matched"]


def evaluate_submission(sub, records, task, *, allow_self=False, hub_root=None, formal_workload=None,
                        runs_dir=None):
    """One evidence gate for ranking, promotion, planning and attribution of credit."""
    hub = _hub()
    hub.assert_workload_matches(task, sub["workload"], context="提交")
    if sub["base_commit"] != task["baseline_commit"] or sub["host_commit"] != task["host_commit"]:
        raise ValueError("提交和任务基线不一致")
    failures = hub._counterexamples(sub, Path(hub_root) if hub_root else hub.HUB)
    instabilities = []
    dev = sub.get("dev_result") or {}
    dev_kind = hub.classify_result(dev, blocks=sub["workload"]["blocks"], action=sub.get("action"))
    if dev_kind == "candidate_failure":
        failures.append("dev_result")
    elif dev_kind == "baseline_instability":
        instabilities.append(f"dev_result:{dev['verdict']}")
    primary = sub["workload"]["primary"]
    samples = []
    for v in records:
        hub.validate_verification_record(v, sub)
        if hub.scenario(v["workload"]) != hub.scenario(sub["workload"]):
            raise ValueError("复验场景与提交不一致")
        kind = hub.classify_result(v, blocks=v["workload"]["blocks"], action=sub.get("action"))
        if kind == "candidate_failure":
            failures.append(v["verify_id"])
        elif kind == "baseline_instability":
            instabilities.append(f"{v['verify_id']}:{v['verdict']}")
        # A historical screen still vetoes on failure, but cannot vote for promotion.
        if (task.get("workload_locked") and v["workload_sha256"] == task["workload_sha256"]
                and v["workload"] != hub.confirmation(task["workload"], task.get("confirmation"))):
            continue
        hub.assert_workload_matches(task, v["workload"], context="独立验证", formal=True)
        if hub._measured(v, primary):
            if v["verdict"] == "review_signal":
                floor = v["workload"]["noise_floor"]
                noise = (v.get("noise") or {}).get(primary, floor)
                if (type(noise) not in (int, float) or not math.isfinite(noise)
                        or not _above_noise(v["gains"][primary], max(noise, floor))
                        or any(type(x) not in (int, float) or not math.isfinite(x) or x <= 0
                               for x in v["block_gains"])):
                    raise ValueError(f"复验 {v['verify_id']} 的收益或噪声与 review_signal 不一致")
            samples.append(v)

    # Keep self runs out of both the independent median and the majority vote.
    independent = [v for v in samples if v["independent"]]
    gains = [v["gains"][primary] for v in independent]
    voting = independent or samples
    # Only the scheduling hint is protocol-specific. Keep the full vote and all vetoes.
    target = formal_workload
    if target is None:
        target = hub.confirmation(sub["workload"], task.get("confirmation"))
    target_sha = hub.workload_sha256(target)
    latest = max((v for v in independent if v.get("workload_sha256") == target_sha),
                 key=lambda v: (v["verified_at"], v["verify_id"]), default=None)
    signals = [v for v in voting if hub.confirmation_signal(v, v["workload"]["blocks"])]
    hits = [v for v in signals if v.get("attribution_verdict") == "verified_faster"]
    level = None
    if failures:
        stage = "revise"
    elif instabilities:
        stage = "inspect"
    elif hits and len(signals) * 2 <= len(voting):
        stage = "inspect"
    elif hits and independent:
        stage, level = "promote", "independent"
    elif hits:
        level = "self"
        stage = "self_verified" if task.get("promoted_submission") == sub["submission_id"] else "promote_self"
    elif any(not v.get("attribution_verdict") for v in signals):
        stage = "attest" if independent else "attest_self"
    else:
        repeated = hub._repeated_noise(samples, hub_root=hub_root, runs_dir=runs_dir)
        if repeated is None:
            stage = "inspect"
        elif repeated:
            stage = "paused"
        else:
            stage = "retest" if any(v["independent"] for v in records) else "verify"
    return {
        "stage": stage,
        "failures": failures,
        "instabilities": instabilities,
        "screening": hub._screening(sub),
        "signals": [v for v in signals if v["independent"] or allow_self],
        "verification_level": level,
        "confirmed": hits if independent or allow_self else [],
        "latest_independent": {
            "verify_id": latest["verify_id"], "verdict": latest["verdict"], "primary": primary,
            "gain": latest["gains"][primary], "noise": (latest.get("noise") or {}).get(primary),
            "workload_sha256": latest["workload_sha256"],
        } if latest else None,
        "gains": gains,
    }


def promotion_evidence(
    submission_id, base, *, allow_self=False, require_l4=True, require_smoke=False, runs_dir=None
):
    hub = _hub()
    sub, patch = hub.load_submission(submission_id, base)
    task = hub.get_task(sub["task_id"], base)
    records = hub.list_verifications(submission_id=submission_id, hub_root=base)
    result = hub.evaluate_submission(
        sub, records, task, allow_self=allow_self, hub_root=base, runs_dir=runs_dir
    )
    if result["failures"]:
        raise ValueError(f"提交 {submission_id} 存在失败或未命中记录 {result['failures']}，禁止晋升，请复核")
    if result.get("instabilities"):
        raise ValueError(f"提交 {submission_id} 存在基线或关闭路径失稳隔离记录 {result['instabilities']}，禁止晋升，请复核")
    if result["stage"] in ("inspect", "paused"):
        raise ValueError(f"提交 {submission_id} 未满足晋升门槛，请复核全部复验结果及归因")
    passing = result["confirmed" if require_l4 else "signals"]
    if not passing:
        requirement = "verified_faster（含 L4 归因）" if require_l4 else "review_signal"
        raise ValueError(f"提交 {submission_id} 未满足晋升门槛：需要独立的 {requirement}")
    if require_smoke and not any((v.get("serving_smoke") or {}).get("status") == "pass" for v in passing):
        raise ValueError(
            f"提交 {submission_id} 未通过 Serving Smoke 检查；"
            f"请先运行 `python lab.py pipeline smoke --submission {submission_id} --verify-id <vid> --execute`"
        )

    status = hub.verification_status(
        sub, task, None, runs_dir=runs_dir or Path(base or hub.HUB).parent / "runs",
        hub_root=base, assessment=result,
    )
    if status["token_alerts"] or status["stage"] in ("closed", "superseded", "verifying"):
        raise ValueError(f"提交 {submission_id} 当前阶段为 {status['stage']}，暂停晋升或组合")
    return sub, task, passing, patch


def _register_phase(items, entry, base):
    """Keep a single switch owner. Split out phase evidence only on a second promotion."""
    hub = _hub()
    flag, phase = entry["flags"][0], entry["phase"]
    owner = next((x for x in items if flag in x.get("flags", [])), None)
    if owner is None:
        if any(x["id"] == entry["id"] for x in items):
            raise ValueError("已有登记与当前提交的开关不一致")
        items.append(entry)
        return entry

    if "host_commit" not in owner:
        old, _ = hub.load_submission(owner["submission_id"], base)
        owner["host_commit"] = old["host_commit"]
    common = ("base_commit", "host_commit", "patch_sha256", "flags", "target", "patch_only")
    if any(owner.get(k) != entry[k] for k in common):
        raise ValueError(f"registry/local.json 已存在开关 {flag}，补丁或基线不一致")

    if owner["phase"] != phase and "by_phase" not in owner:
        if {owner["phase"], phase} != {"prefill", "decode"}:
            raise ValueError("已有登记与当前阶段冲突")
        fields = ("submission_id", "task_id", "workload_sha256", "verifications",
                  "verification_level", "runtime_verified", "performance_verified")
        old = {k: owner.pop(k, None) for k in fields}
        owner["by_phase"] = {owner["phase"]: dict(old, method=owner["method"], guard=owner["guard"])}
        owner["phase"] = "both"

    slot = owner
    if "by_phase" in owner:
        slot = owner["by_phase"].setdefault(phase, {
            k: v for k, v in entry.items() if k not in (*common, "phase", "id")
        })
    for key in ("submission_id", "task_id", "workload_sha256"):
        if slot.get(key) != entry[key]:
            raise ValueError(f"已有登记与当前提交的 {key} 不一致")
    if slot.get("verification_level") == "independent" and entry["verification_level"] != "independent":
        raise ValueError("原独立复验证据缺失，拒绝降级")
    slot["verifications"] = list(dict.fromkeys(slot["verifications"] + entry["verifications"]))
    for key in ("verification_level", "performance_verified", "runtime_verified"):
        slot[key] = entry[key]
    return owner if slot is owner else dict(owner, **slot, phase=phase)


def promote_submission(
    
    submission_id,
    *,
    registry_dir=None,
    hub_root=None,
    allow_self=False,
    require_l4=True,
    require_smoke=False,
    runs_dir=None,
    guard="",
    reject_others=False,
    reason="",
    merged=False,
):
    """Promote a verified submission into local registry (state repo when decoupled) and mark task promoted."""
    hub = _hub()
    base = Path(hub_root) if hub_root else hub.HUB
    default_reg = catalog.REGISTRY
    state_reg = hub.state_registry_dir(base)
    use_state_reg = (
        registry_dir is None
        and state_reg is not None
        and default_reg.resolve() == (catalog.ROOT / "registry").resolve()
    )
    reg = Path(registry_dir) if registry_dir else (state_reg if use_state_reg else default_reg)
    sub, task, passing, _ = hub.promotion_evidence(
        submission_id, base, allow_self=allow_self, require_l4=require_l4,
        require_smoke=require_smoke, runs_dir=runs_dir,
    )
    hits = [v for v in passing if v.get("attribution_verdict") == "verified_faster"]
    independent = any(v["independent"] for v in hits)
    level = "independent" if independent else "self" if hits else "screen"
    local_path = reg / "local.json"
    if use_state_reg:
        local_items = catalog._read_state_dynamic(reg, "local")
    else:
        local_items = hub._read_json(local_path) if local_path.is_file() else []
    item_id = sub["submission_id"]
    if task.get("promoted_submission") not in (None, item_id):
        raise ValueError("该任务已晋升其他提交")
    entry = {
        "id": item_id,
        "base_commit": sub["base_commit"],
        "host_commit": sub["host_commit"],
        "phase": sub["phase"],
        "target": sub["target"],
        "method": sub["method"],
        "flags": [sub["flag"]],
        "guard": guard.strip() or sub["change"].get("change", ""),
        "patch_only": not merged,
        "submission_id": sub["submission_id"],
        "task_id": sub["task_id"],
        "patch_sha256": sub["patch_sha256"],
        "workload_sha256": sub.get("workload_sha256"),
        "verifications": [v["verify_id"] for v in passing],
        "runtime_verified": True if hits else None,
        "performance_verified": True if independent else None,
        "verification_level": level,
    }
    entry = hub._register_phase(local_items, entry, base)
    owner_record = next(x for x in local_items if sub["flag"] in x.get("flags", []))
    task.update(
        status="promoted", promoted_submission=item_id,
        promoted_at=task.get("promoted_at") or node.utc_now(), verification_level=level,
    )
    if use_state_reg:
        owner_file = reg / "local" / f"{node.sanitize_id(owner_record['id'], 'submission_id')}.json"
        writes = {owner_file: owner_record, base / "tasks" / f"{task['task_id']}.json": task}
    else:
        writes = {local_path: local_items, base / "tasks" / f"{task['task_id']}.json": task}
    if oid := task.get("opportunity_id"):
        opp = hub.get_opportunity(oid, base)
        required = ("title", "phase", "target", "hypothesis", "falsifier", "evidence", "workload")
        if (not isinstance(opp, dict) or opp.get("opportunity_id") != oid
                or opp.get("status") not in ("claimed", "completed")
                or not all(opp.get(key) for key in required)):
            raise ValueError(f"关联优化机会 {oid} 无效")
        if opp.get("linked_task_id") != task["task_id"]:
            raise ValueError(f"优化机会 {oid} 与任务 {task['task_id']} 不匹配")
        completed = opp.get("completed_submission")
        if completed not in (None, "", item_id):
            raise ValueError(f"优化机会 {oid} 已由其他提交 {completed} 完成")
        if completed != item_id:
            opp.update(status="completed", completed_submission=item_id, updated_at=node.utc_now())
            writes[base / "opportunities" / f"{oid}.json"] = opp

    rejected_added = []
    if reject_others:
        rej_path = reg / "rejected.json"
        rej_items = catalog._read_state_dynamic(reg, "rejected") if use_state_reg else (
            hub._read_json(rej_path) if rej_path.is_file() else []
        )
        new_rejected = []
        for other in hub.list_submissions(sub["task_id"], base):
            if other["submission_id"] == sub["submission_id"]:
                continue
            if any(x["id"] == other["submission_id"] for x in rej_items):
                continue
            rej_entry = {
                "id": other["submission_id"],
                "phase": other["phase"],
                "target": other["target"],
                "method": other["method"],
                "flags": [other["flag"]],
                "reason": reason.strip() or f"竞争任务 {sub['task_id']} 由 {sub['submission_id']} 胜出",
                "evidence": f"hub/submissions/{other['submission_id']}/submission.json",
                "retry_if": "负载、硬件或实现路径发生实质变化时可重新评估",
            }
            rej_items.append(rej_entry)
            new_rejected.append(rej_entry)
            rejected_added.append(other["submission_id"])
        if use_state_reg:
            for rej_entry in new_rejected:
                rej_file = reg / "rejected" / f"{node.sanitize_id(rej_entry['id'], 'submission_id')}.json"
                writes[rej_file] = rej_entry
        else:
            writes[rej_path] = rej_items

    backups = {p: (p.read_bytes() if p.is_file() else None) for p in writes}
    written = []
    try:
        for path, payload in writes.items():
            hub._write_atomic(path, payload)
            written.append(path)
    except OSError:
        for path in reversed(written):
            prev = backups[path]
            if prev is None:
                path.unlink(missing_ok=True)
            else:
                path.write_bytes(prev)
        raise
    return {
        "promoted": entry,
        "task": task["task_id"],
        "rejected_others": rejected_added,
        "registry_dir": str(reg),
        "written_paths": [str(p) for p in writes],
    }


def _screening(sub):
    result = sub.get("dev_result") or {}
    if not result:
        quick = (sub.get("evidence_digests") or {}).get("quick_screening")
        if quick:
            return dict(verdict="quick_screen", primary=quick["primary"], gain=quick["gain_vs_R0"],
                        noise_floor=quick["noise_floor"], noise=None, sign_test_p=None,
                        advice="Quick 仅用于排序，需独立复验")
        return None
    primary = sub["workload"]["primary"]
    noise = (result.get("noise") or {}).get(primary)
    gain = (result.get("gains") or {}).get(primary)
    return {
        "verdict": result["verdict"], "primary": primary, "gain": gain, "noise": noise,
        "sign_test_p": result.get("sign_test_p"),
        "advice": "收益在噪声带内，先排查同机干扰和基线波动，再决定是否复测"
        if result["verdict"] == "within_noise" else None,
    }


def verification_status(
    sub, task, verifier, *, runs_dir, hub_root=None, parallel=False,
    assessment=None, formal_workload=None,
):
    hub = _hub()
    base = Path(hub_root or hub.HUB)
    sid = sub["submission_id"]
    if assessment is None:
        assessment = hub.evaluate_submission(
            sub, hub.list_verifications(sid, hub_root=base), task,
            hub_root=base, formal_workload=formal_workload, runs_dir=runs_dir,
        )
    latest = hub.latest_submissions(hub.list_submissions(task["task_id"], base))
    current = hub.active_verifications(base).get(sid)
    leased = bool(current)
    if leased and parallel and current.get("owner"):
        leased = all(current["owner"].get(k) == verifier[k] for k in ("node_id", "agent_id"))
    alerts = hub._region_alerts(runs_dir, [sub]).get(sid, [])
    return hub._verification_decision(sub, task, assessment, latest, leased, alerts, verifier)
