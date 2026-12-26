"""Lightweight task creation and local claim ownership."""

import sys
import uuid
from pathlib import Path

from rsi_lab.core import catalog, node


def _hub():
    return sys.modules['rsi_lab.hub']


def create_task(
    
    task_id,
    *,
    title,
    mode="solo",
    phase,
    target="",
    method="",
    hypothesis="",
    workload=None,
    acceptance="",
    tags=None,
    author=None,
    lock_workload=None,
    confirm_settings=None,
    opportunity_id="",
    hub_root=None,
):
    hub = _hub()
    base = hub.ensure_layout(hub_root)
    tid = node.sanitize_id(task_id, "task_id")
    if mode not in hub.TASK_MODES:
        raise ValueError(f"任务模式应为 {hub.TASK_MODES}，实际为 {mode!r}")
    if phase not in ("prefill", "decode", "both"):
        raise ValueError(f"阶段应为 prefill、decode 或 both，实际为 {phase!r}")
    if mode == "competitive" and phase == "both":
        raise ValueError("模式 B（competitive）任务必须指定具体阶段 prefill 或 decode 以锁定统一 Workload")
    if not title or not title.strip():
        raise ValueError("任务缺少 title")
    path = base / "tasks" / f"{tid}.json"
    if path.exists():
        raise ValueError(f"任务已存在: {tid}")
    author = author or node.identity()
    pin = catalog.read("baseline")
    norm_wl = hub._build_workload(phase, workload)
    locked = True if mode == "competitive" else bool(lock_workload)
    formal = hub.confirmation(norm_wl, confirm_settings)
    record = {
        "schema_version": 2,
        "task_id": tid,
        "title": title.strip(),
        "mode": mode,
        "status": "open",
        "phase": phase,
        "target": target.strip(),
        "method": method.strip(),
        "hypothesis": hypothesis.strip(),
        "workload": norm_wl,
        "workload_sha256": hub.workload_sha256(norm_wl),
        "workload_locked": locked,
        "confirmation": {k: formal[k] for k in ("blocks", "rounds", "noise_floor")} if locked else confirm_settings,
        "acceptance": acceptance.strip(),
        "tags": sorted({t.strip() for t in (tags or []) if t.strip()}),
        "baseline_version": pin.get("version"),
        "baseline_commit": pin["development"],
        "host_commit": pin["host"],
        "created_by": author,
        "created_at": node.utc_now(),
        "opportunity_id": opportunity_id.strip() if opportunity_id else None,
        "promoted_submission": None,
    }
    hub.save(path, record)
    return record


def check_task_owner(task, author, hub_root=None, *, claim_id=None, approach=None) -> dict | None:
    """Return the owned claim. Submissions pass an approach (possibly empty) to resolve a race."""
    hub = _hub()
    tid = task["task_id"]
    base = Path(hub_root) if hub_root else hub.HUB
    active = hub.list_claims(tid, base, active_only=True)
    selected = (approach or "").strip().casefold()
    mine = [c for c in active if all(c["owner"][k] == author[k] for k in ("node_id", "agent_id"))]
    if task["mode"] == "solo":
        if len(active) > 1:
            raise ValueError(f"任务 {tid} 的独占认领冲突，请释放多余认领并同步状态仓")
        if not active:
            raise ValueError(f"任务 {tid} 无有效认领，请先执行 task claim")
        if claim_id is None:
            if not mine:
                raise ValueError(f"任务 {tid} 的活跃认领不属于当前节点和 Agent")
            claim_id = mine[0]["claim_id"]
    elif claim_id is None:
        if approach is None or not mine:
            if selected:
                check_competing_approach(tid, active, author, selected)
            return None
        if selected:
            mine = [c for c in mine if c["approach"].strip().casefold() == selected]
        if len(mine) != 1:
            raise ValueError(f"任务 {tid} 无法唯一确定认领，请指定 --claim-id 或匹配的 --approach")
        claim_id = mine[0]["claim_id"]
    cid = node.sanitize_id(claim_id, "claim_id")
    path = base / "claims" / f"{tid}__{cid}.json"
    claim = hub._read_json(path) if path.is_file() else {}
    if (
        claim.get("status") != "active"
        or claim.get("task_id") != tid
        or claim.get("claim_id") != cid
        or hub.is_claim_expired(claim)
        or any(claim["owner"][k] != author[k] for k in ("node_id", "agent_id"))
    ):
        raise ValueError(f"任务 {tid} 的认领 {cid} 已失效或不属于当前节点和 Agent")
    if task["mode"] == "competitive" and approach is not None:
        if selected and claim["approach"].strip().casefold() != selected:
            raise ValueError(f"任务 {tid} 的认领 {cid} 与 --approach 不一致")
        check_competing_approach(tid, active, author, claim["approach"])
    return claim


def check_competing_approach(task_id: str, active: list[dict], author: dict, approach: str) -> None:
    """Check a competitive approach before claiming and after synchronizing its owner."""
    if not approach or not approach.strip():
        raise ValueError("模式 B（competitive）认领必须填写 --approach 说明实现思路差异")
    if any(
        c["approach"].strip().casefold() == approach.strip().casefold()
        and (c["owner"]["node_id"], c["owner"]["agent_id"]) != (author["node_id"], author["agent_id"])
        for c in active
    ):
        raise ValueError(f"模式 B 任务 {task_id} 已有相同思路 {approach!r}，请区分实现方案")


def _new_claim_id(base, tid, requested, default):
    """Avoid overwriting a prior claim record."""
    hub = _hub()
    cid = node.sanitize_id(requested or default, "claim_id")
    path = base / "claims" / f"{tid}__{cid}.json"
    if not path.exists():
        return cid
    existing = hub._read_json(path)
    if existing["status"] == "active" and not hub.is_claim_expired(existing):
        raise ValueError(f"认领记录已存在且活跃: {cid}")
    if requested:
        raise ValueError(f"认领编号已有历史记录，请换新编号: {cid}")
    return f"{cid[:47]}-{uuid.uuid4().hex[:16]}"


def claim_task(
    
    task_id,
    *,
    approach="",
    claim_id=None,
    author=None,
    workspace="",
    devices="",
    hub_root=None,
):
    """Record a task claim locally in hub/claims/."""
    hub = _hub()
    base = hub.ensure_layout(hub_root)
    task = hub.get_task(task_id, base)
    hub.check_baseline(task)
    if task["status"] in ("promoted", "closed"):
        raise ValueError(f"任务 {task_id} 已结束（{task['status']}），请新建任务")
    author = author or node.identity()
    active = hub.list_claims(task_id, base, active_only=True)

    if task["mode"] == "solo":
        if active and claim_id:
            raise ValueError(f"任务 {task_id} 已有活跃认领，请先释放")
        others = [
            c
            for c in active
            if (c["owner"]["node_id"], c["owner"]["agent_id"]) != (author["node_id"], author["agent_id"])
        ]
        if others:
            who = ", ".join(f"{c['owner']['node_id']}/{c['owner']['agent_id']}({c['claim_id']})" for c in others)
            raise ValueError(
                f"模式 A 任务 {task_id} 已被 {who} 认领；如需并行竞争实现，请新建 competitive 任务或等待释放"
            )
    elif task["mode"] == "competitive":
        check_competing_approach(task_id, active, author, approach)

    if not claim_id and any(
        (c["owner"]["node_id"], c["owner"]["agent_id"]) == (author["node_id"], author["agent_id"])
        for c in active
    ):
        raise ValueError("认领记录已存在且活跃，请明确指定另一思路的认领编号或先释放")
    cid = hub._new_claim_id(base, task["task_id"], claim_id, f"{author['node_id']}-{author['agent_id']}")
    path = base / "claims" / f"{task['task_id']}__{cid}.json"
    now_iso = node.utc_now()
    record = {
        "schema_version": 3,
        "claim_id": cid,
        "task_id": task["task_id"],
        "mode": task["mode"],
        "owner": author,
        "approach": approach.strip() or "default",
        "workspace": workspace,
        "devices": devices,
        "status": "active",
        "claimed_at": now_iso,
        "updated_at": now_iso,
        "note": "",
    }
    hub._write_atomic(path, record)
    if task["status"] == "open":
        task["status"] = "active"
        try:
            hub._write_atomic(base / "tasks" / f"{task['task_id']}.json", task)
        except Exception:
            if path.is_file() and hub._read_json(path) == record:
                path.unlink()
            raise
    return record


def update_claim(task_id, claim_id, *, status, author=None, note="", hub_root=None):
    hub = _hub()
    base = Path(hub_root) if hub_root else hub.HUB
    if status not in hub.CLAIM_STATUSES:
        raise ValueError(f"无效认领状态 {status!r}")
    tid = node.sanitize_id(task_id, "task_id")
    cid = node.sanitize_id(claim_id, "claim_id")
    path = base / "claims" / f"{tid}__{cid}.json"
    if not path.is_file():
        raise ValueError(f"未找到认领记录: {tid}__{cid}")
    record = hub._read_json(path)
    author = author or node.identity()
    if any(record["owner"][k] != author[k] for k in ("node_id", "agent_id")):
        raise ValueError(f"认领 {cid} 不属于当前节点和 Agent")
    if record["status"] != "active":
        raise ValueError(f"认领已结束，保留原记录: {cid}")
    record["status"] = status
    record["updated_at"] = node.utc_now()
    if note:
        record["note"] = note.strip()
    hub._write_atomic(path, record)
    if status != "active":
        lock_path = base / "locks" / f"{tid}.json"
        if lock_path.is_file() and hub._read_json(lock_path).get("claim_id") == cid:
            lock_path.unlink()
    return record
