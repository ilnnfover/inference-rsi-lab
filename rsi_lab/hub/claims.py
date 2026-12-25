"""Tasks, claim ownership, leases and Git synchronization."""

import datetime as dt
import subprocess
import sys
import uuid
from contextlib import contextmanager
from pathlib import Path

from rsi_lab.core import catalog
from rsi_lab.core import node

DEFAULT_LEASE_HOURS = 24.0


def create_task(
    hub,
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


def _claim_outcome(winner, losers):
    return {
        "winner": winner["claim_id"],
        "winner_owner": f"{winner['owner']['node_id']}/{winner['owner']['agent_id']}",
        "losers": [c["claim_id"] for c in losers],
    }


def detect_claim_conflicts(hub, hub_root=None):
    """Detect concurrent multi-server claim races after Git merges and pick deterministic winners."""
    base = Path(hub_root) if hub_root else hub.HUB
    conflicts = []
    for task in hub.list_tasks(base):
        tid = task["task_id"]
        active = hub.list_claims(tid, base, active_only=True)
        if task["mode"] == "solo":
            ordered = sorted(active, key=lambda c: (c["claimed_at"], c["claim_id"]))
            lock = hub.get_task_lock(tid, base)
            if len(ordered) > 1:
                reason = "multiple_active_solo_claims"
                winner, losers = ordered[0], ordered[1:]
            elif (
                len(ordered) == 1
                and lock
                and not hub.is_claim_expired(lock)
                and lock["claim_id"] != ordered[0]["claim_id"]
            ):
                reason = "solo_lock_owner_mismatch"
                winner, losers = lock, ordered
            else:
                continue
            conflicts.append({
                "task_id": tid, "mode": "solo", "reason": reason,
                **_claim_outcome(winner, losers),
                "lock_claim_id": lock["claim_id"] if lock else None,
            })
        elif task["mode"] == "competitive":
            by_approach = {}
            for c in active:
                by_approach.setdefault(c["approach"].strip().casefold(), []).append(c)
            for approach, group in sorted(by_approach.items()):
                if len(group) > 1:
                    ordered = sorted(group, key=lambda c: (c["claimed_at"], c["claim_id"]))
                    conflicts.append({
                        "task_id": tid, "mode": "competitive",
                        "reason": "duplicate_competitive_approach", "approach": approach,
                        **_claim_outcome(ordered[0], ordered[1:]),
                    })
    return conflicts


def ensure_no_claim_conflict(hub, task_id, author, hub_root=None):
    """Block a server/agent from continuing work if it lost a cross-server claim race."""
    base = Path(hub_root) if hub_root else hub.HUB
    owner_pair = (author["node_id"], author["agent_id"])
    claims = {c["claim_id"]: c for c in hub.list_claims(task_id, base)}
    for conflict in hub.detect_claim_conflicts(base):
        if conflict["task_id"] != task_id:
            continue
        for loser_id in conflict["losers"]:
            loser = claims.get(loser_id)
            if loser and (loser["owner"]["node_id"], loser["owner"]["agent_id"]) == owner_pair:
                raise ValueError(
                    f"检测到跨服务器认领冲突（{conflict['reason']}）：任务 {task_id} 胜出者为 "
                    f"{conflict['winner_owner']}({conflict['winner']})，请先执行 "
                    f"`python lab.py task release {task_id} --claim-id {loser_id} --status abandoned` 退出竞争"
                )


def check_task_owner(hub, task, author, hub_root=None, *, claim_id=None):
    """Check the current lease before allocating devices or publishing a submission."""
    tid = task["task_id"]
    hub.ensure_no_claim_conflict(tid, author, hub_root)
    if task["mode"] == "solo":
        lock = hub.get_task_lock(tid, hub_root)
        if not lock or not lock.get("expires_at") or hub.is_claim_expired(lock):
            raise ValueError(f"任务 {tid} 无有效排他锁，请同步并重新认领")
        if claim_id is not None and claim_id != lock["claim_id"]:
            raise ValueError(f"任务 {tid} 的 claim_id 与排他锁不一致")
        claim_id = lock["claim_id"]
    elif claim_id is None:
        return
    cid = node.sanitize_id(claim_id, "claim_id")
    base = Path(hub_root) if hub_root else hub.HUB
    path = base / "claims" / f"{tid}__{cid}.json"
    claim = hub._read_json(path) if path.is_file() else {}
    if (
        claim.get("status") != "active" or claim.get("task_id") != tid or claim.get("claim_id") != cid
        or not claim.get("expires_at") or hub.is_claim_expired(claim)
        or any(claim["owner"][k] != author[k] for k in ("node_id", "agent_id"))
    ):
        raise ValueError(f"任务 {tid} 的认领 {cid} 已失效或不属于当前节点和 Agent")
    if task["mode"] == "solo" and any(
        lock.get(k) != claim.get(k) for k in ("task_id", "owner", "claimed_at", "expires_at")
    ):
        raise ValueError(f"任务 {tid} 的排他锁与认领记录不一致")


def _git_atomic_commit_push(repo_root, hub_root, mutate_fn, *, commit_message, remote="origin", branch=None):
    """Run a hub mutation inside a linearizable Git fetch + commit + fast-forward push CAS."""
    repo = Path(repo_root)
    base = Path(hub_root) if hub_root else repo / "hub"
    if (base / ".git").exists():
        repo = base
    dirty = subprocess.check_output(["git", "-C", repo, "status", "--porcelain"], text=True).strip()
    if dirty:
        raise ValueError("原子远端同步要求当前 Git 工作树干净，请先提交或暂存其他改动")
    target_branch = branch or subprocess.check_output(
        ["git", "-C", repo, "rev-parse", "--abbrev-ref", "HEAD"], text=True
    ).strip()
    if target_branch == "HEAD":
        raise ValueError("分离 HEAD 状态不支持原子同步推送，请先切换到共享分支（如 main）")
    subprocess.run(["git", "-C", repo, "fetch", remote, target_branch], check=True)
    behind = int(
        subprocess.check_output(
            ["git", "-C", repo, "rev-list", "--count", f"HEAD..{remote}/{target_branch}"], text=True
        ).strip()
    )
    if behind > 0:
        raise RuntimeError(
            f"本地分支落后 {remote}/{target_branch} {behind} 个提交，请先执行 `python lab.py sync --pull` 再操作"
        )
    orig_head = subprocess.check_output(["git", "-C", repo, "rev-parse", "HEAD"], text=True).strip()
    rel_hub = base.relative_to(repo)
    try:
        result, touched_paths = mutate_fn(base)
        rel_paths = [str(Path(p).relative_to(repo)) for p in touched_paths]
        subprocess.run(["git", "-C", repo, "add", "-A", "--", *rel_paths], check=True)
        subprocess.run(["git", "-C", repo, "commit", "-qm", commit_message(result)], check=True)
        push = subprocess.run(
            ["git", "-C", repo, "push", remote, f"HEAD:{target_branch}"],
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            check=False,
        )
        if push.returncode != 0:
            raise RuntimeError(
                f"跨服务器原子推送竞争失败（{remote}/{target_branch} 已被其他服务器抢先更新），已自动回滚本地变更；"
                f"请执行 `python lab.py sync --pull` 后查看最新状态。\n{push.stdout.strip()}"
            )
    except Exception:
        subprocess.run(["git", "-C", repo, "reset", "--hard", orig_head], check=True)
        clean_cmd = ["git", "-C", repo, "clean", "-fd"]
        if rel_hub != Path("."):
            clean_cmd.extend(["--", str(rel_hub)])
        subprocess.run(clean_cmd, check=True)
        raise
    return dict(result, atomic_pushed=True, remote=remote, branch=target_branch)


@contextmanager
def verification_lease(hub, submission_id, owner, *, hours=6, remote="origin", hub_root=None):
    """A successful fast-forward push is required before the first NPU operation."""
    base = Path(hub_root or hub.HUB)
    repo = hub.git_root(base)
    sid = node.sanitize_id(submission_id, "submission_id")
    if hours <= 0:
        raise ValueError("复验租期必须为正数")
    # One path per attempt. A late release can never remove the successor's lease.
    path = base / "verification_claims" / f"{sid}__{uuid.uuid4().hex}.json"

    def acquire(root):
        hub.load_submission(sid, root)
        current = hub.active_verifications(root).get(sid)
        if current:
            raise ValueError(f"{sid} 正在复验，持有至 {current['expires_at']}")
        expiry = dt.datetime.now(dt.timezone.utc) + dt.timedelta(hours=hours)
        claim = {"submission_id": sid, "owner": owner, "expires_at": expiry.isoformat(), "lease_id": path.stem}
        hub._write_atomic(path, claim)
        return claim, [path]

    lease = hub._git_atomic_commit_push(
        repo, base, acquire, commit_message=lambda _: f"Claim verification {sid}", remote=remote,
    )
    result = {"lease_id": lease["lease_id"]}
    body_exc = None
    try:
        yield result
    except BaseException as exc:
        body_exc = exc
        raise
    finally:
        # Publish the result and release together. Never reset measured results or mask body errors.
        release_err = None
        try:
            paths = [path]
            if result.get("verify_id"):
                paths.append(base / "verifications" / f"{sid}__{result['verify_id']}.json")
                for name in ("report.json", "REPORT.md"):
                    report = base / "submissions" / sid / name
                    if report.is_file():
                        paths.append(report)
            path.unlink(missing_ok=True)
            rel = [str(p.relative_to(repo)) for p in paths]
            git = ["git", "-C", repo]
            subprocess.run([*git, "add", "-A", "--", *rel], check=True)
            staged = subprocess.run([*git, "diff", "--cached", "--quiet", "--", *rel], check=False)
            if staged.returncode != 0:
                subprocess.run(
                    [*git, "commit", "--only", "-qm", f"Release verification {sid}", "--", *rel],
                    check=True,
                )
            branch = lease["branch"]
            push_remote = lease["remote"]
            push = [*git, "push", push_remote, f"HEAD:{branch}"]
            pushed = subprocess.run(push, capture_output=True, text=True, check=False)
            if pushed.returncode != 0:
                # Another server may have published unrelated work during measurement.
                rebased = subprocess.run(
                    [*git, "pull", "--rebase", push_remote, branch],
                    capture_output=True,
                    text=True,
                    check=False,
                )
                if rebased.returncode != 0:
                    subprocess.run([*git, "rebase", "--abort"], capture_output=True, check=False)
                    detail = (rebased.stderr or rebased.stdout).strip()
                    raise RuntimeError(
                        f"复验结果已保留在本地提交，但与 {push_remote}/{branch} 变基失败（已自动中止 rebase），"
                        f"请手工执行 `git pull --rebase {push_remote} {branch}` 解决冲突后再 `git push`：\n{detail}"
                    )
                pushed2 = subprocess.run(push, capture_output=True, text=True, check=False)
                if pushed2.returncode != 0:
                    detail = (pushed2.stderr or pushed2.stdout).strip()
                    raise RuntimeError(
                        f"复验结果已保留在本地提交，但推送到 {push_remote}/{branch} 失败，请手工执行 `git push`：\n{detail}"
                    )
        except (subprocess.CalledProcessError, OSError, RuntimeError, ValueError) as exc:
            release_err = exc
            if body_exc is not None:
                print(
                    f"[警告] 复验异常退出且自动释放/推送租约失败（保留原始异常与本地提交）：{exc}",
                    file=sys.stderr,
                )
        if release_err is not None and body_exc is None:
            raise release_err


def _new_claim_id(hub, base, tid, requested, default):
    """Never reuse the file of a prior lease, including on transfer back to a previous owner."""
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


def _solo_lock_record(claim):
    fields = ("task_id", "claim_id", "owner", "claimed_at", "expires_at")
    lock = {"schema_version": 2, **{key: claim[key] for key in fields}}
    previous = claim["transferred_from"]
    if previous:
        lock.update(previous_claim_id=previous["claim_id"], previous_owner=previous["owner"])
    return lock


def claim_task(
    hub,
    task_id,
    *,
    approach="",
    claim_id=None,
    author=None,
    workspace="",
    devices="",
    lease_hours=DEFAULT_LEASE_HOURS,
    hub_root=None,
):
    """Claim a task. Mode A writes a single shared hub/locks/<task_id>.json for Git conflict safety."""
    base = hub.ensure_layout(hub_root)
    task = hub.get_task(task_id, base)
    if task.get("baseline_version") or catalog.read("baseline").get("version"):
        hub.check_baseline(task)
    if task["status"] in ("promoted", "closed"):
        raise ValueError(f"任务 {task_id} 已结束（{task['status']}），请新建任务")
    if lease_hours <= 0:
        raise ValueError("lease_hours 必须为正数")
    author = author or node.identity()
    active = hub.list_claims(task_id, base, active_only=True)
    lock_path = base / "locks" / f"{task['task_id']}.json"

    if task["mode"] == "solo":
        existing_lock = hub.get_task_lock(task_id, base)
        if (
            existing_lock
            and not hub.is_claim_expired(existing_lock)
            and (existing_lock["owner"]["node_id"], existing_lock["owner"]["agent_id"])
            != (author["node_id"], author["agent_id"])
        ):
            owner = existing_lock["owner"]
            who = f"{owner['node_id']}/{owner['agent_id']}({existing_lock['claim_id']})"
            raise ValueError(
                f"模式 A 任务 {task_id} 锁已被 {who} 持有至 {existing_lock.get('expires_at')}；"
                "如需并行竞争请新建 competitive 任务，或等待释放/转交/租约过期"
            )
        others = [
            c
            for c in active
            if (c["owner"]["node_id"], c["owner"]["agent_id"])
            != (author["node_id"], author["agent_id"])
        ]
        if others:
            who = ", ".join(f"{c['owner']['node_id']}/{c['owner']['agent_id']}({c['claim_id']})" for c in others)
            raise ValueError(
                f"模式 A 任务 {task_id} 已被 {who} 认领；如需并行竞争实现，请新建 competitive 任务或等待释放"
            )
    elif task["mode"] == "competitive":
        if not approach or not approach.strip():
            raise ValueError("模式 B（competitive）认领必须填写 --approach 说明实现思路差异")
        dup = [
            c
            for c in active
            if c["approach"].strip().casefold() == approach.strip().casefold()
            and (c["owner"]["node_id"], c["owner"]["agent_id"])
            != (author["node_id"], author["agent_id"])
        ]
        if dup:
            raise ValueError(f"模式 B 任务 {task_id} 已有相同思路 {approach!r}，请区分实现方案")

    if not claim_id and any(
        (c["owner"]["node_id"], c["owner"]["agent_id"]) == (author["node_id"], author["agent_id"])
        for c in active
    ):
        raise ValueError("认领记录已存在且活跃，请续期或明确指定另一思路的认领编号")
    cid = hub._new_claim_id(base, task["task_id"], claim_id, f"{author['node_id']}-{author['agent_id']}")
    path = base / "claims" / f"{task['task_id']}__{cid}.json"
    now_dt = dt.datetime.now(dt.timezone.utc)
    expires_at = (now_dt + dt.timedelta(hours=lease_hours)).isoformat()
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
        "claimed_at": now_dt.isoformat(),
        "updated_at": now_dt.isoformat(),
        "expires_at": expires_at,
        "transferred_from": None,
        "transferred_to": None,
        "handoff_history": [],
        "note": "",
    }
    hub._write_atomic(path, record)
    if task["mode"] == "solo":
        hub._write_atomic(lock_path, _solo_lock_record(record))
    if task["status"] == "open":
        task["status"] = "active"
        hub._write_atomic(base / "tasks" / f"{task['task_id']}.json", task)
    return record


def atomic_claim_git(
    hub, repo_root, task_id, *, remote="origin", branch=None, hub_root=None, **claim_kwargs
):
    """Linearizable cross-server claim via Git fetch + commit + fast-forward push with auto-rollback."""

    def mutate(base):
        rec = hub.claim_task(task_id, hub_root=base, **claim_kwargs)
        touched = [
            base / "claims" / f"{rec['task_id']}__{rec['claim_id']}.json",
            base / "tasks" / f"{rec['task_id']}.json",
        ]
        lock_file = base / "locks" / f"{rec['task_id']}.json"
        if lock_file.is_file():
            touched.append(lock_file)
        return rec, touched

    return hub._git_atomic_commit_push(
        repo_root, hub_root, mutate,
        commit_message=lambda r: f"Claim task {r['task_id']} ({r['claim_id']})",
        remote=remote, branch=branch,
    )


def transfer_claim(
    hub,
    task_id,
    *,
    from_claim_id,
    to_owner,
    to_claim_id=None,
    workspace="",
    devices="",
    approach="",
    lease_hours=DEFAULT_LEASE_HOURS,
    note="",
    hub_root=None,
):
    """Hand off an active, non-expired claim to another Agent while preserving agent identity lineage."""
    base = hub.ensure_layout(hub_root)
    if lease_hours <= 0:
        raise ValueError("lease_hours 必须为正数")
    task = hub.get_task(task_id, base)
    if task["status"] in ("promoted", "closed"):
        raise ValueError(f"任务 {task_id} 已结束（{task['status']}），无法转交")
    tid = task["task_id"]
    src_id = node.sanitize_id(from_claim_id, "from_claim_id")
    src_path = base / "claims" / f"{tid}__{src_id}.json"
    if not src_path.is_file():
        raise ValueError(f"未找到源认领记录: {tid}__{src_id}")
    src = hub._read_json(src_path)
    if src["status"] != "active":
        raise ValueError(f"仅活跃认领可转交，当前状态: {src['status']}")
    if hub.is_claim_expired(src):
        raise ValueError(f"源认领 {src_id} 已于 {src.get('expires_at')} 过期，禁止转交；请由接手方重新原子认领")
    hub.ensure_no_claim_conflict(tid, src["owner"], base)

    if task["mode"] == "solo":
        lock = hub.get_task_lock(tid, base)
        if not lock or lock["claim_id"] != src_id or hub.is_claim_expired(lock):
            raise ValueError(f"任务 {tid} 的排他锁已丢失、过期或不属于 {src_id}，禁止转交")

    to_node = node.sanitize_id(to_owner["node_id"], "to_node")
    to_agent = node.sanitize_id(to_owner["agent_id"], "to_agent")
    dst_owner = {
        "node_id": to_node,
        "agent_id": to_agent,
        "hardware_tag": to_owner.get("hardware_tag", ""),
    }
    if (dst_owner["node_id"], dst_owner["agent_id"]) == (src["owner"]["node_id"], src["owner"]["agent_id"]):
        raise ValueError("转交目标与当前认领者身份相同；如需延长租约请使用 `task renew`")

    dst_id = hub._new_claim_id(base, tid, to_claim_id, f"{to_node}-{to_agent}")
    dst_path = base / "claims" / f"{tid}__{dst_id}.json"

    now_dt = dt.datetime.now(dt.timezone.utc)
    now_iso = now_dt.isoformat()
    expires_at = (now_dt + dt.timedelta(hours=lease_hours)).isoformat()
    handoff_event = {
        "from_claim_id": src_id,
        "from_owner": src["owner"],
        "to_claim_id": dst_id,
        "to_owner": dst_owner,
        "transferred_at": now_iso,
        "note": note.strip(),
    }

    # Preserve original agent identity on source claim and mark transferred
    src["status"] = "transferred"
    src["updated_at"] = now_iso
    src["transferred_to"] = {
        "claim_id": dst_id,
        "owner": dst_owner,
        "transferred_at": now_iso,
        "note": note.strip(),
    }
    if note.strip():
        src["note"] = note.strip()
    hub._write_atomic(src_path, src)

    history = list(src.get("handoff_history", []))
    history.append(handoff_event)
    dst_record = {
        "schema_version": 3,
        "claim_id": dst_id,
        "task_id": tid,
        "mode": task["mode"],
        "owner": dst_owner,
        "approach": approach.strip() or src.get("approach", "default"),
        "workspace": workspace,
        "devices": devices,
        "status": "active",
        "claimed_at": now_iso,
        "updated_at": now_iso,
        "expires_at": expires_at,
        "transferred_from": {
            "claim_id": src_id,
            "owner": src["owner"],
            "transferred_at": now_iso,
            "note": note.strip(),
        },
        "transferred_to": None,
        "handoff_history": history,
        "note": note.strip(),
    }
    hub._write_atomic(dst_path, dst_record)

    if task["mode"] == "solo":
        hub._write_atomic(base / "locks" / f"{tid}.json", _solo_lock_record(dst_record))
    return dst_record


def atomic_transfer_git(
    hub, repo_root, task_id, *, remote="origin", branch=None, hub_root=None, **transfer_kwargs
):
    """Atomic cross-server claim transfer via Git CAS push with zero unlocked lock gap."""

    def mutate(base):
        rec = hub.transfer_claim(task_id, hub_root=base, **transfer_kwargs)
        src_id = rec["transferred_from"]["claim_id"]
        touched = [
            base / "claims" / f"{rec['task_id']}__{src_id}.json",
            base / "claims" / f"{rec['task_id']}__{rec['claim_id']}.json",
        ]
        lock_file = base / "locks" / f"{rec['task_id']}.json"
        if lock_file.is_file():
            touched.append(lock_file)
        return rec, touched

    return hub._git_atomic_commit_push(
        repo_root, hub_root, mutate,
        commit_message=lambda r: (
            f"Transfer task {r['task_id']} ({r['transferred_from']['claim_id']} -> {r['claim_id']})"
        ),
        remote=remote, branch=branch,
    )


def renew_claim(hub, task_id, claim_id, *, lease_hours=DEFAULT_LEASE_HOURS, hub_root=None):
    """Renew an active, NON-EXPIRED claim. Expired claims must never be resurrected."""
    base = Path(hub_root) if hub_root else hub.HUB
    if lease_hours <= 0:
        raise ValueError("lease_hours 必须为正数")
    task = hub.get_task(task_id, base)
    tid = task["task_id"]
    cid = node.sanitize_id(claim_id, "claim_id")
    path = base / "claims" / f"{tid}__{cid}.json"
    if not path.is_file():
        raise ValueError(f"未找到认领记录: {tid}__{cid}")
    record = hub._read_json(path)
    if record["status"] != "active":
        raise ValueError(f"仅活跃认领可续期，当前状态: {record['status']}")
    if hub.is_claim_expired(record):
        raise ValueError(
            f"认领 {cid} 已于 {record.get('expires_at')} 过期，禁止续期；请先同步远端并重新原子认领任务"
        )
    hub.ensure_no_claim_conflict(tid, record["owner"], base)
    if task["mode"] == "solo":
        lock = hub.get_task_lock(tid, base)
        if not lock or lock["claim_id"] != cid or hub.is_claim_expired(lock):
            raise ValueError(f"任务 {tid} 的排他锁已丢失、过期或已被其他认领接管，禁止续期")
    now_dt = dt.datetime.now(dt.timezone.utc)
    expires_at = (now_dt + dt.timedelta(hours=lease_hours)).isoformat()
    record["updated_at"] = now_dt.isoformat()
    record["expires_at"] = expires_at
    hub._write_atomic(path, record)
    if task["mode"] == "solo":
        lock["expires_at"] = expires_at
        hub._write_atomic(base / "locks" / f"{tid}.json", lock)
    return record


def update_claim(hub, task_id, claim_id, *, status, author=None, note="", hub_root=None):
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
