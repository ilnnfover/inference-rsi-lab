"""Git-synced collaboration hub for multi-server, multi-agent R&D (Modes A/B/C)."""

import datetime as dt
import hashlib
import json
import math
import re
import statistics
import subprocess
import sys
import uuid
from collections import Counter
from contextlib import contextmanager
from pathlib import Path

import catalog
import node
from evidence import (
    MIN_CONFIRM_BLOCKS, SCREEN_BLOCKS, assess_attribution, confirmation_signal, digest, positive, save, schedule, validate_files,
)

ROOT = Path(__file__).resolve().parent
HUB = ROOT / "hub"
TASK_MODES = ("solo", "competitive")
TASK_STATUSES = ("open", "active", "promoted", "closed")
CLAIM_STATUSES = ("active", "submitted", "released", "abandoned", "transferred")
NOTE_KINDS = ("bottleneck", "insight", "dead_end", "technique", "handoff", "decision")
OPP_PRIORITIES = ("high", "medium", "low")
OPP_STATUSES = ("open", "claimed", "dismissed", "completed")
REVIEW_VERDICTS = ("approve", "request_changes", "comment")
# Earlier records remain readable but cannot establish an Agent stage timeline.
TIMED_SUBMISSION_VERSION = 5
TIMED_VERIFICATION_VERSION = 4
SUBMISSION_DOCUMENTS = ("diagnosis", "change", "review")
CANDIDATE_FILES = ("plan.json", "diagnosis.json", "change.json", "review.json", "inputs.json")
SUBDIRS = ("opportunities", "tasks", "claims", "locks", "submissions", "verifications", "reviews", "notes")
WORKLOAD_KEYS = (
    "phase",
    "batch",
    "input_len",
    "output_len",
    "decode_steps",
    "primary",
    "rounds",
    "blocks",
    "noise_floor",
)
DEFAULT_LEASE_HOURS = 24.0


def ensure_layout(hub_root=None):
    base = Path(hub_root) if hub_root else HUB
    for sub in SUBDIRS:
        (base / sub).mkdir(parents=True, exist_ok=True)
    return base


def _read_json(path):
    return json.loads(path.read_text())


def _write_atomic(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


def _iter_json(directory):
    if not directory.is_dir():
        return []
    return [(_read_json(p), p) for p in sorted(directory.glob("*.json"))]


def canonical_bytes(obj):
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False).encode()


def canonical_sha256(obj):
    return hashlib.sha256(canonical_bytes(obj)).hexdigest()


def canonical_workload(data):
    """Normalize and validate all comparable workload contract fields."""
    phase = data.get("phase")
    if phase not in ("prefill", "decode"):
        raise ValueError(f"Workload 阶段必须为 prefill 或 decode，实际为 {phase!r}")
    out = {
        "phase": phase,
        "batch": int(data["batch"]),
        "input_len": int(data["input_len"]),
        "output_len": int(data["output_len"]),
        "decode_steps": None if phase == "prefill" else int(data["decode_steps"]),
        "primary": str(data["primary"]),
        "rounds": int(data["rounds"]),
        "blocks": int(data["blocks"]),
        "noise_floor": float(data["noise_floor"]),
    }
    valid_primaries = (
        {"ttft_s", "input_tokens_per_s"} if phase == "prefill" else {"tpot_s", "output_tokens_per_s"}
    )
    if out["primary"] not in valid_primaries:
        raise ValueError(f"Workload 主指标 {out['primary']!r} 与阶段 {phase} 不一致")
    if (
        out["batch"] < 1
        or out["input_len"] < 1
        or out["output_len"] < 1
        or out["rounds"] < 3
        or out["blocks"] < 1
        or not 0 <= out["noise_floor"] < 1
    ):
        raise ValueError(f"无效 Workload 参数: {out}")
    if phase == "prefill" and out["primary"] == "input_tokens_per_s" and out["output_len"] != 1:
        raise ValueError("Prefill 以 input_tokens_per_s 为主指标时要求 output_len=1")
    if phase == "decode" and (out["output_len"] < 2 or not 1 <= out["decode_steps"] < out["output_len"]):
        raise ValueError(f"Decode workload 要求 output_len>=2 且 1 <= decode_steps < output_len: {out}")
    return out


def workload_sha256(workload):
    return canonical_sha256(canonical_workload(workload))


def scenario(workload):
    """Identity of the inference problem. Keep the full hash for immutable run evidence."""
    wl = canonical_workload(workload)
    return {k: v for k, v in wl.items() if k not in ("blocks", "rounds", "noise_floor")}


def confirmation(workload, settings=None):
    wl = canonical_workload(workload)
    wl["blocks"] = max(MIN_CONFIRM_BLOCKS, wl["blocks"])
    for key in ("blocks", "rounds", "noise_floor"):
        if (settings or {}).get(key) is not None:
            wl[key] = settings[key]
    wl = canonical_workload(wl)
    if wl["blocks"] < MIN_CONFIRM_BLOCKS:
        raise ValueError(f"正式复验需预先指定至少 {MIN_CONFIRM_BLOCKS} 组 ABBA")
    return wl


def check_baseline(item):
    pin = catalog.read("baseline")
    if item["baseline_commit"] != pin["development"] or item["host_commit"] != pin["host"]:
        raise ValueError("任务或机会基线不一致，请选择对应版本的工作区")


def check_phase(phase, workload_phase, source):
    if workload_phase not in ("prefill", "decode") or phase not in ("both", workload_phase):
        raise ValueError(f"声明阶段 {phase} 与{source}阶段 {workload_phase} 不一致")


def assert_workload_matches(task, candidate_workload, *, context="实验", formal=False):
    """Enforce exact workload equality on locked (competitive) tasks."""
    check_phase(task["phase"], candidate_workload["phase"], context)
    if not task.get("workload_locked"):
        return canonical_workload(candidate_workload)
    if workload_sha256(task["workload"]) != task["workload_sha256"]:
        raise ValueError("已锁定 Workload 哈希校验失败")
    expected = canonical_workload(task["workload"])
    if formal:
        expected = confirmation(expected, task.get("confirmation"))
    actual = canonical_workload(candidate_workload)
    diffs = {k: {"expected": expected[k], "actual": actual[k]} for k in WORKLOAD_KEYS if expected[k] != actual[k]}
    if diffs:
        detail = ", ".join(f"{k}: 预期 {v['expected']!r} != 实际 {v['actual']!r}" for k, v in diffs.items())
        raise ValueError(f"竞争任务 {task['task_id']} 已锁定 Workload，{context}参数不一致: {detail}")
    return actual


def collect_evidence_digests(run, manifest=None):
    """Build a compact cryptographic digest snapshot of all key run files and per-arm JSONLs."""
    run = Path(run)
    files = {}
    for name in (
        "plan.json",
        "arms.json",
        "inputs.json",
        "profile.json",
        "alignment.json",
        "diagnosis.json",
        "change.json",
        "review.json",
        "candidate.patch",
        "result.json",
        "manifest.json",
    ):
        p = run / name
        if p.is_file():
            sha = digest(p)
            if manifest is not None and name != "manifest.json" and name in manifest and manifest[name] != sha:
                raise ValueError(f"证据文件 {name} 与 manifest.json 摘要不一致")
            files[name] = sha
    arm_jsonl = {}
    for p in sorted(run.glob("*.jsonl")):
        if p.name in ("failures.jsonl", "post-failures.jsonl", "profile-rounds.jsonl"):
            continue
        sha = digest(p)
        if manifest is not None and manifest.get(p.name) != sha:
            raise ValueError(f"计时记录 {p.name} 未在 manifest.json 登记或摘要不一致")
        arm_jsonl[p.name] = sha
    return {"files": files, "arm_jsonl": arm_jsonl}


def submission_binding_sha256(meta):
    """Cryptographically bind patch, commits, contributors, workload, env, evidence digests, and dev_result."""
    payload = {
        "submission_id": meta["submission_id"],
        "task_id": meta["task_id"],
        "submission_kind": meta["submission_kind"],
        "base_commit": meta["base_commit"],
        "host_commit": meta["host_commit"],
        "patch_sha256": meta["patch_sha256"],
        "patch_bytes": meta["patch_bytes"],
        "flag": meta["flag"],
        "action": meta["action"],
        "target": meta["target"],
        "method": meta["method"],
        "author": meta["author"],
        "contributors": meta.get("contributors"),
        "workload_sha256": meta["workload_sha256"],
        "plan_sha256": meta["plan_sha256"],
        "environment_sha256": meta["environment_sha256"],
        "review_sha256": meta["review_sha256"],
        "change_sha256": meta["change_sha256"],
        "diagnosis_sha256": meta["diagnosis_sha256"],
        "evidence_digests": meta["evidence_digests"],
        "dev_result": meta["dev_result"],
    }
    if meta.get("schema_version", 1) >= TIMED_SUBMISSION_VERSION:
        payload.update(schema_version=meta["schema_version"], source_run=meta["source_run"],
                       submitted_at=meta["submitted_at"])
    return canonical_sha256(payload)


def _inline_sha256(meta):
    return canonical_sha256({name: meta[name] for name in SUBMISSION_DOCUMENTS})


def _matches_legacy_document(document, expected):
    # Old submissions bind file bytes. Try common writer formats, but require
    # an exact digest match even when the original file was edited by hand.
    for options in ({"indent": 2}, {"separators": (",", ":")}, {}, {"indent": 4}):
        for ascii_only in (False, True):
            raw = json.dumps(document, ensure_ascii=ascii_only, allow_nan=False, **options).encode()
            for suffix in (b"\n", b"", b"\r\n"):
                if hashlib.sha256(raw + suffix).hexdigest() == expected:
                    return True
    return False


def _validate_submission_documents(meta):
    evidence = meta["evidence_digests"]
    for name in SUBMISSION_DOCUMENTS:
        expected = meta[f"{name}_sha256"]
        if not isinstance(meta.get(name), dict) or evidence["files"].get(f"{name}.json") != expected:
            raise ValueError(f"提交 {name} 证据校验失败")
        if "inline_sha256" not in evidence and not _matches_legacy_document(meta[name], expected):
            raise ValueError(f"提交 {name} 内容校验失败，无法还原旧版文件摘要，请用原始实验文件重新提交")
    if "inline_sha256" in evidence and _inline_sha256(meta) != evidence["inline_sha256"]:
        raise ValueError("提交内嵌证据校验失败")


def review_binding_sha256(record):
    payload = {
        "schema_version": record["schema_version"],
        "review_id": record["review_id"],
        "submission_id": record["submission_id"],
        "task_id": record["task_id"],
        "patch_sha256": record["patch_sha256"],
        "reviewer": record["reviewer"],
        "independent": record["independent"],
        "verdict": record["verdict"],
        "summary": record["summary"],
        "findings": record["findings"],
        "correctness_risk": record["correctness_risk"],
        "guard_check": record["guard_check"],
    }
    return canonical_sha256(payload)


def verification_binding_sha256(record):
    """Cryptographically bind a verification outcome to patch, verifier, workload, env, and all evidence."""
    payload = {
        "verify_id": record["verify_id"],
        "submission_id": record["submission_id"],
        "task_id": record["task_id"],
        "patch_sha256": record["patch_sha256"],
        "base_commit": record["base_commit"],
        "host_commit": record["host_commit"],
        "flag": record["flag"],
        "verifier": record["verifier"],
        "independent": record["independent"],
        "workload_sha256": record["workload_sha256"],
        "environment_sha256": record["environment_sha256"],
        "manifest_sha256": record["manifest_sha256"],
        "result_sha256": record["result_sha256"],
        "evidence_digests": record["evidence_digests"],
        "verdict": record["verdict"],
        "primary": record["primary"],
        "gains": record["gains"],
        "median": record["median"],
        "noise": record["noise"],
        "block_gains": record["block_gains"],
        "baseline_check_verdict": record["baseline_check_verdict"],
        "sign_test_p": record["sign_test_p"],
        "mismatches_count": record["mismatches_count"],
        "requests": record["requests"],
    }
    if record.get("schema_version", 1) >= TIMED_VERIFICATION_VERSION:
        payload.update(schema_version=record["schema_version"], run_id=record["run_id"],
                       verified_at=record["verified_at"])
    return canonical_sha256(payload)


def attribution_binding_sha256(record):
    """Cryptographically bind post-measurement L4 attribution verdict to the verified run."""
    payload = {
        "verify_id": record["verify_id"],
        "submission_id": record["submission_id"],
        "patch_sha256": record["patch_sha256"],
        "manifest_sha256": record["manifest_sha256"],
        "result_sha256": record["result_sha256"],
        "attribution_verdict": record["attribution_verdict"],
        "attribution_sha256": record["attribution_sha256"],
    }
    return canonical_sha256(payload)


def _parse_ts(text):
    return dt.datetime.fromisoformat(text)


def is_claim_expired(claim, *, now=None):
    expires = claim.get("expires_at")
    if not expires:
        return False
    ref = now or dt.datetime.now(dt.timezone.utc)
    return ref >= _parse_ts(expires)


def _build_workload(phase, workload, original=None):
    original = original or {}
    workload = workload or {}
    if original:
        check_phase(phase, original["phase"], "原始计划")
    actual = workload.get("phase") or original.get("phase") or ("decode" if phase == "both" else phase)
    check_phase(phase, actual, "Workload")
    if original and actual != original["phase"]:
        raise ValueError(f"原始计划阶段 {original['phase']} 与 Workload 阶段 {actual} 不一致")
    values = {
        "phase": actual,
        "batch": 32,
        "input_len": 1024,
        "output_len": 1 if actual == "prefill" else 64,
        "decode_steps": None if actual == "prefill" else 32,
        "primary": "ttft_s" if actual == "prefill" else "tpot_s",
        "rounds": 7,
        "blocks": SCREEN_BLOCKS,
        "noise_floor": 0.01,
    }
    for source in (original, workload):
        values.update({k: v for k, v in source.items() if v is not None})
    return canonical_workload(values)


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
    base = ensure_layout(hub_root)
    tid = node.sanitize_id(task_id, "task_id")
    if mode not in TASK_MODES:
        raise ValueError(f"任务模式应为 {TASK_MODES}，实际为 {mode!r}")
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
    norm_wl = _build_workload(phase, workload)
    locked = True if mode == "competitive" else bool(lock_workload)
    formal = confirmation(norm_wl, confirm_settings)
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
        "workload_sha256": workload_sha256(norm_wl),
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
    save(path, record)
    return record


def get_task(task_id, hub_root=None):
    base = Path(hub_root) if hub_root else HUB
    tid = node.sanitize_id(task_id, "task_id")
    path = base / "tasks" / f"{tid}.json"
    if not path.is_file():
        raise ValueError(f"未找到任务: {tid}")
    task = _read_json(path)
    check_phase(task["phase"], task["workload"]["phase"], "任务 Workload")
    return task


def list_tasks(hub_root=None, *, status=None, mode=None, phase=None):
    base = Path(hub_root) if hub_root else HUB
    items = [data for data, _ in _iter_json(base / "tasks")]
    if status:
        items = [t for t in items if t["status"] == status]
    if mode:
        items = [t for t in items if t["mode"] == mode]
    if phase:
        items = [t for t in items if t["phase"] in (phase, "both")]
    return items


def list_claims(task_id=None, hub_root=None, *, active_only=False, include_expired=False):
    base = Path(hub_root) if hub_root else HUB
    items = [data for data, _ in _iter_json(base / "claims")]
    if task_id:
        items = [c for c in items if c["task_id"] == task_id]
    if active_only:
        items = [
            c
            for c in items
            if c["status"] == "active" and (include_expired or not is_claim_expired(c))
        ]
    return items


def get_task_lock(task_id, hub_root=None):
    base = Path(hub_root) if hub_root else HUB
    path = base / "locks" / f"{node.sanitize_id(task_id, 'task_id')}.json"
    return _read_json(path) if path.is_file() else None


def detect_claim_conflicts(hub_root=None):
    """Detect concurrent multi-server claim races after Git merges and pick deterministic winners."""
    base = Path(hub_root) if hub_root else HUB
    conflicts = []
    for task in list_tasks(base):
        tid = task["task_id"]
        active = list_claims(tid, base, active_only=True)
        if task["mode"] == "solo":
            ordered = sorted(active, key=lambda c: (c["claimed_at"], c["claim_id"]))
            lock = get_task_lock(tid, base)
            if len(ordered) > 1:
                winner = ordered[0]
                losers = ordered[1:]
                conflicts.append(
                    {
                        "task_id": tid,
                        "mode": "solo",
                        "reason": "multiple_active_solo_claims",
                        "winner": winner["claim_id"],
                        "winner_owner": f"{winner['owner']['node_id']}/{winner['owner']['agent_id']}",
                        "losers": [c["claim_id"] for c in losers],
                        "lock_claim_id": lock["claim_id"] if lock else None,
                    }
                )
            elif (
                len(ordered) == 1
                and lock
                and not is_claim_expired(lock)
                and lock["claim_id"] != ordered[0]["claim_id"]
            ):
                conflicts.append(
                    {
                        "task_id": tid,
                        "mode": "solo",
                        "reason": "solo_lock_owner_mismatch",
                        "winner": lock["claim_id"],
                        "winner_owner": f"{lock['owner']['node_id']}/{lock['owner']['agent_id']}",
                        "losers": [ordered[0]["claim_id"]],
                        "lock_claim_id": lock["claim_id"],
                    }
                )
        elif task["mode"] == "competitive":
            by_approach = {}
            for c in active:
                by_approach.setdefault(c["approach"].strip().casefold(), []).append(c)
            for approach, group in sorted(by_approach.items()):
                if len(group) > 1:
                    ordered = sorted(group, key=lambda c: (c["claimed_at"], c["claim_id"]))
                    conflicts.append(
                        {
                            "task_id": tid,
                            "mode": "competitive",
                            "reason": "duplicate_competitive_approach",
                            "approach": approach,
                            "winner": ordered[0]["claim_id"],
                            "winner_owner": f"{ordered[0]['owner']['node_id']}/{ordered[0]['owner']['agent_id']}",
                            "losers": [c["claim_id"] for c in ordered[1:]],
                        }
                    )
    return conflicts


def ensure_no_claim_conflict(task_id, author, hub_root=None):
    """Block a server/agent from continuing work if it lost a cross-server claim race."""
    base = Path(hub_root) if hub_root else HUB
    owner_pair = (author["node_id"], author["agent_id"])
    claims = {c["claim_id"]: c for c in list_claims(task_id, base)}
    for conflict in detect_claim_conflicts(base):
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


def check_task_owner(task, author, hub_root=None, *, claim_id=None):
    """Check the current lease before allocating devices or publishing a submission."""
    tid = task["task_id"]
    ensure_no_claim_conflict(tid, author, hub_root)
    if task["mode"] == "solo":
        lock = get_task_lock(tid, hub_root)
        if not lock or not lock.get("expires_at") or is_claim_expired(lock):
            raise ValueError(f"任务 {tid} 无有效排他锁，请同步并重新认领")
        if claim_id is not None and claim_id != lock["claim_id"]:
            raise ValueError(f"任务 {tid} 的 claim_id 与排他锁不一致")
        claim_id = lock["claim_id"]
    elif claim_id is None:
        return
    cid = node.sanitize_id(claim_id, "claim_id")
    base = Path(hub_root) if hub_root else HUB
    path = base / "claims" / f"{tid}__{cid}.json"
    claim = _read_json(path) if path.is_file() else {}
    if (
        claim.get("status") != "active" or claim.get("task_id") != tid or claim.get("claim_id") != cid
        or not claim.get("expires_at") or is_claim_expired(claim)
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
        subprocess.run(["git", "-C", repo, "clean", "-fd", "--", str(rel_hub)], check=True)
        raise
    return dict(result, atomic_pushed=True, remote=remote, branch=target_branch)


def active_verifications(base):
    return {v["submission_id"]: v for v, _ in _iter_json(base / "verification_claims")
            if not is_claim_expired(v)}


@contextmanager
def verification_lease(submission_id, owner, *, hours=6, remote="origin", hub_root=None):
    """A successful fast-forward push is required before the first NPU operation."""
    base = Path(hub_root or HUB)
    repo = base.parent
    sid = node.sanitize_id(submission_id, "submission_id")
    if hours <= 0:
        raise ValueError("复验租期必须为正数")
    # One path per attempt. A late release can never remove the successor's lease.
    path = base / "verification_claims" / f"{sid}__{uuid.uuid4().hex}.json"

    def acquire(root):
        load_submission(sid, root)
        current = active_verifications(root).get(sid)
        if current:
            raise ValueError(f"{sid} 正在复验，持有至 {current['expires_at']}")
        expiry = dt.datetime.now(dt.timezone.utc) + dt.timedelta(hours=hours)
        claim = {"submission_id": sid, "owner": owner, "expires_at": expiry.isoformat(), "lease_id": path.stem}
        _write_atomic(path, claim)
        return claim, [path]

    lease = _git_atomic_commit_push(
        repo,
        base,
        acquire,
        commit_message=lambda _: f"Claim verification {sid}",
        remote=remote,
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


def _new_claim_id(base, tid, requested, default):
    """Never reuse the file of a prior lease, including on transfer back to a previous owner."""
    cid = node.sanitize_id(requested or default, "claim_id")
    path = base / "claims" / f"{tid}__{cid}.json"
    if not path.exists():
        return cid
    existing = _read_json(path)
    if existing["status"] == "active" and not is_claim_expired(existing):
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
    lease_hours=DEFAULT_LEASE_HOURS,
    hub_root=None,
):
    """Claim a task. Mode A writes a single shared hub/locks/<task_id>.json for Git conflict safety."""
    base = ensure_layout(hub_root)
    task = get_task(task_id, base)
    if task.get("baseline_version") or catalog.read("baseline").get("version"):
        check_baseline(task)
    if task["status"] in ("promoted", "closed"):
        raise ValueError(f"任务 {task_id} 已结束（{task['status']}），请新建任务")
    if lease_hours <= 0:
        raise ValueError("lease_hours 必须为正数")
    author = author or node.identity()
    active = list_claims(task_id, base, active_only=True)
    lock_path = base / "locks" / f"{task['task_id']}.json"

    if task["mode"] == "solo":
        existing_lock = get_task_lock(task_id, base)
        if (
            existing_lock
            and not is_claim_expired(existing_lock)
            and (existing_lock["owner"]["node_id"], existing_lock["owner"]["agent_id"])
            != (author["node_id"], author["agent_id"])
        ):
            who = f"{existing_lock['owner']['node_id']}/{existing_lock['owner']['agent_id']}({existing_lock['claim_id']})"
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
    cid = _new_claim_id(base, task["task_id"], claim_id, f"{author['node_id']}-{author['agent_id']}")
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
    _write_atomic(path, record)
    if task["mode"] == "solo":
        _write_atomic(
            lock_path,
            {
                "schema_version": 2,
                "task_id": task["task_id"],
                "claim_id": cid,
                "owner": author,
                "claimed_at": record["claimed_at"],
                "expires_at": expires_at,
            },
        )
    if task["status"] == "open":
        task["status"] = "active"
        _write_atomic(base / "tasks" / f"{task['task_id']}.json", task)
    return record


def atomic_claim_git(
    repo_root,
    task_id,
    *,
    remote="origin",
    branch=None,
    hub_root=None,
    **claim_kwargs,
):
    """Linearizable cross-server claim via Git fetch + commit + fast-forward push with auto-rollback."""

    def mutate(base):
        rec = claim_task(task_id, hub_root=base, **claim_kwargs)
        touched = [
            base / "claims" / f"{rec['task_id']}__{rec['claim_id']}.json",
            base / "tasks" / f"{rec['task_id']}.json",
        ]
        lock_file = base / "locks" / f"{rec['task_id']}.json"
        if lock_file.is_file():
            touched.append(lock_file)
        return rec, touched

    return _git_atomic_commit_push(
        repo_root,
        hub_root,
        mutate,
        commit_message=lambda r: f"Claim task {r['task_id']} ({r['claim_id']})",
        remote=remote,
        branch=branch,
    )


def transfer_claim(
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
    base = ensure_layout(hub_root)
    if lease_hours <= 0:
        raise ValueError("lease_hours 必须为正数")
    task = get_task(task_id, base)
    if task["status"] in ("promoted", "closed"):
        raise ValueError(f"任务 {task_id} 已结束（{task['status']}），无法转交")
    tid = task["task_id"]
    src_id = node.sanitize_id(from_claim_id, "from_claim_id")
    src_path = base / "claims" / f"{tid}__{src_id}.json"
    if not src_path.is_file():
        raise ValueError(f"未找到源认领记录: {tid}__{src_id}")
    src = _read_json(src_path)
    if src["status"] != "active":
        raise ValueError(f"仅活跃认领可转交，当前状态: {src['status']}")
    if is_claim_expired(src):
        raise ValueError(f"源认领 {src_id} 已于 {src.get('expires_at')} 过期，禁止转交；请由接手方重新原子认领")
    ensure_no_claim_conflict(tid, src["owner"], base)

    if task["mode"] == "solo":
        lock = get_task_lock(tid, base)
        if not lock or lock["claim_id"] != src_id or is_claim_expired(lock):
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

    dst_id = _new_claim_id(base, tid, to_claim_id, f"{to_node}-{to_agent}")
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
    _write_atomic(src_path, src)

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
    _write_atomic(dst_path, dst_record)

    if task["mode"] == "solo":
        _write_atomic(
            base / "locks" / f"{tid}.json",
            {
                "schema_version": 2,
                "task_id": tid,
                "claim_id": dst_id,
                "owner": dst_owner,
                "claimed_at": now_iso,
                "expires_at": expires_at,
                "previous_claim_id": src_id,
                "previous_owner": src["owner"],
            },
        )
    return dst_record


def atomic_transfer_git(
    repo_root,
    task_id,
    *,
    remote="origin",
    branch=None,
    hub_root=None,
    **transfer_kwargs,
):
    """Atomic cross-server claim transfer via Git CAS push with zero unlocked lock gap."""

    def mutate(base):
        rec = transfer_claim(task_id, hub_root=base, **transfer_kwargs)
        src_id = rec["transferred_from"]["claim_id"]
        touched = [
            base / "claims" / f"{rec['task_id']}__{src_id}.json",
            base / "claims" / f"{rec['task_id']}__{rec['claim_id']}.json",
        ]
        lock_file = base / "locks" / f"{rec['task_id']}.json"
        if lock_file.is_file():
            touched.append(lock_file)
        return rec, touched

    return _git_atomic_commit_push(
        repo_root,
        hub_root,
        mutate,
        commit_message=lambda r: (
            f"Transfer task {r['task_id']} ({r['transferred_from']['claim_id']} -> {r['claim_id']})"
        ),
        remote=remote,
        branch=branch,
    )


def renew_claim(task_id, claim_id, *, lease_hours=DEFAULT_LEASE_HOURS, hub_root=None):
    """Renew an active, NON-EXPIRED claim. Expired claims must never be resurrected."""
    base = Path(hub_root) if hub_root else HUB
    if lease_hours <= 0:
        raise ValueError("lease_hours 必须为正数")
    task = get_task(task_id, base)
    tid = task["task_id"]
    cid = node.sanitize_id(claim_id, "claim_id")
    path = base / "claims" / f"{tid}__{cid}.json"
    if not path.is_file():
        raise ValueError(f"未找到认领记录: {tid}__{cid}")
    record = _read_json(path)
    if record["status"] != "active":
        raise ValueError(f"仅活跃认领可续期，当前状态: {record['status']}")
    if is_claim_expired(record):
        raise ValueError(
            f"认领 {cid} 已于 {record.get('expires_at')} 过期，禁止续期；请先同步远端并重新原子认领任务"
        )
    ensure_no_claim_conflict(tid, record["owner"], base)
    if task["mode"] == "solo":
        lock = get_task_lock(tid, base)
        if not lock or lock["claim_id"] != cid or is_claim_expired(lock):
            raise ValueError(f"任务 {tid} 的排他锁已丢失、过期或已被其他认领接管，禁止续期")
    now_dt = dt.datetime.now(dt.timezone.utc)
    expires_at = (now_dt + dt.timedelta(hours=lease_hours)).isoformat()
    record["updated_at"] = now_dt.isoformat()
    record["expires_at"] = expires_at
    _write_atomic(path, record)
    if task["mode"] == "solo":
        lock["expires_at"] = expires_at
        _write_atomic(base / "locks" / f"{tid}.json", lock)
    return record


def update_claim(task_id, claim_id, *, status, author=None, note="", hub_root=None):
    base = Path(hub_root) if hub_root else HUB
    if status not in CLAIM_STATUSES:
        raise ValueError(f"无效认领状态 {status!r}")
    tid = node.sanitize_id(task_id, "task_id")
    cid = node.sanitize_id(claim_id, "claim_id")
    path = base / "claims" / f"{tid}__{cid}.json"
    if not path.is_file():
        raise ValueError(f"未找到认领记录: {tid}__{cid}")
    record = _read_json(path)
    author = author or node.identity()
    if any(record["owner"][k] != author[k] for k in ("node_id", "agent_id")):
        raise ValueError(f"认领 {cid} 不属于当前节点和 Agent")
    if record["status"] != "active":
        raise ValueError(f"认领已结束，保留原记录: {cid}")
    record["status"] = status
    record["updated_at"] = node.utc_now()
    if note:
        record["note"] = note.strip()
    _write_atomic(path, record)
    if status != "active":
        lock_path = base / "locks" / f"{tid}.json"
        if lock_path.is_file() and _read_json(lock_path).get("claim_id") == cid:
            lock_path.unlink()
    return record


def _normalize_identity(ident):
    if not ident:
        return None
    out = dict(ident)
    out.setdefault("node_id", "unknown")
    out.setdefault("agent_id", "unknown")
    out.setdefault("hardware_tag", "")
    out.setdefault("model_provider", "")
    out.setdefault("model_name", "")
    out.setdefault("agent_harness", "")
    out["model_declared"] = bool(str(out.get("model_name", "")).strip())
    out["identity_key"] = node.format_identity_key(out)
    return out


def validate_submission_change(change):
    if change.get("numerical_passed") is not True:
        raise ValueError("数值测试未通过（numerical_passed != true），禁止提交")
    if not all(isinstance(change.get(k), str) and change[k].strip() for k in ("change", "test")):
        raise ValueError("提交前需完整记录 change 和 test")


def quick_e2e_floor(value):
    if type(value) not in (int, float) or not 0 <= value < 1:
        raise ValueError("Quick 整请求降幅门槛必须在 [0, 1) 内，如 0.03")
    return value


def _validate_quick_screening(quick, workload, files, patch_sha):
    """Verify the portable summary against the submitted workload and candidate files."""
    if not isinstance(quick, dict):
        raise ValueError("Quick 预筛摘要格式错误")
    if "mean_e2e" in quick:
        latency = quick["mean_e2e"]
        if not isinstance(latency, dict) or any(
            type(latency.get(k)) not in (int, float) or not math.isfinite(latency[k])
            for k in ("r0_s", "b1_s", "gain")
        ):
            raise ValueError("Quick 整请求耗时摘要缺失或无效")
        if (min(latency["r0_s"], latency["b1_s"]) <= 0
                or latency["gain"] != 1 - latency["b1_s"] / latency["r0_s"]):
            raise ValueError("Quick 整请求耗时与降幅不一致")
        if "min_gain" in latency and latency["gain"] <= quick_e2e_floor(latency["min_gain"]) + 1e-12:
            raise ValueError("Quick 整请求降幅未超过预设门槛")
    binding = {name: files.get(name) for name in CANDIDATE_FILES}
    binding["patch_sha256"] = patch_sha
    if (not all(binding.values()) or quick.get("candidate_sha256") != canonical_sha256(binding)):
        raise ValueError("提交内容与 Quick 预筛不一致")
    trial = node.sanitize_id(quick.get("trial"), "trial")
    gain = quick.get("gain_vs_R0")
    if "overlap_model_info" in quick and (
        quick["overlap_model_info"] is not True or quick.get("fast_start") is not True
    ):
        raise ValueError("并行检查模型描述需要快速预筛")
    if "compact_graphs" in quick:
        from tools.quick_graphs import DEFAULT, compact_sizes

        # The exact union depends on the local control workloads. The portable
        # record must at least cover the source batch, including its mixed tail.
        sizes = quick["compact_graphs"]
        if (quick.get("fast_start") is not True or not isinstance(sizes, list) or not sizes
                or any(type(n) is not int or n not in DEFAULT for n in sizes)
                or sizes != sorted(set(sizes)) or sizes == DEFAULT
                or not set(compact_sizes([workload])).issubset(sizes)):
            raise ValueError("Quick 精简图档位与快速预筛配置不符")
    if (not trial.startswith("trial-") or not re.fullmatch(r"[0-9a-f]{64}", str(quick.get("manifest_sha256")))
            or quick.get("primary") != workload["primary"] or quick.get("noise_floor") != workload["noise_floor"]
            or type(gain) not in (int, float) or not math.isfinite(gain) or gain <= workload["noise_floor"] + 1e-12
            or type(quick.get("cases")) is not int or quick["cases"] < 1
            or type(quick.get("fast_start")) is not bool or quick.get("acceptance_passed", False) is not None):
        raise ValueError("Quick 预筛摘要缺失或与提交负载不一致")


def development_verdict(result, evidence):
    if result:
        return result["verdict"]
    return "quick_screen" if isinstance(evidence, dict) and evidence.get("quick_screening") else "pre_verify"


def publish_submission(
    run_dir,
    *,
    submission_id,
    task_id,
    approach="",
    patch_bytes,
    claim_id=None,
    author=None,
    contributors=None,
    engine_commit=None,
    host_commit=None,
    pre_verify=False,
    quick_screening=None,
    validate_run_fn=None,
    hub_root=None,
):
    """Export a lightweight, cryptographically bound candidate bundle with per-stage contributors."""
    base = ensure_layout(hub_root)
    sid = node.sanitize_id(submission_id, "submission_id")
    task = get_task(task_id, base)
    author = _normalize_identity(author or node.identity())
    check_baseline(task)
    check_task_owner(task, author, base, claim_id=claim_id)

    run = Path(run_dir)
    for req in ("plan.json", "diagnosis.json", "change.json", "review.json"):
        if not (run / req).is_file():
            raise ValueError(f"提交前缺少必要文件 {run / req}（需先完成 profile、diagnose 和 check）")
    plan = _read_json(run / "plan.json")
    if plan.get("task_id") and plan["task_id"] != task_id:
        raise ValueError(f"实验已绑定任务 {plan['task_id']}，不能提交到 {task_id}")
    if plan.get("mode") != "live":
        raise ValueError("仅实机诊断轮次可提交候选")
    diagnosis = _read_json(run / "diagnosis.json")
    change = _read_json(run / "change.json")
    review = _read_json(run / "review.json")
    validate_submission_change(change)
    if bool(patch_bytes) == (change.get("action") == "reuse"):
        raise ValueError("reuse 必须为空补丁，new/extend 必须包含非空补丁")

    run_workload = canonical_workload(
        {
            "phase": plan["phase"],
            "batch": plan["batch"],
            "input_len": plan["input_len"],
            "output_len": plan["output_len"],
            "decode_steps": plan.get("decode_steps"),
            "primary": plan["primary"],
            "rounds": plan["rounds"],
            "blocks": plan["blocks"],
            "noise_floor": plan["noise_floor"],
        }
    )
    assert_workload_matches(task, run_workload, context="提交")

    pin = catalog.read("baseline")
    env_info = plan.get("environment", {})
    base_commit = engine_commit or env_info.get("commit") or pin["development"]
    resolved_host = host_commit or env_info.get("host_commit") or pin["host"]
    if base_commit != pin["development"] or resolved_host != pin["host"]:
        raise ValueError(f"提交基线与锁定版本不一致: engine={base_commit} host={resolved_host}")

    patch_sha = hashlib.sha256(patch_bytes).hexdigest()
    has_result = (run / "result.json").is_file() or (run / "manifest.json").is_file()
    dev_result = None
    if pre_verify:
        if has_result:
            raise ValueError("该实验已包含 result.json/manifest.json，请去掉 --pre-verify 以绑定实测结果提交")
        submission_kind = "pre_verify_patch"
        ev_digests = collect_evidence_digests(run, manifest=None)
    else:
        for req in ("result.json", "manifest.json", "candidate.patch"):
            if not (run / req).is_file():
                raise ValueError(
                    f"提交补丁必须绑定完整实验结果（缺少 {run / req}）；"
                    "轻量流程请用 pipeline screen 预筛，达标后为 submit 加 --from-quick，跳过开发 ABBA"
                )
        if validate_run_fn is None:
            raise ValueError("内部错误：缺少 validate_run_fn 以核验实验证据完整性")
        res = validate_run_fn(run)
        manifest = _read_json(run / "manifest.json")
        if manifest.get("candidate.patch") != patch_sha:
            raise ValueError(
                f"提交补丁 SHA256 ({patch_sha}) 与实验 manifest.json 记录的 candidate.patch "
                f"({manifest.get('candidate.patch')}) 不一致，拒绝未绑定提交"
            )
        ev_digests = collect_evidence_digests(run, manifest=manifest)
        if not ev_digests["arm_jsonl"]:
            raise ValueError("实验目录缺少逐臂计时 JSONL 证据，拒绝提交")
        if (run / "arms.json").is_file():
            arms = _read_json(run / "arms.json")
            expected_b0 = catalog.switches(change["flag"], False)
            expected_b1 = catalog.switches(change["flag"], True)
            if arms.get("B0") != expected_b0 or arms.get("B1") != expected_b1:
                raise ValueError("arms.json 与目标单开关配置不一致，拒绝提交")
        submission_kind = "verified_run"
        dev_result = {
            "patch_sha256": patch_sha,
            "manifest_sha256": digest(run / "manifest.json"),
            "result_sha256": digest(run / "result.json"),
            "verdict": res.get("verdict"),
            "primary": res.get("primary"),
            "gains": res.get("gains"),
            "median": res.get("median"),
            "noise": res.get("noise"),
            "block_gains": res.get("block_gains"),
            "baseline_check_verdict": res.get("baseline_check", {}).get("verdict"),
            "sign_test_p": res.get("sign_test_p"),
            "mismatches_count": len(res.get("mismatches", [])),
            "requests": res.get("requests"),
        }
        if (run / "attribution.json").is_file():
            dev_result["attribution_verdict"] = _read_json(run / "attribution.json").get("verdict")
            dev_result["attribution_sha256"] = digest(run / "attribution.json")

    if quick_screening is not None:
        if not pre_verify:
            raise ValueError("Quick 预筛仅用于轻量交接")
        _validate_quick_screening(quick_screening, run_workload, ev_digests["files"], patch_sha)
        ev_digests["quick_screening"] = quick_screening

    # Resolve per-stage contributors: discovery, design, implementation
    discovery_author = None
    if task.get("opportunity_id"):
        opp_path = base / "opportunities" / f"{task['opportunity_id']}.json"
        if opp_path.is_file():
            discovery_author = _read_json(opp_path).get("author")
    if discovery_author is None and (run / "diagnosis.meta.json").is_file():
        discovery_author = _read_json(run / "diagnosis.meta.json").get("author_identity")

    design_author = None
    for c in list_claims(task["task_id"], base):
        if (
            (c["owner"]["node_id"], c["owner"]["agent_id"]) == (author["node_id"], author["agent_id"])
            and c.get("transferred_from")
        ):
            design_author = c["transferred_from"].get("owner")
            break

    explicit_contrib = contributors or {}
    stage_contributors = {
        "opportunity_discovery": _normalize_identity(
            explicit_contrib.get("opportunity_discovery") or discovery_author or author
        ),
        "solution_design": _normalize_identity(
            explicit_contrib.get("solution_design") or design_author or author
        ),
        "code_implementation": _normalize_identity(
            explicit_contrib.get("code_implementation") or author
        ),
    }

    sub_dir = base / "submissions" / sid
    if sub_dir.exists():
        raise ValueError(f"提交编号已存在: {sid}")
    sub_dir.mkdir(parents=True, exist_ok=False)
    patch_path = sub_dir / "candidate.patch"
    patch_path.write_bytes(patch_bytes)

    record = {
        "schema_version": TIMED_SUBMISSION_VERSION,
        "submission_id": sid,
        "submission_kind": submission_kind,
        "task_id": task["task_id"],
        "mode": task["mode"],
        "approach": approach.strip() or change.get("flag", ""),
        "author": author,
        "contributors": stage_contributors,
        "source_run": run.name,
        "submitted_at": node.utc_now(),
        "base_commit": base_commit,
        "host_commit": resolved_host,
        "patch_file": "candidate.patch",
        "patch_sha256": patch_sha,
        "patch_bytes": len(patch_bytes),
        "flag": change["flag"],
        "action": change["action"],
        "target": review["target"],
        "method": review["method"],
        "phase": plan["phase"],
        "workload": dict(
            run_workload,
            profile_rounds=plan.get("profile_rounds", 1 if plan["phase"] == "decode" else 5),
        ),
        "workload_sha256": workload_sha256(run_workload),
        "plan_sha256": digest(run / "plan.json"),
        "environment_sha256": canonical_sha256(env_info),
        "diagnosis": diagnosis,
        "change": change,
        "review": review,
        "diagnosis_sha256": digest(run / "diagnosis.json"),
        "change_sha256": digest(run / "change.json"),
        "review_sha256": digest(run / "review.json"),
        "evidence_digests": ev_digests,
        "dev_result": dev_result,
        "status": "submitted",
    }
    # Bind the parsed documents as well as the original file bytes, regardless of JSON formatting.
    ev_digests["inline_sha256"] = _inline_sha256(record)
    record["binding_sha256"] = submission_binding_sha256(record)
    save(sub_dir / "submission.json", record)
    return record


def load_submission(submission_id, hub_root=None):
    base = Path(hub_root) if hub_root else HUB
    sid = node.sanitize_id(submission_id, "submission_id")
    sub_dir = base / "submissions" / sid
    meta_path = sub_dir / "submission.json"
    patch_path = sub_dir / "candidate.patch"
    if not meta_path.is_file() or not patch_path.is_file():
        raise ValueError(f"未找到完整提交包: {sid}")
    meta = _read_json(meta_path)
    if meta.get("submission_id") != sid or ("binding_sha256" in meta and meta.get("schema_version", 1) < 3):
        raise ValueError(f"提交编号或绑定版本校验失败: {sid}")
    actual_sha = digest(patch_path)
    if actual_sha != meta["patch_sha256"] or patch_path.stat().st_size != meta.get("patch_bytes", patch_path.stat().st_size):
        raise ValueError(f"提交补丁 SHA256/长度校验失败: {sid}（预期 {meta['patch_sha256']}，实际 {actual_sha}）")
    if meta.get("schema_version", 1) >= 2:
        if workload_sha256(meta["workload"]) != meta["workload_sha256"]:
            raise ValueError(f"提交 Workload 哈希校验失败: {sid}")
        if meta["submission_kind"] == "verified_run":
            dev = meta.get("dev_result") or {}
            ev_files = (meta.get("evidence_digests") or {}).get("files", {})
            ev_arms = (meta.get("evidence_digests") or {}).get("arm_jsonl", {})
            if (
                dev.get("patch_sha256") != actual_sha
                or not dev.get("manifest_sha256")
                or not dev.get("result_sha256")
                or (meta.get("schema_version", 1) >= 3 and (
                    ev_files.get("candidate.patch") != actual_sha
                    or ev_files.get("result.json") != dev.get("result_sha256")
                    or ev_files.get("manifest.json") != dev.get("manifest_sha256")
                    or not ev_arms
                ))
            ):
                raise ValueError(f"提交补丁与实验结果证据链绑定缺失或不一致: {sid}")
        if meta.get("schema_version", 1) >= 3:
            expected_binding = submission_binding_sha256(meta)
            if meta.get("binding_sha256") != expected_binding:
                raise ValueError(f"提交绑定签名校验失败（疑似元信息、证据摘要或结果被篡改）: {sid}")
            _validate_submission_documents(meta)
    evidence = meta.get("evidence_digests") or {}
    if "quick_screening" in evidence:
        if (meta.get("schema_version", 1) < 4 or meta["submission_kind"] != "pre_verify_patch"
                or meta["dev_result"] is not None):
            raise ValueError("Quick 预筛必须绑定轻量交接提交")
        _validate_quick_screening(evidence["quick_screening"], meta["workload"], evidence["files"], actual_sha)
    return meta, patch_path


def list_submissions(task_id=None, hub_root=None):
    base = Path(hub_root) if hub_root else HUB
    root = base / "submissions"
    if not root.is_dir():
        return []
    out = []
    for sub in sorted(root.iterdir()):
        meta_path = sub / "submission.json"
        if sub.is_dir() and meta_path.is_file():
            meta = _read_json(meta_path)
            if task_id is None or meta["task_id"] == task_id:
                out.append(meta)
    return out


def list_verifications(submission_id=None, task_id=None, hub_root=None):
    base = Path(hub_root) if hub_root else HUB
    items = [data for data, _ in _iter_json(base / "verifications")]
    if submission_id:
        items = [v for v in items if v["submission_id"] == submission_id]
    if task_id:
        items = [v for v in items if v["task_id"] == task_id]
    return items


def validate_verification_record(record, submission):
    if record["submission_id"] != submission["submission_id"]:
        raise ValueError("验证记录与提交编号不匹配")
    if record["patch_sha256"] != submission["patch_sha256"]:
        raise ValueError(f"验证记录 {record['verify_id']} 的补丁哈希与提交不一致")
    if record.get("schema_version", 1) >= 2 and workload_sha256(record["workload"]) != record["workload_sha256"]:
        raise ValueError(f"验证记录 {record['verify_id']} 的 Workload 哈希校验失败")
    if record.get("schema_version", 1) >= 3:
        if any(record[k] != submission[k] for k in ("task_id", "base_commit", "host_commit", "flag")):
            raise ValueError("验证记录与提交的任务、基线或开关不一致")
        author = submission["author"]
        verifier = record["verifier"]
        expected_indep = (verifier["node_id"] != author["node_id"]) or (
            verifier["agent_id"] != author["agent_id"]
        )
        if record.get("independent") is not expected_indep:
            raise ValueError(f"验证记录 {record['verify_id']} 的 independent 标记与作者/验证者身份不符")
        ev = record.get("evidence_digests") or {}
        if (
            ev.get("files", {}).get("candidate.patch") != record["patch_sha256"]
            or ev.get("files", {}).get("result.json") != record["result_sha256"]
            or ev.get("files", {}).get("manifest.json") != record["manifest_sha256"]
            or not ev.get("arm_jsonl")
        ):
            raise ValueError(f"验证记录 {record['verify_id']} 的证据摘要链不完整或不一致")
        if record.get("binding_sha256") != verification_binding_sha256(record):
            raise ValueError(f"验证记录 {record['verify_id']} 绑定校验失败（疑似结果被篡改）")
        if record.get("attribution_verdict") is not None and (
            not record.get("attribution_sha256")
            or record.get("attribution_binding_sha256") != attribution_binding_sha256(record)
        ):
            raise ValueError(f"验证记录 {record['verify_id']} 的 L4 归因绑定校验失败（疑似归因被篡改）")


def available_verification_path(submission_id, verify_id, run_id, hub_root=None):
    """Both the immutable record and the later L4 lookup must be unique per submission."""
    base = Path(hub_root) if hub_root else HUB
    sid = node.sanitize_id(submission_id, "submission_id")
    vid = node.sanitize_id(verify_id, "verify_id")
    path = base / "verifications" / f"{sid}__{vid}.json"
    if path.exists() or path.is_symlink():
        raise ValueError(f"验证记录已存在: {sid}__{vid}，复测请用 --run 指定新编号")
    # Imported records can have different verify_id and run_id. Attribution
    # looks up the latter, regardless of the filename or the verifier's node.
    for previous in list_verifications(sid, hub_root=base):
        if previous.get("verify_id") == vid or previous.get("run_id") == run_id:
            raise ValueError(f"验证记录已存在: {sid} 的复验或实验编号重复，复测请用 --run 指定新编号")
    return path


def record_verification(
    submission,
    *,
    verify_id,
    run_id,
    verifier,
    plan,
    result,
    manifest_sha256,
    result_sha256,
    evidence_digests,
    manifest_patch_sha256=None,
    attribution_verdict=None,
    attribution_sha256=None,
    hub_root=None,
):
    """Write an immutable verification record cryptographically bound to patch, workload, env, and manifest."""
    base = ensure_layout(hub_root)
    vid = node.sanitize_id(verify_id, "verify_id")
    sid = submission["submission_id"]
    if manifest_patch_sha256 is not None and manifest_patch_sha256 != submission["patch_sha256"]:
        raise ValueError("独立验证 manifest 中的 candidate.patch 与提交补丁 SHA256 不一致")
    ev_files = (evidence_digests or {}).get("files", {})
    ev_arms = (evidence_digests or {}).get("arm_jsonl", {})
    if (
        ev_files.get("candidate.patch") != submission["patch_sha256"]
        or ev_files.get("result.json") != result_sha256
        or ev_files.get("manifest.json") != manifest_sha256
        or not ev_arms
    ):
        raise ValueError("独立验证缺少完整的 evidence_digests（candidate.patch / result.json / manifest.json / arm_jsonl）")

    task = get_task(submission["task_id"], base)
    wl = canonical_workload(
        {
            "phase": plan["phase"],
            "batch": plan["batch"],
            "input_len": plan["input_len"],
            "output_len": plan["output_len"],
            "decode_steps": plan.get("decode_steps", submission["workload"].get("decode_steps")),
            "primary": plan["primary"],
            "rounds": plan["rounds"],
            "blocks": plan["blocks"],
            "noise_floor": plan["noise_floor"],
        }
    )
    if wl["blocks"] < MIN_CONFIRM_BLOCKS:
        raise ValueError(f"正式复验需预先指定至少 {MIN_CONFIRM_BLOCKS} 组 ABBA")
    assert_workload_matches(task, wl, context="独立验证", formal=True)
    if scenario(wl) != scenario(submission["workload"]):
        raise ValueError("复验场景与提交不一致")

    path = available_verification_path(sid, vid, run_id, base)
    author = _normalize_identity(submission["author"])
    verifier = _normalize_identity(verifier)
    independent = (verifier["node_id"] != author["node_id"]) or (
        verifier["agent_id"] != author["agent_id"]
    )
    env_info = plan.get("environment", {})
    runtime = env_info.get("runtime", {})
    record = {
        "schema_version": TIMED_VERIFICATION_VERSION,
        "verify_id": vid,
        "submission_id": sid,
        "task_id": submission["task_id"],
        "patch_sha256": submission["patch_sha256"],
        "base_commit": submission["base_commit"],
        "host_commit": submission["host_commit"],
        "flag": submission["flag"],
        "verifier": verifier,
        "independent": independent,
        "verified_at": node.utc_now(),
        "run_id": run_id,
        "devices": plan.get("devices"),
        "hardware_tag": verifier.get("hardware_tag", ""),
        "runtime_versions": runtime.get("versions", {}),
        "environment_sha256": canonical_sha256(env_info),
        "workload": wl,
        "workload_sha256": workload_sha256(wl),
        "verdict": result["verdict"],
        "primary": result.get("primary", plan["primary"]),
        "gains": result.get("gains"),
        "median": result.get("median"),
        "noise": result.get("noise"),
        "block_gains": result.get("block_gains"),
        "baseline_check_verdict": result.get("baseline_check", {}).get("verdict"),
        "sign_test_p": result.get("sign_test_p"),
        "mismatches_count": len(result.get("mismatches", [])),
        "requests": result.get("requests"),
        "manifest_sha256": manifest_sha256,
        "result_sha256": result_sha256,
        "evidence_digests": evidence_digests,
        "attribution_verdict": attribution_verdict,
        "attribution_sha256": attribution_sha256,
        "attribution_binding_sha256": None,
        "acceptance_passed": None,
    }
    record["binding_sha256"] = verification_binding_sha256(record)
    if attribution_verdict is not None:
        if not attribution_sha256:
            raise ValueError("记录 L4 归因时必须提供 attribution_sha256")
        record["attribution_binding_sha256"] = attribution_binding_sha256(record)
    save(path, record)
    if (base / "submissions" / sid / "report.json").is_file():
        import report as report_mod

        report_mod.refresh_report(sid, hub_root=base)
    return record


def attach_attribution(submission_id, run_id, attribution_verdict, attribution_sha256, hub_root=None, *, expected):
    """Bind one L4 decision to the measured run, even when two machines reuse a run name."""
    base = Path(hub_root) if hub_root else HUB
    sub, _ = load_submission(submission_id, base)
    matches = [(v, path) for v, path in _iter_json(base / "verifications")
               if v["submission_id"] == submission_id and v["run_id"] == run_id]
    if len(matches) != 1:
        raise ValueError("缺少唯一的复验记录，请同步后重试归因")
    data, path = matches[0]
    validate_verification_record(data, sub)
    keys = ("patch_sha256", "manifest_sha256", "result_sha256", "verifier")
    if not attribution_sha256 or any(not expected.get(k) or expected[k] != data[k] for k in keys):
        raise ValueError("本机归因与复验记录的补丁、清单、结果或验证者不一致")
    if data.get("attribution_verdict") is not None:
        if (data["attribution_verdict"], data["attribution_sha256"]) != (attribution_verdict, attribution_sha256):
            raise ValueError("已绑定不同归因，拒绝覆盖")
    else:
        data.update(attribution_verdict=attribution_verdict, attribution_sha256=attribution_sha256,
                    attribution_updated_at=node.utc_now())
        data["attribution_binding_sha256"] = attribution_binding_sha256(data)
        _write_atomic(path, data)
    # Repeating the same operation can repair a report refresh interrupted after the write.
    if (base / "submissions" / submission_id / "report.json").is_file():
        import report as report_mod

        report_mod.refresh_report(submission_id, hub_root=base)
    return [data]


def compare_task(task_id, hub_root=None):
    """Build a Mode B/C comparison leaderboard, verifying workload parity & full cryptographic bindings."""
    base = Path(hub_root) if hub_root else HUB
    task = get_task(task_id, base)
    subs = [load_submission(s["submission_id"], base)[0] for s in list_submissions(task_id, base)]
    verifs = list_verifications(task_id=task_id, hub_root=base)
    by_sub = {}
    for v in verifs:
        by_sub.setdefault(v["submission_id"], []).append(v)

    rows = []
    hw_tags = set()
    for sub in subs:
        sid = sub["submission_id"]
        sub_verifs = by_sub.get(sid, [])
        assessment = evaluate_submission(sub, sub_verifs, task, hub_root=base)
        indep = [v for v in sub_verifs if v["independent"]]
        primary = sub["workload"]["primary"]
        for v in sub_verifs:
            hw_tags.add((v["verifier"]["node_id"], v.get("hardware_tag", "")))

        gains = assessment["gains"]
        confirmed = assessment["confirmed"]
        rows.append(
            {
                "submission_id": sid,
                "submission_kind": sub.get("submission_kind", "verified_run"),
                "approach": sub["approach"],
                "flag": sub["flag"],
                "action": sub["action"],
                "target": sub["target"],
                "method": sub["method"],
                "author": f"{sub['author']['node_id']}/{sub['author']['agent_id']}",
                "patch_sha256": sub["patch_sha256"][:12],
                "workload_sha256": sub.get("workload_sha256", "")[:12],
                "dev_verdict": development_verdict(sub.get("dev_result"), sub.get("evidence_digests")),
                "dev_primary_gain": (
                    sub["dev_result"]["gains"].get(primary)
                    if sub.get("dev_result") and isinstance(sub["dev_result"].get("gains"), dict)
                    else None
                ),
                "independent_verifications": len(indep),
                "stage": assessment["stage"],
                "verification_level": assessment["verification_level"],
                "failures": assessment["failures"],
                "independent_review_signals": len(assessment["signals"]),
                "independent_verified_faster": len(confirmed),
                "independent_failures": sum(_failed(v) for v in indep),
                "median_independent_gain": statistics.median(gains) if gains else None,
                "gain_samples": len(gains),
                "verifications": [
                    {
                        "verify_id": v["verify_id"],
                        "verifier": f"{v['verifier']['node_id']}/{v['verifier']['agent_id']}",
                        "independent": v["independent"],
                        "hardware_tag": v.get("hardware_tag", ""),
                        "verdict": v["verdict"],
                        "primary_gain": (v.get("gains") or {}).get(primary),
                        "sign_test_p": v.get("sign_test_p"),
                        "attribution_verdict": v.get("attribution_verdict"),
                    }
                    for v in sub_verifs
                ],
            }
        )

    def sort_key(r):
        rank = {"promote": 8, "attest": 7, "self_verified": 6, "promote_self": 5, "attest_self": 4,
                "retest": 3, "verify": 2, "paused": 1, "inspect": 0, "revise": 0}
        gain = r["median_independent_gain"]
        return rank[r["stage"]], gain if gain is not None else float("-inf"), r["gain_samples"]

    rows.sort(key=sort_key, reverse=True)
    distinct_nodes = {n for n, _ in hw_tags}
    return {
        "task_id": task["task_id"],
        "title": task["title"],
        "mode": task["mode"],
        "status": task["status"],
        "phase": task["phase"],
        "workload": task["workload"],
        "workload_sha256": task.get("workload_sha256"),
        "workload_locked": task.get("workload_locked", False),
        "confirmation": task.get("confirmation"),
        "primary": task["workload"]["primary"],
        "submissions_count": len(rows),
        "cross_node_warning": (
            "多节点实测结果仅供初筛排序；跨机绝对收益不可直接混比，决赛对比请在同一节点同硬件上复验。"
            if len(distinct_nodes) > 1
            else None
        ),
        "leaderboard": rows,
    }


def _failed(v):
    return (bool(v.get("mismatches_count"))
            or v.get("verdict") in ("reject_tokens", "regression", "patch_regression", "patch_tokens")
            or v.get("attribution_verdict") in ("correctness_failed", "not_activated"))


def _measured(record, primary):
    """Include neutral, mixed and negative measurements, but never count a partial run."""
    blocks = record["workload"]["blocks"]
    gain = (record.get("gains") or {}).get(primary)
    return (
        record["verdict"] in ("review_signal", "within_noise", "needs_retest", "regression")
        and blocks >= MIN_CONFIRM_BLOCKS and len(record.get("block_gains") or []) == blocks
        and type(gain) in (int, float) and math.isfinite(gain)
        and not record.get("mismatches_count")
        and record.get("baseline_check_verdict") in (None, "within_noise")
        and record.get("attribution_verdict") not in ("not_activated", "correctness_failed")
    )


def _repeated_noise(samples):
    if len(samples) < 2:
        return False
    # A workspace path changes each run, so environment_sha256 is not a stable machine key.
    a, b = sorted(samples, key=lambda v: (v["verified_at"], v["verify_id"]))[-2:]
    return (a["verdict"] == b["verdict"] == "within_noise"
            and a["verifier"]["node_id"] == b["verifier"]["node_id"]
            and all(a.get(k) == b.get(k) for k in (
                "workload_sha256", "hardware_tag", "devices", "runtime_versions"
            )))


def _patch_scope(sub):
    return {k: sub[k] for k in ("base_commit", "host_commit", "patch_sha256")}


def record_counterexample(submission_id, note_id, *, hub_root=None):
    """Confirm an observed numerical failure without rewriting the original experiment."""
    base = ensure_layout(hub_root)
    sub, patch = load_submission(submission_id, base)
    nid = node.sanitize_id(note_id, "note_id")
    note = _read_json(base / "notes" / f"{nid}.json")
    scope = _patch_scope(sub)
    refs = note.get("evidence_refs")
    if not isinstance(refs, list) or not all(isinstance(ref, str) for ref in refs):
        raise ValueError("反例需要证据列表")
    hashes = {ref.split("=", 1)[1] for ref in refs if ref.startswith("patch_sha256=")}
    if hashes != {sub["patch_sha256"]}:
        raise ValueError("反例笔记需要明确匹配唯一的 patch_sha256= 补丁摘要")
    if (
        not patch.stat().st_size
        or note.get("note_id") != nid
        or note.get("kind") != "dead_end"
        or note.get("task_id") != sub["task_id"]
        or not note.get("run_id")
        or not any(ref.strip() and not ref.startswith("patch_sha256=") for ref in refs)
    ):
        raise ValueError("数值反例需要非空补丁和同任务带实验编号与证据的 dead_end 笔记")
    record = dict(scope, submission_id=submission_id, task_id=sub["task_id"], note_id=nid,
                  note_sha256=canonical_sha256(note), run_id=note["run_id"])
    path = base / "counterexamples" / canonical_sha256(scope) / f"{nid}.json"
    if path.exists():
        existing = _read_json(path)
        if any(existing.get(k) != v for k, v in record.items()):
            raise ValueError("反例绑定已改变，请使用新的笔记编号")
        return existing
    record.update(confirmed_by=node.identity(), confirmed_at=node.utc_now())
    _write_atomic(path, record)
    return record


def _counterexamples(sub, base):
    # A change of task, approach or submission ID must not clear the same patch's failure.
    scope = _patch_scope(sub)
    folder = base / "counterexamples" / canonical_sha256(scope)
    failures = []
    for record, path in _iter_json(folder):
        nid = node.sanitize_id(path.stem, "note_id")
        note = _read_json(base / "notes" / f"{nid}.json")
        if (_patch_scope(record) != scope or record["note_id"] != nid
                or record["note_sha256"] != canonical_sha256(note)):
            raise ValueError(f"数值反例绑定校验失败 {nid}")
        failures.append(f"counterexample:{nid}")
    return failures


def evaluate_submission(sub, records, task, *, allow_self=False, hub_root=None, formal_workload=None):
    """One evidence gate for ranking, promotion, planning and attribution of credit."""
    assert_workload_matches(task, sub["workload"], context="提交")
    if sub["base_commit"] != task["baseline_commit"] or sub["host_commit"] != task["host_commit"]:
        raise ValueError("提交和任务基线不一致")
    failures = _counterexamples(sub, Path(hub_root) if hub_root else HUB)
    if _failed(sub.get("dev_result") or {}):
        failures.append("dev_result")
    primary = sub["workload"]["primary"]
    samples = []
    for v in records:
        validate_verification_record(v, sub)
        if scenario(v["workload"]) != scenario(sub["workload"]):
            raise ValueError("复验场景与提交不一致")
        if _failed(v):
            failures.append(v["verify_id"])
        # A historical screen still vetoes on failure, but cannot vote for promotion.
        if (task.get("workload_locked") and v["workload_sha256"] == task["workload_sha256"]
                and v["workload"] != confirmation(task["workload"], task.get("confirmation"))):
            continue
        assert_workload_matches(task, v["workload"], context="独立验证", formal=True)
        if _measured(v, primary):
            samples.append(v)

    # Keep self runs out of both the independent median and the majority vote.
    independent = [v for v in samples if v["independent"]]
    gains = [v["gains"][primary] for v in independent]
    voting = independent or samples
    # Only the scheduling hint is protocol-specific. Keep the full vote and all vetoes.
    target = formal_workload if formal_workload is not None else confirmation(sub["workload"], task.get("confirmation"))
    target_sha = workload_sha256(target)
    latest = max((v for v in independent if v.get("workload_sha256") == target_sha),
                 key=lambda v: (v["verified_at"], v["verify_id"]), default=None)
    signals = [v for v in voting if confirmation_signal(v, v["workload"]["blocks"])]
    hits = [v for v in signals if v.get("attribution_verdict") == "verified_faster"]
    level = None
    if failures:
        stage = "revise"
    elif hits and len(signals) * 2 <= len(voting):
        stage = "inspect"
    elif hits and independent:
        stage, level = "promote", "independent"
    elif hits:
        level = "self"
        stage = "self_verified" if task.get("promoted_submission") == sub["submission_id"] else "promote_self"
    elif any(not v.get("attribution_verdict") for v in signals):
        stage = "attest" if independent else "attest_self"
    elif _repeated_noise(samples):
        stage = "paused"
    else:
        stage = "retest" if any(v["independent"] for v in records) else "verify"
    return {
        "stage": stage,
        "failures": failures,
        "screening": _screening(sub),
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


def promotion_evidence(submission_id, base, *, allow_self=False, require_l4=True, runs_dir=None):
    sub, patch = load_submission(submission_id, base)
    task = get_task(sub["task_id"], base)
    records = list_verifications(submission_id=submission_id, hub_root=base)
    result = evaluate_submission(sub, records, task, allow_self=allow_self, hub_root=base)
    if result["failures"]:
        raise ValueError(f"提交 {submission_id} 存在失败或未命中记录 {result['failures']}，禁止晋升，请复核")
    if result["stage"] in ("inspect", "paused"):
        raise ValueError(f"提交 {submission_id} 未满足晋升门槛，请复核全部复验结果及归因")
    passing = result["confirmed" if require_l4 else "signals"]
    if not passing:
        requirement = "verified_faster（含 L4 归因）" if require_l4 else "review_signal"
        raise ValueError(f"提交 {submission_id} 未满足晋升门槛：需要独立的 {requirement}")

    status = verification_status(sub, task, None, runs_dir=runs_dir or Path(base or HUB).parent / "runs",
                                 hub_root=base, assessment=result)
    if status["token_alerts"] or status["stage"] in ("closed", "superseded", "verifying"):
        raise ValueError(f"提交 {submission_id} 当前阶段为 {status['stage']}，暂停晋升或组合")
    return sub, task, passing, patch


def _register_phase(items, entry, base):
    """Keep a single switch owner. Split out phase evidence only on a second promotion."""
    flag, phase = entry["flags"][0], entry["phase"]
    owner = next((x for x in items if flag in x.get("flags", [])), None)
    if owner is None:
        if any(x["id"] == entry["id"] for x in items):
            raise ValueError("已有登记与当前提交的开关不一致")
        items.append(entry)
        return entry

    if "host_commit" not in owner:
        old, _ = load_submission(owner["submission_id"], base)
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
    runs_dir=None,
    guard="",
    reject_others=False,
    reason="",
    merged=False,
):
    """Promote a verified submission into registry/local.json and mark the task promoted."""
    base = Path(hub_root) if hub_root else HUB
    reg = Path(registry_dir) if registry_dir else catalog.REGISTRY
    sub, task, passing, _ = promotion_evidence(submission_id, base, allow_self=allow_self, require_l4=require_l4,
                                             runs_dir=runs_dir)
    hits = [v for v in passing if v.get("attribution_verdict") == "verified_faster"]
    independent = any(v["independent"] for v in hits)
    level = "independent" if independent else "self" if hits else "screen"
    local_path = reg / "local.json"
    local_items = _read_json(local_path) if local_path.is_file() else []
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
    entry = _register_phase(local_items, entry, base)
    _write_atomic(local_path, local_items)

    task["status"] = "promoted"
    task["promoted_submission"] = sub["submission_id"]
    if not task.get("promoted_at"):
        task["promoted_at"] = node.utc_now()
    task["verification_level"] = level
    _write_atomic(base / "tasks" / f"{task['task_id']}.json", task)
    if task.get("opportunity_id"):
        opp_path = base / "opportunities" / f"{task['opportunity_id']}.json"
        opp = _read_json(opp_path) if opp_path.is_file() else None
        if opp and opp.get("completed_submission") != item_id:
            opp["status"] = "completed"
            opp["completed_submission"] = sub["submission_id"]
            opp["updated_at"] = node.utc_now()
            _write_atomic(opp_path, opp)

    rejected_added = []
    if reject_others:
        rej_path = reg / "rejected.json"
        rej_items = _read_json(rej_path) if rej_path.is_file() else []
        for other in list_submissions(sub["task_id"], base):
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
            rejected_added.append(other["submission_id"])
        _write_atomic(rej_path, rej_items)

    return {"promoted": entry, "task": task["task_id"], "rejected_others": rejected_added}


def _extract_run_evidence(run_dir):
    """Extract verifiable profiling evidence summary & hashes from a local run directory."""
    run = Path(run_dir)
    if not run.is_dir():
        raise ValueError(f"未找到采集目录: {run}")
    ev = {"run_id": run.name}
    workload = None
    if (run / "plan.json").is_file():
        plan = _read_json(run / "plan.json")
        ev["plan_sha256"] = digest(run / "plan.json")
        if plan.get("phase") in ("prefill", "decode"):
            workload = {
                "phase": plan["phase"],
                "batch": plan.get("batch", 32),
                "input_len": plan.get("input_len", 1024),
                "output_len": plan.get("output_len", 1 if plan["phase"] == "prefill" else 64),
                "decode_steps": plan.get("decode_steps"),
                "primary": plan.get("primary") or ("ttft_s" if plan["phase"] == "prefill" else "tpot_s"),
                "rounds": plan.get("rounds", 7),
                "blocks": plan.get("blocks", SCREEN_BLOCKS),
                "noise_floor": plan.get("noise_floor", 0.01),
            }
    if (run / "profile.json").is_file():
        prof = _read_json(run / "profile.json")
        ev["profile_sha256"] = digest(run / "profile.json")
        ev["top_ops"] = {
            r: [op.get("op_type") for op in info.get("top", [])[:5]]
            for r, info in prof.get("ranks", {}).items()
        }
    if (run / "alignment.json").is_file():
        align = _read_json(run / "alignment.json")
        ev["alignment_sha256"] = digest(run / "alignment.json")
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
        ev["manifest_sha256"] = digest(run / "manifest.json")
    return ev, workload


def _opportunity_key(opp):
    def norm(value):
        return " ".join(value.casefold().split())

    return (opp["phase"], norm(opp["target"]).removeprefix("vllm_ascend/"),
            norm(opp.get("method", "")), norm(opp["hypothesis"]), canonical_sha256(scenario(opp["workload"])), opp.get("baseline_commit"))


def _preferred_opportunities(opps):
    # Offline publication can race. Prefer a linked task, then choose one stable winner.
    preferred = {}
    for o in sorted(opps, key=lambda o: (not o.get("linked_task_id"), o["created_at"], o["opportunity_id"])):
        if o["status"] != "dismissed":
            preferred.setdefault(_opportunity_key(o), o)
    return preferred


def _check_duplicate(opp, base, *, claiming=False, skipped=None):
    existing = _preferred_opportunities(list_opportunities(base)).get(_opportunity_key(opp))
    if not existing:
        return False
    if skipped is not None:
        skipped[opp["opportunity_id"]] = existing["opportunity_id"]
        return True
    if not claiming or existing["opportunity_id"] != opp["opportunity_id"]:
        raise ValueError(f"重复优化机会，请查看已有机会 {existing['opportunity_id']}")


def create_opportunity(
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
    base = ensure_layout(hub_root)
    oid = node.sanitize_id(opportunity_id, "opportunity_id")
    if priority not in OPP_PRIORITIES:
        raise ValueError(f"优先级应为 {OPP_PRIORITIES}，实际为 {priority!r}")
    if phase not in ("prefill", "decode", "both"):
        raise ValueError(f"阶段应为 prefill、decode 或 both，实际为 {phase!r}")
    if recommended_mode not in TASK_MODES:
        raise ValueError(f"推荐模式应为 {TASK_MODES}，实际为 {recommended_mode!r}")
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

    norm_author = _normalize_identity(author or node.identity())
    ev = dict(evidence or {})
    run_wl = None
    if run_dir is not None:
        extracted, run_wl = _extract_run_evidence(run_dir)
        ev = dict(extracted, **ev)
    ev["observation"] = observation.strip()

    norm_wl = _build_workload(phase, workload, run_wl)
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
        "workload_sha256": workload_sha256(norm_wl),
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
    if _check_duplicate(record, base, skipped=skipped):
        return None
    save(path, record)
    return record


def publish_opportunities_batch(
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
    base = ensure_layout(hub_root)
    seen = set()
    for item in items:
        oid = node.sanitize_id(item.get("opportunity_id", ""), "opportunity_id")
        if oid in seen:
            raise ValueError(f"批量列表中存在重复 opportunity_id: {oid}")
        if (base / "opportunities" / f"{oid}.json").exists():
            raise ValueError(f"优化机会已存在: {oid}")
        seen.add(oid)

    norm_author = _normalize_identity(author or node.identity())
    created = []
    try:
        for item in items:
            rec = create_opportunity(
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


def get_opportunity(opportunity_id, hub_root=None):
    base = Path(hub_root) if hub_root else HUB
    oid = node.sanitize_id(opportunity_id, "opportunity_id")
    path = base / "opportunities" / f"{oid}.json"
    if not path.is_file():
        raise ValueError(f"未找到优化机会: {oid}")
    return _read_json(path)


def list_opportunities(
    hub_root=None,
    *,
    status=None,
    phase=None,
    priority=None,
    target=None,
    op=None,
    query=None,
):
    base = Path(hub_root) if hub_root else HUB
    items = [data for data, _ in _iter_json(base / "opportunities")]
    if status:
        items = [x for x in items if x["status"] == status]
    if phase:
        items = [x for x in items if x["phase"] in (phase, "both")]
    if priority:
        items = [x for x in items if x["priority"] == priority]
    if target:
        t = target.casefold()
        items = [x for x in items if t in x.get("target", "").casefold()]
    if op:
        needle = op.casefold()
        items = [x for x in items if any(needle in o.casefold() for o in x.get("ops", []))]
    if query:
        q = query.casefold()
        items = [x for x in items if q in json.dumps(x, ensure_ascii=False).casefold()]
    rank = {"high": 0, "medium": 1, "low": 2}
    items.sort(key=lambda x: (rank.get(x["priority"], 9), x["created_at"]))
    return items


def claim_opportunity(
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
    base = ensure_layout(hub_root)
    opp = get_opportunity(opportunity_id, base)
    check_baseline(opp)
    check_phase(opp["phase"], opp["workload"]["phase"], "机会 Workload")
    if opp["status"] in ("dismissed", "completed"):
        raise ValueError(f"优化机会 {opportunity_id} 已结束（{opp['status']}），无法认领")
    author = author or node.identity()
    linked_tid = opp.get("linked_task_id")

    if not linked_tid:
        _check_duplicate(opp, base, claiming=True)
        chosen_mode = mode or opp.get("recommended_mode", "solo")
        chosen_phase = opp["phase"]
        if chosen_mode == "competitive" and chosen_phase == "both":
            chosen_phase = opp["workload"]["phase"]
        tid = node.sanitize_id(task_id or f"task-{opp['opportunity_id']}"[:64], "task_id")
        task = create_task(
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
        task = get_task(linked_tid, base)
        check_phase(opp["workload"]["phase"], task["workload"]["phase"], "关联任务")
        if mode and mode != task["mode"]:
            raise ValueError(f"机会已关联任务 {linked_tid}（模式 {task['mode']}），不可改为 {mode}")

    claim = claim_task(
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
    _write_atomic(base / "opportunities" / f"{opp['opportunity_id']}.json", opp)
    return {"opportunity": opp, "task": get_task(linked_tid, base), "claim": claim}


def atomic_claim_opportunity_git(
    repo_root,
    opportunity_id,
    *,
    remote="origin",
    branch=None,
    hub_root=None,
    **kwargs,
):
    """Atomic cross-server claim of an opportunity (converts to task + claim + lock in one CAS push)."""

    def mutate(base):
        res = claim_opportunity(opportunity_id, hub_root=base, **kwargs)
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

    return _git_atomic_commit_push(
        repo_root,
        hub_root,
        mutate,
        commit_message=lambda r: (
            f"Claim opportunity {r['opportunity']['opportunity_id']} -> {r['task']['task_id']} ({r['claim']['claim_id']})"
        ),
        remote=remote,
        branch=branch,
    )


def dismiss_opportunity(opportunity_id, *, reason, author=None, record_dead_end=False, hub_root=None):
    base = ensure_layout(hub_root)
    if not reason or not reason.strip():
        raise ValueError("驳回优化机会必须说明 reason")
    opp = get_opportunity(opportunity_id, base)
    if opp["status"] == "completed":
        raise ValueError(f"优化机会 {opportunity_id} 已完成晋升，不能驳回")
    opp["status"] = "dismissed"
    opp["dismiss_reason"] = reason.strip()
    opp["updated_at"] = node.utc_now()
    _write_atomic(base / "opportunities" / f"{opp['opportunity_id']}.json", opp)
    note = None
    if record_dead_end:
        note = add_note(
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
    base = ensure_layout(hub_root)
    if verdict not in REVIEW_VERDICTS:
        raise ValueError(f"审查结论应为 {REVIEW_VERDICTS}，实际为 {verdict!r}")
    if correctness_risk not in ("low", "medium", "high"):
        raise ValueError("correctness_risk 应为 low、medium 或 high")
    if guard_check not in ("pass", "warn", "fail"):
        raise ValueError("guard_check 应为 pass、warn 或 fail")
    if not summary or not summary.strip():
        raise ValueError("代码审查缺少 summary")
    sub, _ = load_submission(submission_id, base)
    rid = node.sanitize_id(review_id, "review_id")
    path = base / "reviews" / f"{sub['submission_id']}__{rid}.json"
    if path.exists():
        raise ValueError(f"审查记录已存在: {sub['submission_id']}__{rid}")
    rev_ident = _normalize_identity(reviewer or node.identity())
    impl = _normalize_identity((sub.get("contributors") or {}).get("code_implementation") or sub["author"])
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
    record["review_binding_sha256"] = review_binding_sha256(record)
    save(path, record)
    if (base / "submissions" / sub["submission_id"] / "report.json").is_file():
        import report as report_mod

        report_mod.refresh_report(sub["submission_id"], hub_root=base)
    return record


def list_reviews(submission_id=None, task_id=None, hub_root=None):
    base = Path(hub_root) if hub_root else HUB
    items = [data for data, _ in _iter_json(base / "reviews")]
    if submission_id:
        items = [r for r in items if r["submission_id"] == submission_id]
    if task_id:
        items = [r for r in items if r["task_id"] == task_id]
    return items


def validate_review_record(record, submission):
    if record["submission_id"] != submission["submission_id"]:
        raise ValueError("审查记录与提交编号不匹配")
    if record["patch_sha256"] != submission["patch_sha256"]:
        raise ValueError(f"审查记录 {record['review_id']} 的补丁哈希与提交不一致")
    if record.get("review_binding_sha256") != review_binding_sha256(record):
        raise ValueError(f"审查记录 {record['review_id']} 绑定校验失败（疑似被篡改）")


def _assessment(sub, records, task, base):
    try:
        # Pending candidates already influence the queue, even before a first verification.
        checked, _ = load_submission(sub["submission_id"], base)
        return evaluate_submission(checked, records, task, hub_root=base)
    except (ValueError, KeyError, TypeError, OSError, OverflowError):
        return {"stage": "inspect", "gains": [], "signals": [], "confirmed": [], "screening": None,
                "failures": ["invalid_evidence"]}


def _directions(sub, task):
    text = " ".join([sub["target"], sub["method"], *task.get("tags", [])]).casefold()
    groups = {
        "gdn": ("gdn", "gated_delta"), "moe": ("moe", "groupedmatmul"),
        "attention": ("attention", "attn", "qkv"), "triton": ("triton",),
        "communication": ("allreduce", "all_reduce", "alltoall", "all_to_all", "hccl", "通信"),
        "fusion": ("fuse", "fusion", "融合"),
    }
    return [name for name, terms in groups.items() if any(t in text for t in terms)] or ["other"]


def _run_identity(raw):
    if not isinstance(raw, dict) or not raw.get("agent_id"):
        raise ValueError("缺少实验 Agent 身份")
    for key in ("node_id", "agent_id", "model_provider", "model_name", "agent_harness"):
        if not isinstance(raw.get(key, ""), str):
            raise TypeError(f"身份字段无效 {key}")
    return raw


def _local_result(run, plan):
    # Check the small records used for statistics. Full trace validation stays in verify/attest.
    manifest = _read_json(run / "manifest.json")
    names = ("plan.json", "result.json")
    validate_files(run, {name: manifest[name] for name in names})
    result = _read_json(run / "result.json")
    if result["mode"] != "live" or not isinstance(result["mismatches"], list):
        raise ValueError("实机结果无效")
    verdict = result["verdict"]
    if not isinstance(verdict, str) or not verdict:
        raise ValueError("缺少实验判定")
    gain = None
    if "gains" in result:
        gain = result["gains"][plan["primary"]]
        if type(gain) not in (int, float) or not math.isfinite(gain):
            raise ValueError("主指标收益无效")
    if verdict == "review_signal":
        positive(gain)
    return result, gain


def _local_attribution(run, result):
    path = run / "attribution.json"
    if not path.is_file():
        return None
    saved = _read_json(path)
    manifest = _read_json(run / "manifest.json")
    validate_files(run, {"change.json": manifest["change.json"]})
    flag = _read_json(run / "change.json")["flag"]
    verdict, hit = assess_attribution(
        result, saved["evidence"], digest(run / "manifest.json"), flag, saved_verdict=saved["verdict"]
    )
    if verdict != saved["verdict"]:
        raise ValueError("本机归因判定不一致")
    return verdict, hit


def _local_diagnosis_author(run, owner):
    diagnosis = run / "diagnosis.json"
    if not diagnosis.is_file() or not _read_json(diagnosis).get("observation", "").strip():
        return None
    meta = run / "diagnosis.meta.json"
    return _run_identity(_read_json(meta)["author_identity"]) if meta.is_file() else owner


def _add_local_decisions(run, plan, base, bucket):
    if not (run.parent / ".coding" / run.name).is_dir():
        return
    import coding
    import progress
    parent = progress._review_parent(run, plan)
    if parent:
        if base != run.parent / ".local-hubs" / parent / plan["environment"]["commit"]:
            return
    elif ".local-hubs" in base.parts:
        return
    for receipt in list(coding.receipts(run)):
        stats = bucket(receipt["identity"])["local_agent_decisions"]
        stats["calls"] += 1
        for row in receipt["decisions"]:
            stats["actions"][row["action"]] += 1
            stats["sources"][row["source"]] += 1


def _add_local_runs(runs_dir, bucket, base):
    record_errors = (OSError, ValueError, TypeError, KeyError, AttributeError, OverflowError)
    for path in sorted(Path(runs_dir).glob("*/plan.json")):
        run = path.parent
        if run.is_symlink() or path.is_symlink():
            continue
        try:
            plan = _read_json(path)
            if plan["mode"] != "live" or "verification_of" in plan or "combination" in plan:
                continue
            try:
                _add_local_decisions(run, plan, base, bucket)
            except record_errors as exc:
                print(f"跳过本机实验 {run.name} 的无效决策记录 {exc}", file=sys.stderr)
            owner = plan.get("node") or plan.get("environment", {}).get("runtime", {}).get("node")
            profile = bucket(_run_identity(owner))
            local = profile["local_experiments"]
            local["runs"] += 1
            if (run / "failures.jsonl").is_file():
                local["runs_with_errors"] += 1
            try:
                author = _local_diagnosis_author(run, owner)
                if author:
                    bucket(author)["local_experiments"]["diagnoses"] += 1
            except record_errors as exc:
                print(f"跳过本机实验 {run.name} 的无效诊断：{exc}", file=sys.stderr)
            if not (run / "result.json").is_file():
                continue
            result, gain = _local_result(run, plan)
            verdict = result["verdict"]
            local["completed"] += 1
            local["verdicts"][verdict] += 1
            local["token_exact_passes"] += int(not result["mismatches"])
            if gain is not None:
                local["_gains"].append(gain)
            if result["mismatches"] or verdict in ("regression", "patch_regression"):
                local["failed"] += 1

            attribution = _local_attribution(run, result)
            if attribution is not None:
                verdict, hit = attribution
                validation = profile["local_validation"]
                validation["attested"] += 1
                validation["hits"] += int(hit)
                validation["verdicts"][verdict] += 1
                if verdict == "verified_faster":
                    validation["_gains"].append(gain)
        except record_errors as exc:
            print(f"跳过本机实验 {run.name} 的无效记录：{exc}", file=sys.stderr)


def _finish_local_stats(entry):
    local = entry["local_experiments"]
    completed = local["completed"]
    local["token_exact_rate"] = round(local["token_exact_passes"] / completed, 4) if completed else None
    local["failure_rate"] = round(local["failed"] / completed, 4) if completed else None
    validation = entry["local_validation"]
    verified = validation["verdicts"]["verified_faster"]
    attested = validation["attested"]
    validation["effective_rate"] = round(verified / attested, 4) if attested else None
    for stats in (local, validation):
        gains = stats.pop("_gains")
        stats["gain_samples"] = len(gains)
        stats["median_primary_gain"] = round(statistics.median(gains), 6) if gains else None


def _improvement_stats():
    return {
        "improvements_proposed": 0, "improvements_implemented": 0, "improvements_tested": 0,
        "improvements_effective": 0, "improvements_regressed": 0, "improvements_neutral": 0,
        "improvements_failed": 0, "improvements_withdrawn": 0, "improvements_mixed": 0,
        "pending_validation": 0, "followup_counts": Counter(), "improvements": [],
        "history_decisions": 0, "history_by_source": {},
    }


def _review_evidence(refs, run, name="manifest.json"):
    prefix = f"runs/{run}/{name}#"
    return any(isinstance(ref, str) and ref.startswith(prefix) and len(ref) == len(prefix) + 64
               and all(c in "0123456789abcdef" for c in ref[len(prefix):]) for ref in refs)


def _followup_status(check, item, review, origin, refs):
    run = check.get("run")
    if (not run or run == origin or not check.get("observation") or not check.get("context")
            or not review.get("context") or check.get("evidence") not in refs
            or not _review_evidence([check.get("evidence")], run)):
        return "unknown"
    if (check.get("comparable") is not True or check["context"] != review["context"]
            or not item.get("condition") or check.get("condition") != item["condition"]):
        return "incomparable"
    outcome = check.get("outcome")
    return outcome if outcome in ("effective", "regressed", "neutral") else "unknown"


def _count_review(note, stats, bucket=None):
    """Summarize reviewed notes once, keeping experimental outcomes separate from test results."""
    review = note["rsi"]
    origin = note.get("run_id")
    refs = note.get("evidence_refs")
    if not isinstance(refs, list):
        refs = []
    link = {"note_id": note["note_id"], "run_id": origin, "evidence_refs": refs}
    has_result = _review_evidence(refs, origin)
    history = review.get("history_refs")
    rows = [(row, False) for row in history] if isinstance(history, list) else []
    agent_rows = review.get("agent_decisions")
    if isinstance(agent_rows, list):
        rows.extend((row, True) for row in agent_rows)
    for row, from_agent in rows:
        if not isinstance(row, dict) or not isinstance(row.get("source"), str) or not row.get("source") or not row.get("reason"):
            continue
        action = row.get("action")
        if action not in ("adopted", "modified", "ignored", "retried"):
            continue
        target, proof, detail = stats, has_result, {}
        if from_agent:
            try:
                identity = _run_identity(row["identity"])
            except (KeyError, ValueError, TypeError):
                continue
            if bucket:
                target = bucket(identity)["self_improvement"]
            detail = {"stage": row.get("stage"), "record_sha256": row.get("record_sha256")}
            proof = proof or any(isinstance(ref, str) and ref in refs
                                 and re.fullmatch(r"verifications/[\w.-]+#[a-f0-9]{64}", ref)
                                 for ref in row.get("verification_refs", []))
        outcome = row.get("outcome")
        if outcome == "":
            outcome = "pending"
        elif not proof or outcome not in ("supported", "neutral", "misleading", "inconclusive"):
            outcome = "inconclusive"
        source = target["history_by_source"].setdefault(
            row["source"], {"samples": 0, "actions": Counter(), "outcomes": Counter(), "records": []}
        )
        target["history_decisions"] += 1
        source["samples"] += 1
        source["actions"][action] += 1
        source["outcomes"][outcome] += 1
        source["records"].append(dict(link, action=action, outcome=outcome, **detail))

    item = review.get("improvement")
    if not isinstance(item, dict) or item.get("type") not in ("tool", "workflow", "rule"):
        return
    stage = item.get("stage")
    implemented = bool(item.get("change_ref") and stage in (
        "implemented", "tested", "pending_validation", "failed", "withdrawn"
    ))
    tested = bool(implemented and item.get("test") and stage in ("tested", "pending_validation"))
    stats["improvements_proposed"] += 1
    stats["improvements_implemented"] += int(implemented)
    stats["improvements_tested"] += int(tested)
    checks = []
    outcomes = set()
    failure = review.get("failure_evidence")
    has_basis = has_result or (failure in refs and any(
        _review_evidence([failure], origin, name) for name in ("failures.jsonl", "change.json")
    ))
    followups = item.get("followups")
    for check in followups if isinstance(followups, list) else []:
        if not isinstance(check, dict):
            continue
        status = _followup_status(check, item, review, origin, refs) if has_basis and tested else "unknown"
        stats["followup_counts"][status] += 1
        checks.append({"run": check.get("run"), "status": status, "evidence": check.get("evidence")})
        if status in ("effective", "neutral", "regressed"):
            outcomes.add(status)

    if stage in ("withdrawn", "failed"):
        status = stage
    elif outcomes:
        status = next(iter(outcomes)) if len(outcomes) == 1 else "mixed"
    elif tested:
        status = "pending_validation"
        stats["pending_validation"] += 1
    else:
        status = "implemented" if implemented else "proposed"
    if status in ("effective", "neutral", "regressed", "mixed", "withdrawn", "failed"):
        stats["improvements_" + status] += 1
    stats["improvements"].append(dict(link, type=item["type"], stage=stage, status=status,
                                      change_ref=item.get("change_ref"), followups=checks))


def agent_capability_profiles(hub_root=None, *, model=None, agent=None, runs_dir=None):
    """Group local experiments and shared contributions by their recorded identities."""
    base = Path(hub_root) if hub_root else HUB
    profiles = {}

    def bucket(raw_ident):
        ident = _normalize_identity(raw_ident)
        # Keep every contributor separate until selection, even for a shared model.
        key = (ident["identity_key"], ident["agent_id"] if agent else None)
        if key not in profiles:
            profiles[key] = {
                "identity_key": ident["identity_key"],
                "model_declared": ident["model_declared"],
                "model_provider": ident["model_provider"],
                "model_name": ident["model_name"],
                "agent_harness": ident["agent_harness"],
                "observed_agents": set(),
                "observed_nodes": set(),
                "self_improvement": _improvement_stats(),
                "local_agent_decisions": {"calls": 0, "actions": Counter(), "sources": Counter()},
                "local_experiments": {
                    "runs": 0,
                    "runs_with_errors": 0,
                    "diagnoses": 0,
                    "completed": 0,
                    "token_exact_passes": 0,
                    "failed": 0,
                    "verdicts": Counter(),
                    "_gains": [],
                },
                "local_validation": {"attested": 0, "hits": 0, "verdicts": Counter(), "_gains": []},
                "opportunity_discovery": {
                    "published": 0,
                    "claimed": 0,
                    "completed": 0,
                    "dismissed": 0,
                    "with_profiling_summary": 0,
                },
                "solution_design": {
                    "by_direction": {},
                    "submitted": 0,
                    "independent_review_signals": 0,
                    "verified_faster": 0,
                    "promoted": 0,
                    "failed_attempts_documented": 0,
                    "dead_ends_shared": 0,
                    "_gains": [],
                },
                "code_implementation": {
                    "by_direction": {},
                    "submitted": 0,
                    "verified_runs": 0,
                    "token_exact_passes": 0,
                    "off_path_parity_passes": 0,
                    "no_regression_count": 0,
                },
                "code_review_and_verification": {
                    "code_reviews_submitted": 0,
                    "independent_code_reviews": 0,
                    "changes_requested": 0,
                    "findings_raised": 0,
                    "independent_verifications_run": 0,
                    "bugs_or_regressions_caught": 0,
                    "l4_attestations_completed": 0,
                },
            }
        entry = profiles[key]
        entry["observed_agents"].add(ident["agent_id"])
        entry["observed_nodes"].add(ident["node_id"])
        return entry

    if runs_dir is not None:
        _add_local_runs(runs_dir, bucket, base)

    # 1. Opportunity discovery
    for opp in list_opportunities(base):
        p = bucket(opp.get("author"))
        d = p["opportunity_discovery"]
        d["published"] += 1
        if opp["status"] in ("claimed", "completed"):
            d["claimed"] += 1
        if opp["status"] == "completed":
            d["completed"] += 1
        if opp["status"] == "dismissed":
            d["dismissed"] += 1
        ev = opp.get("evidence") or {}
        if ev.get("step_summary") or ev.get("profile_sha256"):
            d["with_profiling_summary"] += 1

    # Optional reviewed decisions never contribute to promotion or performance metrics.
    for note in list_notes(base):
        if note["kind"] == "decision" and isinstance(note.get("rsi"), dict) and note.get("author"):
            _count_review(note, bucket(note["author"])["self_improvement"], bucket)
        if note["kind"] == "dead_end":
            p = bucket(note.get("author"))
            p["solution_design"]["dead_ends_shared"] += 1

    # 2 & 3. Solution design & Code implementation across submissions + verifications + tasks
    tasks_by_id = {t["task_id"]: t for t in list_tasks(base)}
    verifs_by_sub = {}
    for v in list_verifications(hub_root=base):
        verifs_by_sub.setdefault(v["submission_id"], []).append(v)

    for sub in list_submissions(hub_root=base):
        sid = sub["submission_id"]
        contribs = sub.get("contributors") or {}
        designer = contribs.get("solution_design") or sub["author"]
        implementer = contribs.get("code_implementation") or sub["author"]
        dp = bucket(designer)["solution_design"]
        ip = bucket(implementer)["code_implementation"]
        dp["submitted"] += 1
        ip["submitted"] += 1

        # Count documented failed attempts from report.json if present
        rpath = base / "submissions" / sid / "report.json"
        if rpath.is_file():
            rep = _read_json(rpath)
            dp["failed_attempts_documented"] += len(
                (rep.get("what_failed") or {}).get("author_attempts", [])
            )

        sub_verifs = [v for v in verifs_by_sub.get(sid, []) if v["patch_sha256"] == sub["patch_sha256"]]
        indep = [v for v in sub_verifs if v["independent"]]
        result = _assessment(sub, verifs_by_sub.get(sid, []), tasks_by_id.get(sub["task_id"], {}), base)
        if result["signals"]:
            dp["independent_review_signals"] += 1
        stage = result["stage"]
        for direction in _directions(sub, tasks_by_id.get(sub["task_id"], {})):
            for role in (dp, ip):
                counts = role["by_direction"].setdefault(direction, {"effective": 0, "evaluated": 0})
                counts["evaluated"] += int(bool(indep) and stage in ("promote", "revise"))
                counts["effective"] += int(stage == "promote")
        if stage == "promote":
            dp["verified_faster"] += 1
        if stage == "promote" and tasks_by_id.get(sub["task_id"], {}).get("promoted_submission") == sid:
            dp["promoted"] += 1
        if result["gains"]:
            dp["_gains"].append(statistics.median(result["gains"]))

        # Implementation quality evaluated on independent verifications (or dev_result if no indep yet)
        eval_records = indep or ([sub["dev_result"]] if sub.get("dev_result") else [])
        for rec in eval_records:
            ip["verified_runs"] += 1
            if rec.get("mismatches_count", 0) == 0:
                ip["token_exact_passes"] += 1
            if rec.get("baseline_check_verdict") in (None, "within_noise") and rec.get("verdict") not in (
                "patch_regression",
                "patch_tokens",
                "patch_shift",
                "patch_inconclusive",
            ):
                ip["off_path_parity_passes"] += 1
            if not _failed(rec):
                ip["no_regression_count"] += 1

    # 4. Code review & Independent verification
    for rev in list_reviews(hub_root=base):
        cp = bucket(rev.get("reviewer"))["code_review_and_verification"]
        cp["code_reviews_submitted"] += 1
        if rev.get("independent"):
            cp["independent_code_reviews"] += 1
        if rev.get("verdict") == "request_changes":
            cp["changes_requested"] += 1
        cp["findings_raised"] += len(rev.get("findings") or [])

    for v in list_verifications(hub_root=base):
        cp = bucket(v.get("verifier"))["code_review_and_verification"]
        if v.get("independent"):
            cp["independent_verifications_run"] += 1
            if _failed(v) or v.get("verdict") == "patch_shift":
                cp["bugs_or_regressions_caught"] += 1
        if v.get("attribution_verdict") is not None:
            cp["l4_attestations_completed"] += 1

    # Finalize derived rates and apply optional filters
    results = []
    m_filter = model.casefold() if model else None
    for (_, agent_id), entry in profiles.items():
        if agent and agent_id != agent:
            continue
        entry["observed_agents"] = sorted(entry["observed_agents"])
        entry["observed_nodes"] = sorted(entry["observed_nodes"])
        _finish_local_stats(entry)
        if m_filter and m_filter not in entry["identity_key"].casefold() and m_filter not in entry["model_name"].casefold():
            continue
        od = entry["opportunity_discovery"]
        od["conversion_rate"] = round(od["completed"] / od["published"], 4) if od["published"] else None
        od["false_positive_rate"] = round(od["dismissed"] / od["published"], 4) if od["published"] else None
        sd = entry["solution_design"]
        gains = sd.pop("_gains")
        sd["median_primary_gain"] = round(statistics.median(gains), 6) if gains else None
        ci = entry["code_implementation"]
        ci["token_exact_rate"] = round(ci["token_exact_passes"] / ci["verified_runs"], 4) if ci["verified_runs"] else None
        ci["off_path_parity_rate"] = (
            round(ci["off_path_parity_passes"] / ci["verified_runs"], 4) if ci["verified_runs"] else None
        )
        results.append(entry)
    results.sort(key=lambda r: (not r["model_declared"], r["identity_key"]))
    return {"profiles_count": len(results), "profiles": results}


def add_note(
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
    base = ensure_layout(hub_root)
    nid = node.sanitize_id(note_id, "note_id")
    if kind not in NOTE_KINDS:
        raise ValueError(f"经验类型应为 {NOTE_KINDS}，实际为 {kind!r}")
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
    save(path, record)
    return record


def list_notes(hub_root=None, *, kind=None, phase=None, target=None, query=None):
    base = Path(hub_root) if hub_root else HUB
    items = [data for data, _ in _iter_json(base / "notes")]
    if kind:
        items = [n for n in items if n["kind"] == kind]
    if phase:
        items = [n for n in items if n["phase"] in (phase, "both")]
    if target:
        t = target.casefold()
        items = [n for n in items if t in n.get("target", "").casefold()]
    if query:
        q = query.casefold()
        items = [n for n in items if q in json.dumps(n, ensure_ascii=False).casefold()]
    return items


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


def _region_alerts(runs_dir, subs):
    if not (Path(runs_dir) / ".regions").is_dir():
        return {}
    from tools import region_report

    return region_report.pending(runs_dir, subs)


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
    return {"stage": stage, "independent": independent, "eligible": eligible and not assessment["failures"],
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
    starts = len(schedule(workload["blocks"]))
    admitted = action == "confirm" or (audit and action == "defer")
    return {
        "recommendation": action, "defer_reason": reason, "blocked_by": blockers,
        "audit": audit, "formal_starts": starts, "planned_starts": starts if admitted else 0,
        "quick_suggested": action == "confirm" and stage == "verify" and not screen and not observations,
    }


def verification_status(sub, task, verifier, *, runs_dir, hub_root=None, lease_id=None, parallel=False,
                        assessment=None, formal_workload=None):
    base = Path(hub_root or HUB)
    sid = sub["submission_id"]
    if assessment is None:
        assessment = evaluate_submission(sub, list_verifications(sid, hub_root=base), task, hub_root=base,
                                         formal_workload=formal_workload)
    latest = latest_submissions(list_submissions(task["task_id"], base))
    current = active_verifications(base).get(sid)
    if lease_id and (not current or current.get("lease_id") != lease_id or current["owner"] != verifier):
        raise ValueError("复验租约已失效或持有者变化")
    # Parallel is an explicit exception for a different verifier, never a way
    # for the holder to schedule the same interrupted run a second time.
    leased = bool(current and not lease_id)
    if leased and parallel and current.get("owner"):
        leased = all(current["owner"].get(k) == verifier[k] for k in ("node_id", "agent_id"))
    alerts = _region_alerts(runs_dir, [sub]).get(sid, [])
    return _verification_decision(sub, task, assessment, latest, leased, alerts, verifier)


def board(hub_root=None, *, runs_dir=None):
    """Situational awareness across all servers, opportunities, tasks, claims, conflicts, and Mode C queue."""
    base = Path(hub_root) if hub_root else HUB
    opps = list_opportunities(base)
    tasks = list_tasks(base)
    claims = list_claims(hub_root=base)
    subs = list_submissions(hub_root=base)
    verifs = list_verifications(hub_root=base)
    notes = list_notes(base)
    conflicts = detect_claim_conflicts(base)
    preferred_ids = {o["opportunity_id"] for o in _preferred_opportunities(opps).values()}
    open_opps = [o for o in opps if o["status"] == "open" and o["opportunity_id"] in preferred_ids]

    verifs_by_sub = {}
    for v in verifs:
        verifs_by_sub.setdefault(v["submission_id"], []).append(v)

    leases = active_verifications(base)
    alerts = _region_alerts(runs_dir or base.parent / "runs", subs)
    pending_independent = []
    actions = []
    stages = {}
    latest = latest_submissions(subs)
    by_id = {t["task_id"]: t for t in tasks}
    for s in subs:
        sid = s["submission_id"]
        task = by_id.get(s["task_id"])
        if not task or inactive_reason(task, sid, latest):
            continue
        assessment = _assessment(s, verifs_by_sub.get(sid, []), task, base)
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


def explore(hub_root=None, *, skill_dir=None, phase=None, target=None, query=None, runs_dir=None):
    """Unified view of the shared optimization space to guide next agent actions."""
    base = Path(hub_root) if hub_root else HUB
    q = query.casefold() if query else None
    t = target.casefold() if target else None

    def keep(obj):
        if phase and obj.get("phase") not in (None, "", "both", phase):
            return False
        if t and t not in str(obj.get("target", "")).casefold():
            return False
        return not (q and q not in json.dumps(obj, ensure_ascii=False).casefold())

    inv = [item for item in catalog.inventory() if keep(item)]
    opps = list_opportunities(base, phase=phase, target=target, query=query)
    tasks = [item for item in list_tasks(base) if keep(item)]
    subs = [item for item in list_submissions(hub_root=base) if keep(item)]
    notes = list_notes(base, phase=phase, target=target, query=query)

    refs = []
    skill_refs = (Path(skill_dir) if skill_dir else ROOT / ".agents/skills/ascend-inference-loop") / "references"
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

    overview = board(base, runs_dir=runs_dir)
    task_stages = {x["task_id"]: x["stage"] for x in overview["tasks"]}
    task_ids = {x["task_id"] for x in tasks}
    sub_ids = {x["submission_id"] for x in subs}
    overview["tasks"] = [x for x in overview["tasks"] if x["task_id"] in task_ids]
    overview["claim_conflicts"] = [x for x in overview["claim_conflicts"] if x["task_id"] in task_ids]
    opp_ids = {x["opportunity_id"] for x in opps}
    overview["open_opportunities"] = [x for x in overview["open_opportunities"] if x["opportunity_id"] in opp_ids]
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

    import report as report_mod

    reports = [r for r in report_mod.list_reports(base, phase=phase) if keep(r)]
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
                "dev_verdict": development_verdict(s.get("dev_result"), s.get("evidence_digests")),
            }
            for s in subs
        ],
        "research_reports": reports,
        "skill_references": refs,
        "suggested_next_actions": next_actions,
    }
