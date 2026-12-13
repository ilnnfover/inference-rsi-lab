"""Git-synced, per-file collaboration hub for multi-server, multi-agent R&D (Modes A/B/C)."""

import hashlib
import json
from pathlib import Path

import catalog
import node
from evidence import digest, save

ROOT = Path(__file__).resolve().parent
HUB = ROOT / "hub"
TASK_MODES = ("solo", "competitive")
TASK_STATUSES = ("open", "active", "promoted", "closed")
CLAIM_STATUSES = ("active", "submitted", "released", "abandoned")
NOTE_KINDS = ("bottleneck", "insight", "dead_end", "technique", "handoff", "decision")
SUBDIRS = ("tasks", "claims", "submissions", "verifications", "notes")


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
    hub_root=None,
):
    base = ensure_layout(hub_root)
    tid = node.sanitize_id(task_id, "task_id")
    if mode not in TASK_MODES:
        raise ValueError(f"任务模式应为 {TASK_MODES}，实际为 {mode!r}")
    if phase not in ("prefill", "decode", "both"):
        raise ValueError(f"阶段应为 prefill、decode 或 both，实际为 {phase!r}")
    if not title or not title.strip():
        raise ValueError("任务缺少 title")
    path = base / "tasks" / f"{tid}.json"
    if path.exists():
        raise ValueError(f"任务已存在: {tid}")
    author = author or node.identity()
    pin = catalog.read("baseline")
    default_workload = {
        "phase": "decode" if phase == "both" else phase,
        "batch": 32,
        "input_len": 1024,
        "output_len": 1 if phase == "prefill" else 64,
        "decode_steps": None if phase == "prefill" else 32,
        "primary": "ttft_s" if phase == "prefill" else "tpot_s",
        "rounds": 7,
        "blocks": 2,
        "noise_floor": 0.01,
    }
    if workload:
        for k, v in workload.items():
            if v is not None:
                default_workload[k] = v
    record = {
        "schema_version": 1,
        "task_id": tid,
        "title": title.strip(),
        "mode": mode,
        "status": "open",
        "phase": phase,
        "target": target.strip(),
        "method": method.strip(),
        "hypothesis": hypothesis.strip(),
        "workload": default_workload,
        "acceptance": acceptance.strip(),
        "tags": sorted({t.strip() for t in (tags or []) if t.strip()}),
        "baseline_commit": pin["development"],
        "host_commit": pin["host"],
        "created_by": author,
        "created_at": node.utc_now(),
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
    return _read_json(path)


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


def list_claims(task_id=None, hub_root=None, *, active_only=False):
    base = Path(hub_root) if hub_root else HUB
    items = [data for data, _ in _iter_json(base / "claims")]
    if task_id:
        items = [c for c in items if c["task_id"] == task_id]
    if active_only:
        items = [c for c in items if c["status"] == "active"]
    return items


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
    """Claim a task. Mode A (solo) blocks concurrent active claims; Mode B (competitive) allows many."""
    base = ensure_layout(hub_root)
    task = get_task(task_id, base)
    if task["status"] in ("promoted", "closed"):
        raise ValueError(f"任务 {task_id} 已结束（{task['status']}），请新建任务")
    author = author or node.identity()
    active = list_claims(task_id, base, active_only=True)
    if task["mode"] == "solo":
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

    cid = node.sanitize_id(
        claim_id or f"{author['node_id']}-{author['agent_id']}",
        "claim_id",
    )
    path = base / "claims" / f"{task['task_id']}__{cid}.json"
    if path.exists():
        existing = _read_json(path)
        if existing["status"] == "active":
            raise ValueError(f"认领记录已存在且活跃: {cid}")
    record = {
        "schema_version": 1,
        "claim_id": cid,
        "task_id": task["task_id"],
        "mode": task["mode"],
        "owner": author,
        "approach": approach.strip() or "default",
        "workspace": workspace,
        "devices": devices,
        "status": "active",
        "claimed_at": node.utc_now(),
        "updated_at": node.utc_now(),
        "note": "",
    }
    _write_atomic(path, record)
    if task["status"] == "open":
        task["status"] = "active"
        _write_atomic(base / "tasks" / f"{task['task_id']}.json", task)
    return record


def update_claim(task_id, claim_id, *, status, note="", hub_root=None):
    base = Path(hub_root) if hub_root else HUB
    if status not in CLAIM_STATUSES:
        raise ValueError(f"无效认领状态 {status!r}")
    tid = node.sanitize_id(task_id, "task_id")
    cid = node.sanitize_id(claim_id, "claim_id")
    path = base / "claims" / f"{tid}__{cid}.json"
    if not path.is_file():
        raise ValueError(f"未找到认领记录: {tid}__{cid}")
    record = _read_json(path)
    record["status"] = status
    record["updated_at"] = node.utc_now()
    if note:
        record["note"] = note.strip()
    _write_atomic(path, record)
    return record


def publish_submission(
    run_dir,
    *,
    submission_id,
    task_id,
    approach="",
    patch_bytes,
    author=None,
    engine_commit=None,
    host_commit=None,
    hub_root=None,
):
    """Export a portable, tamper-evident candidate bundle for Mode B competition or Mode C verification."""
    base = ensure_layout(hub_root)
    sid = node.sanitize_id(submission_id, "submission_id")
    task = get_task(task_id, base)
    run = Path(run_dir)
    for req in ("plan.json", "diagnosis.json", "change.json", "review.json"):
        if not (run / req).is_file():
            raise ValueError(f"提交前缺少必要文件 {run / req}（需先完成 profile、diagnose 和 check）")
    plan = _read_json(run / "plan.json")
    if plan.get("mode") != "live":
        raise ValueError("仅实机诊断轮次可提交候选")
    diagnosis = _read_json(run / "diagnosis.json")
    change = _read_json(run / "change.json")
    review = _read_json(run / "review.json")
    if change.get("numerical_passed") is not True:
        raise ValueError("数值测试未通过（numerical_passed != true），禁止提交")
    if not all(isinstance(change.get(k), str) and change[k].strip() for k in ("change", "test")):
        raise ValueError("提交前需完整记录 change 和 test")
    if bool(patch_bytes) == (change.get("action") == "reuse"):
        raise ValueError("reuse 必须为空补丁，new/extend 必须包含非空补丁")

    pin = catalog.read("baseline")
    env_info = plan.get("environment", {})
    base_commit = engine_commit or env_info.get("commit") or pin["development"]
    resolved_host = host_commit or env_info.get("host_commit") or pin["host"]
    if base_commit != pin["development"] or resolved_host != pin["host"]:
        raise ValueError(
            f"提交基线与锁定版本不一致: engine={base_commit} host={resolved_host}"
        )

    sub_dir = base / "submissions" / sid
    if sub_dir.exists():
        raise ValueError(f"提交编号已存在: {sid}")
    sub_dir.mkdir(parents=True, exist_ok=False)
    patch_path = sub_dir / "candidate.patch"
    patch_path.write_bytes(patch_bytes)
    patch_sha = hashlib.sha256(patch_bytes).hexdigest()

    dev_result = None
    if (run / "result.json").is_file() and (run / "manifest.json").is_file():
        res = _read_json(run / "result.json")
        dev_result = {
            "verdict": res.get("verdict"),
            "primary": res.get("primary"),
            "gains": res.get("gains"),
            "median": res.get("median"),
            "sign_test_p": res.get("sign_test_p"),
            "mismatches_count": len(res.get("mismatches", [])),
            "requests": res.get("requests"),
            "manifest_sha256": digest(run / "manifest.json"),
        }
        if (run / "attribution.json").is_file():
            dev_result["attribution_verdict"] = _read_json(run / "attribution.json").get("verdict")

    author = author or node.identity()
    record = {
        "schema_version": 1,
        "submission_id": sid,
        "task_id": task["task_id"],
        "mode": task["mode"],
        "approach": approach.strip() or change.get("flag", ""),
        "author": author,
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
        "workload": {
            "phase": plan["phase"],
            "batch": plan["batch"],
            "input_len": plan["input_len"],
            "output_len": plan["output_len"],
            "decode_steps": plan.get("decode_steps"),
            "primary": plan["primary"],
            "rounds": plan["rounds"],
            "blocks": plan["blocks"],
            "noise_floor": plan["noise_floor"],
            "profile_rounds": plan.get("profile_rounds", 1 if plan["phase"] == "decode" else 5),
        },
        "diagnosis": diagnosis,
        "change": change,
        "review": review,
        "dev_result": dev_result,
        "status": "submitted",
    }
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
    actual_sha = digest(patch_path)
    if actual_sha != meta["patch_sha256"]:
        raise ValueError(f"提交补丁 SHA256 校验失败: {sid}（预期 {meta['patch_sha256']}，实际 {actual_sha}）")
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


def record_verification(
    submission,
    *,
    verify_id,
    run_id,
    verifier,
    plan,
    result,
    manifest_sha256,
    attribution_verdict=None,
    hub_root=None,
):
    """Write an immutable verification record linked to a submission's exact patch_sha256."""
    base = ensure_layout(hub_root)
    vid = node.sanitize_id(verify_id, "verify_id")
    sid = submission["submission_id"]
    path = base / "verifications" / f"{sid}__{vid}.json"
    if path.exists():
        raise ValueError(f"验证记录已存在: {sid}__{vid}")
    author = submission["author"]
    independent = (verifier["node_id"] != author["node_id"]) or (
        verifier["agent_id"] != author["agent_id"]
    )
    runtime = plan.get("environment", {}).get("runtime", {})
    record = {
        "schema_version": 1,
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
        "workload": {
            "phase": plan["phase"],
            "batch": plan["batch"],
            "input_len": plan["input_len"],
            "output_len": plan["output_len"],
            "primary": plan["primary"],
            "rounds": plan["rounds"],
            "blocks": plan["blocks"],
            "noise_floor": plan["noise_floor"],
        },
        "verdict": result["verdict"],
        "primary": result.get("primary", plan["primary"]),
        "gains": result.get("gains"),
        "median": result.get("median"),
        "noise": result.get("noise"),
        "baseline_check_verdict": result.get("baseline_check", {}).get("verdict"),
        "sign_test_p": result.get("sign_test_p"),
        "mismatches_count": len(result.get("mismatches", [])),
        "requests": result.get("requests"),
        "manifest_sha256": manifest_sha256,
        "attribution_verdict": attribution_verdict,
        "acceptance_passed": None,
    }
    save(path, record)
    return record


def attach_attribution(submission_id, run_id, attribution_verdict, hub_root=None):
    """Attach L4 attribution verdict to the matching verification record."""
    base = Path(hub_root) if hub_root else HUB
    updated = []
    for data, path in _iter_json(base / "verifications"):
        if data["submission_id"] == submission_id and data["run_id"] == run_id:
            data["attribution_verdict"] = attribution_verdict
            data["attribution_updated_at"] = node.utc_now()
            _write_atomic(path, data)
            updated.append(data)
    return updated


def compare_task(task_id, hub_root=None):
    """Build a Mode B/C comparison leaderboard across all submissions for one task."""
    base = Path(hub_root) if hub_root else HUB
    task = get_task(task_id, base)
    subs = list_submissions(task_id, base)
    verifs = list_verifications(task_id=task_id, hub_root=base)
    by_sub = {}
    for v in verifs:
        by_sub.setdefault(v["submission_id"], []).append(v)

    rows = []
    hw_tags = set()
    for sub in subs:
        sid = sub["submission_id"]
        sub_verifs = [v for v in by_sub.get(sid, []) if v["patch_sha256"] == sub["patch_sha256"]]
        indep = [v for v in sub_verifs if v["independent"]]
        primary = sub["workload"]["primary"]
        for v in sub_verifs:
            hw_tags.add((v["verifier"]["node_id"], v.get("hardware_tag", "")))

        def best_gain(records, metric=primary):
            scored = [
                r["gains"][metric]
                for r in records
                if isinstance(r.get("gains"), dict) and metric in r["gains"]
            ]
            return max(scored) if scored else None

        indep_pass = [v for v in indep if v["verdict"] == "review_signal"]
        indep_l4 = [v for v in indep if v.get("attribution_verdict") == "verified_faster"]
        indep_fail = [
            v
            for v in indep
            if v["verdict"] in ("reject_tokens", "regression", "patch_regression", "patch_tokens")
        ]
        rows.append(
            {
                "submission_id": sid,
                "approach": sub["approach"],
                "flag": sub["flag"],
                "action": sub["action"],
                "target": sub["target"],
                "method": sub["method"],
                "author": f"{sub['author']['node_id']}/{sub['author']['agent_id']}",
                "patch_sha256": sub["patch_sha256"][:12],
                "dev_verdict": sub["dev_result"]["verdict"] if sub.get("dev_result") else "unverified",
                "dev_primary_gain": (
                    sub["dev_result"]["gains"].get(primary)
                    if sub.get("dev_result") and isinstance(sub["dev_result"].get("gains"), dict)
                    else None
                ),
                "independent_verifications": len(indep),
                "independent_review_signals": len(indep_pass),
                "independent_verified_faster": len(indep_l4),
                "independent_failures": len(indep_fail),
                "best_independent_gain": best_gain(indep),
                "best_independent_p": min(
                    (v["sign_test_p"] for v in indep if v.get("sign_test_p") is not None),
                    default=None,
                ),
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
        return (
            r["independent_verified_faster"] > 0,
            r["independent_review_signals"] > 0 and r["independent_failures"] == 0,
            r["best_independent_gain"] if r["best_independent_gain"] is not None else -999.0,
            r["dev_primary_gain"] if r["dev_primary_gain"] is not None else -999.0,
        )

    rows.sort(key=sort_key, reverse=True)
    distinct_nodes = {n for n, _ in hw_tags}
    return {
        "task_id": task["task_id"],
        "title": task["title"],
        "mode": task["mode"],
        "status": task["status"],
        "phase": task["phase"],
        "primary": task["workload"]["primary"],
        "submissions_count": len(rows),
        "cross_node_warning": (
            "多节点实测结果仅供初筛排序；跨机绝对收益不可直接混比，决赛对比请在同一节点同硬件上复验。"
            if len(distinct_nodes) > 1
            else None
        ),
        "leaderboard": rows,
    }


def promote_submission(
    submission_id,
    *,
    registry_dir=None,
    hub_root=None,
    allow_self=False,
    require_l4=False,
    guard="",
    reject_others=False,
    reason="",
    merged=False,
):
    """Promote a verified submission into registry/local.json and mark the task promoted."""
    base = Path(hub_root) if hub_root else HUB
    reg = Path(registry_dir) if registry_dir else catalog.REGISTRY
    sub, _ = load_submission(submission_id, base)
    verifs = [
        v
        for v in list_verifications(submission_id=submission_id, hub_root=base)
        if v["patch_sha256"] == sub["patch_sha256"]
    ]
    eligible = [v for v in verifs if (allow_self or v["independent"])]
    passing = [
        v
        for v in eligible
        if (
            v.get("attribution_verdict") == "verified_faster"
            if require_l4
            else v["verdict"] == "review_signal"
        )
    ]
    if not passing:
        requirement = "独立的 verified_faster（含 L4 归因）" if require_l4 else "至少一条独立 review_signal 验证记录"
        raise ValueError(f"提交 {submission_id} 未满足晋升门槛：需要{requirement}")
    failures = [
        v
        for v in eligible
        if v["verdict"] in ("reject_tokens", "regression", "patch_regression", "patch_tokens")
    ]
    if failures:
        raise ValueError(f"提交 {submission_id} 存在失败/退化验证记录，禁止晋升")

    local_path = reg / "local.json"
    local_items = _read_json(local_path) if local_path.is_file() else []
    item_id = sub["submission_id"]
    if any(x["id"] == item_id or sub["flag"] in x.get("flags", []) for x in local_items):
        raise ValueError(f"registry/local.json 已存在 {item_id} 或开关 {sub['flag']}")
    entry = {
        "id": item_id,
        "phase": sub["phase"],
        "target": sub["target"],
        "method": sub["method"],
        "flags": [sub["flag"]],
        "guard": guard.strip() or sub["change"].get("change", ""),
        "patch_only": not merged,
        "submission_id": sub["submission_id"],
        "task_id": sub["task_id"],
        "patch_sha256": sub["patch_sha256"],
        "verifications": [v["verify_id"] for v in passing],
    }
    local_items.append(entry)
    _write_atomic(local_path, local_items)

    task = get_task(sub["task_id"], base)
    task["status"] = "promoted"
    task["promoted_submission"] = sub["submission_id"]
    task["promoted_at"] = node.utc_now()
    _write_atomic(base / "tasks" / f"{task['task_id']}.json", task)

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
        items = [
            n
            for n in items
            if q in json.dumps(n, ensure_ascii=False).casefold()
        ]
    return items


def board(hub_root=None):
    """Situational awareness across all servers, tasks, claims, competitions, and Mode C queue."""
    base = Path(hub_root) if hub_root else HUB
    tasks = list_tasks(base)
    claims = list_claims(hub_root=base)
    subs = list_submissions(hub_root=base)
    verifs = list_verifications(hub_root=base)
    notes = list_notes(base)

    verifs_by_sub = {}
    for v in verifs:
        verifs_by_sub.setdefault(v["submission_id"], []).append(v)

    pending_independent = []
    for s in subs:
        sid = s["submission_id"]
        indep = [
            v
            for v in verifs_by_sub.get(sid, [])
            if v["independent"] and v["patch_sha256"] == s["patch_sha256"]
        ]
        if not indep:
            pending_independent.append(
                {
                    "submission_id": sid,
                    "task_id": s["task_id"],
                    "approach": s["approach"],
                    "flag": s["flag"],
                    "author": f"{s['author']['node_id']}/{s['author']['agent_id']}",
                    "phase": s["phase"],
                    "dev_verdict": s["dev_result"]["verdict"] if s.get("dev_result") else "pre_verify",
                }
            )

    task_summaries = []
    for t in tasks:
        tid = t["task_id"]
        t_claims = [c for c in claims if c["task_id"] == tid and c["status"] == "active"]
        t_subs = [s for s in subs if s["task_id"] == tid]
        t_verifs = [v for v in verifs if v["task_id"] == tid and v["independent"]]
        task_summaries.append(
            {
                "task_id": tid,
                "title": t["title"],
                "mode": t["mode"],
                "status": t["status"],
                "phase": t["phase"],
                "target": t["target"],
                "active_claims": [
                    {
                        "claim_id": c["claim_id"],
                        "owner": f"{c['owner']['node_id']}/{c['owner']['agent_id']}",
                        "approach": c["approach"],
                    }
                    for c in t_claims
                ],
                "submissions": len(t_subs),
                "independent_verifications": len(t_verifs),
                "promoted_submission": t.get("promoted_submission"),
            }
        )

    return {
        "summary": {
            "tasks": len(tasks),
            "active_claims": sum(1 for c in claims if c["status"] == "active"),
            "submissions": len(subs),
            "verifications": len(verifs),
            "pending_independent_verification": len(pending_independent),
            "notes": len(notes),
        },
        "tasks": task_summaries,
        "mode_c_verification_queue": pending_independent,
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


def explore(hub_root=None, *, skill_dir=None, phase=None, target=None, query=None):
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
    tasks = [item for item in list_tasks(base) if keep(item)]
    subs = [item for item in list_submissions(hub_root=base) if keep(item)]
    notes = list_notes(base, phase=phase, target=target, query=query)

    refs = []
    skill_refs = (Path(skill_dir) if skill_dir else ROOT / ".agents/skills/ascend-inference-loop") / "references"
    if skill_refs.is_dir():
        for md in sorted(skill_refs.glob("*.md")):
            text = md.read_text()
            if q and q not in text.casefold() and q not in md.name.casefold():
                continue
            first_line = next((line.strip("# ").strip() for line in text.splitlines() if line.strip()), md.name)
            refs.append({"file": md.name, "heading": first_line})

    overview = board(base)
    next_actions = []
    if overview["mode_c_verification_queue"]:
        next_actions.append(
            {
                "mode": "C",
                "action": "verify-submission",
                "detail": f"有 {len(overview['mode_c_verification_queue'])} 个提交待跨 Agent 独立验证",
                "items": [x["submission_id"] for x in overview["mode_c_verification_queue"]],
            }
        )
    competing = [x for x in overview["tasks"] if x["mode"] == "competitive" and x["status"] in ("open", "active")]
    if competing:
        next_actions.append(
            {
                "mode": "B",
                "action": "task claim --approach ...",
                "detail": f"有 {len(competing)} 个竞争任务接受新思路实现",
                "items": [x["task_id"] for x in competing],
            }
        )
    unclaimed = [
        x for x in overview["tasks"] if x["status"] in ("open", "active") and not x["active_claims"]
    ]
    if unclaimed:
        next_actions.append(
            {
                "mode": "A",
                "action": "task claim",
                "detail": f"有 {len(unclaimed)} 个任务无人认领",
                "items": [x["task_id"] for x in unclaimed],
            }
        )

    return {
        "filters": {"phase": phase, "target": target, "query": query},
        "registered": {
            "upstream": [x for x in inv if x["source"] == "upstream"],
            "local": [x for x in inv if x["source"] == "local"],
            "rejected": [x for x in inv if x["source"] == "rejected"],
        },
        "dead_ends": [n for n in notes if n["kind"] == "dead_end"],
        "insights_and_bottlenecks": [n for n in notes if n["kind"] != "dead_end"],
        "tasks": tasks,
        "submissions": [
            {
                "submission_id": s["submission_id"],
                "task_id": s["task_id"],
                "approach": s["approach"],
                "flag": s["flag"],
                "target": s["target"],
                "method": s["method"],
                "dev_verdict": s["dev_result"]["verdict"] if s.get("dev_result") else "pre_verify",
            }
            for s in subs
        ],
        "skill_references": refs,
        "suggested_next_actions": next_actions,
    }
