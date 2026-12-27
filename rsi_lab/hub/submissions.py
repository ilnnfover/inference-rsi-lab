"""Candidate bundles, independent verification, attribution and comparison."""

import hashlib
import statistics
import sys
from pathlib import Path

from rsi_lab.core import catalog, node
from rsi_lab.hub.records import verification_execution


def _hub():
    return sys.modules['rsi_lab.hub']


def _plan_workload(hub, plan, decode_steps=None):
    return hub.canonical_workload({
        key: plan.get(key, decode_steps) if key == "decode_steps" else plan[key]
        for key in hub.WORKLOAD_KEYS
    })


def _result_metrics(result):
    metrics = {
        "gains": result.get("gains"),
        "median": result.get("median"),
        "noise": result.get("noise"),
        "block_gains": result.get("block_gains"),
        "baseline_check_verdict": result.get("baseline_check", {}).get("verdict"),
        "sign_test_p": result.get("sign_test_p"),
        "mismatches_count": len(result.get("mismatches", [])),
        "requests": result.get("requests"),
    }
    if result.get("stopped_at"):
        metrics["stopped_at"] = result["stopped_at"]
    return metrics


def _submission_documents(hub, run, task_id, patch_bytes):
    for req in ("plan.json", "diagnosis.json", "change.json", "review.json"):
        if not (run / req).is_file():
            raise ValueError(f"提交前缺少必要文件 {run / req}（需先完成 profile、diagnose 和 check）")
    plan = hub._read_json(run / "plan.json")
    if plan.get("task_id") and plan["task_id"] != task_id:
        raise ValueError(f"实验已绑定任务 {plan['task_id']}，不能提交到 {task_id}")
    if plan.get("mode") != "live":
        raise ValueError("仅实机诊断轮次可提交候选")
    diagnosis = hub._read_json(run / "diagnosis.json")
    change = hub._read_json(run / "change.json")
    review = hub._read_json(run / "review.json")
    hub.validate_submission_change(change)
    if bool(patch_bytes) == (change.get("action") == "reuse"):
        raise ValueError("reuse 必须为空补丁，new/extend 必须包含非空补丁")
    return plan, diagnosis, change, review


def _verified_evidence(hub, run, change, patch_sha, validate_run_fn):
    for req in ("result.json", "manifest.json", "candidate.patch"):
        if not (run / req).is_file():
            raise ValueError(
                f"提交补丁必须绑定完整实验结果（缺少 {run / req}）；"
                "轻量流程请用 pipeline screen 预筛，达标后为 submit 加 --from-quick，跳过开发 ABBA"
            )
    if validate_run_fn is None:
        raise ValueError("内部错误：缺少 validate_run_fn 以核验实验证据完整性")
    res = validate_run_fn(run)
    manifest = hub._read_json(run / "manifest.json")
    if manifest.get("candidate.patch") != patch_sha:
        raise ValueError(
            f"提交补丁 SHA256 ({patch_sha}) 与实验 manifest.json 记录的 candidate.patch "
            f"({manifest.get('candidate.patch')}) 不一致，拒绝未绑定提交"
        )
    ev_digests = hub.collect_evidence_digests(run, manifest=manifest)
    if not ev_digests["arm_jsonl"]:
        raise ValueError("实验目录缺少逐臂计时 JSONL 证据，拒绝提交")
    if (run / "arms.json").is_file():
        arms = hub._read_json(run / "arms.json")
        expected_b0 = catalog.switches(change["flag"], False)
        expected_b1 = catalog.switches(change["flag"], True)
        if arms.get("B0") != expected_b0 or arms.get("B1") != expected_b1:
            raise ValueError("arms.json 与目标单开关配置不一致，拒绝提交")
    dev_result = {
        "patch_sha256": patch_sha,
        "manifest_sha256": hub.digest(run / "manifest.json"),
        "result_sha256": hub.digest(run / "result.json"),
        "verdict": res.get("verdict"),
        "primary": res.get("primary"),
        **_result_metrics(res),
    }
    if res.get("stopped_at"):
        dev_result["protocol"] = hub._read_json(run / "plan.json").get("protocol", "legacy")
    if (run / "attribution.json").is_file():
        dev_result["attribution_verdict"] = hub._read_json(run / "attribution.json").get("verdict")
        dev_result["attribution_sha256"] = hub.digest(run / "attribution.json")
    return ev_digests, dev_result


def _contributors(hub, base, task, run, author, contributors, claim):
    discovery_author = None
    if task.get("opportunity_id"):
        opp_path = base / "opportunities" / f"{task['opportunity_id']}.json"
        if opp_path.is_file():
            discovery_author = hub._read_json(opp_path).get("author")
    if discovery_author is None and (run / "diagnosis.meta.json").is_file():
        discovery_author = hub._read_json(run / "diagnosis.meta.json").get("author_identity")

    design_author = ((claim or {}).get("transferred_from") or {}).get("owner")
    explicit = contributors or {}
    return {
        "opportunity_discovery": hub._normalize_identity(
            explicit.get("opportunity_discovery") or discovery_author or author
        ),
        "solution_design": hub._normalize_identity(explicit.get("solution_design") or design_author or author),
        "code_implementation": hub._normalize_identity(explicit.get("code_implementation") or author),
    }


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
    hub = _hub()
    base = hub.ensure_layout(hub_root)
    sid = node.sanitize_id(submission_id, "submission_id")
    task = hub.get_task(task_id, base)
    author = hub._normalize_identity(author or node.identity())
    hub.check_baseline(task)

    run = Path(run_dir)
    plan, diagnosis, change, review = _submission_documents(hub, run, task_id, patch_bytes)
    run_workload = _plan_workload(hub, plan)
    hub.assert_workload_matches(task, run_workload, context="提交")
    claim = hub.check_task_owner(task, author, base, claim_id=claim_id, approach=approach)
    if claim and task["mode"] == "competitive":
        approach = claim["approach"]

    pin = catalog.read("baseline")
    env_info = plan.get("environment", {})
    base_commit = engine_commit or env_info.get("commit") or pin["development"]
    resolved_host = host_commit or env_info.get("host_commit") or pin["host"]
    if base_commit != pin["development"] or resolved_host != pin["host"]:
        raise ValueError(f"提交基线与锁定版本不一致: engine={base_commit} host={resolved_host}")

    patch_sha = hashlib.sha256(patch_bytes).hexdigest()
    has_result = (run / "result.json").is_file() or (run / "manifest.json").is_file()
    if pre_verify:
        if has_result:
            raise ValueError("该实验已包含 result.json/manifest.json，请去掉 --pre-verify 以绑定实测结果提交")
        submission_kind = "pre_verify_patch"
        ev_digests = hub.collect_evidence_digests(run, manifest=None)
        dev_result = None
    else:
        submission_kind = "verified_run"
        ev_digests, dev_result = _verified_evidence(hub, run, change, patch_sha, validate_run_fn)
    if quick_screening is not None:
        if not pre_verify:
            raise ValueError("Quick 预筛仅用于轻量交接")
        hub._validate_quick_screening(quick_screening, run_workload, ev_digests["files"], patch_sha)
        ev_digests["quick_screening"] = quick_screening

    stage_contributors = _contributors(hub, base, task, run, author, contributors, claim)
    sub_dir = base / "submissions" / sid
    if sub_dir.exists():
        raise ValueError(f"提交编号已存在: {sid}")
    sub_dir.mkdir(parents=True, exist_ok=False)
    (sub_dir / "candidate.patch").write_bytes(patch_bytes)

    record = {
        "schema_version": 5,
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
        "workload_sha256": hub.workload_sha256(run_workload),
        "plan_sha256": hub.digest(run / "plan.json"),
        "environment_sha256": hub.canonical_sha256(env_info),
        "diagnosis": diagnosis,
        "change": change,
        "review": review,
        "diagnosis_sha256": hub.digest(run / "diagnosis.json"),
        "change_sha256": hub.digest(run / "change.json"),
        "review_sha256": hub.digest(run / "review.json"),
        "evidence_digests": ev_digests,
        "dev_result": dev_result,
        "status": "submitted",
    }
    hub.save(sub_dir / "submission.json", record)
    return dict(record, claim_id=claim["claim_id"]) if claim else record


def load_submission(submission_id, hub_root=None):
    hub = _hub()
    base = Path(hub_root) if hub_root else hub.HUB
    sid = node.sanitize_id(submission_id, "submission_id")
    sub_dir = base / "submissions" / sid
    meta_path = sub_dir / "submission.json"
    patch_path = sub_dir / "candidate.patch"
    if not meta_path.is_file() or not patch_path.is_file():
        raise ValueError(f"未找到完整提交包: {sid}")
    meta = hub._read_json(meta_path)
    if meta.get("submission_id") != sid:
        raise ValueError(f"提交编号校验失败: {sid}")
    actual_sha = hub.digest(patch_path)
    if actual_sha != meta["patch_sha256"] or patch_path.stat().st_size != meta.get(
        "patch_bytes", patch_path.stat().st_size
    ):
        raise ValueError(f"提交补丁 SHA256/长度校验失败: {sid}（预期 {meta['patch_sha256']}，实际 {actual_sha}）")
    if meta.get("schema_version", 1) >= 2:
        if hub.workload_sha256(meta["workload"]) != meta["workload_sha256"]:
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
            for name in hub.SUBMISSION_DOCUMENTS:
                if not isinstance(meta.get(name), dict):
                    raise ValueError(f"提交 {name} 文档缺失: {sid}")
    evidence = meta.get("evidence_digests") or {}
    if "quick_screening" in evidence:
        if (meta.get("schema_version", 1) < 4 or meta["submission_kind"] != "pre_verify_patch"
                or meta["dev_result"] is not None):
            raise ValueError("Quick 预筛必须绑定轻量交接提交")
        hub._validate_quick_screening(evidence["quick_screening"], meta["workload"], evidence["files"], actual_sha)
    return meta, patch_path


def available_verification_path(submission_id, verify_id, run_id, hub_root=None):
    """Both the immutable record and the later L4 lookup must be unique per submission."""
    hub = _hub()
    base = Path(hub_root) if hub_root else hub.HUB
    sid = node.sanitize_id(submission_id, "submission_id")
    vid = node.sanitize_id(verify_id, "verify_id")
    path = base / "verifications" / f"{sid}__{vid}.json"
    if path.exists() or path.is_symlink():
        raise ValueError(f"验证记录已存在: {sid}__{vid}，复测请用 --run 指定新编号")
    # Imported records can have different verify_id and run_id. Attribution
    # looks up the latter, regardless of the filename or the verifier's node.
    for previous in hub.list_verifications(sid, hub_root=base):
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
    hub = _hub()
    base = hub.ensure_layout(hub_root)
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

    task = hub.get_task(submission["task_id"], base)
    wl = _plan_workload(hub, plan, submission["workload"].get("decode_steps"))
    if wl["blocks"] < hub.MIN_CONFIRM_BLOCKS:
        raise ValueError(f"正式复验需预先指定至少 {hub.MIN_CONFIRM_BLOCKS} 组 ABBA")
    hub.assert_workload_matches(task, wl, context="独立验证", formal=True)
    if hub.scenario(wl) != hub.scenario(submission["workload"]):
        raise ValueError("复验场景与提交不一致")

    path = hub.available_verification_path(sid, vid, run_id, base)
    author = hub._normalize_identity(submission["author"])
    verifier = hub._normalize_identity(verifier)
    independent = (verifier["node_id"] != author["node_id"]) or (
        verifier["agent_id"] != author["agent_id"]
    )
    env_info = plan.get("environment", {})
    runtime = env_info.get("runtime", {})
    record = {
        "schema_version": 4,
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
        "environment_sha256": hub.canonical_sha256(env_info),
        "workload": wl,
        "workload_sha256": hub.workload_sha256(wl),
        "verdict": result["verdict"],
        "primary": result.get("primary", plan["primary"]),
        **_result_metrics(result),
        "manifest_sha256": manifest_sha256,
        "result_sha256": result_sha256,
        "evidence_digests": evidence_digests,
        "attribution_verdict": attribution_verdict,
        "attribution_sha256": attribution_sha256,
        "acceptance_passed": None,
    }
    if attribution_verdict is not None and not attribution_sha256:
        raise ValueError("记录 L4 归因时必须提供 attribution_sha256")
    if result.get("stopped_at"):
        record["protocol"] = plan.get("protocol", "legacy")
    record.update(verification_execution(plan, record))
    hub.validate_verification_record(record, submission)
    hub.save(path, record)
    hub.refresh_existing_report(sid, base)
    return record


def attach_attribution(
    submission_id, run_id, attribution_verdict, attribution_sha256, hub_root=None, *, expected
):
    """Bind one L4 decision to the measured run, even when two machines reuse a run name."""
    hub = _hub()
    base = Path(hub_root) if hub_root else hub.HUB
    sub, _ = hub.load_submission(submission_id, base)
    matches = [(v, path) for v, path in hub._iter_json(base / "verifications")
               if v["submission_id"] == submission_id and v["run_id"] == run_id]
    if len(matches) != 1:
        raise ValueError("缺少唯一的复验记录，请同步后重试归因")
    data, path = matches[0]
    hub.validate_verification_record(data, sub)
    keys = ("patch_sha256", "manifest_sha256", "result_sha256", "verifier")
    if not attribution_sha256 or any(not expected.get(k) or expected[k] != data[k] for k in keys):
        raise ValueError("本机归因与复验记录的补丁、清单、结果或验证者不一致")
    if data.get("attribution_verdict") is not None:
        if (data["attribution_verdict"], data["attribution_sha256"]) != (attribution_verdict, attribution_sha256):
            raise ValueError("已绑定不同归因，拒绝覆盖")
    else:
        data.update(attribution_verdict=attribution_verdict, attribution_sha256=attribution_sha256,
                    attribution_updated_at=node.utc_now())
        hub._write_atomic(path, data)
    # Repeating the same operation can repair a report refresh interrupted after the write.
    hub.refresh_existing_report(submission_id, base)
    return [data]


def attach_serving_smoke(submission_id, verify_id, smoke, *, hub_root=None):
    """Attach a portable Serving Smoke summary to an existing verification record."""
    hub = _hub()
    base = Path(hub_root) if hub_root else hub.HUB
    sid = node.sanitize_id(submission_id, "submission_id")
    vid = node.sanitize_id(verify_id, "verify_id")
    sub, _ = hub.load_submission(sid, base)
    hub.validate_serving_smoke(smoke)
    if smoke.get("patch_sha256") != sub["patch_sha256"]:
        raise ValueError("Serving Smoke 补丁摘要与提交不一致")
    matches = [
        (v, path)
        for v, path in hub._iter_json(base / "verifications")
        if v["submission_id"] == sid and v["verify_id"] == vid
    ]
    if len(matches) != 1:
        raise ValueError(f"未找到唯一的复验记录: {sid}__{vid}")
    data, path = matches[0]
    hub.validate_verification_record(data, sub)
    existing = data.get("serving_smoke")
    if existing is not None:
        if existing != smoke:
            raise ValueError(f"复验记录 {vid} 已绑定不同的 Serving Smoke 结果，拒绝覆盖")
    else:
        data["serving_smoke"] = dict(smoke)
        data["serving_smoke_updated_at"] = node.utc_now()
        hub._write_atomic(path, data)
    hub.refresh_existing_report(sid, base)
    return data


def compare_task(task_id, hub_root=None):
    """Build a Mode B/C comparison leaderboard, verifying workload parity & full cryptographic bindings."""
    hub = _hub()
    base = Path(hub_root) if hub_root else hub.HUB
    task = hub.get_task(task_id, base)
    subs = [hub.load_submission(s["submission_id"], base)[0] for s in hub.list_submissions(task_id, base)]
    verifs = hub.list_verifications(task_id=task_id, hub_root=base)
    by_sub = {}
    for v in verifs:
        by_sub.setdefault(v["submission_id"], []).append(v)

    rows = []
    hw_tags = set()
    for sub in subs:
        sid = sub["submission_id"]
        sub_verifs = by_sub.get(sid, [])
        assessment = hub.evaluate_submission(sub, sub_verifs, task, hub_root=base)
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
                "dev_verdict": hub.development_verdict(sub.get("dev_result"), sub.get("evidence_digests")),
                "dev_primary_gain": (
                    sub["dev_result"]["gains"].get(primary)
                    if sub.get("dev_result") and isinstance(sub["dev_result"].get("gains"), dict)
                    else None
                ),
                "independent_verifications": len(indep),
                "stage": assessment["stage"],
                "verification_level": assessment["verification_level"],
                "failures": assessment["failures"],
                "instabilities": assessment["instabilities"],
                "independent_review_signals": len(assessment["signals"]),
                "independent_verified_faster": len(confirmed),
                "independent_failures": sum(hub._failed(v, action=sub.get("action")) for v in indep),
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


def _patch_scope(sub):
    return {k: sub[k] for k in ("base_commit", "host_commit", "patch_sha256")}


def record_counterexample(submission_id, note_id, *, hub_root=None):
    """Confirm an observed numerical failure without rewriting the original experiment."""
    hub = _hub()
    base = hub.ensure_layout(hub_root)
    sub, patch = hub.load_submission(submission_id, base)
    nid = node.sanitize_id(note_id, "note_id")
    note = hub._read_json(base / "notes" / f"{nid}.json")
    scope = hub._patch_scope(sub)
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
                  note_sha256=hub.canonical_sha256(note), run_id=note["run_id"])
    path = base / "counterexamples" / hub.canonical_sha256(scope) / f"{nid}.json"
    if path.exists():
        existing = hub._read_json(path)
        if any(existing.get(k) != v for k, v in record.items()):
            raise ValueError("反例绑定已改变，请使用新的笔记编号")
        return existing
    record.update(confirmed_by=node.identity(), confirmed_at=node.utc_now())
    hub._write_atomic(path, record)
    return record


def _counterexamples(sub, base):
    # A change of task, approach or submission ID must not clear the same patch's failure.
    hub = _hub()
    scope = hub._patch_scope(sub)
    folder = base / "counterexamples" / hub.canonical_sha256(scope)
    failures = []
    for record, path in hub._iter_json(folder):
        nid = node.sanitize_id(path.stem, "note_id")
        note = hub._read_json(base / "notes" / f"{nid}.json")
        if (hub._patch_scope(record) != scope or record["note_id"] != nid
                or record["note_sha256"] != hub.canonical_sha256(note)):
            raise ValueError(f"数值反例绑定校验失败 {nid}")
        failures.append(f"counterexample:{nid}")
    return failures
