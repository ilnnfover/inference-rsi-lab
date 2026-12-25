"""Aggregate local run evidence and shared contributions by recorded identity."""

import math
import re
import statistics
import sys
from collections import Counter
from pathlib import Path

from rsi_lab.core.evidence import assess_attribution, digest, positive, validate_files
from rsi_lab.hub.records import _failed, _normalize_identity, _read_json
from rsi_lab.runs import review_parent

_CODING_RECEIPTS_PROVIDER = None


def register_coding_receipts(provider) -> None:
    """Register the agent-layer receipt reader without introducing a hub -> agent dependency."""
    global _CODING_RECEIPTS_PROVIDER
    _CODING_RECEIPTS_PROVIDER = provider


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
    if not (run.parent / ".coding" / run.name).is_dir() or _CODING_RECEIPTS_PROVIDER is None:
        return
    parent = review_parent(run, plan)
    if parent:
        if base != run.parent / ".local-hubs" / parent / plan["environment"]["commit"]:
            return
    elif ".local-hubs" in base.parts:
        return
    for receipt in list(_CODING_RECEIPTS_PROVIDER(run)):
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


def build_profiles(snapshot, reviews, *, model, agent, runs_dir):
    base = snapshot.base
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
    for opp in snapshot.opportunities:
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
    for note in snapshot.notes:
        if note["kind"] == "decision" and isinstance(note.get("rsi"), dict) and note.get("author"):
            _count_review(note, bucket(note["author"])["self_improvement"], bucket)
        if note["kind"] == "dead_end":
            p = bucket(note.get("author"))
            p["solution_design"]["dead_ends_shared"] += 1

    # 2 & 3. Solution design & Code implementation across submissions + verifications + tasks
    for sub in snapshot.submissions:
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

        task = snapshot.tasks_by_id.get(sub["task_id"], {})
        indep = [
            v for v in snapshot.verifications_by_sub.get(sid, [])
            if v["patch_sha256"] == sub["patch_sha256"] and v["independent"]
        ]
        result = snapshot.assess(sub)
        if result["signals"]:
            dp["independent_review_signals"] += 1
        stage = result["stage"]
        for direction in _directions(sub, task):
            for role in (dp, ip):
                counts = role["by_direction"].setdefault(direction, {"effective": 0, "evaluated": 0})
                counts["evaluated"] += int(bool(indep) and stage in ("promote", "revise"))
                counts["effective"] += int(stage == "promote")
        if stage == "promote":
            dp["verified_faster"] += 1
        if stage == "promote" and task.get("promoted_submission") == sid:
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
    for rev in reviews:
        cp = bucket(rev.get("reviewer"))["code_review_and_verification"]
        cp["code_reviews_submitted"] += 1
        if rev.get("independent"):
            cp["independent_code_reviews"] += 1
        if rev.get("verdict") == "request_changes":
            cp["changes_requested"] += 1
        cp["findings_raised"] += len(rev.get("findings") or [])

    for v in snapshot.verifications:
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
