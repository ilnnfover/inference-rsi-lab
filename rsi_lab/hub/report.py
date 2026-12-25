"""Self-contained, fully bound Agent Research Reports for every submission."""

from pathlib import Path

from rsi_lab import hub
from rsi_lab.core import node
from rsi_lab.hub.records import _read_json
from rsi_lab.hub import reports
from rsi_lab.hub.reports import (
    live_binding_sha256,
    render_markdown,
    report_binding_sha256,
)


def parse_patch_stats(patch_bytes):
    """Extract touched files and added/removed line counts from a git binary/unified diff."""
    text = patch_bytes.decode("utf-8", errors="replace")
    files = []
    added = 0
    removed = 0
    for line in text.splitlines():
        if line.startswith("diff --git "):
            parts = line.split()
            if len(parts) >= 4:
                b_path = parts[3].removeprefix("b/")
                if b_path not in files:
                    files.append(b_path)
        elif line.startswith("+") and not line.startswith("+++"):
            added += 1
        elif line.startswith("-") and not line.startswith("---"):
            removed += 1
    return {
        "files_changed": files,
        "files_count": len(files),
        "added_lines": added,
        "removed_lines": removed,
        "patch_bytes": len(patch_bytes),
        "is_empty": len(patch_bytes) == 0,
    }


def normalize_failed_attempts(items):
    """Normalize failed attempts from CLI strings or structured JSON entries."""
    out = []
    for raw in items or []:
        if isinstance(raw, str):
            text = raw.strip()
            if not text:
                continue
            if "->" in text:
                attempt, why = (part.strip() for part in text.split("->", 1))
            elif "=>" in text:
                attempt, why = (part.strip() for part in text.split("=>", 1))
            else:
                attempt, why = text, ""
            out.append({"attempt": attempt, "why_failed": why, "evidence": ""})
        elif isinstance(raw, dict):
            attempt = str(raw.get("attempt", "")).strip()
            why = str(raw.get("why_failed", raw.get("reason", ""))).strip()
            ev = str(raw.get("evidence", "")).strip()
            if not attempt:
                raise ValueError(f"failed_attempts 条目缺少 attempt: {raw}")
            out.append({"attempt": attempt, "why_failed": why, "evidence": ev})
        else:
            raise TypeError(f"无效 failed_attempts 条目类型: {type(raw).__name__}")
    return out


def extract_profile_context(run_dir):
    if not run_dir:
        return None
    run = Path(run_dir)
    if not run.is_dir():
        return None
    ctx = {}
    if (run / "plan.json").is_file():
        source = _read_json(run / "plan.json").get("profile_source")
        if source:
            ctx["profile_source"] = {k: source[k] for k in ("run", "inputs_sha256", "captured_at")}
    if (run / "profile.json").is_file():
        prof = _read_json(run / "profile.json")
        ctx["backend"] = prof.get("backend")
        ctx["top_operators"] = {
            r: [
                {
                    "op_type": op.get("op_type"),
                    "count": op.get("count"),
                    "total_time": op.get("total_time"),
                    "ratio": op.get("ratio"),
                }
                for op in info.get("top", [])[:5]
            ]
            for r, info in prof.get("ranks", {}).items()
        }
    if (run / "alignment.json").is_file():
        align = _read_json(run / "alignment.json")
        ctx["alignment_status"] = align.get("status")
        ctx["matched_steps"] = align.get("matched_steps")
        if align.get("groups"):
            g = align["groups"][0]
            ctx["step_summary"] = {
                "samples": g.get("samples"),
                "kv_range": g.get("kv_range"),
                "p50_us": g.get("p50_us"),
                "p95_us": g.get("p95_us"),
                "worst_us": g.get("worst_us"),
            }
    return ctx or None


def generate_report(
    submission,
    patch_path,
    *,
    run_dir=None,
    failed_attempts=None,
    design_notes="",
    takeaways="",
    limitations="",
    hub_root=None,
):
    """Create fully bound report.json and REPORT.md inside hub/submissions/<id>/."""
    base = Path(hub_root) if hub_root else hub.HUB
    sub_dir = Path(patch_path).parent
    task = hub.get_task(submission["task_id"], base)
    opp_id = task.get("opportunity_id")
    opp_summary = None
    if opp_id:
        opp_path = base / "opportunities" / f"{opp_id}.json"
        if opp_path.is_file():
            opp = _read_json(opp_path)
            opp_summary = {
                "opportunity_id": opp["opportunity_id"],
                "priority": opp["priority"],
                "expected_impact": opp.get("expected_impact", ""),
                "ops": opp.get("ops", []),
                "author": opp["author"].get("identity_key") or f"{opp['author']['node_id']}/{opp['author']['agent_id']}",
            }

    related_dead_ends = [
        {
            "note_id": n["note_id"],
            "title": n["title"],
            "body": n["body"],
            "author": n["author"].get("identity_key") or f"{n['author']['node_id']}/{n['author']['agent_id']}",
        }
        for n in hub.list_notes(base, kind="dead_end")
        if (n.get("task_id") and n["task_id"] == submission["task_id"])
        or (n.get("target") and submission["target"] in n["target"])
    ]

    norm_failed = normalize_failed_attempts(failed_attempts)
    diag = submission["diagnosis"]
    change = submission["change"]
    pstats = parse_patch_stats(Path(patch_path).read_bytes())
    sid = submission["submission_id"]
    verifs = reports.summarize_verifications(submission, hub.list_verifications(sid, hub_root=base))
    reviews = reports.summarize_reviews(submission, hub.list_reviews(sid, hub_root=base))
    contribs = submission.get("contributors") or {
        "opportunity_discovery": submission["author"],
        "solution_design": submission["author"],
        "code_implementation": submission["author"],
    }

    report = {
        "schema_version": 2,
        "submission_id": submission["submission_id"],
        "submission_kind": submission["submission_kind"],
        "task_id": submission["task_id"],
        "opportunity_id": opp_id,
        "mode": submission["mode"],
        "approach": submission["approach"],
        "author": submission["author"],
        "contributors": contribs,
        "submitted_at": submission["submitted_at"],
        "generated_at": node.utc_now(),
        "workload": submission["workload"],
        "why_optimize": {
            "observation": diag.get("observation", ""),
            "hypothesis": diag.get("hypothesis", ""),
            "falsifier": diag.get("falsifier", ""),
            "dedup_review": change.get("review", ""),
            "opportunity_summary": opp_summary,
            "profile_context": extract_profile_context(run_dir),
        },
        "how_implemented": {
            "target": submission["target"],
            "method": submission["method"],
            "flag": submission["flag"],
            "action": submission["action"],
            "change": change.get("change", ""),
            "design_notes": design_notes.strip(),
            "test": change.get("test", ""),
            "numerical_passed": change.get("numerical_passed"),
            "patch_stats": pstats,
        },
        "what_failed": {
            "author_attempts": norm_failed,
            "note": (
                "已记录上述失败尝试。"
                if norm_failed
                else "作者未记录额外失败尝试（首轮命中或复用已有实现）。"
            ),
            "related_dead_ends": related_dead_ends,
        },
        "developer_results": submission.get("dev_result"),
        "independent_verifications": verifs,
        "code_reviews": reviews,
        "takeaways": takeaways.strip(),
        "limitations": limitations.strip(),
        "integrity": {
            "base_commit": submission["base_commit"],
            "host_commit": submission["host_commit"],
            "patch_sha256": submission["patch_sha256"],
            "workload_sha256": submission["workload_sha256"],
            "submission_binding_sha256": submission["binding_sha256"],
            "evidence_digests": submission.get("evidence_digests"),
        },
        "acceptance_passed": None,
    }
    report["report_binding_sha256"] = report_binding_sha256(report)
    report["live_binding_sha256"] = live_binding_sha256(report)
    reports.write_report(sub_dir, report)
    return report


def refresh_report(submission_id, hub_root=None):
    """Refresh independent verifications & code reviews inside report.json and REPORT.md."""
    base = Path(hub_root) if hub_root else hub.HUB
    report = hub.refresh_existing_report(submission_id, base)
    if report is not None:
        return report
    sub, patch_path = hub.load_submission(submission_id, base)
    return generate_report(sub, patch_path, hub_root=base)


def verify_report(submission_id, hub_root=None):
    """Cryptographically audit report.json, REPORT.md, linked evidence bundle, verifications & reviews."""
    base = Path(hub_root) if hub_root else hub.HUB
    sub, patch_path = hub.load_submission(submission_id, base)
    sub_dir = patch_path.parent
    rpath = sub_dir / "report.json"
    md_path = sub_dir / "REPORT.md"
    if not rpath.is_file() or not md_path.is_file():
        raise ValueError(f"提交 {submission_id} 缺少完整研发报告（report.json / REPORT.md）")
    report = _read_json(rpath)
    if report.get("report_binding_sha256") != report_binding_sha256(report):
        raise ValueError(f"研发报告 {submission_id} 绑定签名校验失败（疑似报告正文或元信息被篡改）")
    if report.get("schema_version", 1) >= 2 and report.get("live_binding_sha256") != live_binding_sha256(report):
        raise ValueError(f"研发报告 {submission_id} 的验证/审查实时绑定签名校验失败")
    integ = report["integrity"]
    if (
        integ["patch_sha256"] != sub["patch_sha256"]
        or integ["workload_sha256"] != sub["workload_sha256"]
        or integ["submission_binding_sha256"] != sub["binding_sha256"]
        or integ["base_commit"] != sub["base_commit"]
        or integ["host_commit"] != sub["host_commit"]
        or report.get("author") != sub.get("author")
        or report.get("contributors") != sub.get("contributors")
        or report.get("acceptance_passed") is not None
    ):
        raise ValueError(f"研发报告 {submission_id} 与 submission.json / candidate.patch 不一致")
    verifications = hub.list_verifications(submission_id, hub_root=base)
    expected_verifs = reports.summarize_verifications(sub, verifications)
    if report.get("independent_verifications") != expected_verifs:
        raise ValueError(
            f"研发报告 {submission_id} 的独立验证列表已过期或不一致，请运行 `python lab.py report refresh {submission_id}`"
        )
    reviews = hub.list_reviews(submission_id, hub_root=base)
    expected_reviews = reports.summarize_reviews(sub, reviews)
    if report.get("code_reviews", []) != expected_reviews:
        raise ValueError(
            f"研发报告 {submission_id} 的代码审查列表已过期或不一致，请运行 `python lab.py report refresh {submission_id}`"
        )
    if md_path.read_text() != render_markdown(report):
        raise ValueError(f"研发报告 {submission_id} 的 REPORT.md 与 report.json 不一致（疑似手工改写）")
    return {
        "submission_id": submission_id,
        "valid": True,
        "report_binding_sha256": report["report_binding_sha256"],
        "live_binding_sha256": report.get("live_binding_sha256"),
        "independent_verifications": len(expected_verifs),
        "code_reviews": len(expected_reviews),
        "failed_attempts_recorded": len(report["what_failed"]["author_attempts"]),
    }


def list_reports(hub_root=None, *, task_id=None, phase=None, verdict=None):
    base = Path(hub_root) if hub_root else hub.HUB
    return reports.list_reports(base, task_id=task_id, phase=phase, verdict=verdict)
