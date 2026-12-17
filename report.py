"""Self-contained, fully bound Agent Research Reports for every submission."""

import json
from pathlib import Path

import hub
import node


def _read_json(path):
    return json.loads(path.read_text())


def _write_atomic_text(path, text):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(text)
    tmp.replace(path)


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


def report_binding_sha256(report):
    """Cryptographically bind ALL author-time report fields (zero unbound critical metadata)."""
    payload = {
        "schema_version": report["schema_version"],
        "submission_id": report["submission_id"],
        "submission_kind": report["submission_kind"],
        "task_id": report["task_id"],
        "opportunity_id": report["opportunity_id"],
        "mode": report["mode"],
        "approach": report["approach"],
        "author": report["author"],
        "contributors": report["contributors"],
        "submitted_at": report["submitted_at"],
        "workload": report["workload"],
        "why_optimize": report["why_optimize"],
        "how_implemented": report["how_implemented"],
        "what_failed": report["what_failed"],
        "developer_results": report["developer_results"],
        "takeaways": report["takeaways"],
        "limitations": report["limitations"],
        "integrity": report["integrity"],
        "acceptance_passed": report["acceptance_passed"],
    }
    return hub.canonical_sha256(payload)


def live_binding_sha256(report):
    """Cryptographically bind refreshed post-submission verifications and code reviews."""
    payload = {
        "submission_id": report["submission_id"],
        "report_binding_sha256": report["report_binding_sha256"],
        "independent_verifications": report["independent_verifications"],
        "code_reviews": report["code_reviews"],
    }
    return hub.canonical_sha256(payload)


def _summarize_verifications(submission, hub_root):
    verifs = []
    for v in hub.list_verifications(submission_id=submission["submission_id"], hub_root=hub_root):
        hub.validate_verification_record(v, submission)
        primary = submission["workload"]["primary"]
        ver_ident = v["verifier"]
        verifs.append(
            {
                "verify_id": v["verify_id"],
                "verifier": f"{ver_ident['node_id']}/{ver_ident['agent_id']}",
                "verifier_identity": ver_ident.get("identity_key") or f"{ver_ident['node_id']}/{ver_ident['agent_id']}",
                "independent": v["independent"],
                "hardware_tag": v.get("hardware_tag", ""),
                "verified_at": v.get("verified_at", ""),
                "verdict": v["verdict"],
                "primary": primary,
                "primary_gain": (v.get("gains") or {}).get(primary),
                "gains": v.get("gains"),
                "baseline_check_verdict": v.get("baseline_check_verdict"),
                "sign_test_p": v.get("sign_test_p"),
                "mismatches_count": v.get("mismatches_count"),
                "attribution_verdict": v.get("attribution_verdict"),
                "manifest_sha256": v.get("manifest_sha256"),
                "binding_sha256": v.get("binding_sha256"),
            }
        )
    return verifs


def _summarize_reviews(submission, hub_root):
    out = []
    for r in hub.list_reviews(submission_id=submission["submission_id"], hub_root=hub_root):
        hub.validate_review_record(r, submission)
        rev = r["reviewer"]
        out.append(
            {
                "review_id": r["review_id"],
                "reviewer": f"{rev['node_id']}/{rev['agent_id']}",
                "reviewer_identity": rev.get("identity_key") or f"{rev['node_id']}/{rev['agent_id']}",
                "independent": r["independent"],
                "reviewed_at": r["reviewed_at"],
                "verdict": r["verdict"],
                "correctness_risk": r["correctness_risk"],
                "guard_check": r["guard_check"],
                "summary": r["summary"],
                "findings": r["findings"],
                "review_binding_sha256": r["review_binding_sha256"],
            }
        )
    return out


def _fmt_pct(val):
    if val is None:
        return "N/A"
    return f"{val * 100:+.2f}%"


def _fmt_ident(ident):
    if not ident:
        return "N/A"
    key = ident.get("identity_key") or f"{ident.get('node_id')}/{ident.get('agent_id')}"
    return f"`{key}` (`{ident.get('node_id')}/{ident.get('agent_id')}`)"


def render_markdown(report):
    """Render a self-contained, readable Markdown report from report.json."""
    why = report["why_optimize"]
    how = report["how_implemented"]
    failed = report["what_failed"]
    dev = report["developer_results"]
    evidence = report["integrity"].get("evidence_digests") or {}
    quick = evidence.get("quick_screening")
    verdict = hub.development_verdict(dev, evidence)
    label = {"quick_screen": "quick_screen (已预筛，未做开发 ABBA)",
             "pre_verify": "pre_verify (未本地计时)"}.get(verdict, verdict)
    verifs = report["independent_verifications"]
    reviews = report.get("code_reviews", [])
    integ = report["integrity"]
    wl = report["workload"]
    author = report["author"]
    contribs = report["contributors"]

    lines = [
        f"# Agent Research Report: `{report['submission_id']}`",
        "",
        (
            f"> 任务 `{report['task_id']}`（模式 `{report['mode']}`） · 思路 `{report['approach']}` · "
            f"提交者 `{author.get('identity_key') or author['agent_id']}` · 提交时间 `{report['submitted_at']}`"
        ),
        "",
        "| 字段 | 值 |",
        "|---|---|",
        f"| Submission ID | `{report['submission_id']}` (`{report['submission_kind']}`) |",
        f"| Task / Opportunity | `{report['task_id']}` / `{report['opportunity_id'] or 'N/A'}` |",
        f"| Target / Method | `vllm_ascend/{how['target']}` / `{how['method']}` |",
        f"| Flag / Action | `{how['flag']}` (`{how['action']}`) |",
        f"| Phase / Primary | `{wl['phase']}` / `{wl['primary']}` |",
        (
            f"| Workload | batch={wl['batch']}, in={wl['input_len']}, out={wl['output_len']}, "
            f"decode_steps={wl.get('decode_steps')}, rounds={wl['rounds']}, blocks={wl['blocks']} |"
        ),
        f"| Baseline / Host | `{integ['base_commit'][:12]}` / `{integ['host_commit'][:12]}` |",
        f"| Dev Verdict | `{label}` |",
        f"| Independent Verifications | {sum(1 for v in verifs if v['independent'])} 条独立复验（共 {len(verifs)} 条） |",
        f"| Code Reviews | {len(reviews)} 条代码审查 |",
        "",
        "## 0. 分阶段贡献者（真实模型身份）",
        "",
        "| 研发阶段 | 贡献者身份（provider/model@harness） |",
        "|---|---|",
        f"| 机会发现（Opportunity Discovery） | {_fmt_ident(contribs.get('opportunity_discovery'))} |",
        f"| 方案设计（Solution Design） | {_fmt_ident(contribs.get('solution_design'))} |",
        f"| 代码实现（Code Implementation） | {_fmt_ident(contribs.get('code_implementation'))} |",
        "",
        "## 1. 为什么优化（Motivation & Profiling Evidence）",
        "",
        f"- **瓶颈观测（Observation）**：{why['observation']}",
        f"- **可证伪假设（Hypothesis）**：{why['hypothesis']}",
        f"- **否证条件（Falsifier）**：{why['falsifier']}",
    ]
    if why.get("opportunity_summary"):
        opp = why["opportunity_summary"]
        lines.append(
            f"- **来源优化机会**：`{opp['opportunity_id']}`（优先级 `{opp['priority']}`，预期收益：{opp.get('expected_impact') or '待测'}）"
        )
    if why.get("dedup_review"):
        lines.append(f"- **查重与路径差异**：{why['dedup_review']}")
    if why.get("profile_context"):
        pctx = why["profile_context"]
        if source := pctx.get("profile_source"):
            lines.append(f"- 复用原始采集 `{source['run']}`（{source['captured_at']}），不计为新的独立样本。")
        step = pctx.get("step_summary")
        if step:
            lines.append(
                f"- **基线逻辑步摘要**：status=`{pctx.get('alignment_status')}`, samples={step.get('samples')}, "
                f"kv_range={step.get('kv_range')}, P50={step.get('p50_us')} us, P95={step.get('p95_us')} us"
            )
        tops = pctx.get("top_operators") or {}
        for rank_id, op_list in sorted(tops.items()):
            summary = ", ".join(f"{o['op_type']}({o.get('ratio')}%)" for o in op_list[:3])
            lines.append(f"- **Rank {rank_id} Top 算子**：{summary}")

    pstats = how["patch_stats"]
    lines.extend(
        [
            "",
            "## 2. 如何实现（Implementation & Numerical Tests）",
            "",
            f"- **改动说明**：{how['change']}",
            f"- **开关与默认状态**：`{how['flag']}`（默认关闭，关闭路径保持基线行为）",
        ]
    )
    if how.get("design_notes"):
        lines.append(f"- **设计权衡与守卫**：{how['design_notes']}")
    lines.append(
        f"- **补丁规模**：{pstats['files_count']} 个文件，+{pstats['added_lines']} / -{pstats['removed_lines']} 行，"
        f"{pstats['patch_bytes']} bytes（SHA256 `{integ['patch_sha256'][:16]}`）"
    )
    if pstats["files_changed"]:
        lines.append("- **涉及文件**：" + ", ".join(f"`{f}`" for f in pstats["files_changed"]))
    lines.append(f"- **数值与边界测试（numerical_passed={how['numerical_passed']}）**：{how['test']}")

    lines.extend(["", "## 3. 失败过什么（Failed Attempts & Dead Ends）", ""])
    if failed["author_attempts"]:
        for idx, item in enumerate(failed["author_attempts"], 1):
            why_txt = f" → **失败原因**：{item['why_failed']}" if item.get("why_failed") else ""
            ev_txt = f"（证据：`{item['evidence']}`）" if item.get("evidence") else ""
            lines.append(f"{idx}. **尝试**：{item['attempt']}{why_txt}{ev_txt}")
    else:
        lines.append(f"- {failed['note']}")
    if failed["related_dead_ends"]:
        lines.append("")
        lines.append("**关联共享死胡同（hub/notes）**：")
        for de in failed["related_dead_ends"]:
            lines.append(f"- `{de['note_id']}`（{de['author']}）：**{de['title']}** — {de['body']}")

    lines.extend(["", "## 4. 实验结果与代码审查（Results, Verifications & Reviews）", ""])
    if dev:
        primary = dev.get("primary") or wl["primary"]
        p_gain = (dev.get("gains") or {}).get(primary)
        lines.extend(
            [
                "### 4.1 开发者本机验证结果",
                "",
                "| 指标 | 结果 |",
                "|---|---|",
                f"| Verdict | `{dev['verdict']}` |",
                f"| 主指标 `{primary}` 增益 | `{_fmt_pct(p_gain)}` |",
                f"| Baseline Check (OFF vs Unpatched) | `{dev.get('baseline_check_verdict')}` |",
                f"| Sign-Test p | `{dev.get('sign_test_p')}` |",
                f"| Token 不一致数 | `{dev.get('mismatches_count')}/{dev.get('requests')}` |",
                f"| 全部指标增益 | `{json.dumps(dev.get('gains'), ensure_ascii=False)}` |",
                f"| A/A 噪声带 | `{json.dumps(dev.get('noise'), ensure_ascii=False)}` |",
                f"| 逐组 ABBA 增益 | `{json.dumps(dev.get('block_gains'), ensure_ascii=False)}` |",
            ]
        )
    elif quick:
        if "mean_e2e" in quick:
            latency = quick["mean_e2e"]
            threshold = f"，预设门槛 > {_fmt_pct(latency['min_gain'])}" if "min_gain" in latency else ""
            lines.append(f"- 原场景进程内平均整请求耗时从 {latency['r0_s'] * 1000:.2f} ms "
                         f"变为 {latency['b1_s'] * 1000:.2f} ms，降幅 {_fmt_pct(latency['gain'])}{threshold}。")
        lines.append(f"- Quick 预筛 `{quick['trial']}` 覆盖 {quick['cases']} 个场景，原场景 "
                     f"`{quick['primary']}` 相对 R0 增益 {_fmt_pct(quick['gain_vs_R0'])}，"
                     f"噪声下限 {_fmt_pct(quick['noise_floor'])}。已跳过开发 ABBA，收益以独立复验为准。")
        if "compact_graphs" in quick:
            lines.append(f"- 预筛使用精简图捕获，共 {len(quick['compact_graphs'])} 档。正式复验使用默认图档位。")
    else:
        lines.append("- 本提交为 `--pre-verify` 模式 C 代码交接，尚未运行本机计时，等待独立验证。")

    lines.extend(["", "### 4.2 独立验证记录（Mode C / 跨机复验）", ""])
    if verifs:
        lines.extend(
            [
                "| Verify ID | 验证者身份 | 独立 | 硬件 | Verdict | 主指标增益 | p 值 | L4 归因 |",
                "|---|---|---|---|---|---|---|---|",
            ]
        )
        for v in verifs:
            lines.append(
                f"| `{v['verify_id']}` | `{v['verifier_identity']}` | `{v['independent']}` | "
                f"`{v['hardware_tag'] or '-'}` | `{v['verdict']}` | `{_fmt_pct(v['primary_gain'])}` | "
                f"`{v['sign_test_p']}` | `{v['attribution_verdict'] or 'unverified'}` |"
            )
    else:
        lines.append("- 暂无独立验证记录。其他服务器可执行下方命令直接复验。")

    lines.extend(["", "### 4.3 代码审查记录（Code Reviews）", ""])
    if reviews:
        lines.extend(
            [
                "| Review ID | 审查者身份 | 独立 | 结论 | 风险 | 守卫 | 摘要 |",
                "|---|---|---|---|---|---|---|",
            ]
        )
        for r in reviews:
            lines.append(
                f"| `{r['review_id']}` | `{r['reviewer_identity']}` | `{r['independent']}` | "
                f"`{r['verdict']}` | `{r['correctness_risk']}` | `{r['guard_check']}` | {r['summary']} |"
            )
    else:
        lines.append("- 暂无独立代码审查记录，可通过 `python lab.py review add` 提交。")

    if report.get("takeaways") or report.get("limitations"):
        lines.extend(["", "## 5. 可迁移经验与局限（Takeaways & Limitations）", ""])
        if report.get("takeaways"):
            lines.append(f"- **可迁移经验**：{report['takeaways']}")
        if report.get("limitations"):
            lines.append(f"- **已知局限与未覆盖边界**：{report['limitations']}")

    lines.extend(
        [
            "",
            "## 6. 复现与完整性核验（Reproducibility & Integrity）",
            "",
            "```bash",
            f"python lab.py profile <your_run_id> --task {report['task_id']} --use-task-workload --devices 0,1",
            f"python lab.py verify-submission {report['submission_id']} --devices 0,1",
            f"python lab.py report verify {report['submission_id']}",
            "```",
            "",
            f"- `patch_sha256`: `{integ['patch_sha256']}`",
            f"- `workload_sha256`: `{integ['workload_sha256']}`",
            f"- `submission_binding_sha256`: `{integ['submission_binding_sha256']}`",
            f"- `report_binding_sha256`: `{report['report_binding_sha256']}`",
            f"- `live_binding_sha256`: `{report['live_binding_sha256']}`",
            "",
            "> **适用边界**：本报告仅覆盖进程内诊断负载（`acceptance_passed: null`，开关默认关闭），不替代正式服务五数据集/长窗口/算力/成本验收。",
            "",
        ]
    )
    return "\n".join(lines)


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
    verifs = _summarize_verifications(submission, base)
    reviews = _summarize_reviews(submission, base)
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
    _write_atomic_text(
        sub_dir / "report.json",
        json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
    )
    _write_atomic_text(sub_dir / "REPORT.md", render_markdown(report))
    return report


def refresh_report(submission_id, hub_root=None):
    """Refresh independent verifications & code reviews inside report.json and REPORT.md."""
    base = Path(hub_root) if hub_root else hub.HUB
    sub, patch_path = hub.load_submission(submission_id, base)
    sub_dir = patch_path.parent
    rpath = sub_dir / "report.json"
    if not rpath.is_file():
        return generate_report(sub, patch_path, hub_root=base)
    report = _read_json(rpath)
    if report.get("report_binding_sha256") != report_binding_sha256(report):
        raise ValueError(f"研发报告 {submission_id} 的作者核心签名校验失败，拒绝刷新")
    report["independent_verifications"] = _summarize_verifications(sub, base)
    report["code_reviews"] = _summarize_reviews(sub, base)
    report["live_binding_sha256"] = live_binding_sha256(report)
    report["refreshed_at"] = node.utc_now()
    _write_atomic_text(
        rpath,
        json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
    )
    _write_atomic_text(sub_dir / "REPORT.md", render_markdown(report))
    return report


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
    expected_verifs = _summarize_verifications(sub, base)
    if report.get("independent_verifications") != expected_verifs:
        raise ValueError(
            f"研发报告 {submission_id} 的独立验证列表已过期或不一致，请运行 `python lab.py report refresh {submission_id}`"
        )
    expected_reviews = _summarize_reviews(sub, base)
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
    root = base / "submissions"
    if not root.is_dir():
        return []
    out = []
    for sub_dir in sorted(root.iterdir()):
        rpath = sub_dir / "report.json"
        if not sub_dir.is_dir() or not rpath.is_file():
            continue
        r = _read_json(rpath)
        if task_id and r["task_id"] != task_id:
            continue
        if phase and r["workload"]["phase"] != phase:
            continue
        dev_verdict = hub.development_verdict(r.get("developer_results"), r["integrity"].get("evidence_digests"))
        indep_verdicts = [v["verdict"] for v in r.get("independent_verifications", []) if v.get("independent")]
        if verdict and verdict != dev_verdict and verdict not in indep_verdicts:
            continue
        out.append(
            {
                "submission_id": r["submission_id"],
                "task_id": r["task_id"],
                "opportunity_id": r.get("opportunity_id"),
                "approach": r["approach"],
                "phase": r["workload"]["phase"],
                "target": r["how_implemented"]["target"],
                "flag": r["how_implemented"]["flag"],
                "author": r["author"].get("identity_key") or f"{r['author']['node_id']}/{r['author']['agent_id']}",
                "contributors": {
                    k: (v.get("identity_key") if isinstance(v, dict) else None)
                    for k, v in (r.get("contributors") or {}).items()
                },
                "dev_verdict": dev_verdict,
                "independent_verifications": len(indep_verdicts),
                "code_reviews": len(r.get("code_reviews", [])),
                "failed_attempts_count": len(r["what_failed"]["author_attempts"]),
                "takeaways": r.get("takeaways", ""),
                "report_md": f"hub/submissions/{r['submission_id']}/REPORT.md",
            }
        )
    return out
