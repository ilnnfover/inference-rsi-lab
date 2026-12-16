"""Read-only, phase-specific references for profiler prompts."""

import json
import math
import re
from pathlib import Path

import catalog
import hub

LIMIT = 240
# Reserve 0..7 for the original phase, hotspot and file tie-breakers.
LINK, METHOD, OPERATOR = 24, 16, 8
INVALID = (OSError, ValueError, KeyError, TypeError, AttributeError)
SWITCH = re.compile(r"(?:qwen35|vllm_hust)_[a-z0-9_]+", re.I)
OP_NAMES = (
    ("GroupedMatmul", "Grouped-Matmul", "GMM"),
    ("FusedInferAttentionScore", "FIA"),
    ("hcom_allReduce_", "AllReduce", "All_Reduce"),
    ("MM-AllReduce", "mm_allreduce_fused", "npu_mm_all_reduce_base", "MatmulAllReduce"),
)


def _names(values):
    names = {v.strip().casefold().replace("-", "_") for v in values if isinstance(v, str) and v.strip()}
    names.update(re.sub(r"^(qwen35|vllm_hust)_", "", v) for v in list(names))
    return names


def _pattern(names, *, switches=False):
    variants = [re.escape(n).replace("_", "[-_]") for n in sorted(names, key=lambda n: (-len(n), n))]
    if variants:
        prefix = r"(?:qwen35_|vllm_hust_)?" if switches else ""
        return re.compile(r"(?<![a-z0-9_])" + prefix + "(?:" + "|".join(variants) + r")(?![a-z0-9_])", re.I)


def _context(plan, profile, base):
    """A capture plan usually contains only a task ID. Follow the link before ranking."""
    rows = [plan]
    tid = plan.get("task_id") or plan.get("linked_task_id")
    if tid:
        try:
            rows.append(hub.get_task(tid, base))
        except INVALID:
            pass
    oid = next((r["opportunity_id"] for r in rows if r.get("opportunity_id")), None)
    if oid:
        try:
            rows.append(hub.get_opportunity(oid, base))
        except INVALID:
            pass
    ids = _names([tid, oid])
    targets = {r["target"].removeprefix("vllm_ascend/") for r in rows if r.get("target")}
    names = _names(r.get(k) for r in rows for k in ("method", "flag", "operator_id"))
    for row in rows:
        names.update(_names(v for k in ("flags", "aliases") for v in row.get(k, [])))
        description = f"{row.get('title', '')} {row.get('hypothesis', '')} {' '.join(row.get('tags', []))}"
        names.update(_names(SWITCH.findall(description)))
    ops = _names(op for r in rows for op in r.get("ops", []))
    hot = _names(op.get("op_type") for rank in profile.get("ranks", {}).values()
                 for op in rank.get("top", [])[:5])
    groups = [_names(group) for group in OP_NAMES]
    if names or ops or hot:
        mapping = {}
        if (catalog.REGISTRY / "evidence.json").is_file():
            mapping = catalog.read("evidence").get("operator_mapping", {})
        for item in catalog.inventory():
            groups.append(_names([item["id"], item.get("method"), mapping.get(item["id"]), *item.get("flags", [])]))
    for aliases in groups:
        for terms in (names, ops, hot):
            if terms & aliases:
                terms.update(aliases)
    return ids, targets, names, ops, hot


def _text_match(text, patterns, phase, *, title="", tags=()):
    """Prefer a matching conclusion in the body over a title, tag or another phase."""
    whole = " ".join([title, text, *tags]).strip()
    other = "prefill" if phase == "decode" else "decode"
    for score, pattern in patterns:
        if not pattern or not pattern.search(whole):
            continue
        if len(whole) <= LIMIT and other not in whole.casefold():
            return score, whole
        # Delimit statements without splitting decimal values or shape strings.
        clauses = re.split(r"(?<=[。；！？\n])|(?<=[.;])(?=\s)", text)
        best = None
        for i, clause in enumerate(clauses):
            hit = pattern.search(clause)
            if not hit:
                continue
            lower = clause.casefold()
            if other in lower and phase not in lower:
                continue
            priority = (phase in lower, any(word in lower for word in
                                           ("within_noise", "review_signal", "verified_faster", "regression")))
            if best is None or priority > best[0]:
                best = priority, i, hit.start()
        if best:
            _, i, offset = best
            clause = clauses[i]
            if len(clause) > LIMIT:
                start = min(max(0, offset - LIMIT // 3), len(clause) - LIMIT)
                return score, clause[start:start + LIMIT].strip()
            # A short statement may introduce its result in the following sentence.
            if clause.endswith(("。", ".")) and i + 1 < len(clauses):
                following = clauses[i + 1]
                if len(clause + following) <= LIMIT and other not in following.casefold():
                    clause += following
            return score, clause.strip()
        if pattern.search(" ".join([title, *tags])) and not pattern.search(text):
            return score, whole[:LIMIT]
    return 0, whole[:LIMIT]


def _summary(sub, result, stage, workload, *, quick=False):
    primary = workload["primary"]
    parts = [stage, workload["phase"], f"batch={workload['batch']}", f"in={workload['input_len']}",
             f"out={workload['output_len']}"]
    if workload.get("decode_steps") is not None:
        parts.append(f"steps={workload['decode_steps']}")
    parts.append(primary)
    failed = False
    if quick:
        parts.extend([f"gain_vs_R0={result['gain_vs_R0']:+.2%}", f"noise_floor={result['noise_floor']:.2%}"])
    else:
        parts.append(result["verdict"])
        if result.get("attribution_verdict"):
            parts.append("L4=" + result["attribution_verdict"])
        if result.get("mismatches_count"):
            parts.append(f"mismatches={result['mismatches_count']}")
        if result.get("baseline_check_verdict") not in (None, "within_noise"):
            parts.append("baseline=" + result["baseline_check_verdict"])
        invalid = (result.get("mismatches_count") or result.get("baseline_check_verdict") not in (None, "within_noise")
                   or result.get("attribution_verdict") in ("not_activated", "correctness_failed"))
        failed = hub._failed(result) or bool(invalid)
        if not invalid and result["verdict"] in ("review_signal", "within_noise", "needs_retest", "regression"):
            for field, key in (("gain", "gains"), ("noise", "noise")):
                value = (result.get(key) or {}).get(primary)
                if type(value) in (float, int) and math.isfinite(value):
                    parts.append(f"{field}={value:.2%}")
    hardware = result.get("verifier", sub["author"]).get("hardware_tag")
    if hardware:
        parts.append(hardware)
    parts.extend([sub["flag"], "base=" + sub["base_commit"][:8], "host=" + sub["host_commit"][:8],
                  "patch=" + sub["patch_sha256"][:8]])
    return failed, " ".join(parts)[:LIMIT]


def _results(sub, task, base):
    """Rank failures above positive signals, and independent confirmation above screens."""
    sid = sub["submission_id"]
    wl = sub["workload"]
    failures = hub._counterexamples(sub, base)
    if failures:
        nid = failures[0].removeprefix("counterexample:")
        note = json.loads((base / "notes" / f"{nid}.json").read_text())
        text = f"{note['phase']} 数值反例 patch={sub['patch_sha256'][:8]} base={sub['base_commit'][:8]} {note['title']}"
        yield 5, note["created_at"], "notes/" + nid, text[:LIMIT]
        return
    dev = sub.get("dev_result")
    quick = sub["evidence_digests"].get("quick_screening")
    if quick:
        _, text = _summary(sub, quick, "Quick 预筛", wl, quick=True)
        yield 1, sub["submitted_at"], "submissions/" + sid, text
    elif sub["submission_kind"] == "verified_run" and dev and (dev.get("primary") == wl["primary"] or hub._failed(dev)):
        failed, text = _summary(sub, dev, "开发初筛", wl)
        yield 4 if failed else 2, sub["submitted_at"], "submissions/" + sid, text
    for path in (base / "verifications").glob(f"{sid}__*.json"):
        try:
            v = json.loads(path.read_text())
            if v.get("schema_version", 1) < 3 or path.stem != f"{sid}__{v['verify_id']}":
                continue
            hub.validate_verification_record(v, sub)
            actual = hub.assert_workload_matches(task, v["workload"], formal=True)
            if hub.scenario(actual) != hub.scenario(wl) or v["primary"] != wl["primary"]:
                continue
            stage = "自验"
            if v["independent"]:
                stage = "独立正式复验" if actual["blocks"] >= hub.MIN_CONFIRM_BLOCKS else "独立初筛"
            failed, text = _summary(sub, v, stage, actual)
            if failed or hub._measured(v, wl["primary"]):
                rank = 4 if failed else (3 if v["independent"] else 2)
                yield rank, v["verified_at"], "verifications/" + path.stem, text
        except INVALID:
            continue


def _measurements(phase, base, ids, names, ops):
    if not (ids or names or ops):
        return
    for path in (base / "submissions").glob("*/submission.json"):
        try:
            # Only hash patch files for plausible matches, especially across a large matrix.
            sub = json.loads(path.read_text())
            if sub.get("schema_version", 1) < 3 or sub["workload"]["phase"] != phase:
                continue
            task = hub.get_task(sub["task_id"], base)
            keys = _names([sub["method"], sub["flag"]])
            if ids & _names([sub["task_id"], task.get("opportunity_id")]):
                score = LINK
            elif names & keys:
                score = METHOD
            elif ops & keys:
                score = OPERATOR
            else:
                continue
            checked, _ = hub.load_submission(path.parent.name, base)
            if (checked != sub or sub["base_commit"] != task["baseline_commit"]
                    or sub["host_commit"] != task["host_commit"]):
                continue
            hub.assert_workload_matches(task, sub["workload"])
            result = max(_results(sub, task, base), default=None)
            if result:
                yield (score + 6, *result)
        except INVALID:  # Invalid or incomplete history must not prevent a new capture.
            continue


def references(plan, profile, hub_root, rules):
    phase = plan.get("phase")
    if not phase:
        return []
    base = Path(hub_root) if hub_root else hub.HUB
    ids, targets, names, ops, hot = _context(plan, profile, base)
    patterns = [(LINK, _pattern(ids)), (METHOD, _pattern(names, switches=True)),
                (OPERATOR, _pattern(ops)), (2, _pattern(hot))]
    matches = list(_measurements(phase, base, ids, names, ops | hot))
    for note in hub.list_notes(base, phase=phase):
        if "rsi" in note:
            continue
        score, excerpt = _text_match(note["body"], patterns, phase, title=note["title"], tags=note.get("tags", []))
        if ids & _names([note.get("task_id"), note.get("opportunity_id")]):
            score = LINK
        score += 4 * (note["target"].removeprefix("vllm_ascend/") in targets) + int(note["phase"] == phase)
        if score:
            matches.append((score, 0, note["created_at"], "notes/" + note["note_id"], excerpt))
    for path in rules.glob("*.md"):
        text = path.read_text()
        heading = text.partition("\n")[0].casefold()
        if any(other in heading and other != phase for other in ("decode", "prefill")):
            continue
        rule = text.split("复核建议（仅供诊断）")[-1].strip()
        score, excerpt = _text_match(rule, patterns, phase)
        score += int(phase in text.casefold())
        if score:
            matches.append((score, 0, "", "references/" + path.name, excerpt))
    selected = {}
    for *_, src, text in sorted(matches, reverse=True):
        selected.setdefault(src, text)
        if len(selected) == 3:
            break
    return [{"source": src, "excerpt": text} for src, text in selected.items()]
