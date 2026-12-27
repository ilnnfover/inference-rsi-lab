"""Read-only, phase-specific references for profiler and coding prompts."""

import json
import math
import re
from pathlib import Path

from rsi_lab import hub
from rsi_lab.agent import experience
from rsi_lab.core import catalog, experiment_scope

LIMIT = 240
# Reserve 0..7 for the original phase, hotspot and file tie-breakers.
LINK, METHOD, OPERATOR = 24, 16, 8
COUNTEREXAMPLE, INDEPENDENT = 5, 3
INVALID = experience.INVALID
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
    author_hw = sub["author"].get("hardware_tag")
    failures = hub._counterexamples(sub, base)
    if failures:
        nid = failures[0].removeprefix("counterexample:")
        note = json.loads((base / "notes" / f"{nid}.json").read_text())
        text = f"{note['phase']} 数值反例 patch={sub['patch_sha256'][:8]} base={sub['base_commit'][:8]} {note['title']}"
        yield author_hw, note, COUNTEREXAMPLE, note["created_at"], False, "notes/" + nid, text[:LIMIT]
        return
    dev = sub.get("dev_result")
    quick = sub["evidence_digests"].get("quick_screening")
    if quick:
        _, text = _summary(sub, quick, "Quick 预筛", wl, quick=True)
        yield author_hw, None, 1, sub["submitted_at"], False, "submissions/" + sid, text
    elif sub["submission_kind"] == "verified_run" and dev and (dev.get("primary") == wl["primary"] or hub._failed(dev)):
        failed, text = _summary(sub, dev, "开发初筛", wl)
        yield author_hw, None, 4 if failed else 2, sub["submitted_at"], False, "submissions/" + sid, text
    for name, v in verifications(sub, task, base):
        stage = "自验"
        if v["independent"]:
            stage = "独立正式复验" if v["workload"]["blocks"] >= hub.MIN_CONFIRM_BLOCKS else "独立初筛"
        failed, text = _summary(sub, v, stage, v["workload"])
        if failed or hub._measured(v, wl["primary"]):
            rank = 4 if failed else (INDEPENDENT if v["independent"] else 2)
            yield (v["verifier"].get("hardware_tag"), v, rank, v["verified_at"],
                   bool(v.get("attribution_verdict")), "verifications/" + name, text)


def verifications(sub, task, base):
    """Share record, candidate and formal workload checks with the decision report."""
    sid, wl = sub["submission_id"], sub["workload"]
    for path in (base / "verifications").glob(f"{sid}__*.json"):
        try:
            v = json.loads(path.read_text())
            if v.get("schema_version", 1) < 3 or path.stem != f"{sid}__{v['verify_id']}":
                continue
            hub.validate_verification_record(v, sub)
            actual = hub.assert_workload_matches(task, v["workload"], formal=True)
            if hub.scenario(actual) != hub.scenario(wl) or v["primary"] != wl["primary"]:
                continue
            yield path.stem, v
        except INVALID:
            continue


def _score(plan, item, context):
    ids, targets, names, ops, hot = context
    keys = _names([item.get("method"), item.get("flag")])
    wl = item["workload"]
    env = plan.get("environment", {})
    model = experience.model_key(plan)
    if model and item.get("model_config_sha256") and model != item["model_config_sha256"]:
        return 0
    hardware = plan.get("node", {}).get("hardware_tag")
    same_machine = hardware and hardware == item.get("hardware_tag")
    same_base = (env.get("commit") == item["base_commit"] and env.get("host_commit") == item["host_commit"])
    fields = ("batch", "input_len", "output_len", "decode_steps", "primary")
    same_case = all(wl.get(k) == plan.get(k) for k in fields)
    if ids & _names([item.get("task_id"), item.get("opportunity_id")]):
        score = LINK
    elif names & keys:
        score = METHOD
    elif ((ops | hot) & keys
          or (item.get("target", "").removeprefix("vllm_ascend/") in targets and not names)
          or (not (ids or names or targets or ops) and same_case and same_machine and same_base)):
        # Older Hub submissions have no model fingerprint. Only fall back on
        # a fully identified problem, never just "decode" or a batch size.
        score = OPERATOR
    elif ops & _names(item.get("hot_ops", [])) or len(hot & _names(item.get("hot_ops", []))) >= 2:
        score = 2
    else:
        return 0
    return score + int(same_case) * 2 + int(bool(same_machine)) + int(same_base)


def _key(item, group=""):
    # Keep the strongest result for a build only within one measured execution.
    return (item["base_commit"], item["host_commit"], item["patch_sha256"], item["flag"],
            item.get("hardware_tag"), hub.canonical_sha256(item["workload"]), group)


def _conditions(plan, prior, text):
    if not prior:
        return "", ("工况未知 " + text)[:LIMIT]
    experiment_scope.validate(prior)
    comparison = experiment_scope.compare(experiment_scope.scope(plan), prior)
    cards = "/".join(prior.get("physical") or [])
    group = ""
    if all(prior.get(k) for k in experiment_scope.R0_FIELDS):
        group = hub.canonical_sha256({k: prior[k] for k in experiment_scope.R0_FIELDS})
    label = "同工况" if comparison["matched"] else "工况未知"
    if comparison["differences"]:
        label = "异工况"
    difference = ",".join(comparison["differences"])
    missing = "缺证" if comparison["missing"] else ""
    return group, " ".join(filter(None, (label, cards, difference, missing, text)))[:LIMIT]


def _pairable(plan, sub, hardware, record, rank, current_run):
    """Check the actual note or verification, never a title or a shared switch alone."""
    if not record or not record.get("run_id") or not hardware:
        return False
    if current_run and current_run in (sub.get("source_run"), record["run_id"]):
        return False
    target = (plan.get("target") or "").removeprefix("vllm_ascend/")
    family = _family(plan.get("flag"))
    env = plan.get("environment", {})
    if (not target or target != (sub.get("target") or "").removeprefix("vllm_ascend/")
            or not family or family != _family(sub["flag"])
            or hardware != plan.get("node", {}).get("hardware_tag")
            or not env.get("commit") or env["commit"] != sub["base_commit"]
            or not env.get("host_commit") or env["host_commit"] != sub["host_commit"]):
        return False
    if rank == COUNTEREXAMPLE:
        return (record["phase"] == plan["phase"]
                and (record.get("author") or {}).get("hardware_tag") == hardware
                and (record.get("target") or "").removeprefix("vllm_ascend/") == target)
    return (rank == INDEPENDENT and record.get("attribution_verdict") == "verified_faster"
            and record.get("hardware_tag") == hardware and hub.confirmation_signal(record))


def _measurements(plan, base, context, *, design=False, current_run=None, manifests):
    phase = plan["phase"]
    runs = experience.observation_store(base)
    for path in (base / "submissions").glob("*/submission.json"):
        try:
            sub = json.loads(path.read_text())
            if sub.get("schema_version", 1) < 3 or sub["workload"]["phase"] != phase:
                continue
            task = hub.get_task(sub["task_id"], base)
            checked, _ = hub.load_submission(path.parent.name, base)
            if (checked != sub or sub["base_commit"] != task["baseline_commit"]
                    or sub["host_commit"] != task["host_commit"]):
                continue
            hub.assert_workload_matches(task, sub["workload"])
            # A replica can verify on different hardware. Score and group each
            # measurement before choosing the strongest evidence for a build.
            item = dict(sub, opportunity_id=task.get("opportunity_id"), workload=hub.scenario(sub["workload"]))
            for hardware, record, *result in _results(sub, task, base):
                item["hardware_tag"] = hardware
                score = _score(plan, item, context)
                if score and isinstance(result[1], str):
                    scoped = design and _pairable(plan, sub, hardware, record, result[0], current_run)
                    group = ""
                    if record and result[0] != COUNTEREXAMPLE:
                        try:
                            prior = hub.verification_scope(record, base, runs_dir=runs)
                            group, result[4] = _conditions(plan, prior, result[4])
                        except INVALID:
                            continue
                        # Unknown cards do not establish that two observations share a group.
                        group = group or record["manifest_sha256"]
                        manifests.add(record["manifest_sha256"])
                    yield (score + 6, *result, _key(item, group), _family(item["flag"]), scoped)
        except INVALID:  # Invalid or incomplete history must not prevent a new capture.
            continue


def _observations(plan, base, context, current_run, manifests=()):
    for key, row in experience.observations(base, plan["phase"]):
        try:
            if current_run and row["run"] == current_run:
                continue
            score = _score(plan, row, context)
            if not score:
                continue
            wl = row["workload"]
            case = f"{wl['phase']} batch={wl['batch']} in={wl['input_len']} out={wl['output_len']}"
            rank = 0
            if row["stage"] == "failure":
                text = f"执行失败 {case} {row['operation']} {row['verdict']}，无性能结论"
            elif row["stage"] == "quick":
                text = f"Quick 预筛 {case} {wl['primary']} {row['verdict']} {row['recommendation']}"
                if row["verdict"] == "screen" and row["gain_vs_R0"] is not None:
                    text += f" gain_vs_R0={row['gain_vs_R0']:+.2%}"
                elif row["mismatches_count"]:
                    rank = 4
                    text += f" mismatches={row['mismatches_count']}"
            elif row["stage"] == "measurement":
                if row["evidence_sha256"] in manifests:
                    continue
                sub = dict(row, author={"hardware_tag": row["hardware_tag"]})
                failed, text = _summary(sub, row, "本机测量", wl)
                rank = 4 if failed else 2
            else:
                continue
            if row["stage"] != "measurement":
                text += f" {row['hardware_tag']} {row['flag']} {row['target']}"
            if row.get("operator_replay_gain_by_rows"):
                gains = row["operator_replay_gain_by_rows"].values()
                text += f" 算子回放 {min(gains):+.2%} 至 {max(gains):+.2%}（仅局部）"
            elif isinstance(row.get("operator_replay_summary"), dict):
                summary = row["operator_replay_summary"]
                if summary.get("schema_version") == 1:
                    gains = [
                        c["median_gain"]
                        for c in (summary.get("cases") or {}).values()
                        if isinstance(c, dict) and c.get("median_gain") is not None
                    ]
                    label = f"{summary.get('adapter_id', 'unknown')}:{summary.get('policy_status', 'unknown')}"
                    if gains:
                        text += f" 算子实验[{label}] {min(gains):+.2%} 至 {max(gains):+.2%}（仅局部）"
                    else:
                        text += f" 算子实验[{label}]（仅局部）"
            group = ""
            if row.get("applies_when"):
                group, text = _conditions(plan, row["applies_when"], text)
            if row["stage"] == "measurement" and not group:
                group = row["evidence_sha256"]
            identity = ("failure", key) if row["stage"] == "failure" else _key(row, group)
            yield (score + 5, rank, row["recorded_at"], bool(row.get("attribution_verdict")),
                   "experience/" + key, text[:LIMIT], identity, _family(row["flag"]), False)
        except INVALID:
            continue


def _review_text(note):
    """Quote reviewed choices as observations, never as automated prescriptions."""
    review = note["rsi"]
    parts = []
    for row in review.get("history_refs", []) + review.get("agent_decisions", []):
        if row.get("action") in ("adopted", "modified", "ignored", "retried") and row.get("reason"):
            prefix = f"{row['stage']} {row['source']} " if row.get("stage") else ""
            parts.append(f"{prefix}{row['action']} ({row.get('outcome') or 'pending'}) {row['reason']} {row.get('changed', '')}")
    item = review.get("improvement")
    if item and item.get("problem"):
        parts.append(f"改进提案 {item['problem']} {item.get('condition', '')} {item.get('proposal', '')}")
    return "\n".join(parts)


def _patterns(context):
    ids, _, names, ops, hot = context
    return [(LINK, _pattern(ids)), (METHOD, _pattern(names, switches=True)),
            (OPERATOR, _pattern(ops)), (2, _pattern(hot))]


def _family(flag):
    # Only use explicit switches. Grouping by operator or target would hide
    # different approaches to the very same bottleneck.
    return re.sub(r"^(qwen35|vllm_hust)_", "", (flag or "").casefold())


def _notes(phase, base, context, current_run):
    ids, targets, *_ = context
    patterns = _patterns(context)
    for path in (base / "notes").glob("*.json"):
        try:
            note = json.loads(path.read_text())
            if (note["phase"] not in (phase, "both") or note["note_id"] != path.stem
                    or not isinstance(note["created_at"], str)):
                continue
            if "rsi" in note and current_run and note.get("run_id") == current_run:
                continue
            text = _review_text(note) if "rsi" in note else note["body"]
            if not text:
                continue
            score, excerpt = _text_match(text, patterns, phase, title=note["title"], tags=note.get("tags", []))
            if ids & _names([note.get("task_id"), note.get("opportunity_id")]):
                score = LINK
            score += 4 * (note["target"].removeprefix("vllm_ascend/") in targets) + int(note["phase"] == phase)
            if score and ("rsi" not in note or score > 1):
                switches = {_family(t) for t in note.get("tags", []) if SWITCH.fullmatch(t)}
                family = switches.pop() if len(switches) == 1 else ""
                yield score, 0, note["created_at"], "notes/" + path.stem, excerpt, family
        except INVALID:
            continue


def run_query(run, plan):
    query = dict(plan)
    for name in ("diagnosis.json", "change.json"):
        path = run / name
        if path.is_file():
            query.update({k: v for k, v in json.loads(path.read_text()).items()
                          if k in ("flag", "method", "target") and v})
    return query


def for_run(run, plan, rules, *, limit=3, exclude_self=False, selection=None,
            design=False, with_candidates=False):
    """Use the current diagnosis and candidate for both inspection and dispatch."""
    query = run_query(run, plan)
    if selection:
        query.update({k: selection[k] for k in ("target", "method", "ops", "flag") if k in selection})
    profile = run / "profile.json"
    return references(query, json.loads(profile.read_text()) if profile.is_file() else {}, hub.HUB, rules,
                      limit=limit, current_run=run.name if exclude_self else None,
                      design=design, with_candidates=with_candidates)


def _patch_pair(builds):
    """Pick the strongest bound counterexample and independent success on a different patch."""
    eligible = sorted(((match, key[2]) for key, (_, match, scoped) in builds.items() if scoped),
                      reverse=True)
    verified = [(match, patch) for match, patch in eligible if match[1] == INDEPENDENT]
    for failure, patch in eligible:
        if failure[1] != COUNTEREXAMPLE:
            continue
        for success, other in verified:
            if other != patch:
                return failure, success
    return ()


def references(plan, profile, hub_root, rules, *, limit=3, current_run=None,
               design=False, with_candidates=False):
    """Optionally return (displayed references, eligible source IDs) from the same snapshot."""
    phase = plan.get("phase")
    if not phase:
        return ([], []) if with_candidates else []
    base = Path(hub_root) if hub_root else hub.HUB
    matches = []
    builds = {}
    manifests = set()
    local = _context(plan, profile, base)
    measurements, observations = [], []
    for origin in experience.sources(base, plan):
        context = local if origin == base else _context(plan, profile, origin)
        skip = current_run if origin == base else None
        measurements.append(_measurements(plan, origin, context, design=design, current_run=skip,
                                           manifests=manifests))
        observations.append(_observations(plan, origin, context, skip, manifests))
        matches.extend(_notes(phase, origin, context, skip))
    # Visit all Hub records before local summaries so replicas share the same manifest set.
    for rows in (*measurements, *observations):
        for score, rank, when, attested, src, text, key, family, scoped in rows:
            priority = (rank, when, attested, score)
            if key not in builds or priority > builds[key][0]:
                # A counterexample or failure applies to one specific patch.
                group = "" if rank >= 4 or key[0] == "failure" else family
                if group and key[-1]:
                    group += "/" + key[-1]
                builds[key] = (priority, (score, rank, when, src, text, group), scoped)
    matches.extend(match for _, match, _ in builds.values())
    patterns = _patterns(local)
    for path in rules.glob("*.md"):
        text = path.read_text()
        heading = text.partition("\n")[0].casefold()
        if any(other in heading and other != phase for other in ("decode", "prefill")):
            continue
        rule = text.split("复核建议（仅供诊断）")[-1].strip()
        score, excerpt = _text_match(rule, patterns, phase)
        score += int(phase in text.casefold())
        if score:
            matches.append((score, 0, "", "references/" + path.name, excerpt, ""))
    # Reserve the pair before filling remaining slots, then restore relevance order.
    pair = _patch_pair(builds) if design and limit >= 2 else ()
    selected = {}
    families = set()
    matches.sort(reverse=True)
    matches[:0] = pair
    for match in matches:
        *_, src, text, family = match
        if src in selected or (family and family in families):
            continue
        selected[src] = match
        if family:
            families.add(family)
            # A Quick screen or note with no scope cannot displace a measured group.
            families.add(family.partition("/")[0])
        if len(selected) == limit and not with_candidates:
            break
    top = list(selected.values())[:limit]
    refs = [{"source": src, "excerpt": text}
            for *_, src, text, _ in sorted(top, reverse=True)]
    return (refs, list(selected)) if with_candidates else refs
