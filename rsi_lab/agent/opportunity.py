"""Pre-code estimates are advisory evidence. Nothing here writes to a measurement or promotes a patch."""
import json
import math
import re
import statistics as stats

from rsi_lab import hub
from rsi_lab.agent import experience, history
from rsi_lab.core import experiment_scope
from rsi_lab.core.evidence import (
    batch_timing,
    digest,
    local_result,
    positive,
    table,
    validate_files,
)
from rsi_lab.paths import ROOT
from rsi_lab.runs import review_parent

PRIORS = ROOT / "priors"
GOAL = 0.05


DESCRIPTORS = ("mechanism", "flag", "bottleneck", "retry_when", "changed", "shape")
BASIC = {"target", "method", "ops"}
DESIGN = BASIC | set(DESCRIPTORS) | {"predicted_pct", "covered_intervals"}
EXTRA = {"trial", "proof", "bytes", "flops", "extra_us"}


def validate_case(row, design=False):
    # Keep old receipts readable, but never accept a model-authored proof or trial.
    if (not isinstance(row, dict) or not BASIC <= row.keys() or row.keys() - DESIGN - EXTRA
            or design and set(row) not in (BASIC, DESIGN)
            or not isinstance(row["target"], str) or len(row["target"]) > 256
            or not re.fullmatch(r"[a-zA-Z0-9_][a-zA-Z0-9_.-]*(?:/[a-zA-Z0-9_][a-zA-Z0-9_.-]*)*", row["target"])
            or not isinstance(row["ops"], list) or len(row["ops"]) > (8 if design else 32)
            or not all(isinstance(v, str) and re.fullmatch(r"[a-zA-Z0-9_][a-zA-Z0-9_.-]{0,95}", v)
                       for v in [row["method"], *row["ops"]])
            or any(not isinstance(row[k], str) or len(row[k]) > 512 for k in DESCRIPTORS if k in row)
            or any(not row[k].strip() for k in ("mechanism", "flag", "bottleneck", "retry_when") if k in row)):
        raise ValueError("选题需要仓库相对文件名、方法标识、算子名列表与有效的机制说明")
    pred = row.get("predicted_pct")
    if pred is not None and _number(pred, signed=True) > 100:
        raise ValueError("预测降幅不能超过 100%")
    for name in ("bytes", "flops", "extra_us"):
        if name in row:
            _number(row[name])
    hits = row.get("covered_intervals")
    if hits is not None and (type(hits) is not int or hits < 1):
        raise ValueError("无效覆盖数")


def forecast(run, record, observations):
    """Only calibrate a measured implementation matching its declared switch and target."""
    estimate, selection = record["assessment"], record["selection"]
    predicted = estimate["predicted_pct"]
    if estimate["decision"] != "implement" or predicted is None or not selection.get("flag"):
        return
    for obs in observations:
        if (obs["stage"] != "measurement" or obs["primary_gain"] is None or obs["mismatches"]
                or obs["baseline"] != "within_noise" or not obs["attribution"]
                or obs["attribution"] in ("correctness_failed", "not_activated")):
            continue
        manifest = read(run / "manifest.json")
        validate_files(run, {"change.json": manifest["change.json"], "candidate.patch": obs["patch_sha256"]})
        target = selection["target"].removeprefix("vllm_ascend/")
        files = {line[6:].removeprefix("vllm_ascend/") for line in
                 (run / "candidate.patch").read_text().splitlines() if line.startswith("+++ b/")}
        if read(run / "change.json")["flag"] != selection["flag"] or target not in files:
            continue
        actual = 100 * obs["primary_gain"]
        return dict(primary=estimate["primary"], target=selection["target"], mechanism=estimate["mechanism"],
                    method=selection["method"], shape=selection.get("shape"), predicted_pct=predicted,
                    actual_pct=actual, error_pp=actual - predicted, bottleneck=selection.get("bottleneck"),
                    retry_when=selection.get("retry_when"), patch_sha256=obs["patch_sha256"],
                    evidence_sha256=obs["evidence_sha256"], source=obs["source"])


def _binding(case, key, plan, hits):
    # Commit to the proposed implementation and cost assumptions, never to
    # the evidence itself or the prediction that the evidence will inform.
    proposal = {k: v for k, v in case.items() if k not in ("trial", "proof", "predicted_pct")}
    return dict(context=key, method=case["method"], target=case["target"], primary=plan["primary"],
                proposal_sha256=hub.canonical_sha256(proposal), runtime_sha256=runtime_digest(plan),
                shape=case.get("shape"), covered_intervals=hits, flag=case.get("flag"),
                mechanism=case.get("mechanism", case["method"]))


def read(path):
    return json.loads(path.read_bytes())


def context(plan):
    env, engine = plan.get("environment", {}), plan.get("engine", {})
    return dict(hardware=plan.get("node", {}).get("hardware_tag"), phase=plan["phase"],
                dtype=engine.get("dtype"), tp=engine.get("tensor_parallel_size"),
                ep=engine.get("enable_expert_parallel"), batch=plan["batch"],
                input_len=plan["input_len"], output_len=plan["output_len"],
                model_sha256=experience.model_key(plan), base=env.get("commit"), host=env.get("host_commit"))


def runtime_digest(plan):
    """Keep local paths and raw runtime details out of prompts and evidence bindings."""
    current = experiment_scope.scope(plan)
    return hub.canonical_sha256({k: current[k] for k in experiment_scope.R0_FIELDS})


def _compare(plan, other):
    if plan.get("mode") != "live" or other.get("mode") != "live":
        return dict(matched=False, differences=["mode"], missing=[])
    return experiment_scope.compare(experiment_scope.scope(plan), experiment_scope.scope(other))


def compatible(plan, other):
    """Use exactly the native R0 conditions for forecast calibration."""
    return _compare(plan, other)["matched"]


def reference(folder, plan):
    """Only native R0 from a completed, compatible run. Profiled request timing is not R0."""
    if folder.is_symlink():
        raise ValueError("原生 R0 目录不能使用符号链接")
    parent = plan.get("environment", {}).get("local_parent")
    if (folder / "scope.json").exists() and review_parent(folder, {}) != parent:
        raise ValueError("原生 R0 的父工作区不匹配 (parent)")
    manifest = read(folder / "manifest.json")
    validate_files(folder, {"plan.json": manifest["plan.json"]})
    other = read(folder / "plan.json")
    review_parent(folder, other)
    diff = _compare(plan, other)
    if not diff["matched"]:
        raise ValueError(f"原生 R0 工况不匹配，差异 {diff['differences']}，缺证 {diff['missing']}")
    validate_files(folder, {"R0.jsonl": manifest["R0.jsonl"]})
    result, _ = local_result(folder, other)
    if result.get("baseline_check", {}).get("verdict") != "within_noise":
        raise ValueError("原生对照未通过同源检查")
    samples = []
    for i, line in enumerate((folder / "R0.jsonl").read_text().splitlines()):
        row = json.loads(line)
        batch_timing(row, other)
        requests = row["requests"]
        if (row["round"] != i or not row.get("prompt_sha256") or row["batch"] != plan["batch"] or len(requests) != plan["batch"]
                or any(not isinstance(r["tokens"], list) or len(r["tokens"]) != plan["output_len"]
                       or any(type(t) is not int or t < 0 for t in r["tokens"]) for r in requests)):
            raise ValueError("原生批次或 token 数不符")
        if plan["primary"] == "tpot_s":
            seconds = [positive(r["e2e_s"] - r["ttft_s"]) / (plan["output_len"] - 1) for r in requests]
        elif plan["primary"] == "ttft_s":
            seconds = [r["ttft_s"] for r in requests]
        else:
            raise ValueError("收益预算仅用于 TTFT 或 TPOT")
        samples.append(1000 * stats.mean(seconds))
    if not samples or len(samples) != other["rounds"]:
        raise ValueError("原生 R0 轮数不完整")
    return dict(ms=stats.mean(samples), rounds=len(samples), sha256=manifest["R0.jsonl"])


def baseline(run, plan, explicit):
    if explicit:
        return reference(explicit, plan)
    # Only auto-discover under this workspace. A missing baseline is uncertainty, not zero.
    for path in sorted(run.parent.glob("*/R0.jsonl"), key=lambda p: p.stat().st_mtime_ns, reverse=True):
        if path.parent == run or path.parent.is_symlink() or path.parent.name.startswith("."):
            continue
        try:
            return reference(path.parent, plan)
        except experience.INVALID:
            continue


def _operators(ops):
    names = history._names(ops)
    for aliases in history.OP_NAMES:
        if names & history._names(aliases):
            names.update(history._names(aliases))
    return names


def profile_cost(run, profile, plan, ops):
    """Rank-local operator totals, never presented as a critical-path bound."""
    aligned = profile.get("alignment", {})
    steps = aligned.get("matched_steps")
    if (aligned.get("status") != "anchored" or type(steps) is not int or steps < 1
            or plan.get("profile_rounds", 1) != 1 or plan["phase"] != "decode"
            or steps != plan["decode_steps"]):
        return {}, {}
    result, sources = {}, {}
    names = _operators(ops)
    # Never follow arbitrary absolute paths from a profile. Also works with relocated captures.
    raw = run / "raw"
    local = {}
    if raw.is_dir() and not raw.is_symlink():
        expected = {r.get("sha256") for r in profile.get("ranks", {}).values()}
        for path in raw.glob("*/ASCEND_PROFILER_OUTPUT/op_statistic.csv"):
            if path.resolve() != raw.resolve() / path.relative_to(raw):
                continue
            sha = digest(path)
            if sha in expected:
                local[sha] = path
    for rank, stats_row in profile.get("ranks", {}).items():
        path = local.get(stats_row.get("sha256"))
        if path:
            hits = [positive(float(r["Total Time(us)"])) for r in table(path) if _operators([r["OP Type"]]) & names]
            sources[rank] = dict(scope="operator_table", sha256=stats_row["sha256"])
        else:
            hits = [positive(r["total_time"]) for r in stats_row.get("top", []) if _operators([r["op_type"]]) & names]
            sources[rank] = dict(scope="top_only")
        if hits:
            result[rank] = sum(hits) / (steps * 1000)
    return result, sources


def _number(value, *, signed=False):
    if type(value) not in (float, int) or not math.isfinite(value) or (not signed and value < 0):
        raise ValueError("预算必须是有效数字，只有预测降幅允许负数")
    return value


def failures(key, ops, family, method):
    for row in read(PRIORS / "failures.json"):
        if row["context"] != key or not _operators([row["operator"]]) & ops:
            continue
        note = hub.HUB / (row["source"] + ".json")
        if not note.is_file() or digest(note) != row["source_sha256"]:
            continue
        match = ("exact_method" if method == row["method"] else
                 "family" if family in (row["family"], row["mechanism"]) else "operator_only")
        yield dict(match=match, **{k: row[k] for k in (
            "mechanism", "scope", "source", "bottleneck_hypothesis", "retry_when", "added_time_pct")})


def roofline(key, ops, case, needed):
    """Historical effective rates, NOT physical limits. Never hard-reject with these."""
    for row in read(PRIORS / "hardware.json"):
        if (not all(row.get(k) == v for k, v in key.items()) or row["shape"] != case.get("shape")
                or not (_operators([row["op"]]) & ops)):
            continue
        traffic = _number(case.get("bytes", row["mean_bytes"]))
        work = _number(case.get("flops", row["flops"]))
        io_ms = traffic / positive(row["observed_gbps"]) / 1e6
        compute_ms = work / positive(row["observed_tflops"]) / 1e9
        extra = _number(case.get("extra_us", 0)) / 1000
        cost = max(io_ms, compute_ms) + extra
        native = positive(row["mean_us"]) / 1000
        budget = native - needed - extra if needed is not None else None
        return dict(observed_gbps=row["observed_gbps"], observed_tflops=row["observed_tflops"],
                    source_sha256=row["source_sha256"], samples=row["samples"],
                    memory_ms=io_ms, compute_ms=compute_ms, estimated_ms=cost,
                    native_ms=native, estimated_saving_ms=native - cost,
                    required_gbps=traffic / budget / 1e6 if budget and budget > 0 else None,
                    required_tflops=work / budget / 1e9 if budget and budget > 0 else None,
                    scope="native_replay_estimate_only")


def trial_evidence(case, binding):
    trial = case.get("trial")
    if trial is None:
        return None
    pairs = trial.get("pairs_ms") if isinstance(trial, dict) else None
    if (not isinstance(trial, dict) or not binding.items() <= trial.items()
            or not isinstance(pairs, list) or len(pairs) < 15
            or any(type(trial.get(k)) is not bool for k in ("exact", "activated"))
            or any(not isinstance(pair, list) or len(pair) != 2 for pair in pairs)):
        raise ValueError("局部实测须匹配工况、目标和方法，至少需要 15 对计时")
    savings = [positive(x) - positive(y) for x, y in pairs]
    return dict(pairs=len(savings), saved_ms=stats.median(savings),
                exact=trial["exact"] is True, activated=trial["activated"] is True,
                sha256=hub.canonical_sha256(trial))


def assess(run, plan, case, reference_dir=None, forecasts=()):
    validate_case(case)
    key = context(plan)
    metric = plan["primary"]
    hub.scenario(plan)
    if metric not in ("ttft_s", "tpot_s"):
        raise ValueError("收益预算只支持 TTFT 和 TPOT")
    total = plan["output_len"] - 1 if metric == "tpot_s" else 1
    hits = case.get("covered_intervals") or total
    if type(hits) is not int or not 1 <= hits <= total:
        raise ValueError("覆盖数应在请求实际间隔内，TTFT 使用整请求一次")
    known = metric == "ttft_s" or case.get("covered_intervals") is not None
    ref = baseline(run, plan, reference_dir)
    need = ref["ms"] * GOAL * total / hits if ref else None
    ops = _operators(case["ops"])
    family = case.get("mechanism", case["method"])
    prior = list(failures(key, ops, family, case["method"]))
    path = run / "profile.json"
    ranks, sources = {}, {}
    if path.is_file() and metric == "tpot_s":
        ranks, sources = profile_cost(run, read(path), plan, case["ops"])
    rates = roofline(key, ops, case, need)
    binding = _binding(case, key, plan, hits)
    if (case.get("trial") is not None or case.get("proof") is not None) and not compatible(plan, plan):
        raise ValueError("局部实测和复核须有完整工况")
    trial = trial_evidence(case, binding)
    prediction = case.get("predicted_pct")
    # Only explicit reviewer evidence can assert an upper bound or exact duplication.
    proof = case.get("proof")
    decision, reason = "probe", "missing_matched_r0" if ref is None else "unverified_savings"
    if prior and ref and any(p["match"] != "operator_only" for p in prior):
        reason = "related_failure"
    if rates and need is not None and rates["estimated_saving_ms"] <= need:
        reason = "measured_rates_insufficient"
    if proof is not None:
        if (not isinstance(proof, dict) or proof.get("reviewed") is not True or not isinstance(proof.get("basis"), str)
                or not proof["basis"].strip() or not binding.items() <= proof.items()):
            raise ValueError("硬约束缺少同工况同方案的复核依据")
        if "upper_ms" not in proof and proof.get("unchanged_duplicate") is not True:
            raise ValueError("复核须指明上界或原样重复")
        if "upper_ms" in proof:
            _number(proof["upper_ms"])
        if proof.get("unchanged_duplicate") is True and not case.get("changed", "").strip():
            decision, reason = "reject", "unchanged_duplicate"
        if "upper_ms" in proof and need is not None and proof["upper_ms"] <= need:
            decision, reason = "reject", "reviewed_upper_bound"
    if trial and need is not None:
        if not trial["exact"] or not trial["activated"] or trial["saved_ms"] <= need:
            if decision != "reject":
                reason = "trial_failed"
        elif decision == "reject":
            decision, reason = "probe", "conflicting_evidence"
        elif known:
            decision, reason = "implement", "matched_trial"
        else:
            reason = "unknown_coverage"
    bias = stats.median(f["error_pp"] for f in forecasts) if forecasts else None
    return dict(decision=decision, reason=reason, primary=metric, strict_goal_pct=100 * GOAL,
                baseline=ref, coverage_known=known, covered_intervals=hits, total_intervals=total, required_ms_per_hit=need,
                profile_sha256=digest(path) if path.is_file() else None, rank_operator_ms=ranks,
                rank_sources=sources,
                required_local_pct={r: 100 * need / v for r, v in ranks.items()} if need is not None else {},
                mechanism=family, changed=case.get("changed", ""), failures=prior, effective_rates=rates, trial=trial,
                case_sha256=hub.canonical_sha256(case), predicted_pct=prediction, prior_count=len(forecasts),
                binding=binding, proof=proof, prior_forecasts=list(forecasts[-3:]),
                prior_median_error_pp=bias,
                adjusted_pct=prediction + bias if prediction is not None and bias is not None else None,
                acceptance_passed=None)
