"""Replay completed Quick submission batches to measure costs and model screening tradeoffs."""

import argparse
import hashlib
import json
import math
from collections import defaultdict
from pathlib import Path

import lab
import worker
from evidence import positive
from tools import quick_graphs, startup
from tools import quick_submissions as quick

# Archived Quick plans recorded the planner digest before sparse padding targets
# were introduced. Select their original grid by provenance, never by the output.
DENSE_GRAPH_PLANNER = "8510e903a3a08a5907115c29b0296e589ca98e9aabca6644988a350ae2baa967"


def cost(root, summary, folders, device_ids):
    """Charge the whole device reservation once, including optional control launches."""
    expected = set()
    for folder in folders:
        plan = lab.read(folder / "plan.json")
        if plan["devices"] != device_ids or not plan.get("quick") or plan["mode"] != "live":
            raise ValueError("Quick 设备或运行模式不一致")
        for arm in plan["order"]:
            if arm in ("R0", "R1") and lab.read(folder / f"{arm}.settings.json") != plan["baseline"]:
                raise ValueError("Quick 基线开关不匹配")
            expected.add(folder / f"{arm}.command.json")
    if set(root.rglob("*.command.json")) != expected or len(expected) != summary["engine_starts"]:
        raise ValueError("Quick 启动记录不完整或有额外进程")
    totals = dict.fromkeys(("process_s", *startup.TIMINGS), 0.0)
    for path in sorted(expected):
        cmd = lab.read(path)
        if cmd["exit_code"] != 0 or cmd["devices"] != device_ids:
            raise ValueError(f"启动未成功或设备不符 {path}")
        if "--quick-spawn" in cmd.get("cmd", []) and "early_spawn" not in summary:
            raise ValueError("提前导入的启动命令缺少探索性预筛标记")
        elapsed = positive(cmd["process_s"])
        timing = lab.read(path.with_name(path.name.removesuffix(".command.json") + ".timing.json"))
        values = {k: positive(timing[k]) for k in startup.TIMINGS}
        if sum(values.values()) > elapsed + 1e-6:
            raise ValueError("启动、预热及请求计时超过进程总耗时")
        totals["process_s"] += elapsed
        for key, seconds in values.items():
            totals[key] += seconds
    # Pre-#55 grouped (non-shared) trials had only one pair and no control.
    legacy = "total_wall_s" not in summary and "total_card_minutes" not in summary
    if legacy and (len(folders) != 1 or len(expected) != 2):
        raise ValueError("共享预筛缺少全批占卡成本")
    key = "pair" if legacy else "total"
    wall = positive(summary[f"{key}_wall_s"])
    minutes = positive(summary[f"{key}_card_minutes"])
    if (not math.isclose(minutes, wall / 30) or totals["process_s"] > wall + 1e-6
            or positive(summary["pair_wall_s"]) > wall + 1e-6):
        raise ValueError("Quick 墙钟、进程耗时与卡分钟不一致")
    identity = lab.hub.canonical_sha256(sorted(lab.digest(p) for p in expected))
    return {"card_minutes": minutes, "starts": len(expected), "cost_basis": key, "batch_id": identity,
            "timings": totals}


def check_submission(sub, wl, plan):
    env = plan["environment"]
    if (sub.get("schema_version", 1) < 3 or sub["patch_sha256"] != plan["patch_sha256"]
            or sub["base_commit"] != env["commit"] or sub["host_commit"] != env["host_commit"]
            or sub["flag"] != plan["flag"] or sub["workload_sha256"] != lab.hub.workload_sha256(wl)):
        raise ValueError("Quick 提交、补丁或负载不匹配")


def check_switches(root, flag, baseline, *, offline_env=None):
    arms = lab.read(root / "arms.json")
    registry = lab.catalog.offline_registry(offline_env) if offline_env else None
    if registry is not None and baseline != lab.catalog.switches(registry=registry):
        raise ValueError("Quick 基线与原始 registry 不匹配")
    enabled = lab.catalog.switches(flag, True, registry=registry)
    if (arms["reference"] != baseline or arms["B1"] != enabled
            or lab.read(root / "00-0-B1.settings.json") != enabled):
        raise ValueError("Quick 开关不匹配")


def load_pair(root, sid):
    """Local verify --quick predates submission, so require an explicit bound ID."""
    summary = lab.read(root / "quick.json")
    plan = lab.read(root / "plan.json")
    if (summary["scope"] != "quick_screen" or summary["acceptance_passed"] is not None
            or plan["order"] != ["R0", "00-0-B1"] or summary["order"] != plan["order"]):
        raise ValueError("需要完整的单负载 Quick 对照")
    lab._parse_tp2_devices(plan["devices"])
    sub, _ = lab.hub.load_submission(sid)
    check_switches(root, sub["flag"], plan["baseline"], offline_env=plan["environment"])
    check_submission(sub, plan, dict(plan, flag=sub["flag"], patch_sha256=lab.digest(root / "candidate.patch")))
    billing = cost(root, dict(summary, engine_starts=2), [root], plan["devices"])
    pair = quick.compare_files(root / "R0.jsonl", root / "00-0-B1.jsonl", plan)
    key = plan["primary"]
    row = {"submission_id": sid, "noise_floor": plan["noise_floor"],
           "next": "inspect_tokens" if pair["mismatches"] else "needs_full_verify",
           "gain": None if pair["mismatches"] else lab.gain(key, pair["median"][key])}
    return dict(billing, path=str(root), rows=[row])


def check_spawn(root, summary, plan):
    """A fallback still costs two starts, but is not a preloading measurement."""
    scripts = plan.get("early_spawn")
    status = summary.get("early_spawn")
    if (summary.get("shared_baseline") or not summary.get("fast_start")
            or not isinstance(scripts, dict) or set(scripts) != {"spawn_entry.py", "early_spawn.py", "import_workers.py"}
            or not plan.get("reuse_model_info") or plan.get("quick_compile_cache") is not False
            or plan["order"] != ["R0", "00-0-B1"] or "tp2_shards" in plan
            or not isinstance(status, dict)):
        raise ValueError("提前导入的计划、日志或摘要不一致")
    # Older candidate-only trials used the same temporary directory for
    # baseline recording and candidate replay. Keep their cost readable.
    commands = [lab.read(root / f"{arm}.command.json").get("cmd", []) for arm in plan["order"]]
    if "arms" not in status:
        if (not all(len(cmd) == 6 and cmd[3:5] == [arm, "--quick-spawn"] and cmd[5]
                    for arm, cmd in zip(plan["order"], commands, strict=True))
                or commands[0][5] != commands[1][5] or status != quick.spawn_status(root, "00-0-B1")):
            raise ValueError("旧版候选提前导入日志或命令不完整")
        return
    for arm, cmd in zip(plan["order"], commands, strict=True):
        if len(cmd) != 5 or cmd[3:] != [arm, "--quick-spawn"]:
            raise ValueError("缺少双臂提前导入启动命令")
    arms = {arm: quick.spawn_status(root, arm) for arm in plan["order"]}
    if status != {"arms": arms, "complete": all(row["complete"] for row in arms.values())}:
        raise ValueError("提前导入的双臂日志与摘要不一致")


def check_graphs(root, summary, base, groups):
    engine = base["engine"]
    compact = ("compact_graphs" in base or "compact_graphs" in summary
               or engine.get("worker_cls") == quick_graphs.WORKER)
    if not compact and "graph_sha256" not in summary:
        return  # Older Quick batches did not bind graph files.
    if summary.get("shared_baseline"):
        expected = {"baseline/R0.graph.json", "baseline/R1.graph.json"}
        expected.update(f"{group.name}/00-0-B1.graph.json" for group in groups)
    else:
        expected = {"R0.graph.json", "00-0-B1.graph.json"}
    if set(summary.get("graph_sha256", {})) != expected:
        raise ValueError("预筛的图配置摘要不完整")
    lab.validate_files(root, summary["graph_sha256"])
    if compact:
        original = dict(engine, compilation_config={"cudagraph_mode": "FULL_AND_PIECEWISE"})
        original.pop("worker_cls", None)
        dense = base.get("compact_graphs", {}).get("quick_graphs.py") == DENSE_GRAPH_PLANNER
        if (not base.get("compact_graphs") or not summary.get("fast_start")
                or engine != quick_graphs.compact_engine(original, base["screen_workloads"], legacy=dense)
                or summary.get("compact_graphs") != engine["compilation_config"]["cudagraph_capture_sizes"]):
            raise ValueError("精简图档位与预筛计划不一致")
        for name in expected:
            quick_graphs.check_resolved(engine, lab.read(root / name))


def inspection_digest(folder, overlap):
    """Check the actual R0 registry path and the record exported after initialization."""
    log = folder / "R0.log"
    status = startup.parse_log(log)
    if status["model_info_hit"] is not overlap or (status["model_info_wait_s"] is not None) != overlap:
        raise ValueError("R0 模型描述命中情况与计划不符")
    digest = hashlib.sha256(worker.read_model_info(folder / "R0.modelinfo.json")).hexdigest()
    with log.open(errors="replace") as lines:
        if not any(line.strip() == f"Quick model info captured {digest}" for line in lines):
            raise ValueError("R0 模型描述与启动记录不符")
    return digest


def load_batch(root):
    summary = lab.read(root / "quick.json")
    if (summary["scope"] != "quick_screen" or summary["acceptance_passed"] is not None
            or "workloads" not in summary):
        raise ValueError("仅支持已完成的 Quick 提交批次")
    shared = summary.get("shared_baseline", False)
    refs = None
    groups = [root]
    controls = []
    if shared:
        batch = lab.read(root / "batch.json")
        names = batch["groups"]
        if (not names or names != [f"candidate-{i:02d}" for i in range(len(names))]
                or batch["reference"] != "baseline" or batch["order"] != ["R0", *names, "R1"]):
            raise ValueError("共享预筛分组或基线顺序异常")
        groups = [root / name for name in names]
        baseline = root / "baseline"
        controls.append(baseline)
        if batch.get("text_check") or batch.get("compile_cache_check"):
            controls.append(root / "default")
        base = lab.read(baseline / "plan.json")
        if base["order"] != ["R0", "R1"] or not base.get("shared_reference"):
            raise ValueError("缺少共享首尾基线")
        refs = {lab.hub.workload_sha256(w): baseline / str(i) for i, w in enumerate(base["screen_workloads"])}
        if len(refs) != len(base["screen_workloads"]):
            raise ValueError("基线负载重复")
    else:
        base = lab.read(root / "plan.json")
    if "overlap_model_info" in base or "overlap_model_info" in summary:
        if (base.get("overlap_model_info") is not True or summary.get("overlap_model_info") is not True
                or not summary.get("fast_start") or not base["engine"].get("language_model_only")
                or base.get("quick_compile_cache") is not False):
            raise ValueError("并行检查模型描述与快速预筛配置不符")
        inspection_digest(baseline if shared else root, True)
    check_graphs(root, summary, base, groups)
    if "early_spawn" in base or "early_spawn" in summary:
        check_spawn(root, summary, base)
    lab._parse_tp2_devices(base["devices"])
    billing = cost(root, summary, controls + groups, base["devices"])
    rows = []
    for folder in groups:
        plan = lab.read(folder / "plan.json")
        env = plan["environment"]
        if (plan["order"] != (["00-0-B1"] if shared else ["R0", "00-0-B1"])
                or plan["engine"] != base["engine"] or plan["baseline"] != base["baseline"]
                or plan.get("compact_graphs") != base.get("compact_graphs")
                or plan.get("overlap_model_info") != base.get("overlap_model_info")
                or env != dict(base["environment"], source=env["source"])):
            raise ValueError("候选与基线的配置、环境或启动顺序不一致")
        lab.validate_files(folder, {"candidate.patch": plan["patch_sha256"]})
        check_switches(folder, plan["flag"], plan["baseline"], offline_env=env)
        for i, wl in enumerate(plan["screen_workloads"]):
            if refs is not None:
                ref = refs[lab.hub.workload_sha256(wl)]
                lab.validate_files(folder, {f"{i}/R0.jsonl": lab.digest(ref / "R0.jsonl")})
        # Historical quick.json may predate reference-order and drift fixes.
        for row, wl in zip(quick.results(folder, plan, refs), plan["screen_workloads"], strict=True):
            sub, _ = lab.hub.load_submission(row["submission_id"])
            check_submission(sub, wl, plan)
            rows.append({"submission_id": row["submission_id"], "next": row["next"],
                         "gain": row["gain_vs_R0"], "noise_floor": wl["noise_floor"]})
    ids = [r["submission_id"] for r in rows]
    if not ids or len(set(ids)) != len(ids) or ids != [w["submission_id"] for w in summary["workloads"]]:
        raise ValueError("Quick 提交列表重复或与批次不一致")
    return dict(billing, path=str(root), rows=rows)


def check_tp2_pair(root, plan, summary):
    """Only normalize the reviewed worker after confirming both arms used sealed shards."""
    from tools import tp2_pipeline, tp2_quick

    config = plan.get("tp2_shards", {})
    run = summary.get("tp2_shards", {})
    engine = plan["engine"]
    env = plan["environment"]
    sub = {"flag": plan["flag"], "patch_sha256": plan["patch_sha256"],
           "base_commit": env["commit"], "host_commit": env["host_commit"]}
    if (not summary.get("fast_start") or not config.get("digests") or run.get("used") is not True
            or any(run.get(k) != v for k, v in config.items())
            or not tp2_quick.compatible(sub, plan["baseline"], lab.read(root / "arms.json")["B1"])
            or engine.get("worker_cls") != "tools.tp2_ready.PreparedWorker"
            or not engine.get("language_model_only") or engine.get("safetensors_load_strategy") != "lazy"
            or plan.get("quick_compile_cache") is not False):
        raise ValueError("缺少可比较的 TP2 分片预筛，不能计入回退或未审核的补丁")
    for arm, stage in (("R0", "parallel"), ("00-0-B1", "again")):
        receipt = lab.read(root / f"{arm}.preparation.json")
        record = run["arms"][stage]
        log = root / f"{arm}.log"
        if (receipt != {k: v for k, v in record.items() if k != "cgroup_memory"}
                or record.get("fallback") or record["wait_s"] != tp2_pipeline.gates(log)
                or "[sharded_state_loader.py:" not in log.read_text(errors="replace")):
            raise ValueError("TP2 分片准备和加载证据不一致")
    first = run["arms"]["parallel"]
    checks = first["checks"]
    if (len(checks) != 2 or any(c["differences"] or c["checked"] != c["native"] or c["checked"] <= 0 for c in checks)
            or any(startup.seconds(run["arms"]["again"].get(key)) is None
                   for key in ("release_s", "release_tail_s", "release_lead_s"))):
        raise ValueError("缺少双卡张量校验或末轮回收计时")


def check_spawn_comparison(before, after):
    """Keep the preloading comparison isolated from model cache or engine changes."""
    records = []
    for root in (before, after):
        plan = lab.read(root / "plan.json")
        summary = lab.read(root / "quick.json")
        if "early_spawn" in plan:
            if "arms" not in summary["early_spawn"] or not summary["early_spawn"]["complete"]:
                raise ValueError("提前导入未全部命中，不能用于耗时对照")
            lab.validate_files(Path(__file__).parent, plan["early_spawn"])
        elif any("--quick-spawn" in lab.read(root / f"{arm}.command.json")["cmd"] for arm in plan["order"]):
            raise ValueError("对照组含提前导入启动命令")
        if (not summary.get("fast_start") or not plan.get("reuse_model_info")
                or plan.get("quick_compile_cache") is not False or "tp2_shards" in plan
                or not plan["engine"].get("language_model_only")
                or plan["engine"].get("safetensors_load_strategy") != "lazy"
                or startup.parse_log(root / "00-0-B1.log")["model_info_hit"] is not True):
            raise ValueError("提前导入对照要求两轮都是模型描述命中的快速预筛")
        digest = lab.digest(root / "R0.modelinfo.json")
        for arm, action in (("R0", "captured"), ("00-0-B1", "seeded")):
            with (root / f"{arm}.log").open(errors="replace") as lines:
                if not any(line.strip() == f"Quick model info {action} {digest}" for line in lines):
                    raise ValueError("模型描述或缓存记录与该臂日志不一致")
        records.append((digest, startup.parse_log(root / "R0.log")["model_info_hit"]))
    if records[0] != records[1] or records[0][1] is None:
        raise ValueError("两轮 R0 模型描述或缓存命中状态不同")


def spawn_recheck_cost(standard, early):
    """Price an extra standard screen at the observed cost of the control.

    For n development iterations and k extra standard screens, the cost is
    n * early + k * standard. Savings require k/n strictly below the limit.
    """
    return {"standard": standard, "early": early, "early_plus_one_standard": early + standard,
            "break_even_recheck_fraction": 1 - early / standard if early <= standard else None}


def compare_iterations(before, after):
    """Compare two full two-arm screens, without assuming equal output from equal shapes."""
    iterations = []
    for root in (before, after):
        plan = lab.read(root / "plan.json")
        summary = lab.read(root / "quick.json")
        if (summary.get("shared_baseline") or summary["engine_starts"] != 2
                or plan["order"] != ["R0", "00-0-B1"]):
            raise ValueError("需要同一补丁的两次完整双臂预筛")
        batch = load_batch(root)
        expected = "recheck_standard_spawn" if "early_spawn" in plan else "needs_full_verify"
        if any(row["next"] != expected for row in batch["rows"]):
            raise ValueError("预筛轮次不完整或 token 不一致")
        elapsed = positive(summary["time_to_result_s"])
        if elapsed < summary["total_wall_s"]:
            raise ValueError("结果时间短于占卡时间")
        # Never discard a custom worker or the Quick script fingerprint
        # solely because two runs reported equal outputs.
        signature = dict(plan)
        signature["environment"] = dict(plan["environment"], source=None)
        signature["engine"] = dict(plan["engine"])
        if "tp2_shards" in plan or "tp2_shards" in summary:
            check_tp2_pair(root, plan, summary)
            signature.pop("tp2_shards")
            signature["engine"].pop("worker_cls")
        for key in ("language_model_only", "safetensors_load_strategy"):
            signature["engine"].pop(key, None)
        for key in ("sweep", "reuse_model_info", "quick_compile_cache"):
            signature.pop(key, None)
        iterations.append((signature, batch, elapsed))
    preloaded = ["early_spawn" in signature for signature, _, _ in iterations]
    if any(preloaded):
        check_spawn_comparison(before, after)
        for signature, _, _ in iterations:
            signature.pop("early_spawn", None)
    (plan, base, old), (other, trial, new) = iterations
    if plan.get("overlap_model_info") or other.get("overlap_model_info"):
        first_digest = inspection_digest(before, plan.pop("overlap_model_info", False))
        second_digest = inspection_digest(after, other.pop("overlap_model_info", False))
        if first_digest != second_digest:
            raise ValueError("两次预筛的 R0 模型描述不同")
    if plan != other or base["batch_id"] == trial["batch_id"]:
        raise ValueError("请提供同环境、同负载与同补丁的两次独立执行")
    pairs = []
    for i, workload in enumerate(plan["screen_workloads"]):
        for arm in plan["order"]:
            path = Path(str(i), arm + ".jsonl")
            pair = quick.compare_files(before / path, after / path, workload)
            if pair["mismatches"] or pair["requests"] != pair["planned"]:
                raise ValueError(f"{arm} {workload['phase']} 两次预筛的 token 不一致或未跑满")
            change = pair["median"][workload["primary"]] - 1
            pairs.append({"arm": arm, "phase": workload["phase"], "requests": pair["requests"],
                          "primary_change": change, "within_noise": abs(change) <= workload["noise_floor"] + 1e-12})
    result = {
        "scope": "quick_iteration_comparison", "acceptance_passed": None, "pairs": pairs,
        "time_to_result_s": [old, new], "observed_saved_s": old - new,
        "observed_fraction_saved": 1 - new / old,
        "card_minutes": [base["card_minutes"], trial["card_minutes"]],
        "timings": [base["timings"], trial["timings"]],
    }
    if any(preloaded):
        # Small movements in opposite directions in R0 and B1 can still
        # change whether the patch gain clears the workload noise floor.
        signals = []
        for left, right in zip(base["rows"], trial["rows"], strict=True):
            gains = [left["gain"], right["gain"]]
            above = [gain > left["noise_floor"] + 1e-12 for gain in gains]
            signals.append({"submission_id": left["submission_id"], "gain_vs_R0": gains,
                            "above_noise": above, "crossed_threshold": above[0] != above[1]})
        result["early_spawn"] = {"enabled": preloaded, "signals": signals}
        if preloaded.count(True) == 1:
            standard, early = preloaded.index(False), preloaded.index(True)
            result["early_spawn"]["recheck_cost"] = {
                key: spawn_recheck_cost(result[key][standard], result[key][early])
                for key in ("time_to_result_s", "card_minutes")
            }
    return result


def outcome(sid):
    """Match exact confirmation settings, independently of development results."""
    sub, _ = lab.hub.load_submission(sid)
    task = lab.hub.get_task(sub["task_id"])
    target = lab.hub.confirmation(sub["workload"], task.get("confirmation"))
    records = lab.hub.list_verifications(submission_id=sid)
    evidence = lab.hub.evaluate_submission(sub, records, task)
    matching = [r for r in records if r.get("schema_version", 1) >= 3 and r["independent"]
                and r["workload_sha256"] == lab.hub.workload_sha256(target)]
    if any(r in evidence["confirmed"] for r in matching):
        return "verified_faster"
    if any(r["verdict"] == "review_signal" for r in matching):
        return "review_signal"
    if matching and all(r["verdict"] == "within_noise" for r in matching):
        return "within_noise"
    return "other_formal" if matching else "no_formal"


def scenario(deferred, outcomes, minutes, audit_count, verify_minutes):
    """One possible avoided confirmation per submission, even across repeated trials."""
    audited = min(audit_count, len(deferred))
    avoided = len(deferred) - audited
    positives = {sid for sid, label in outcomes.items() if label == "verified_faster"}
    at_risk = sorted(positives.intersection(deferred))
    return {
        "deferred_before_audit": sorted(deferred),
        "audit_count": audited, "potentially_avoided": avoided,
        "confirmed_at_risk_before_audit": at_risk,
        "miss_rate_before_audit": len(at_risk) / len(positives) if positives else None,
        "deferred_without_formal": sorted(s for s in deferred if outcomes[s] == "no_formal"),
        "deferred_review_signals": sorted(s for s in deferred if outcomes[s] == "review_signal"),
        "break_even_card_minutes_per_avoided": minutes / avoided if avoided else None,
        "estimated_net_card_minutes_saved": None if verify_minutes is None else avoided * verify_minutes - minutes,
    }


def analyze(paths, *, pairs=(), audit_count=0, verify_minutes=None):
    inputs = [(p.resolve(), None) for p in paths] + [(Path(p).resolve(), sid) for p, sid in pairs]
    roots = [p for p, _ in inputs]
    if not roots or len(set(roots)) != len(roots):
        raise ValueError("请提供不重复的批次目录")
    if type(audit_count) is not int or audit_count < 0:
        raise ValueError("抽查数量不能为负数")
    if verify_minutes is not None:
        positive(verify_minutes)
    batches = [load_batch(root) if sid is None else load_pair(root, sid) for root, sid in inputs]
    if len({b["batch_id"] for b in batches}) != len(batches):
        raise ValueError("相同启动记录不能重复计费")
    minutes = sum(b["card_minutes"] for b in batches)
    observed = defaultdict(list)
    for batch in batches:
        for row in batch["rows"]:
            observed[row["submission_id"]].append(row)
    outcomes = {sid: outcome(sid) for sid in observed}
    scenarios = {}
    for name, sign in (("at_or_below_negative_noise_floor", -1), ("not_above_noise_floor", 1)):
        deferred = []
        for sid, rows in observed.items():
            # Unknown, unstable, token mismatches and conflicting repeats
            # always retain full verification. Never average across machines.
            if all(r["next"] == "needs_full_verify" and r["gain"] is not None
                   and r["gain"] <= sign * r["noise_floor"] for r in rows):
                deferred.append(sid)
        scenarios[name] = scenario(deferred, outcomes, minutes, audit_count, verify_minutes)
    totals = {key: sum(b["timings"][key] for b in batches) for key in batches[0]["timings"]}
    return {
        "scope": "quick_value_diagnostic", "acceptance_passed": None, "timings": totals,
        "batches": batches, "starts": sum(b["starts"] for b in batches),
        "observations": sum(map(len, observed.values())), "unique_submissions": len(observed),
        "screen_card_minutes": minutes, "measured_net_card_minutes_saved": None,
        "confirmed_count": sum(label == "verified_faster" for label in outcomes.values()),
        "outcomes": outcomes, "assumed_verification_card_minutes": verify_minutes,
        "scenarios": scenarios,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directories", type=Path, nargs="*", help="completed quick_submissions batches")
    parser.add_argument("--pair", action="append", nargs=2, metavar=("DIRECTORY", "SUBMISSION"), default=[],
                        help="completed verify --quick directory and subsequent submission")
    parser.add_argument("--audit-count", type=int, default=0, help="deferred submissions still fully verified")
    parser.add_argument("--verify-minutes", type=float, help="assumed card-minutes per independent confirmation")
    parser.add_argument("--compare", nargs=2, type=Path, metavar=("BEFORE", "AFTER"),
                        help="compare two timed, unshared screens for identical submissions")
    args = parser.parse_args()
    if args.compare:
        if args.directories or args.pair or args.audit_count or args.verify_minutes is not None:
            parser.error("--compare 仅接收两个预筛目录")
        result = compare_iterations(*args.compare)
    else:
        result = analyze(args.directories, pairs=args.pair, audit_count=args.audit_count,
                         verify_minutes=args.verify_minutes)
    print(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False))
