"""Replay a completed region screen from local evidence, without an engine or Hub lookup."""

import argparse
import hashlib
import json
import warnings
from datetime import datetime
from pathlib import Path

import lab
from rsi_lab import hub
from rsi_lab.core import catalog
from rsi_lab.lab.workspace import parent_info
from tools.quick import quick_graphs, quick_value, region_screen
from tools.quick import quick_submissions as quick


def check_launches(base, groups, compact):
    previous = None
    for folder, arm in [(base, "R0"), *((g, "00-0-B1") for g in groups), (base, "R1")]:
        cmd = lab.read(folder / f"{arm}.command.json")
        env = lab.read(folder / "plan.json")["environment"]
        start, end = (datetime.fromisoformat(cmd[k]) for k in ("start", "end"))
        if (cmd["cmd"][-1] != arm or cmd["source_kind"] != ("clean" if folder == base else "candidate")
                or cmd["source"] != env["source"] or cmd["commit"] != env["commit"]
                or start >= end or (previous is not None and start < previous)):
            raise ValueError("实测进程顺序或源码与计划不匹配")
        previous = end
        if compact:
            lines = (folder / f"{arm}.log").read_text(errors="replace").splitlines()
            records = [line for line in lines if line.startswith(("Quick AOT compile", "Quick JIT compile"))]
            if records != ["Quick AOT compile enabled, compile cache enabled False"]:
                raise ValueError("缺少精简纯文本预筛的 AOT 与编译缓存关闭记录")


def check_startup(batch, plan):
    engine = plan["engine"]
    compact = "compact_graphs" in batch
    if compact:
        if (batch.get("fast_start") is not True or batch.get("quick_compile_cache") is not False
                or plan.get("quick_compile_cache") is not False or plan.get("reuse_model_info")
                or plan.get("overlap_model_info") or engine.get("language_model_only") is not True
                or engine.get("safetensors_load_strategy") != "lazy" or engine.get("model_loader_extra_config")
                or set(plan.get("compact_graphs", {})) != {"quick_graphs.py", "quick_graph_worker.py"}):
            raise ValueError("精简纯文本启动配置不匹配")
    elif ("compact_graphs" in plan or "quick_compile_cache" in plan or "fast_start" in batch
          or "quick_compile_cache" in batch or engine.get("worker_cls") == quick_graphs.WORKER
          or "cudagraph_capture_sizes" in engine["compilation_config"]):
        raise ValueError("默认启动配置中存在精简图或编译缓存覆盖")
    return compact


def first_difference(reference, trial, mismatches):
    if not mismatches:
        return None
    index, request = mismatches[0]
    left, right = (json.loads(path.read_text().splitlines()[index]) for path in (reference, trial))
    a, b = (row["requests"][request]["tokens"] for row in (left, right))
    offset = next(i for i, (x, y) in enumerate(zip(a, b, strict=True)) if x != y)
    return {"round": index, "request": request, "token_offset": offset, "prompt_sha256": left["prompt_sha256"]}


def describe(row, wl, reference, group, blocked):
    """Use paired medians against each endpoint. Never interpolate unmeasured shapes."""
    result = dict(row, gain_vs_R1=None, signal=row["next"])
    if blocked:
        # A mismatch in any shape invalidates recommendations for the whole switch.
        result["candidate_difference"] = first_difference(
            reference / "R0.jsonl", group / "00-0-B1.jsonl", row["mismatches"])
        result["reference_difference"] = first_difference(
            reference / "R0.jsonl", reference / "R1.jsonl", row["reference_mismatches"])
        signal = "blocked_tokens" if row["next"] == "needs_full_verify" else row["next"]
        return dict(result, next="inspect_tokens", signal=signal, gain_vs_R0=None)
    if row["next"] != "needs_full_verify" or row["requests"] != row["planned"]:
        return result
    gains = {}
    for arm in ("R0", "R1"):
        pair = quick.compare_files(reference / f"{arm}.jsonl", group / "00-0-B1.jsonl", wl)
        gains[arm] = {k: lab.gain(k, ratio) for k, ratio in pair["median"].items()}
    primary = wl["primary"]
    floor = wl["noise_floor"] + 1e-12
    values = [g[primary] for g in gains.values()]
    if max(values) < -floor:
        signal = "regression"
    elif min(values) <= floor:
        signal = "inconclusive"
    elif any(gain < -floor for metrics in gains.values() for gain in metrics.values()):
        signal = "tradeoff"
    else:
        signal = "retest"
    return dict(result, gain_vs_R1=gains["R1"][primary], gains=gains, signal=signal)


def report(root):
    root = Path(root)
    if root.is_symlink() or not (root / "manifest.json").is_file():
        raise ValueError("场景预筛尚未完成或目录无效")
    files = lab.evidence_files(root)
    files.pop("manifest.json")
    if files != lab.read(root / "manifest.json"):
        raise ValueError("场景预筛证据已变化")
    batch = lab.read(root / "batch.json")
    summary = lab.read(root / "summary.json")
    cost = lab.read(root / "cost.json")
    base = root / "baseline"
    plan = lab.read(base / "plan.json")
    matrix = batch["workloads"]
    entries = batch["candidates"]
    lab._parse_tp2_devices(batch["devices"])
    if (not entries or len({e["flag"] for e in entries}) != len(entries)
            or batch["scope"] != "region_screen" or batch["acceptance_passed"] is not None
            or batch["shared_baseline"] is not True or batch["engine_starts"] != len(entries) + 2
            or batch["comparisons"] != len(entries) * len(matrix) or not summary.get("graph_sha256")
            or any(summary[k] != v for k, v in {**batch, **cost}.items())
            or not plan.get("region_screen") or not plan.get("shared_reference")
            or plan["order"] != ["R0", "R1"] or plan["screen_workloads"] != matrix
            or plan["engine"] != batch["engine"] or plan["baseline"] != batch["baseline"]
            or matrix != region_screen.workloads([w["case"] for w in matrix], plan["engine"])):
        raise ValueError("场景、基线配置或启动计划不匹配")
    registry = catalog.offline_registry(plan["environment"])
    pin = catalog.read("baseline", registry)
    if (pin["development"] != plan["environment"]["commit"] or pin["host"] != plan["environment"]["host_commit"]
            or plan["baseline"] != catalog.switches(registry=registry)):
        raise ValueError("注册表与基线不匹配")
    parent = plan.get("parent")
    if parent != batch.get("parent") or (parent is not None and parent != parent_info(
            plan["environment"].get("local_parent", parent["workspace"]), pin, plan["baseline"], parent.get("source"))):
        raise ValueError("归档父版本与实测基线不一致")
    groups = [root / f"candidate-{i:02d}" for i in range(len(entries))]
    billing = quick_value.cost(root, summary, [base, *groups], batch["devices"])
    compact = check_startup(batch, plan)
    check_launches(base, groups, compact)
    quick_value.check_graphs(root, summary, plan, groups)
    quick_graphs.check_resolved(plan["engine"], lab.read(base / "R0.graph.json"))
    refs = {hub.workload_sha256(wl): base / str(i) for i, wl in enumerate(matrix)}
    expected = {f"{i}/R0.jsonl": lab.digest(base / str(i) / "R0.jsonl") for i in range(len(matrix))}
    observations, results = [], []
    for entry, group in zip(entries, groups, strict=True):
        current = lab.read(group / "plan.json")
        target = dict(plan, order=["00-0-B1"], flag=entry["flag"], origin=entry,
                      patch_sha256=lab.digest(group / "candidate.patch"),
                      environment=dict(plan["environment"], source=current["environment"]["source"]))
        target.pop("shared_reference")
        if (target != current or current["patch_sha256"] != entry["patch_sha256"]
                or current["environment"]["source"] == plan["environment"]["source"]):
            raise ValueError("候选环境、场景顺序或补丁不匹配")
        quick_value.check_switches(group, entry["flag"], plan["baseline"], offline_env=plan["environment"])
        lab.validate_files(group, expected)
        rows = quick.results(group, current, refs)
        observations.extend(rows)
        mismatch = any(row["mismatches"] or row["reference_mismatches"] for row in rows)
        cases = [describe(row, wl, base / str(i), group / str(i), mismatch)
                 for i, (row, wl) in enumerate(zip(rows, matrix, strict=True))]
        priority = [] if mismatch else [r["case"] for r in cases if r["signal"] == "retest"]
        results.append(dict(entry, cases=cases, inspect_tokens=mismatch, priority_cases=priority))
    if observations != summary["rows"]:
        raise ValueError("场景摘要与原始记录复算不一致")
    return dict(trial=root.name, parent=parent, scope="region_screen", acceptance_passed=None, default_on=False,
                manifest_sha256=lab.digest(root / "manifest.json"), engine_commit=pin["development"],
                host_commit=pin["host"], compact_text=compact, graph=lab.read(base / "R0.graph.json"), workloads=matrix,
                candidates=results, comparisons=batch["comparisons"], billing=billing, **cost)


def _scope(engine, host, entry):
    # Upstream switches all have the empty patch, so the switch is part of their identity.
    patch = entry["patch_sha256"]
    return (engine, host, patch, entry["flag"] if patch == hashlib.sha256(b"").hexdigest() else None)


def _alert(result, candidate):
    # A divergence in the references alone is not evidence against every candidate.
    cases = [dict(case=row["case"], **row["candidate_difference"]) for row in candidate["cases"]
             if row.get("candidate_difference") and not row.get("reference_difference")]
    if cases:
        return {"trial": result["trial"], "manifest_sha256": result["manifest_sha256"], "flag": candidate["flag"],
                "patch_sha256": candidate["patch_sha256"], "cases": cases}


def _review_path(root, alert):
    return root.parent / ".reviews" / (hub.canonical_sha256(alert) + ".json")


def resolve(root, flag, reason):
    """A local, explicit disposition of this exact observation. Never clears a Hub counterexample."""
    result = report(root)
    for candidate in result["candidates"]:
        if candidate["flag"] == flag and (alert := _alert(result, candidate)) and reason.strip():
            path = _review_path(root, alert)
            path.parent.mkdir(parents=True, exist_ok=True)
            receipt = {"alert": alert, "reason": reason.strip(), "reviewer": lab.node.identity(lab.NODE_CFG),
                       "reviewed_at": lab.node.utc_now()}
            lab.save(path, receipt)
            return receipt
    raise ValueError("需要有候选首差的开关和非空复核依据")


def _recover_scopes(root):
    """Use redundant, manifest-bound identities only to hold a damaged trial for review."""
    try:
        files = lab.read(root / "manifest.json")
    except (ValueError, OSError):
        return set()
    try:
        names = ("baseline/plan.json", "summary.json")
        lab.validate_files(root, {name: files[name] for name in names})
        env = lab.read(root / "baseline/plan.json")["environment"]
        return {_scope(env["commit"], env["host_commit"], entry)
                for entry in lab.read(root / "summary.json")["candidates"]}
    except (KeyError, TypeError, ValueError, OSError):
        pass

    scopes = set()
    for path in root.glob("candidate-*/plan.json"):
        name = path.relative_to(root).as_posix()
        try:
            lab.validate_files(root, {name: files[name]})
            plan = lab.read(path)
            env = plan["environment"]
            scopes.add(_scope(env["commit"], env["host_commit"], plan["origin"]))
        except (KeyError, TypeError, ValueError, OSError):
            continue
    return scopes


def pending(runs, submissions):
    """Recompute matching local anomalies. No device, Hub or archive writes on read."""
    targets = {}
    for sub in submissions:
        key = _scope(sub["base_commit"], sub["host_commit"], sub)
        targets.setdefault(key, []).append(sub["submission_id"])
    alerts = {}
    for manifest in sorted((Path(runs) / ".regions").glob("trial-*/manifest.json")):
        root = manifest.parent
        # Use only the small headers to select archives for full replay. A damaged
        # trial must not prevent the board from displaying unrelated submissions.
        matching = set()
        headers_valid = False
        try:
            env = lab.read(root / "baseline/plan.json")["environment"]
            entries = lab.read(root / "batch.json")["candidates"]
            for entry in entries:
                key = _scope(env["commit"], env["host_commit"], entry)
                matching.update(targets.get(key, []))
            files = lab.read(manifest)
            lab.validate_files(root, {name: files[name] for name in ("baseline/plan.json", "batch.json")})
            headers_valid = True
            if not matching:
                continue
            lab.validate_files(root, {"summary.json": files["summary.json"]})
            if not any(row["mismatches"] for row in lab.read(root / "summary.json")["rows"]):
                continue
            result = report(root)
            for entry in result["candidates"]:
                key = _scope(result["engine_commit"], result["host_commit"], entry)
                alert = _alert(result, entry)
                if key not in targets or not alert:
                    continue
                review = _review_path(root, alert)
                if review.is_symlink() or review.exists():
                    try:
                        if review.is_symlink():
                            raise ValueError("区域预筛复核凭据不能使用符号链接")
                        receipt = lab.read(review)
                        if (receipt["alert"] != alert or not isinstance(receipt["reason"], str)
                                or not receipt["reason"].strip() or not receipt["reviewer"] or not receipt["reviewed_at"]):
                            raise ValueError("区域预筛复核凭据不一致")
                        continue
                    except (KeyError, TypeError, ValueError, OSError) as exc:
                        alert = dict(alert, integrity_error=str(exc))
                for sid in targets[key]:
                    alerts.setdefault(sid, []).append(alert)
        except (KeyError, TypeError, ValueError, OSError, IndexError) as exc:
            if not headers_valid and (scopes := _recover_scopes(root)):
                matching = {sid for key in scopes for sid in targets.get(key, [])}
            elif not matching:
                warnings.warn(f"无法关联区域预筛 {root.name}，请检查原件 {exc}", stacklevel=2)
            for sid in matching:
                alerts.setdefault(sid, []).append({"trial": root.name, "integrity_error": str(exc)})
    return alerts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trial", type=Path)
    parser.add_argument("--resolve", metavar="FLAG", help="人工复核候选首差后，仅解除本批次该开关的本机待核状态")
    parser.add_argument("--reason", help="复核证据及解除原因，不会清除 Hub 已确认反例")
    args = parser.parse_args()
    if (args.resolve is None) != (args.reason is None):
        parser.error("--resolve 和 --reason 需要同时指定")
    result = report(args.trial) if args.resolve is None else resolve(args.trial, args.resolve, args.reason)
    print(json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False))


if __name__ == "__main__":
    main()
