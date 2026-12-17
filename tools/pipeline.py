"""Local development pipeline. Screening never produces a submission or a formal verdict."""
import argparse
from contextlib import ExitStack, contextmanager
import fcntl
import hashlib
import json
import os
from pathlib import Path
import statistics
import tempfile
import time

import catalog
import hub
import lab
import node
from evidence import digest, evidence_files, matching_graphs, positive, save, validate_files
from tools import operator_replay as replay, pipeline_matrix as matrix
from tools import quick_graphs, quick_submissions as quick, quick_value, startup

B1 = "00-0-B1"


@contextmanager
def workspace(name, *, preview=False):
    previous = lab.ENGINE, catalog.REGISTRY
    try:
        with ExitStack() as stack:
            if name:
                lab._select_workspace(name, preview_stack=stack if preview else None)
            yield
    finally:
        lab.ENGINE, catalog.REGISTRY = previous


def plan_batch(names, *, cases=None, limit=3, fast_start=False, skip_replay=False,
               overlap_model_info=False, compact_graphs=False, min_e2e_gain=None):
    if not names or len(names) != len(set(names)):
        raise ValueError("需要不重复的实验编号")
    if overlap_model_info and not fast_start:
        raise ValueError("--overlap-model-info 需要 --fast-start")
    if compact_graphs and not fast_start:
        raise ValueError("--compact-graphs 需要 --fast-start")
    entries = []
    for name in names:
        run = lab.RUNS / node.sanitize_id(name, "run")
        plan = lab.read(run / "plan.json")
        if run.is_symlink() or lab.progress._review_parent(run, plan) != lab.NODE_CFG.get("local_parent"):
            raise ValueError("请在原采集的父工作区运行")
        if overlap_model_info and (plan["engine"].get("worker_cls")
                                   or "cudagraph_capture_sizes" in plan["engine"].get("compilation_config", {})):
            raise ValueError("开发预筛并行检查需要默认图配置与快速启动")
        entry = matrix.select(run, plan, cases, limit)
        if min_e2e_gain is not None:
            entry["min_e2e_gain"] = hub.quick_e2e_floor(min_e2e_gain)
        lab._parse_tp2_devices(plan["devices"])
        env = plan["environment"]
        identity = hub.canonical_sha256([
            plan["devices"], plan["engine"], plan["baseline"], {k: v for k, v in env.items() if k != "source"},
        ])
        if entries and (
            entries[0]["environment_sha256"] != identity or entries[0]["workloads"][0]["phase"] != plan["phase"]
        ):
            raise ValueError("共享预筛要求相同阶段、环境、基线、设备与引擎配置")
        entry.update(environment_sha256=identity, plan_sha256=digest(run / "plan.json"))
        entries.append(entry)
    workloads = matrix.combine(entries)
    shared = len(entries) > 1
    batch = {
        "scope": "pipeline_screen", "acceptance_passed": None, "candidates": entries,
        "workloads": workloads, "fast_start": fast_start, "skip_replay": skip_replay,
        **({"overlap_model_info": True} if overlap_model_info else {}),
        "shared_baseline": shared, "quick_starts": len(entries) + 1 + int(shared),
        "stages": ["check", "optional_replay", "quick", "submit --from-quick", "confirm", "attest"],
    }
    if compact_graphs:
        # All candidates share the same engine. Plan once over the *union* of
        # measured shapes, including controls selected for other candidates.
        engine = quick_graphs.compact_engine(dict(plan["engine"], language_model_only=True), workloads)
        batch["compact_graphs"] = engine["compilation_config"]["cudagraph_capture_sizes"]
    return batch


def _profile_name(batch):
    # The worker compares profile.graph.json to each arm in its directory.
    # A full-grid source profile is separate evidence, never a compact arm.
    return "source-profile.json" if "compact_graphs" in batch else "profile.graph.json"


def _compact_options(batch):
    if "compact_graphs" not in batch:
        return {}
    if batch.get("fast_start") is not True:
        raise ValueError("--compact-graphs 需要 --fast-start")
    return {"compact_graphs": batch["compact_graphs"]}


def _inspection_options(batch):
    # Keep the old serialized report and handoff format when the option is absent.
    if "overlap_model_info" not in batch:
        return {}
    if batch["overlap_model_info"] is not True or batch.get("fast_start") is not True:
        raise ValueError("--overlap-model-info 需要 --fast-start")
    return {"overlap_model_info": True}


def prepare_local(dest, entry, batch, sweep):
    run = lab.RUNS / entry["run"]
    with workspace(entry["workspace"]):
        plan, review, patch, frozen = lab.checked_candidate(run)
        if (frozen["plan.json"] != entry["plan_sha256"] or review["flag"] != entry["flag"]
                or review["target"] != entry["target"] or review["method"] != entry["method"].strip().casefold()):
            raise ValueError("预筛计划与候选不一致")
        if plan["engine"] != lab.engine_config() or plan["baseline"] != catalog.switches():
            raise ValueError("采集配置与当前基线不一致")
        if plan["engine"]["enable_prefix_caching"]:
            raise ValueError("批量 Quick 要求禁用前缀缓存")
        inputs = lab.read(run / "inputs.json")
        if "profile.graph.json" not in inputs:
            raise ValueError("缺少绑定的采集图配置，请重新采集")
        entry["binding"] = dict(frozen, patch_sha256=hashlib.sha256(patch).hexdigest())
        arms = {"reference": plan["baseline"], "B1": catalog.switches(entry["flag"], True)}
        workloads = batch["workloads"]
        work = dict(plan, quick=True, pipeline=True, sweep=sweep, screen_workloads=workloads,
                    rounds=sum(w["rounds"] for w in workloads), order=[B1] if batch["shared_baseline"] else ["R0", B1],
                    flag=entry["flag"], patch_sha256=entry["binding"]["patch_sha256"],
                    screen_script_sha256=digest(Path(quick.__file__)),
                    runtime_env_sha256=digest(Path(lab.NODE_CFG["runtime_env"])), **_inspection_options(batch))
        if batch["fast_start"]:
            if work["engine"].get("safetensors_load_strategy") or work["engine"].get("model_loader_extra_config"):
                raise ValueError("快速启动需要默认的 Safetensors 配置")
            work["engine"] = dict(work["engine"], language_model_only=True, safetensors_load_strategy="lazy")
            work.update(quick_compile_cache=False,
                        reuse_model_info=quick.can_reuse_model_info(lab.ENGINE, arms["reference"], arms["B1"]))
        if _compact_options(batch):
            quick_graphs.check_resolved(plan["engine"], lab.read(run / "profile.graph.json"))
            entry["source_profile_sha256"] = inputs["profile.graph.json"]
            work["engine"] = quick_graphs.compact_engine(work["engine"], workloads)
            if batch["compact_graphs"] != work["engine"]["compilation_config"]["cudagraph_capture_sizes"]:
                raise ValueError("精简图档位与预筛计划不一致")
            work["compact_graphs"] = {name: digest(Path(quick_graphs.__file__).with_name(name))
                                      for name in ("quick_graphs.py", "quick_graph_worker.py")}
        dest.mkdir()
        for i in range(len(workloads)):
            (dest / str(i)).mkdir()
        save(dest / "plan.json", work)
        save(dest / "arms.json", arms)
        (dest / "candidate.patch").write_bytes(patch)
        (dest / _profile_name(batch)).write_bytes((run / "profile.graph.json").read_bytes())
        return quick.ArmSet(dest, lab.ENGINE, work, patch)


def run_replay(trial, entry, skip):
    if skip or not entry["replay_supported"]:
        return {"status": "skipped", "reason": "explicit" if skip else "unsupported"}
    run = lab.RUNS / entry["run"]
    source = lab.read(run / "plan.json")
    env = source["environment"]
    descriptor = dict(run=run.name, base_commit=env["commit"], host_commit=env["host_commit"],
                      binding_sha256=hub.canonical_sha256(entry["binding"]),
                      workload_sha256=hub.workload_sha256(source))
    try:
        trace = replay.extract(run, descriptor)
    except ValueError as exc:
        # Missing replay coverage does not disqualify an engine test.
        return {"status": "skipped", "reason": str(exc)}
    folder = trial.folder / "replay"
    folder.mkdir()
    plan = replay.replay_plan([trace], source["devices"], trial.plan["patch_sha256"])
    save(folder / "replay.json", plan)
    owner = dict(source["node"], run=run.name, scope="experiment", stage="pipeline-replay")
    replay.measure(folder, trial, plan, owner)
    result = replay_result(folder, plan["patch_sha256"])
    save(folder / "summary.json", result)
    return result


def replay_result(folder, patch_sha256):
    plan = lab.read(folder / "replay.json")
    if plan["patch_sha256"] != patch_sha256 or plan["scope"] != "operator_replay":
        raise ValueError("回放补丁不匹配")
    stats = replay.summarize(plan, [lab.read(folder / f"rank-{r}.json") for r in (0, 1)])
    return {"status": "measured", "card_minutes": lab.read(folder / "cost.json")["card_minutes"],
            "shapes": plan["shapes"], "gain_by_rows": {str(k): v["paired_gain"] for k, v in stats.items()}}


def validate_candidate(entry, trial):
    run = lab.RUNS / entry["run"]
    validate_files(run, {k: v for k, v in entry["binding"].items() if k != "patch_sha256"})
    if lab.progress.measurement_started(run):
        raise ValueError("原实验已开始计时")
    validate_files(run, lab.read(run / "inputs.json"))
    validate_files(run, lab.read(run / "review.json")["agent_files"])
    trial.check()


def measure_batch(folder, batch, groups):
    first = groups[0]
    shared = batch["shared_baseline"]
    devices = first.plan["devices"]
    owner = dict(first.plan["node"], run=folder.name, sweep=folder.name, stage="pipeline-quick", scope="experiment")
    with lab.reference_source(first.plan, engine=first.engine) as clean:
        baseline = first
        if shared:
            common = dict(first.plan)
            for key in ("flag", "patch_sha256"):
                common.pop(key)
            if batch["fast_start"]:
                # R1 uses the same clean source as R0 even when no candidate is eligible.
                common["reuse_model_info"] = bool(batch.get("overlap_model_info")) or any(
                    group.plan["reuse_model_info"] for group in groups)
            baseline = quick.reference(folder / "baseline", common, clean, batch["workloads"], ["R0", "R1"])
            if baseline.plan["environment"] != dict(first.plan["environment"], source=str(clean)):
                raise ValueError("共享基线与采集环境不一致")
        with node.acquire_devices(lab._parse_tp2_devices(devices), owner, lab.NODE_CFG["locks_dir"]):
            start = time.monotonic()
            try:
                rows, wall, graphs = quick.measure(folder, groups, baseline, None, clean, shared)
            finally:
                occupied = time.monotonic() - start
                save(folder / "cost.json", {"locked_s": occupied, "card_minutes": occupied / 30})
    return dict(scope="pipeline_screen", acceptance_passed=None, engine_starts=batch["quick_starts"],
                shared_baseline=shared, workloads=rows, graph_sha256=graphs,
                pair_wall_s=wall, total_wall_s=occupied, total_card_minutes=occupied / 30,
                fast_start=batch["fast_start"], **_inspection_options(batch), **_compact_options(batch))


@contextmanager
def _attempt_lock(root):
    # Serialize registration and final publication, never the NPU work or evidence replay.
    with (root / ".attempts.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        yield


def _attempts(root):
    path = root / "attempts.json"
    if path.is_symlink():
        raise ValueError("预筛登记文件不能是符号链接")
    if not path.exists():
        return []
    index = lab.read(path)
    records = index.get("attempts") if isinstance(index, dict) else None
    if not isinstance(records, list) or index.get("sha256") != hub.canonical_sha256(records):
        raise ValueError("预筛登记校验失败，无法确认最新批次")
    return records


def _register_attempt(root, runs):
    # Record the start before any preflight that can fail. Finishing an earlier
    # screen must never make it current again.
    with _attempt_lock(root):
        records = _attempts(root)
        folder = Path(tempfile.mkdtemp(prefix="trial-", dir=root)).resolve()
        records.append({"trial": folder.name, "runs": runs})
        hub._write_atomic(root / "attempts.json", {"attempts": records, "sha256": hub.canonical_sha256(records)})
        return folder, len(records)


def latest_attempt(root, name, *, required=True):
    records = _attempts(root)
    for i in range(len(records) - 1, -1, -1):
        record = records[i]
        if name in record["runs"]:
            return root / node.sanitize_id(record["trial"], "trial"), i + 1
    if required:
        raise ValueError("未找到该实验的预筛登记，请重新预筛或用 --trial 查看历史批次")
    return None


@contextmanager
def publishing_handoff(name, quick):
    root = lab.RUNS / ".pipeline"
    with _attempt_lock(root):
        folder, sequence = latest_attempt(root, name)
        if (folder.name != quick["trial"] or sequence != quick["attempt"]
                or digest(folder / "manifest.json") != quick["manifest_sha256"]):
            raise ValueError("最新预筛已变化，请重新核对后提交")
        yield


def screen(batch):
    root = lab.RUNS / ".pipeline"
    root.mkdir(parents=True, exist_ok=True)
    entries = batch["candidates"]
    names = [e["run"] for e in entries]
    folder, sequence = _register_attempt(root, names)
    batch = dict(batch, attempt=sequence)
    print(folder, flush=True)
    with lab.record_failure(folder, "pipeline-screen"), ExitStack() as stack:
        save(folder / "runs.json", names)
        for entry in entries:
            if entry["workspace"]:
                engine = node.workspace_engine(entry["workspace"], lab.NODE_CFG)
                stack.enter_context(node.workspace_guard(engine, lab.NODE_CFG))
        groups = [prepare_local(folder / f"candidate-{i}", entry, batch, folder.name)
                  for i, entry in enumerate(entries)]
        if len({(g.plan["flag"], g.plan["patch_sha256"]) for g in groups}) != len(groups):
            raise ValueError("重复的开关和补丁，请在同一个候选上增加场景")
        with workspace(entries[0]["workspace"]):
            if not matching_graphs(*(g.folder / _profile_name(batch) for g in groups)):
                raise ValueError("采集图配置缺失或不一致")
            for entry, trial in zip(entries, groups, strict=True):
                validate_candidate(entry, trial)
            frozen = evidence_files(folder)
            for entry, trial in zip(entries, groups, strict=True):
                entry["replay"] = run_replay(trial, entry, batch["skip_replay"])
            validate_files(folder, frozen)
            save(folder / "pipeline.json", batch)
            summary = measure_batch(folder, batch, groups)
            for entry, trial in zip(entries, groups, strict=True):
                validate_candidate(entry, trial)
        save(folder / "quick.json", summary)
        result = recompute(folder)
        save(folder / "report.json", result)
        save(folder / "manifest.json", evidence_files(folder))
    return folder


def _request_latency(folder, index):
    """Only called after quick.results validated the paired inputs, tokens and timing."""
    def mean(arm):
        with (folder / str(index) / f"{arm}.jsonl").open() as stream:
            return statistics.fmean(positive(req["e2e_s"]) for line in stream
                                    for req in json.loads(line)["requests"])

    ref, candidate = mean("R0"), mean(B1)
    return {"r0_s": ref, "b1_s": candidate, "gain": 1 - candidate / ref}


def recommend(entry, rows, workloads, folder):
    selected = {w["index"]: w["case"] for w in entry["workloads"]}
    cases = [dict(row, selected_as=selected.get(i), noise_floor=workloads[i]["noise_floor"])
             for i, row in enumerate(rows)]
    index = entry["workloads"][0]["index"]
    source = cases[index]
    extra = {}
    if "optional_development_order" in entry:
        extra.update(handoff_starts=0, optional_development_starts=len(entry["optional_development_order"]))
        if source["next"] == "needs_full_verify" and source["requests"] == source["planned"]:
            latency = _request_latency(folder, index)
            if "min_e2e_gain" in entry:
                latency["min_gain"] = hub.quick_e2e_floor(entry["min_e2e_gain"])
            extra["mean_e2e"] = latency
    else:
        # Keep the exact frozen report format for pre-handoff-budget archives.
        extra["formal_starts"] = len(entry["formal_order"])
    if any(r["next"] != "needs_full_verify" or r["requests"] != r["planned"] for r in cases):
        action = "blocked"
    elif source["gain_vs_R0"] <= source["noise_floor"] + 1e-12:
        action = "defer"
    elif any(r["gain_vs_R0"] < -r["noise_floor"] - 1e-12 for r in cases):
        action = "review_tradeoff"
    elif "min_e2e_gain" in entry and extra["mean_e2e"]["gain"] <= entry["min_e2e_gain"] + 1e-12:
        action = "defer"
    else:
        action = "verify"
    if "optional_development_order" in entry:
        extra["next_step"] = {"verify": "submit --from-quick", "blocked": "inspect"}.get(action, "defer")
    return dict(run=entry["run"], flag=entry["flag"], patch_sha256=entry["binding"]["patch_sha256"],
                replay=entry["replay"], cases=cases, recommendation=action,
                acceptance_passed=None, **extra)


def recompute(folder):
    """Read only the archived trial. No development checkout or devices are needed."""
    batch = lab.read(folder / "pipeline.json")
    summary = lab.read(folder / "quick.json")
    entries, workloads = batch["candidates"], batch["workloads"]
    groups = [folder / f"candidate-{i}" for i in range(len(entries))]
    shared = len(entries) > 1
    base = folder / "baseline" if shared else groups[0]
    base_plan = lab.read(base / "plan.json")
    options = _inspection_options(batch)
    overlap = options.get("overlap_model_info")
    compact = _compact_options(batch)
    if summary.get("overlap_model_info") is not overlap or base_plan.get("overlap_model_info") is not overlap:
        raise ValueError("并行检查模型描述与预筛计划不一致")
    if overlap or compact:
        engine = base_plan["engine"]
        if (base_plan.get("pipeline") is not True or base_plan.get("quick_compile_cache") is not False
                or not engine.get("language_model_only") or engine.get("safetensors_load_strategy") != "lazy"):
            raise ValueError("并行检查模型描述或精简图档位需要快速预筛")
    if overlap:
        seed_sha = quick_value.inspection_digest(base, True)
    if (lab.read(folder / "runs.json") != [e["run"] for e in entries]
            or batch["scope"] != "pipeline_screen" or summary["scope"] != batch["scope"]
            or summary["acceptance_passed"] is not None or summary["shared_baseline"] != shared
            or summary["engine_starts"] != batch["quick_starts"]
            or base_plan["screen_workloads"] != workloads
            or base_plan["order"] != ["R0", "R1" if shared else B1]):
        raise ValueError("Quick 计划与启动记录不符")
    billing = quick_value.cost(folder, summary, ([base] if shared else []) + groups, entries[0]["devices"])
    if (compact != _compact_options(summary) or bool(compact) != ("compact_graphs" in base_plan)):
        raise ValueError("精简图档位与预筛批次不一致")
    if compact:
        scripts = base_plan["compact_graphs"]
        if not isinstance(scripts, dict) or set(scripts) != {"quick_graphs.py", "quick_graph_worker.py"}:
            raise ValueError("精简图脚本摘要不完整")
        quick_value.check_graphs(folder, summary, base_plan, groups)
    else:
        validate_files(folder, summary["graph_sha256"])
    graphs = [base / "R0.graph.json"]
    refs = None
    if shared:
        graphs.append(base / "R1.graph.json")
        refs = {hub.workload_sha256(w): base / str(i) for i, w in enumerate(workloads)}
    all_rows, results = [], []
    for entry, dest in zip(entries, groups, strict=True):
        plan = lab.read(dest / "plan.json")
        arms = lab.read(dest / "arms.json")
        if (plan["screen_workloads"] != workloads or plan["flag"] != entry["flag"]
                or plan["order"] != ([B1] if shared else ["R0", B1])
                or plan.get("overlap_model_info") is not overlap
                or plan.get("compact_graphs") != base_plan.get("compact_graphs")
                or plan["engine"] != base_plan["engine"] or plan["baseline"] != base_plan["baseline"]
                or plan["patch_sha256"] != entry["binding"]["patch_sha256"]
                or digest(dest / "candidate.patch") != plan["patch_sha256"]
                or arms["reference"] != plan["baseline"] or arms["B1"] != lab.read(dest / f"{B1}.settings.json")):
            raise ValueError("候选计划、补丁或开关不匹配")
        profile = dest / _profile_name(batch)
        if compact:
            validate_files(dest, {profile.name: entry["source_profile_sha256"]})
            # No override is permitted on the source. Use the pinned grid
            # rather than this machine's current engine configuration.
            quick_graphs.check_resolved(None, lab.read(profile))
            if plan.get("pipeline") is not True or plan.get("quick_compile_cache") is not False:
                raise ValueError("候选的精简图配置与基线不一致")
        elif not matching_graphs(*graphs, dest / f"{B1}.graph.json", profile):
            raise ValueError("采集、基线和候选的实测图配置不一致")
        if shared:
            validate_files(dest, {f"{i}/R0.jsonl": digest(base / str(i) / "R0.jsonl")
                                  for i in range(len(workloads))})
            if overlap and plan["reuse_model_info"]:
                validate_files(dest, {"R0.modelinfo.json": seed_sha})
        if (entry["replay"]["status"] == "measured"
                and replay_result(dest / "replay", plan["patch_sha256"]) != entry["replay"]):
            raise ValueError("算子回放复算不一致")
        rows = quick.results(dest, plan, refs)
        all_rows.extend(rows)
        results.append(recommend(entry, rows, workloads, dest))
    if all_rows != summary["workloads"]:
        raise ValueError("Quick 结果复算不一致")
    replay_minutes = sum(e["replay"].get("card_minutes", 0) for e in entries)
    return dict(trial=folder.name, scope=batch["scope"], acceptance_passed=None, fast_start=batch["fast_start"],
                workloads=workloads, candidates=results, quick=billing, replay_card_minutes=replay_minutes,
                total_card_minutes=billing["card_minutes"] + replay_minutes, **options, **compact)


def load_trial(name, trial=None):
    node.sanitize_id(name, "run")
    root = lab.RUNS / ".pipeline"
    if trial:
        folder = root / node.sanitize_id(trial, "trial")
    else:
        folder, sequence = latest_attempt(root, name)
    if folder.is_symlink() or not folder.name.startswith("trial-") or not (folder / "manifest.json").is_file():
        raise ValueError(f"预筛未完成，请检查 {folder}")
    files = evidence_files(folder)
    files.pop("manifest.json")
    if files != lab.read(folder / "manifest.json"):
        raise ValueError("预筛证据已变化")
    result = recompute(folder)
    if result != lab.read(folder / "report.json"):
        raise ValueError("预筛报告复算不一致")
    batch = lab.read(folder / "pipeline.json")
    if not trial and batch.get("attempt") != sequence:
        raise ValueError("预筛批次与登记顺序不一致")
    for i, entry in enumerate(batch["candidates"]):
        if entry["run"] == name:
            dest = folder / f"candidate-{i}"
            plan = lab.read(dest / "plan.json")
            if plan["environment"].get("local_parent") != lab.NODE_CFG.get("local_parent"):
                raise ValueError("请在原采集的父工作区运行")
            return dest, entry, result
    raise ValueError("指定批次没有该实验")


def report(name, trial=None):
    dest, entry, result = load_trial(name, trial)
    # Compare old and new runs without changing the frozen report. Waiting
    # for inspection is part of frontend startup, outside the engine timer.
    base = dest.parent / "baseline" if len(result["candidates"]) > 1 else dest
    r0 = startup.single_report(base)["arms"][0]
    if r0["status"] == "complete" and r0["before_engine_s"] is not None:
        result["r0_startup"] = {key: r0[key] for key in (
            "before_engine_s", "engine_init_s", "model_info_wait_s", "registry_inspect_s")}
        result["r0_startup"]["frontend_to_ready_s"] = r0["before_engine_s"] + r0["engine_init_s"]
    run = lab.RUNS / name
    screen_sha = digest(dest.parent / "manifest.json")
    candidate_sha = hub.canonical_sha256(entry["binding"])
    formal_sha = None
    if (run / "manifest.json").is_file():
        manifest = lab.read(run / "manifest.json")
        binding = entry["binding"].copy()
        binding["candidate.patch"] = binding.pop("patch_sha256")
        if any(manifest.get(k) != v for k, v in binding.items()):
            result["formal"] = {"run": name, "status": "different_candidate"}
        else:
            verdict = lab.validate_result(run)
            formal_sha = digest(run / "manifest.json")
            result["formal"] = dict(run=name, verdict=verdict["verdict"], manifest_sha256=formal_sha,
                                    submissions=[], confirmations=[])
    for sub in hub.list_submissions():
        quick = (sub.get("evidence_digests") or {}).get("quick_screening", {})
        if formal_sha and (sub.get("dev_result") or {}).get("manifest_sha256") == formal_sha:
            link = result["formal"]
        elif quick.get("manifest_sha256") == screen_sha and quick.get("candidate_sha256") == candidate_sha:
            link = result.setdefault("handoff", dict(run=name, submissions=[], confirmations=[]))
        else:
            continue
        sid = sub["submission_id"]
        checked, _ = hub.load_submission(sid)
        if checked["patch_sha256"] != entry["binding"]["patch_sha256"]:
            raise ValueError("预筛补丁与提交不一致")
        link["submissions"].append(sid)
        for record in hub.list_verifications(sid):
            hub.validate_verification_record(record, checked)
            link["confirmations"].append({k: record.get(k) for k in (
                "submission_id", "run_id", "independent", "verdict", "attribution_verdict",
            )})
    return result


def admitted(name, trial=None, *, audit=False):
    dest, entry, result = load_trial(name, trial)
    row = next(c for c in result["candidates"] if c["run"] == name)
    action = row["recommendation"]
    if action == "blocked":
        raise ValueError("预筛不可比，请检查输出、顺序和基线漂移")
    if action != "verify" and not audit:
        raise ValueError(f"预筛建议 {action}，抽检请使用 pipeline verify {name} --audit")
    plan = lab.read(dest / "plan.json")
    if digest(Path(lab.NODE_CFG["runtime_env"])) != plan["runtime_env_sha256"]:
        raise ValueError("运行环境已变化，请重新预筛")
    return dest, entry, result, row


def handoff(name):
    """Only the latest comparable, positive screen can replace a developer ABBA run."""
    dest, entry, result, row = admitted(name)
    run = lab.RUNS / name
    plan, review, patch, frozen = lab.checked_candidate(run)
    binding = dict(frozen, patch_sha256=hashlib.sha256(patch).hexdigest())
    if (binding != entry["binding"] or plan.get("workspace") != entry["workspace"]
            or review["flag"] != entry["flag"] or plan["baseline"] != catalog.switches()):
        raise ValueError("候选已变化，请重新预筛")
    quick_value.check_switches(dest, entry["flag"], plan["baseline"])
    index = entry["workloads"][0]["index"]
    source = row["cases"][index]
    if (source["selected_as"] != "source"
            or hub.workload_sha256(result["workloads"][index]) != hub.workload_sha256(plan)):
        raise ValueError("预筛与提交的原始负载不一致")
    return patch, dict(
        **({"mean_e2e": row["mean_e2e"]} if "mean_e2e" in row else {}),
        trial=result["trial"], attempt=lab.read(dest.parent / "pipeline.json")["attempt"],
        manifest_sha256=digest(dest.parent / "manifest.json"),
        candidate_sha256=hub.canonical_sha256(binding), fast_start=result["fast_start"],
        primary=plan["primary"], gain_vs_R0=source["gain_vs_R0"], noise_floor=source["noise_floor"],
        cases=len(row["cases"]), acceptance_passed=None, **_inspection_options(result), **_compact_options(result),
    )


def verify(name, trial=None, *, audit=False):
    dest, entry, _, _ = admitted(name, trial, audit=audit)
    run = lab.RUNS / name
    with workspace(entry["workspace"]):
        plan = lab.read(dest / "plan.json")
        quick_value.check_switches(dest, entry["flag"], plan["baseline"])
        with lab.record_failure(run, "verify"):
            lab.verify(run, expected=entry["binding"])
        return lab.validate_result(run)


def _confirmation_row(root, sid, devices):
    """Recompute the specified submission only after validating its whole Quick batch."""
    if not (root / "quick.json").is_file():
        raise ValueError("请指定已完成的提交预筛批次目录")
    frozen = evidence_files(root)
    batch = quick_value.load_batch(root)
    summary = lab.read(root / "quick.json")
    shared = summary.get("shared_baseline", False)
    plan = lab.read((root / "baseline" if shared else root) / "plan.json")
    rows = [row for row in batch["rows"] if row["submission_id"] == sid]
    if len(rows) != 1:
        raise ValueError(f"预筛批次 {root.name} 未包含提交 {sid}")
    row = rows[0]
    saved = next(w for w in summary["workloads"] if w["submission_id"] == sid)
    if saved["next"] != row["next"] or saved["gain_vs_R0"] != row["gain"]:
        raise ValueError("预筛摘要与逐请求复算结果不一致")

    # Reconstruct only supported Quick overrides. Never forward them to the formal run.
    engine = lab.engine_config()
    if summary.get("text_only"):
        engine["language_model_only"] = True
    if summary.get("safetensors_load_strategy") == "lazy":
        engine["safetensors_load_strategy"] = "lazy"
    if "compact_graphs" in plan:
        validate_files(Path(quick.__file__).parent, plan["compact_graphs"])
        engine = quick_graphs.compact_engine(engine, plan["screen_workloads"])
    if summary.get("tp2_shards", {}).get("used"):
        quick_value.check_tp2_pair(root, plan, summary)
        engine["worker_cls"] = plan["engine"]["worker_cls"]
    if (plan["devices"] != devices or plan["engine"] != engine or plan["baseline"] != catalog.switches()
            or plan.get("screen_script_sha256") != digest(Path(quick.__file__))
            or plan.get("runtime_env_sha256") != digest(Path(lab.NODE_CFG["runtime_env"]))):
        raise ValueError("预筛设备、引擎、基线或脚本与当前配置不一致")
    # The temporary checkout was removed after screening. Everything else must still match.
    current = lab.snapshot(plan)
    if current != dict(plan["environment"], source=current["source"]):
        raise ValueError("预筛环境已变化，请重新预筛")
    for path in root.rglob("*.command.json"):
        command = lab.read(path)
        kind = "candidate" if path.name == f"{B1}.command.json" else "clean"
        if command.get("source_kind") != kind or command.get("commit") != current["commit"]:
            raise ValueError(f"预筛源码或基线提交不匹配 {path.name}")
    if not shared and not matching_graphs(root / "R0.graph.json", root / f"{B1}.graph.json"):
        row = dict(row, next="incomparable_graph", gain=None)
    validate_files(root, frozen)
    return dict(row, trial=root.name, batch_id=batch["batch_id"], batch_starts=batch["starts"],
                batch_card_minutes=batch["card_minutes"])


def confirmation_plan(sid, batches, devices, *, run_name=None, audit=False):
    """Decide before creating a lease, run, workspace or device reservation."""
    sub, _, task, _, workload, verifier, verify_id, _ = lab._preflight_verification(
        sid, run_name=run_name, devices=devices)
    evidence = hub.evaluate_submission(sub, hub.list_verifications(sid), task)
    latest = hub.latest_submissions(hub.list_submissions(task["task_id"]))
    stage = hub.inactive_reason(task, sid, latest) or evidence["stage"]
    independent = any(verifier[k] != sub["author"][k] for k in ("node_id", "agent_id"))
    if sid in hub.active_verifications(hub.HUB):
        stage = "verifying"
    elif task["status"] == "promoted" and stage == "promote":
        stage = "promoted"
    # An independent measurement can upgrade a self result. A second self
    # measurement cannot do that or replace pending attribution.
    eligible = stage in ("verify", "retest") or (
        independent and stage in ("attest_self", "promote_self", "self_verified"))
    if batches is None and audit:
        raise ValueError("--audit 需要指定 --quick-batch")
    rows = [_confirmation_row(path.resolve(), sid, devices) for path in batches or ()]
    if (batches is not None and not rows) or len({row["batch_id"] for row in rows}) != len(rows):
        raise ValueError("请提供非空且启动记录不重复的预筛批次")
    # A single positive observation keeps the candidate in contention. Never average
    # different launches or use a higher screening floor to hide a smaller formal target.
    blockers = [] if eligible else [stage]
    blockers.extend(row["next"] for row in rows if row["next"] != "needs_full_verify")
    if blockers or evidence["failures"]:
        action = "blocked"
    elif rows and all(row["gain"] <= min(row["noise_floor"], workload["noise_floor"]) + 1e-12 for row in rows):
        action = "defer"
    else:
        action = "confirm"
    starts = len(lab.schedule(workload["blocks"]))
    admitted = action == "confirm" or (audit and action == "defer")
    return {
        "scope": "confirmation_plan", "acceptance_passed": None, "submission_id": sid, "devices": devices,
        "verify_id": verify_id, "stage": stage, "independent": independent,
        "flag": sub["flag"], "patch_sha256": sub["patch_sha256"], "formal_workload": workload,
        "screen_workload_sha256": sub["workload_sha256"], "observations": rows,
        "failures": evidence["failures"], "blocked_by": blockers, "recommendation": action, "audit": audit,
        "formal_starts": starts, "planned_starts": starts if admitted else 0,
    }


def main(argv):
    parser = argparse.ArgumentParser(prog="lab.py pipeline", description="研发候选分级验证")
    stages = parser.add_subparsers(dest="stage", required=True)
    for stage in ("plan", "screen"):
        cmd = stages.add_parser(stage, help="预览矩阵和预算" if stage == "plan" else "可选算子回放与批量 Quick")
        cmd.add_argument("runs", nargs="+")
        cmd.add_argument("--min-e2e-gain", type=float, help="原场景平均整请求耗时降幅须严格超过该比例，如 0.03")
        choice = cmd.add_mutually_exclusive_group()
        choice.add_argument("--limit", type=int, default=3, help="每个候选的自动场景上限，含原实验")
        choice.add_argument("--cases", nargs="+", help="在原实验外指定固定场景")
        cmd.add_argument("--skip-replay", action="store_true")
        cmd.add_argument("--compact-graphs", action="store_true", help="按整批固定负载精简图捕获，需 --fast-start")
        cmd.add_argument("--fast-start", action="store_true", help="仅为本次 Quick 启用快速启动")
        cmd.add_argument("--overlap-model-info", action="store_true",
                         help="在干净 R0 导入前端时并行检查模型描述，需 --fast-start")
    for stage in ("report", "verify"):
        cmd = stages.add_parser(stage, help="复算预筛证据" if stage == "report" else "在原实验上完整验证")
        cmd.add_argument("run")
        cmd.add_argument("--trial", help="指定批次，默认最近一次尝试")
        if stage == "verify":
            cmd.add_argument("--audit", action="store_true", help="抽检弱信号或有权衡的候选")
    cmd = stages.add_parser("confirm", help="通过现有 verify-submission 独立复验已提交候选")
    cmd.add_argument("submission_id")
    cmd.add_argument("--devices")
    cmd.add_argument("--run")
    cmd.add_argument("--workspace")
    cmd.add_argument("--keep-workspace", action="store_true", help="保留复验工作区供 L4 归因")
    cmd.add_argument("--quick-batch", type=Path, action="append", help="复算本机提交预筛目录，可重复指定")
    cmd.add_argument("--audit", action="store_true", help="抽检预筛建议暂缓的提交，仍须完整复验")
    lease = cmd.add_mutually_exclusive_group(required=True)
    lease.add_argument("--preview", action="store_true", help="检查当前复验阶段、可选预筛证据与启动预算")
    lease.add_argument("--claim", action="store_true", help="通过 Git 认领复验")
    lease.add_argument("--local-only", action="store_true", help="离线复验，手动同步")
    args = parser.parse_args(argv)
    if args.stage == "confirm":
        if lab.NODE_CFG.get("local_parent") and args.claim:
            raise ValueError("本机父工作区仅支持 --local-only")
        if args.audit and not args.quick_batch:
            parser.error("--audit 需要指定 --quick-batch")
        devices = args.devices or os.environ.get("ASCEND_RT_VISIBLE_DEVICES", "0,1")
        with workspace(args.workspace, preview=True):
            plan = confirmation_plan(args.submission_id, args.quick_batch, devices,
                                     run_name=args.run, audit=args.audit)
        if args.preview:
            return lab._print_json(plan)
        if plan["recommendation"] == "blocked":
            reasons = ", ".join(plan["blocked_by"] + plan["failures"])
            if plan["stage"] in plan["blocked_by"]:
                raise ValueError(f"当前复验阶段为 {plan['stage']}，本次不启动，请用 --preview 查看原因")
            raise ValueError(f"预筛不可比或已有失败证据 ({reasons})，请用 --preview 排查")
        if not plan["planned_starts"]:
            raise ValueError("预筛收益未超过噪声下限，暂缓正式复验，抽检请加 --audit")
        if not args.quick_batch:
            return lab._dispatch_hub(["verify-submission", *argv[1:]])
        command = ["verify-submission", args.submission_id, "--claim" if args.claim else "--local-only",
                   "--devices", devices]
        if args.run:
            command.extend(["--run", args.run])
        if args.workspace:
            command.extend(["--workspace", args.workspace])
        if args.keep_workspace:
            command.append("--keep-workspace")
        return lab._dispatch_hub(command)
    if args.stage in ("plan", "screen"):
        batch = plan_batch(args.runs, cases=args.cases, limit=args.limit, min_e2e_gain=args.min_e2e_gain,
                           fast_start=args.fast_start, skip_replay=args.skip_replay,
                           overlap_model_info=args.overlap_model_info, compact_graphs=args.compact_graphs)
        output = batch if args.stage == "plan" else lab.read(screen(batch) / "report.json")
    elif args.stage == "report":
        output = report(args.run, args.trial)
    else:
        output = verify(args.run, args.trial, audit=args.audit)
    lab._print_json(output)
