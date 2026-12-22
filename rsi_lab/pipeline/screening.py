"""Prepare and measure Quick batches, then recompute and report archived results."""

import fcntl
import hashlib
import json
import statistics
import tempfile
import time
from contextlib import ExitStack, contextmanager
from pathlib import Path
from types import ModuleType

import catalog
import experience
import hub
import lab
import node
from rsi_lab.pipeline import coverage
from tools import quick_graphs, quick_value, startup
from tools import quick_submissions as quick


def prepare_local(pipeline, dest, entry, batch, sweep):
    run = lab.RUNS / entry["run"]
    with pipeline.workspace(entry["workspace"]):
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
                    rounds=sum(w["rounds"] for w in workloads),
                    order=[pipeline.B1] if batch["shared_baseline"] else ["R0", pipeline.B1],
                    flag=entry["flag"], patch_sha256=entry["binding"]["patch_sha256"],
                    screen_script_sha256=pipeline.digest(Path(quick.__file__)),
                    runtime_env_sha256=pipeline.digest(Path(lab.NODE_CFG["runtime_env"])),
                    **pipeline._inspection_options(batch))
        if batch["fast_start"]:
            if work["engine"].get("safetensors_load_strategy") or work["engine"].get("model_loader_extra_config"):
                raise ValueError("快速启动需要默认的 Safetensors 配置")
            work["engine"] = dict(work["engine"], language_model_only=True, safetensors_load_strategy="lazy")
            work.update(quick_compile_cache=False,
                        reuse_model_info=quick.can_reuse_model_info(lab.ENGINE, arms["reference"], arms["B1"]))
        if pipeline._compact_options(batch):
            quick_graphs.check_resolved(plan["engine"], lab.read(run / "profile.graph.json"))
            entry["source_profile_sha256"] = inputs["profile.graph.json"]
            work["engine"] = quick_graphs.compact_engine(work["engine"], workloads)
            if batch["compact_graphs"] != work["engine"]["compilation_config"]["cudagraph_capture_sizes"]:
                raise ValueError("精简图档位与预筛计划不一致")
            work["compact_graphs"] = {name: pipeline.digest(Path(quick_graphs.__file__).with_name(name))
                                      for name in ("quick_graphs.py", "quick_graph_worker.py")}
        dest.mkdir()
        for i in range(len(workloads)):
            (dest / str(i)).mkdir()
        pipeline.save(dest / "plan.json", work)
        pipeline.save(dest / "arms.json", arms)
        (dest / "candidate.patch").write_bytes(patch)
        (dest / pipeline._profile_name(batch)).write_bytes((run / "profile.graph.json").read_bytes())
        return quick.ArmSet(dest, lab.ENGINE, work, patch)


def validate_candidate(pipeline, entry, trial):
    run = lab.RUNS / entry["run"]
    pipeline.validate_files(run, {k: v for k, v in entry["binding"].items() if k != "patch_sha256"})
    if lab.progress.measurement_started(run):
        raise ValueError("原实验已开始计时")
    pipeline.validate_files(run, lab.read(run / "inputs.json"))
    pipeline.validate_files(run, lab.read(run / "review.json")["agent_files"])
    trial.check()


def measure_batch(pipeline, folder, batch, groups):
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
                pipeline.save(folder / "cost.json", {"locked_s": occupied, "card_minutes": occupied / 30})
    return dict(scope="pipeline_screen", acceptance_passed=None, engine_starts=batch["quick_starts"],
                shared_baseline=shared, workloads=rows, graph_sha256=graphs,
                pair_wall_s=wall, total_wall_s=occupied, total_card_minutes=occupied / 30,
                fast_start=batch["fast_start"],
                **pipeline._inspection_options(batch), **pipeline._compact_options(batch))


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


def _register_attempt(pipeline, root, runs):
    # Record the start before any preflight that can fail. Finishing an earlier
    # screen must never make it current again.
    with pipeline._attempt_lock(root):
        records = pipeline._attempts(root)
        folder = Path(tempfile.mkdtemp(prefix="trial-", dir=root)).resolve()
        records.append({"trial": folder.name, "runs": runs})
        hub._write_atomic(root / "attempts.json", {"attempts": records, "sha256": hub.canonical_sha256(records)})
        return folder, len(records)


def latest_attempt(pipeline, root, name, *, required=True):
    records = pipeline._attempts(root)
    for i in range(len(records) - 1, -1, -1):
        record = records[i]
        if name in record["runs"]:
            return root / node.sanitize_id(record["trial"], "trial"), i + 1
    if required:
        raise ValueError("未找到该实验的预筛登记，请重新预筛或用 --trial 查看历史批次")
    return None


@contextmanager
def publishing_handoff(pipeline, name, quick):
    root = lab.RUNS / ".pipeline"
    with pipeline._attempt_lock(root):
        folder, sequence = pipeline.latest_attempt(root, name)
        if (folder.name != quick["trial"] or sequence != quick["attempt"]
                or pipeline.digest(folder / "manifest.json") != quick["manifest_sha256"]):
            raise ValueError("最新预筛已变化，请重新核对后提交")
        yield


def screen(pipeline: ModuleType, batch: dict) -> Path:
    """Validate the frozen plan before registering and measuring one new Quick trial."""
    coverage.check_selection(batch, planner=pipeline.matrix.op_planner)
    root = lab.RUNS / ".pipeline"
    root.mkdir(parents=True, exist_ok=True)
    entries = batch["candidates"]
    names = [e["run"] for e in entries]
    folder, sequence = pipeline._register_attempt(root, names)
    batch = dict(batch, attempt=sequence)
    print(folder, flush=True)
    with lab.record_failure(folder, "pipeline-screen"), ExitStack() as stack:
        pipeline.save(folder / "runs.json", names)
        for entry in entries:
            if entry["workspace"]:
                engine = node.workspace_engine(entry["workspace"], lab.NODE_CFG)
                stack.enter_context(node.workspace_guard(engine, lab.NODE_CFG))
        groups = [pipeline.prepare_local(folder / f"candidate-{i}", entry, batch, folder.name)
                  for i, entry in enumerate(entries)]
        if len({(g.plan["flag"], g.plan["patch_sha256"]) for g in groups}) != len(groups):
            raise ValueError("重复的开关和补丁，请在同一个候选上增加场景")
        with pipeline.workspace(entries[0]["workspace"]):
            if not pipeline.matching_graphs(*(g.folder / pipeline._profile_name(batch) for g in groups)):
                raise ValueError("采集图配置缺失或不一致")
            for entry, trial in zip(entries, groups, strict=True):
                pipeline.validate_candidate(entry, trial)
            frozen = pipeline.evidence_files(folder)
            for entry, trial in zip(entries, groups, strict=True):
                entry["replay"] = pipeline.run_replay(trial, entry, batch["skip_replay"])
            pipeline.validate_files(folder, frozen)
            pipeline.save(folder / "pipeline.json", batch)
            summary = pipeline.measure_batch(folder, batch, groups)
            for entry, trial in zip(entries, groups, strict=True):
                pipeline.validate_candidate(entry, trial)
        pipeline.save(folder / "quick.json", summary)
        result = pipeline.recompute(folder)
        pipeline.save(folder / "report.json", result)
        pipeline.save(folder / "manifest.json", pipeline.evidence_files(folder))
    for candidate in result["candidates"]:
        experience.remember(lab.RUNS / candidate["run"], pipeline=(folder, result, candidate),
                            parent=lab.NODE_CFG.get("local_parent"))
    return folder


def _request_latency(pipeline, folder, index):
    """Only called after quick.results validated the paired inputs, tokens and timing."""
    def mean(arm):
        with (folder / str(index) / f"{arm}.jsonl").open() as stream:
            return statistics.fmean(
                pipeline.positive(req["e2e_s"]) for line in stream for req in json.loads(line)["requests"]
            )

    ref, candidate = mean("R0"), mean(pipeline.B1)
    return {"r0_s": ref, "b1_s": candidate, "gain": 1 - candidate / ref}


def recommend(pipeline, entry, rows, workloads, folder):
    selected = {w["index"]: w["case"] for w in entry["workloads"]}
    cases = [dict(row, selected_as=selected.get(i), noise_floor=workloads[i]["noise_floor"])
             for i, row in enumerate(rows)]
    index = entry["workloads"][0]["index"]
    source = cases[index]
    extra = {}
    if "optional_development_order" in entry:
        extra.update(handoff_starts=0, optional_development_starts=len(entry["optional_development_order"]))
        if source["next"] == "needs_full_verify" and source["requests"] == source["planned"]:
            latency = pipeline._request_latency(folder, index)
            if "min_e2e_gain" in entry:
                latency["min_gain"] = hub.quick_e2e_floor(entry["min_e2e_gain"])
            extra["mean_e2e"] = latency
    else:
        # Keep the exact frozen report format for pre-handoff-budget archives.
        extra["formal_starts"] = len(entry["formal_order"])
    replay_info = entry.get("replay") or {}
    replay_blocked = (
        replay_info.get("status") == "numerical_failed"
        or replay_info.get("numerical_failed") is True
        or replay_info.get("global_blocked") is True
    )
    if replay_blocked or any(r["next"] != "needs_full_verify" or r["requests"] != r["planned"] for r in cases):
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


def recompute(pipeline: ModuleType, folder: Path) -> dict:
    """Read only the archived trial. No development checkout or devices are needed."""
    batch = lab.read(folder / "pipeline.json")
    summary = lab.read(folder / "quick.json")
    entries, workloads = batch["candidates"], batch["workloads"]
    groups = [folder / f"candidate-{i}" for i in range(len(entries))]
    shared = len(entries) > 1
    base = folder / "baseline" if shared else groups[0]
    base_plan = lab.read(base / "plan.json")
    options = pipeline._inspection_options(batch)
    overlap = options.get("overlap_model_info")
    compact = pipeline._compact_options(batch)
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
            or base_plan["order"] != ["R0", "R1" if shared else pipeline.B1]):
        raise ValueError("Quick 计划与启动记录不符")
    billing = quick_value.cost(folder, summary, ([base] if shared else []) + groups, entries[0]["devices"])
    if (compact != pipeline._compact_options(summary) or bool(compact) != ("compact_graphs" in base_plan)):
        raise ValueError("精简图档位与预筛批次不一致")
    if compact:
        scripts = base_plan["compact_graphs"]
        if not isinstance(scripts, dict) or set(scripts) != {"quick_graphs.py", "quick_graph_worker.py"}:
            raise ValueError("精简图脚本摘要不完整")
        quick_value.check_graphs(folder, summary, base_plan, groups)
    else:
        pipeline.validate_files(folder, summary["graph_sha256"])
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
                or plan["order"] != ([pipeline.B1] if shared else ["R0", pipeline.B1])
                or plan.get("overlap_model_info") is not overlap
                or plan.get("compact_graphs") != base_plan.get("compact_graphs")
                or plan["engine"] != base_plan["engine"] or plan["baseline"] != base_plan["baseline"]
                or plan["patch_sha256"] != entry["binding"]["patch_sha256"]
                or pipeline.digest(dest / "candidate.patch") != plan["patch_sha256"]
                or arms["reference"] != plan["baseline"]
                or arms["B1"] != lab.read(dest / f"{pipeline.B1}.settings.json")):
            raise ValueError("候选计划、补丁或开关不匹配")
        profile = dest / pipeline._profile_name(batch)
        if compact:
            pipeline.validate_files(dest, {profile.name: entry["source_profile_sha256"]})
            # No override is permitted on the source. Use the pinned grid
            # rather than this machine's current engine configuration.
            quick_graphs.check_resolved(None, lab.read(profile))
            if plan.get("pipeline") is not True or plan.get("quick_compile_cache") is not False:
                raise ValueError("候选的精简图配置与基线不一致")
        elif not pipeline.matching_graphs(*graphs, dest / f"{pipeline.B1}.graph.json", profile):
            raise ValueError("采集、基线和候选的实测图配置不一致")
        if shared:
            pipeline.validate_files(dest, {
                f"{i}/R0.jsonl": pipeline.digest(base / str(i) / "R0.jsonl")
                for i in range(len(workloads))
            })
            if overlap and plan["reuse_model_info"]:
                pipeline.validate_files(dest, {"R0.modelinfo.json": seed_sha})
        if (entry["replay"]["status"] in ("measured", "numerical_failed")
                and pipeline.replay_result(dest / "replay", plan["patch_sha256"], entry=entry) != entry["replay"]):
            raise ValueError("算子回放复算不一致")
        rows = quick.results(dest, plan, refs)
        all_rows.extend(rows)
        results.append(pipeline.recommend(entry, rows, workloads, dest))
    if all_rows != summary["workloads"]:
        raise ValueError("Quick 结果复算不一致")
    selection = coverage.check_selection(batch, planner=pipeline.matrix.op_planner)
    return _report_summary(folder, batch, results, billing, options, compact, selection)


def _report_summary(folder, batch, results, billing, options, compact, selection):
    if selection:
        keys = (
            "selection_source",
            "selection_reason",
            "covered_cases",
            "uncovered_cases",
            "covered_baseline_us",
            "evidence_summary",
            "skipped",
            "skipped_evidence",
        )
        for entry, result in zip(batch["candidates"], results, strict=True):
            result.update({k: entry[k] for k in keys if k in entry})
    replay_minutes = sum(e["replay"].get("card_minutes", 0) for e in batch["candidates"])
    return dict(
        trial=folder.name,
        scope=batch["scope"],
        acceptance_passed=None,
        fast_start=batch["fast_start"],
        workloads=batch["workloads"],
        candidates=results,
        quick=billing,
        replay_card_minutes=replay_minutes,
        total_card_minutes=billing["card_minutes"] + replay_minutes,
        **options,
        **compact,
        **selection,
    )


def load_trial(pipeline, name, trial=None):
    node.sanitize_id(name, "run")
    root = lab.RUNS / ".pipeline"
    if trial:
        folder = root / node.sanitize_id(trial, "trial")
    else:
        folder, sequence = pipeline.latest_attempt(root, name)
    if folder.is_symlink() or not folder.name.startswith("trial-") or not (folder / "manifest.json").is_file():
        raise ValueError(f"预筛未完成，请检查 {folder}")
    files = pipeline.evidence_files(folder)
    files.pop("manifest.json")
    if files != lab.read(folder / "manifest.json"):
        raise ValueError("预筛证据已变化")
    result = pipeline.recompute(folder)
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


def report(pipeline, name, trial=None):
    dest, entry, result = pipeline.load_trial(name, trial)
    # Compare old and new runs without changing the frozen report. Waiting
    # for inspection is part of frontend startup, outside the engine timer.
    base = dest.parent / "baseline" if len(result["candidates"]) > 1 else dest
    r0 = startup.single_report(base)["arms"][0]
    if r0["status"] == "complete" and r0["before_engine_s"] is not None:
        result["r0_startup"] = {key: r0[key] for key in (
            "before_engine_s", "engine_init_s", "model_info_wait_s", "registry_inspect_s")}
        result["r0_startup"]["frontend_to_ready_s"] = r0["before_engine_s"] + r0["engine_init_s"]
    run = lab.RUNS / name
    screen_sha = pipeline.digest(dest.parent / "manifest.json")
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
            formal_sha = pipeline.digest(run / "manifest.json")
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
