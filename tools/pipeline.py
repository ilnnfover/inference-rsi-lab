"""Local development pipeline. Screening never produces a submission or a formal verdict."""
import argparse
from contextlib import ExitStack, contextmanager
import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import statistics
import tempfile
import time

import catalog
import experience
import hub
import lab
import node
from evidence import digest, evidence_files, matching_graphs, positive, save, validate_files
from tools import operator_replay as replay, pipeline_matrix as matrix
from tools.operator_lab import (
    artifacts as op_artifacts,
    compat as op_compat,
    registry as op_registry,
    service as op_service,
)
from tools.operator_lab.dispatch import audit as op_audit, selector as op_selector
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


def preview_budget(batch):
    """Count one shared screen, then each separate formal schedule if all candidates advance."""
    formal = {}
    development = 0
    for entry in batch["candidates"]:
        run = lab.RUNS / entry["run"]
        plan = lab.read(run / "plan.json")
        validate_files(run, {"plan.json": entry["plan_sha256"]})
        settings = None
        if plan.get("task_id"):
            task = hub.get_task(plan["task_id"])
            hub.assert_workload_matches(task, plan, context="预算")
            settings = task.get("confirmation")
        workload = hub.confirmation(plan, settings)
        formal[entry["run"]] = len(lab.schedule(workload["blocks"]))
        development += len(entry["optional_development_order"])
    count = sum(formal.values())
    return {
        "quick_starts": batch["quick_starts"], "handoff_starts": 0, "optional_development_starts": development,
        "formal_starts_by_run": formal, "formal_starts_if_all_advance": count,
        "total_starts_if_all_advance": batch["quick_starts"] + count,
        "break_even_fraction_of_formal_starts": batch["quick_starts"] / count,
    }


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


_INTEGRITY_ERROR_MARKERS = (
    "已变化",
    "符号链接",
    "摘要",
    "篡改",
    "冲突",
    "不符",
    "不一致",
    "数值",
    "补丁",
)
_MISSING_COVERAGE_MARKERS = (
    "缺少两卡 kernel_details.csv",
    "缺少采集",
    "采集窗口缺失",
    "未对齐",
    "缺少有效的采集图档位",
    "采集未覆盖",
    "形状、调用次数或逻辑步不匹配",
    "缺少唯一的 MM-AllReduce",
    "双卡均缺少 GDN 预处理窗口",
    "未覆盖",
    "未在对齐步中发现",
)


def _is_missing_coverage_error(exc):
    # Integrity/tampering, identity conflicts, patch/baseline mismatches, and
    # numerical failures must ALWAYS propagate — never be overridden by filenames.
    if isinstance(exc, op_registry.ConfigConflictError):
        return False
    msg = str(exc)
    if any(bad in msg for bad in _INTEGRITY_ERROR_MARKERS):
        return False
    return any(tok in msg for tok in _MISSING_COVERAGE_MARKERS)


def _resolve_entry_adapter_id(entry):
    info = entry.get("replay_adapter")
    if isinstance(info, dict) and info.get("adapter_id"):
        return info["adapter_id"]
    if entry.get("flag") == replay.FLAG and entry.get("target") == "ops/linear.py":
        return "mm_allreduce"
    res = op_registry.resolve(
        {
            "target": entry.get("target"),
            "method": entry.get("method"),
            "flag": entry.get("flag"),
            "required_capabilities": ["pipeline_replay"],
        }
    )
    return res.adapter_id if res.status == "resolved" else None


def _replay_binding(run, adapter_id, binding):
    return {
        "run": run,
        "adapter_id": adapter_id,
        "patch_sha256": binding["patch_sha256"],
        "binding_sha256": hub.canonical_sha256(binding),
    }


def _check_replay_binding(folder, plan, patch_sha256, *, expected=None, profile_sha=None):
    """Match the archive to the selected candidate before execution or offline recomputation."""
    binding = plan.get("pipeline_binding") or {}
    if expected is not None and binding != expected:
        raise ValueError("回放 pipeline_binding 与候选不一致")
    if binding.get("patch_sha256") != patch_sha256:
        raise ValueError("回放补丁不匹配")
    if (not binding.get("run") or binding.get("adapter_id") != plan["operator_id"]
            or not re.fullmatch("[0-9a-f]{64}", str(binding.get("binding_sha256")))):
        raise ValueError("回放计划与 pipeline_binding 身份不一致")
    if not plan.get("fixture_only"):
        profiles = plan.get("profiles") or []
        if len(profiles) != 1 or profiles[0].get("name") != binding["run"]:
            raise ValueError("回放采集与绑定的 run 不一致")
        profile_sha = binding.get("profile_inputs_sha256", profile_sha)
        if profile_sha is not None and profiles[0].get("inputs_sha256") != profile_sha:
            raise ValueError("回放采集摘要与候选绑定不一致")

    path = folder / "candidate.patch"
    if patch_sha256 == hashlib.sha256(b"").hexdigest():
        if plan.get("candidate_patch") is not None or path.exists() or path.is_symlink():
            raise ValueError("空补丁候选的回放目录不能含有 candidate.patch")
    else:
        if plan.get("candidate_patch") != {"file": path.name, "sha256": patch_sha256}:
            raise ValueError("回放计划缺少 candidate_patch 或与当前候选补丁不一致")
        validate_files(folder, {path.name: patch_sha256})
    for variant in plan["variants"]:
        if "patch_sha256" in variant and variant["patch_sha256"] != patch_sha256:
            raise ValueError("回放实现与当前候选补丁不一致")


def run_replay(trial, entry, skip):
    if skip or not entry["replay_supported"]:
        return {"status": "skipped", "reason": "explicit" if skip else "unsupported"}
    adapter_id = _resolve_entry_adapter_id(entry)
    if not adapter_id:
        return {"status": "skipped", "reason": "unsupported"}
    run = lab.RUNS / entry["run"]
    source = lab.read(run / "plan.json")
    env = source["environment"]
    if adapter_id == "mm_allreduce":
        descriptor = dict(run=run.name, base_commit=env["commit"], host_commit=env["host_commit"],
                          binding_sha256=hub.canonical_sha256(entry["binding"]),
                          workload_sha256=hub.workload_sha256(source))
        try:
            trace = replay.extract(run, descriptor)
        except ValueError as exc:
            if not _is_missing_coverage_error(exc):
                raise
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

    folder = trial.folder / "replay"
    patch_file = trial.folder / "candidate.patch"
    trial_patch_path = patch_file if patch_file.is_file() and patch_file.read_bytes().strip() else None
    try:
        op_service.build_experiment(
            op=adapter_id,
            profiles=[run],
            out_root=folder,
            devices=source["devices"],
            allow_derived_layout=True,
            patch_path=trial_patch_path,
        )
    except ValueError as exc:
        if not _is_missing_coverage_error(exc):
            raise
        return {"status": "skipped", "reason": str(exc)}
    plan_path = folder / "plan.json"
    plan = op_artifacts.load_json(plan_path)
    if trial.plan["patch_sha256"] != entry["binding"]["patch_sha256"]:
        raise ValueError("候选补丁与预筛绑定不一致")
    plan["pipeline_binding"] = _replay_binding(run.name, adapter_id, entry["binding"])
    _check_replay_binding(folder, plan, trial.plan["patch_sha256"], profile_sha=entry["binding"].get("inputs.json"))
    op_artifacts.save_json(plan_path, plan)
    validate_candidate(entry, trial)
    op_service.run_experiment(
        folder,
        devices=source["devices"],
        stage="discovery",
        execute=True,
        engine_override=trial.engine,
    )
    validate_candidate(entry, trial)
    op_service.fit_experiment(folder)
    result = replay_result(folder, trial.plan["patch_sha256"], entry=entry)
    save(folder / "summary.json", result)
    return result


def _replay_result_v1(folder, patch_sha256, entry):
    plan = op_artifacts.load_json(folder / "plan.json")
    op_artifacts.check_version_header(plan, expected_scope="operator_lab", expected_version=1)
    expected = profile_sha = None
    if entry is not None:
        expected = _replay_binding(entry["run"], _resolve_entry_adapter_id(entry), entry["binding"])
        profile_sha = entry["binding"].get("inputs.json")
    _check_replay_binding(folder, plan, patch_sha256, expected=expected, profile_sha=profile_sha)

    workloads = op_artifacts.load_jsonl(folder / "workloads.jsonl")
    wl_map = {w["case_id"]: w for w in workloads}
    batches_dir = folder / "batches"
    if not batches_dir.is_dir():
        raise ValueError("新格式回放缺少 batches 目录")
    card_minutes = 0.0
    batch_manifests = {}
    for bdir in sorted(p for p in batches_dir.iterdir() if p.is_dir()):
        op_artifacts.verify_manifest(bdir)
        cost = op_artifacts.load_json(bdir / "cost.json")
        cm = cost.get("card_minutes")
        if not isinstance(cm, (int, float)) or isinstance(cm, bool) or cm < 0:
            raise ValueError(f"回放批次 cost.json 无效: {bdir.name}")
        card_minutes += float(cm)
        batch_manifests[bdir.name] = digest(bdir / "manifest.json")

    cases_summary = {}
    global_blocked = False
    numerical_failed = False
    if (folder / "policy.json").is_file() and (folder / "manifest.json").is_file():
        op_service.audit_experiment(folder)
        policy = op_artifacts.load_json(folder / "policy.json")
        global_blocked = bool(policy.get("global_blocked")) or any(
            r.get("reason") in ("incorrect_variant_blocked", "heldout_incorrect_blocked", "global_correctness_block")
            or any(hc.get("status") == "incorrect" for hc in (r.get("heldout_cases") or {}).values())
            for r in policy["routes"].values()
        )
        numerical_failed = global_blocked
        policy_status = (
            "blocked"
            if global_blocked
            else (
                "proposed"
                if any(r.get("status") == "proposed" for r in policy["routes"].values())
                else "fallback"
            )
        )
        manifest_sha = digest(folder / "manifest.json")
        for cid, crec in sorted(policy["cases"].items()):
            w = wl_map.get(cid, {})
            rk = crec["route_key_id"]
            hcase = (policy["routes"][rk].get("heldout_cases") or {}).get(cid)
            metrics = (hcase or {}).get("metrics") or {}
            cases_summary[cid] = {
                "op_rows": w.get("op_rows"),
                "route_key_id": rk,
                "status": "proposed" if crec["selected_variant"] != "baseline" else "fallback",
                "selected_variant": crec["selected_variant"],
                "median_gain": metrics.get("median_gain"),
                "delta": metrics.get("delta"),
            }
    else:
        sel = op_artifacts.load_json(folder / "selection.json")
        op_artifacts.check_version_header(sel, expected_scope="operator_lab", expected_version=1)
        disc_evals, _, disc_digest, _ = op_audit._collect_stage_evals(plan, workloads, folder, "discovery")
        expected_sel = op_selector.select_discovery(plan, workloads, disc_evals, discovery_digest=disc_digest)
        if sel != expected_sel:
            raise ValueError("selection.json 与原始发现集样本复算结果不一致")
        numerical_failed = any(ev.get("status") == "incorrect" for ev in disc_evals.values()) or any(
            d.get("reason") == "incorrect_variant_blocked" for d in sel["decisions"].values()
        )
        global_blocked = numerical_failed
        policy_status = "blocked" if numerical_failed else "awaiting_heldout"
        manifest_sha = hub.canonical_sha256(batch_manifests)
        for (cid, vid), ev in sorted(disc_evals.items()):
            w = wl_map.get(cid, {})
            m = ev.get("metrics") or {}
            cases_summary[cid] = {
                "op_rows": w.get("op_rows"),
                "route_key_id": w.get("route_key_id"),
                "variant_id": vid,
                "status": ev["status"],
                "median_gain": m.get("median_gain"),
                "delta": m.get("delta"),
            }

    return {
        "scope": "operator_lab",
        "schema_version": 1,
        "stats_version": int(plan.get("stats_version", 1)),
        "status": "numerical_failed" if numerical_failed else "measured",
        "numerical_failed": numerical_failed,
        "global_blocked": global_blocked,
        "adapter_id": plan["operator_id"],
        "adapter_version": plan.get("adapter_version", "1.0"),
        "policy_status": policy_status,
        "card_minutes": card_minutes,
        "manifest_sha256": manifest_sha,
        "cases": cases_summary,
    }


def replay_result(folder, patch_sha256, *, entry=None):
    if (folder / "plan.json").is_file():
        return _replay_result_v1(folder, patch_sha256, entry)
    if (folder / "replay.json").is_file():
        plan = lab.read(folder / "replay.json")
        if plan.get("patch_sha256") != patch_sha256:
            raise ValueError("回放补丁不匹配")
        stats = op_compat.recompute_legacy_mmar(plan, [lab.read(folder / f"rank-{r}.json") for r in (0, 1)])
        return {
            "status": "measured",
            "card_minutes": lab.read(folder / "cost.json")["card_minutes"],
            "shapes": plan["shapes"],
            "gain_by_rows": {k: v["paired_gain"] for k, v in stats["results"].items()},
        }
    raise ValueError("缺少有效算子回放清单或不支持的回放版本")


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
    for candidate in result["candidates"]:
        experience.remember(lab.RUNS / candidate["run"], pipeline=(folder, result, candidate),
                            parent=lab.NODE_CFG.get("local_parent"))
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
        if (entry["replay"]["status"] in ("measured", "numerical_failed")
                and replay_result(dest / "replay", plan["patch_sha256"], entry=entry) != entry["replay"]):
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


def _confirmation_row(root, sid, devices, *, hub_root=None):
    """Recompute the specified submission only after validating its whole Quick batch."""
    if not (root / "quick.json").is_file():
        raise ValueError("请指定已完成的提交预筛批次目录")
    frozen = evidence_files(root)
    batch = quick_value.load_batch(root, hub_root=hub_root)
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
    if plan.get("profile_runtime") != lab.profile_reuse.runtime_settings(lab.NODE_CFG):
        raise ValueError("预筛运行环境摘要缺失或插件、继承开关已变化，请重新预筛")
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


def confirmation_rows(sid, batches, devices, *, hub_root=None):
    rows = [_confirmation_row(path.resolve(), sid, devices, hub_root=hub_root) for path in batches]
    if not rows or len({row["batch_id"] for row in rows}) != len(rows):
        raise ValueError("请提供非空且启动记录不重复的预筛批次")
    return rows


def confirmation_plan(sid, batches, devices, *, run_name=None, audit=False):
    """Preview the same budget used before and after acquiring the verification lease."""
    inputs, status = lab._verification_plan(sid, run_name=run_name, devices=devices, batches=batches, audit=audit)
    sub, _, _, _, workload, _, verify_id, _ = inputs
    # One charge per distinct batch, even when a baseline covers several submissions.
    rows = status["observations"]
    status["stage_eligible"] = status.pop("eligible")
    return {
        "scope": "confirmation_plan", "acceptance_passed": None, "submission_id": sid, "devices": devices,
        "observed_batch_starts": sum(r["batch_starts"] for r in rows),
        "observed_batch_card_minutes": sum(r["batch_card_minutes"] for r in rows),
        "verify_id": verify_id, "flag": sub["flag"], "patch_sha256": sub["patch_sha256"],
        "formal_workload": workload, "screen_workload_sha256": sub["workload_sha256"], **status,
    }


def build_parser():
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
    p_rep = stages.add_parser("replay", help="复用候选绑定生成或执行 Operator Lab 回放（默认预览）")
    p_rep.add_argument("run")
    p_rep.add_argument("--out", type=Path, required=True)
    p_rep.add_argument("--devices")
    p_rep.add_argument("--stage", choices=("discovery", "heldout"), default="discovery", dest="replay_stage")
    # Omitted options inherit the frozen plan on reuse or the builder defaults on first use.
    p_rep.add_argument("--rounds", type=int)
    p_rep.add_argument("--repeats", type=int)
    p_rep.add_argument("--allow-derived-layout", action="store_true", default=None)
    p_rep.add_argument("--execute", action="store_true", help="获取设备锁并实际执行双卡回放")
    p_ana = stages.add_parser("analyze", help="转发 operator_lab fit 离线复算")
    p_ana.add_argument("root", type=Path)
    p_disp = stages.add_parser("dispatch", help="转发 operator_lab audit + render")
    p_disp.add_argument("root", type=Path)
    dmode = p_disp.add_mutually_exclusive_group(required=True)
    dmode.add_argument("--test-only", action="store_true")
    dmode.add_argument("--experiment", action="store_true")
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
    return parser


def _pipeline_replay_cmd(args):
    run = lab.RUNS / node.sanitize_id(args.run, "run")
    source = lab.read(run / "plan.json")
    with workspace(source.get("workspace"), preview=not args.execute):
        return _replay_in_workspace(args, run)


def _replay_in_workspace(args, run):
    source, _review, patch, frozen = lab.checked_candidate(run)
    patch_sha = hashlib.sha256(patch).hexdigest()
    binding = dict(frozen, patch_sha256=patch_sha)
    diag = lab.read(run / "diagnosis.json")
    change = lab.read(run / "change.json")
    target = diag["target"].removeprefix("vllm_ascend/")
    res = op_registry.resolve(
        {
            "target": target,
            "method": diag["method"],
            "flag": change.get("flag") or "",
            "phase": source["phase"],
            "required_capabilities": ["pipeline_replay"],
        }
    )
    if res.status != "resolved" or not res.adapter_id:
        raise ValueError(f"当前候选不支持 Operator Lab 回放: {','.join(res.reason_codes)}")
    expected_binding = _replay_binding(run.name, res.adapter_id, binding)
    expected_binding["profile_inputs_sha256"] = digest(run / "inputs.json")
    options = {
        key: getattr(args, key)
        for key in ("devices", "rounds", "repeats", "allow_derived_layout")
        if getattr(args, key) is not None
    }
    root = args.out.resolve()
    if (root / "plan.json").is_file():
        existing = op_artifacts.load_json(root / "plan.json")
        if existing.get("operator_id") != res.adapter_id:
            raise ValueError(f"复用目录适配器不一致: 期望 {res.adapter_id!r}，实际 {existing.get('operator_id')!r}")
        _check_replay_binding(root, existing, patch_sha, expected=expected_binding)
        devices = existing["devices"]
        settings = {
            "devices": devices,
            "rounds": existing["thresholds"]["min_rounds"],
            "repeats": existing["thresholds"]["repeats"],
            "allow_derived_layout": existing["allow_derived_layout"],
        }
        for key, requested in options.items():
            if requested != settings[key]:
                flag = "--" + key.replace("_", "-")
                raise ValueError(f"{flag}={requested} 与冻结值 {settings[key]} 不一致，请指定新的 --out")
    else:
        devices = args.devices or source["devices"]
        options["devices"] = devices
        root.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=root.parent, prefix=".oplab-build-") as stage_tmp:
            stage_root = Path(stage_tmp) / "exp"
            tmp_patch = None
            if patch and patch.strip():
                tmp_patch = Path(stage_tmp) / "candidate.patch"
                tmp_patch.write_bytes(patch)
            op_service.build_experiment(
                op=res.adapter_id,
                profiles=[run],
                out_root=stage_root,
                patch_path=tmp_patch,
                **options,
            )
            plan = op_artifacts.load_json(stage_root / "plan.json")
            plan["pipeline_binding"] = expected_binding
            _check_replay_binding(stage_root, plan, patch_sha)
            op_artifacts.save_json(stage_root / "plan.json", plan)
            if root.exists():
                raise ValueError(f"目标输出目录已存在，拒绝覆盖: {root}")
            os.replace(stage_root, root)
    return op_service.run_experiment(root, devices=devices, stage=args.replay_stage, execute=args.execute)


def main(argv):
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.stage == "confirm":
        if lab.NODE_CFG.get("local_parent") and args.claim:
            raise ValueError("本机父工作区仅支持 --local-only")
        if args.preview:
            devices = args.devices or os.environ.get("ASCEND_RT_VISIBLE_DEVICES", "0,1")
            with workspace(args.workspace, preview=True):
                plan = confirmation_plan(args.submission_id, args.quick_batch, devices,
                                         run_name=args.run, audit=args.audit)
            return lab._print_json(plan)
        return lab._dispatch_hub(["verify-submission", *argv[1:]])
    if args.stage == "replay":
        return lab._print_json(_pipeline_replay_cmd(args))
    if args.stage == "analyze":
        return lab._print_json(op_service.fit_experiment(args.root))
    if args.stage == "dispatch":
        op_service.audit_experiment(args.root, require_experiment_eligible=args.experiment)
        mode = "test-only" if args.test_only else "experiment"
        return lab._print_json(op_service.render_policy(args.root, mode=mode))
    if args.stage in ("plan", "screen"):
        batch = plan_batch(args.runs, cases=args.cases, limit=args.limit, min_e2e_gain=args.min_e2e_gain,
                           fast_start=args.fast_start, skip_replay=args.skip_replay,
                           overlap_model_info=args.overlap_model_info, compact_graphs=args.compact_graphs)
        # Keep cost projections out of the frozen Quick protocol and historical replay.
        output = (dict(batch, budget=preview_budget(batch)) if args.stage == "plan"
                  else lab.read(screen(batch) / "report.json"))
    elif args.stage == "report":
        output = report(args.run, args.trial)
    else:
        output = verify(args.run, args.trial, audit=args.audit)
    lab._print_json(output)
