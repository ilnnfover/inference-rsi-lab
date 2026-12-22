"""Bind, run and recompute operator replays for pipeline candidates."""

import hashlib
import os
import re
import tempfile
from pathlib import Path

import hub
import lab
import node
from tools import operator_replay as replay
from tools.operator_lab import artifacts as op_artifacts
from tools.operator_lab import compat as op_compat
from tools.operator_lab import registry as op_registry
from tools.operator_lab import replay_inputs
from tools.operator_lab import service as op_service
from tools.operator_lab.dispatch import audit as op_audit
from tools.operator_lab.dispatch import selector as op_selector

_INTEGRITY_ERROR_MARKERS = (
    "已变化", "符号链接", "摘要", "篡改", "冲突", "不符", "不一致", "数值", "补丁",
)
_MISSING_COVERAGE_MARKERS = (
    "缺少两卡 kernel_details.csv", "缺少采集", "采集窗口缺失", "未对齐", "缺少有效的采集图档位",
    "采集未覆盖", "形状、调用次数或逻辑步不匹配", "缺少唯一的 MM-AllReduce",
    "双卡均缺少 GDN 预处理窗口", "未覆盖", "未在对齐步中发现",
)


def _is_missing_coverage_error(pipeline, exc):
    # Integrity/tampering, identity conflicts, patch/baseline mismatches, and
    # numerical failures must ALWAYS propagate — never be overridden by filenames.
    if isinstance(exc, op_registry.ConfigConflictError):
        return False
    msg = str(exc)
    if any(bad in msg for bad in pipeline._INTEGRITY_ERROR_MARKERS):
        return False
    return any(tok in msg for tok in pipeline._MISSING_COVERAGE_MARKERS)


def _resolve_entry_adapter_id(entry):
    info = entry.get("replay_adapter")
    if isinstance(info, dict) and info.get("adapter_id"):
        return info["adapter_id"]
    if entry.get("flag") == replay.FLAG and entry.get("target") == "ops/linear.py":
        return "mm_allreduce"
    res = op_registry.resolve({
        "target": entry.get("target"), "method": entry.get("method"), "flag": entry.get("flag"),
        "required_capabilities": ["pipeline_replay"],
    })
    return res.adapter_id if res.status == "resolved" else None


def _replay_binding(run, adapter_id, binding):
    return {
        "run": run,
        "adapter_id": adapter_id,
        "patch_sha256": binding["patch_sha256"],
        "binding_sha256": hub.canonical_sha256(binding),
    }


def _check_replay_binding(pipeline, folder, plan, patch_sha256, *, expected=None, profile_sha=None):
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
        pipeline.validate_files(folder, {path.name: patch_sha256})
    for variant in plan["variants"]:
        if "patch_sha256" in variant and variant["patch_sha256"] != patch_sha256:
            raise ValueError("回放实现与当前候选补丁不一致")


def _save_bound_plan(root, plan, workloads):
    """写入新建归档的候选绑定，沿用构建时已复核的 GDN 原件。"""
    if replay_inputs.requires_gdn_binding(plan, workloads):
        path = root / "build_report.json"
        report = op_artifacts.load_json(path)
        report["gdn_inputs_sha256"] = replay_inputs.gdn_build_digest(plan, workloads)
        op_artifacts.save_json(path, report)
    op_artifacts.save_json(root / "plan.json", plan)


def run_replay(pipeline, trial, entry, skip):
    if skip or not entry["replay_supported"]:
        return {"status": "skipped", "reason": "explicit" if skip else "unsupported"}
    adapter_id = pipeline._resolve_entry_adapter_id(entry)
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
            if not pipeline._is_missing_coverage_error(exc):
                raise
            # Missing replay coverage does not disqualify an engine test.
            return {"status": "skipped", "reason": str(exc)}
        folder = trial.folder / "replay"
        folder.mkdir()
        plan = replay.replay_plan([trace], source["devices"], trial.plan["patch_sha256"])
        pipeline.save(folder / "replay.json", plan)
        owner = dict(source["node"], run=run.name, scope="experiment", stage="pipeline-replay")
        replay.measure(folder, trial, plan, owner)
        result = pipeline.replay_result(folder, plan["patch_sha256"])
        pipeline.save(folder / "summary.json", result)
        return result

    folder = trial.folder / "replay"
    patch_file = trial.folder / "candidate.patch"
    trial_patch_path = patch_file if patch_file.is_file() and patch_file.read_bytes().strip() else None
    try:
        op_service.build_experiment(
            op=adapter_id, profiles=[run], out_root=folder, devices=source["devices"],
            allow_derived_layout=True, patch_path=trial_patch_path,
        )
    except ValueError as exc:
        if not pipeline._is_missing_coverage_error(exc):
            raise
        return {"status": "skipped", "reason": str(exc)}
    plan, workloads = replay_inputs.load_batch_inputs(folder)
    if trial.plan["patch_sha256"] != entry["binding"]["patch_sha256"]:
        raise ValueError("候选补丁与预筛绑定不一致")
    plan["pipeline_binding"] = pipeline._replay_binding(run.name, adapter_id, entry["binding"])
    pipeline._check_replay_binding(
        folder, plan, trial.plan["patch_sha256"], profile_sha=entry["binding"].get("inputs.json"),
    )
    _save_bound_plan(folder, plan, workloads)
    pipeline.validate_candidate(entry, trial)
    op_service.run_experiment(
        folder, devices=source["devices"], stage="discovery", execute=True, engine_override=trial.engine,
    )
    pipeline.validate_candidate(entry, trial)
    op_service.fit_experiment(folder)
    result = pipeline.replay_result(folder, trial.plan["patch_sha256"], entry=entry)
    pipeline.save(folder / "summary.json", result)
    return result


def _policy_summary(pipeline, folder, wl_map):
    cases_summary = {}
    op_service.audit_experiment(folder)
    policy = op_artifacts.load_json(folder / "policy.json")
    global_blocked = bool(policy.get("global_blocked")) or any(
        r.get("reason") in ("incorrect_variant_blocked", "heldout_incorrect_blocked", "global_correctness_block")
        or any(hc.get("status") == "incorrect" for hc in (r.get("heldout_cases") or {}).values())
        for r in policy["routes"].values()
    )
    if global_blocked:
        policy_status = "blocked"
    elif any(r.get("status") == "proposed" for r in policy["routes"].values()):
        policy_status = "proposed"
    else:
        policy_status = "fallback"
    manifest_sha = pipeline.digest(folder / "manifest.json")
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
    return global_blocked, policy_status, manifest_sha, cases_summary


def _discovery_summary(folder, plan, workloads, wl_map, batch_manifests):
    cases_summary = {}
    sel = op_artifacts.load_json(folder / "selection.json")
    op_artifacts.check_version_header(sel, expected_scope="operator_lab", expected_version=1)
    disc_evals, _, disc_digest, _ = op_audit._collect_stage_evals(plan, workloads, folder, "discovery")
    expected_sel = op_selector.select_discovery(plan, workloads, disc_evals, discovery_digest=disc_digest)
    if sel != expected_sel:
        raise ValueError("selection.json 与原始发现集样本复算结果不一致")
    numerical_failed = any(ev.get("status") == "incorrect" for ev in disc_evals.values()) or any(
        d.get("reason") == "incorrect_variant_blocked" for d in sel["decisions"].values()
    )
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
    return numerical_failed, policy_status, manifest_sha, cases_summary


def _replay_result_v1(pipeline, folder, patch_sha256, entry):
    plan = op_artifacts.load_json(folder / "plan.json")
    op_artifacts.check_version_header(plan, expected_scope="operator_lab", expected_version=1)
    expected = profile_sha = None
    if entry is not None:
        expected = pipeline._replay_binding(entry["run"], pipeline._resolve_entry_adapter_id(entry), entry["binding"])
        profile_sha = entry["binding"].get("inputs.json")
    pipeline._check_replay_binding(folder, plan, patch_sha256, expected=expected, profile_sha=profile_sha)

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
        batch_manifests[bdir.name] = pipeline.digest(bdir / "manifest.json")

    if (folder / "policy.json").is_file() and (folder / "manifest.json").is_file():
        summary = _policy_summary(pipeline, folder, wl_map)
    else:
        summary = _discovery_summary(folder, plan, workloads, wl_map, batch_manifests)
    blocked, policy_status, manifest_sha, cases_summary = summary
    return {
        "scope": "operator_lab",
        "schema_version": 1,
        "stats_version": int(plan.get("stats_version", 1)),
        "status": "numerical_failed" if blocked else "measured",
        "numerical_failed": blocked,
        "global_blocked": blocked,
        "adapter_id": plan["operator_id"],
        "adapter_version": plan.get("adapter_version", "1.0"),
        "policy_status": policy_status,
        "card_minutes": card_minutes,
        "manifest_sha256": manifest_sha,
        "cases": cases_summary,
    }


def replay_result(pipeline, folder, patch_sha256, *, entry=None):
    if (folder / "plan.json").is_file():
        return pipeline._replay_result_v1(folder, patch_sha256, entry)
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


def _pipeline_replay_cmd(pipeline, args):
    run = lab.RUNS / node.sanitize_id(args.run, "run")
    source = lab.read(run / "plan.json")
    with pipeline.workspace(source.get("workspace"), preview=not args.execute):
        return pipeline._replay_in_workspace(args, run)


def _replay_in_workspace(pipeline, args, run):
    source, _review, patch, frozen = lab.checked_candidate(run)
    patch_sha = hashlib.sha256(patch).hexdigest()
    binding = dict(frozen, patch_sha256=patch_sha)
    diag = lab.read(run / "diagnosis.json")
    change = lab.read(run / "change.json")
    target = diag["target"].removeprefix("vllm_ascend/")
    res = op_registry.resolve({
        "target": target, "method": diag["method"], "flag": change.get("flag") or "",
        "phase": source["phase"], "required_capabilities": ["pipeline_replay"],
    })
    if res.status != "resolved" or not res.adapter_id:
        raise ValueError(f"当前候选不支持 Operator Lab 回放: {','.join(res.reason_codes)}")
    expected_binding = pipeline._replay_binding(run.name, res.adapter_id, binding)
    expected_binding["profile_inputs_sha256"] = pipeline.digest(run / "inputs.json")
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
        pipeline._check_replay_binding(root, existing, patch_sha, expected=expected_binding)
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
                op=res.adapter_id, profiles=[run], out_root=stage_root, patch_path=tmp_patch, **options,
            )
            plan, workloads = replay_inputs.load_batch_inputs(stage_root)
            plan["pipeline_binding"] = expected_binding
            pipeline._check_replay_binding(stage_root, plan, patch_sha)
            _save_bound_plan(stage_root, plan, workloads)
            if root.exists():
                raise ValueError(f"目标输出目录已存在，拒绝覆盖: {root}")
            os.replace(stage_root, root)
    return op_service.run_experiment(root, devices=devices, stage=args.replay_stage, execute=args.execute)
