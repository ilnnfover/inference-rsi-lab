"""Rebuild fixed Quick coverage from local Operator Lab archives, without device access."""

from __future__ import annotations

import statistics
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from types import ModuleType
from typing import Any, NamedTuple

import node
import profile_reuse
from evidence import digest, validate_files
from hub_records import canonical_sha256, canonical_workload
from tools import quick_graphs
from tools.operator_lab import artifacts, contracts, replay_inputs, sources
from tools.operator_lab.analysis import read_probe_evidence
from tools.operator_lab.dispatch.audit import probe_parent_sha256
from tools.operator_lab.gdn_workloads import MAX_FUSED_DECODE_TOKENS
from tools.operator_lab.probe_records import card_minutes, probe_rounds


class _Incompatible(ValueError):
    """Valid evidence for another execution context can be skipped by automatic discovery."""


@dataclass(frozen=True)
class Evidence:
    mapping: dict[str, Any] | None
    sources: list[dict[str, Any]]
    skipped: dict[str, str]


class _Archive(NamedTuple):
    plan: dict
    workloads: list[dict]
    scenarios: dict[str, str | None]
    routes: dict
    evals: dict
    baseline: str | None
    summary: dict


def _check_profile(profile, source, graph):
    plan = profile.plan
    if any(
        k in plan
        for k in ("profile_source", "compact_graphs", "quick", "verification_of", "combination")
    ):
        raise ValueError("需要原始固定采集，禁止混用精简图或复用副本")
    if (
        plan["phase"] != source["phase"]
        or "profile.graph.json" not in profile.files
        or profile.graph != graph
    ):
        raise _Incompatible("原采集阶段或实测图配置不一致")
    # Compare execution, including the device mapping and capture code, across different workloads.
    workload = canonical_workload(plan)
    expected = dict(source, **workload, profile_rounds=plan["profile_rounds"])
    if not source.get("profile_runtime") or not profile_reuse.same_execution(plan, expected):
        raise _Incompatible("原采集环境、设备、提交或基线与候选不一致")
    if plan["node"]["hardware_tag"] != plan["environment"]["runtime"]["node"]["hardware_tag"]:
        raise ValueError("采集硬件标识冲突")
    validate_files(profile.path, artifacts.load_json(profile.path / "inputs.json"))
    return workload


def _profiles(run, source, plan, planner):
    manifest = artifacts.load_json(run / "inputs.json")
    validate_files(run, {k: manifest[k] for k in ("plan.json", "profile.graph.json")})
    graph = artifacts.load_json(run / "profile.graph.json")
    if "compact_graphs" in source or source["engine"].get("worker_cls") == quick_graphs.WORKER:
        raise ValueError("原采集不能是精简图")
    quick_graphs.check_resolved(source["engine"], graph)
    paths = [run.parent / node.sanitize_id(p["name"], "采集编号") for p in plan["profiles"]]
    if any(p.is_symlink() for p in paths):
        raise ValueError("原采集目录不允许符号链接")
    loaded, _ = sources.load_profiles(paths)
    expected = [dict(name=p.name, inputs_sha256=p.inputs_sha256, sources=p.files) for p in loaded]
    for item, profile, recorded in zip(expected, loaded, plan["profiles"], strict=True):
        if "path" in recorded:
            item["path"] = str(profile.path)
    if plan["profiles"] != expected:
        raise ValueError("算子归档的原采集摘要不一致")
    scenarios = {
        p.inputs_sha256: planner.fixed_scenario(_check_profile(p, source, graph)) for p in loaded
    }
    return loaded, scenarios


def _check_frozen_plan(root, plan):
    """Check the archived identity before using it to skip an unrelated experiment."""
    plan_sha = canonical_sha256(plan)
    discovery = {}
    for folder in (root / "batches").iterdir():
        if not folder.is_dir():
            continue
        path = folder / "manifest.json"
        manifest = artifacts.load_json(path)
        if manifest["batch"]["stage"] == "discovery":
            discovery[folder.name] = digest(path)
        # S1 demo fixtures have neither a backend nor a frozen worker plan.
        if "backend" not in plan and manifest["batch"]["fixture_only"] is True:
            continue
        validate_files(folder, {"batch_plan.json": manifest["files"]["batch_plan.json"]})
        if artifacts.load_json(folder / "batch_plan.json")["plan_sha256"] != plan_sha:
            raise ValueError("算子归档与批次冻结的计划摘要不一致")
    selection = artifacts.load_json(root / "selection.json")
    if not discovery or selection["discovery_digest"] != canonical_sha256(discovery):
        raise ValueError("算子归档与冻结的发现批次不一致")


def _check_plan(root, plan, source, adapter, planner):
    artifacts.check_version_header(plan)
    _check_frozen_plan(root, plan)
    if plan["operator_id"] != adapter.adapter_id or plan["fixture_only"] is True:
        raise _Incompatible("算子身份或夹具来源不兼容")
    if (
        type(plan["stats_version"]) is not int
        or plan["stats_version"] != contracts.STATS_VERSION
        or plan["fixture_only"] is not False
        or plan["replay_only"] is not False
        or plan["adapter_version"] != adapter.adapter_version
        or plan["backend"] != adapter.backend
        or "probe" in plan
        or plan["adapter_ids"] != [adapter.adapter_id]
    ):
        raise ValueError("算子身份、版本或来源不兼容")
    if (
        plan["context_id"] != planner.context_id_for_plan(source)
        or plan["context"] != sources.extract_context_signature(source)
        or plan["devices"] != source["devices"]
    ):
        raise _Incompatible("算子归档环境、设备、提交或基线不一致")
    worker = adapter.worker_path()
    if plan["code_digests"][f"workers/{worker.name}"] != digest(worker):
        raise ValueError("算子回放 worker 版本不一致")
    _check_variants(root, plan, adapter)


def _check_variants(root, plan, adapter):
    patch = plan["candidate_patch"]
    sha = None
    if patch is not None:
        sha = patch["sha256"]
        if patch["file"] != "candidate.patch":
            raise ValueError("算子补丁来源错误")
        validate_files(root, {"candidate.patch": sha})
    if plan["variants"][0].get("role") == "F":
        if adapter.adapter_id != "gdn_decode_preprocess":
            raise ValueError("F/V 试验仅支持 GDN")
        expected = contracts.gdn_trial_variants(plan["context"]["engine_commit"], sha)
    else:
        expected = adapter.default_variants(plan["context"], patch_sha256=sha)
    if plan["variants"] != expected:
        raise ValueError("算子基线或补丁身份冲突")


def _check_batches(root, discovery):
    # read_probe_evidence has verified each manifest. Reconcile both costs with the same devices.
    for folder in (root / "batches").iterdir():
        if not folder.is_dir():
            continue
        manifest = artifacts.load_json(folder / "manifest.json")
        batch = manifest["batch"]
        cost = artifacts.load_json(folder / "cost.json")
        card_minutes(cost)
        if (
            manifest["files"]["cost.json"] != digest(folder / "cost.json")
            or batch["fixture_only"] is not False
            or cost["batch_id"] != folder.name
            or cost["stage"] != batch["stage"]
            or cost["status"] != "completed"
            or cost["rank_exit_codes"] != {"0": 0, "1": 0}
            or cost.get("trial_environment") != discovery.get("trial_environment")
        ):
            raise ValueError("双卡批次未完成或发现集与留出集的环境不一致")


def _check_runtime(cost, plan, source):
    if cost["stage"] != "discovery":
        raise ValueError("发现批次成本的阶段不一致")
    trial = cost.get("trial_environment")
    if not trial:
        raise _Incompatible("发现集缺少双卡环境绑定")
    if trial.get("backend") == "cpu_test_worker":
        raise _Incompatible("CPU 测试批次不能作为设备证据")
    runtime = source["environment"]["runtime"]
    devices = [runtime["logical_to_physical"][d] for d in source["devices"].split(",")]
    if (
        trial["runtime"] != source["profile_runtime"]
        or trial["devices"] != devices
        or any(trial[key] != runtime["node"][key] for key in ("node_id", "hardware_tag"))
        or any(trial[key] != runtime[key] for key in ("versions", "extensions"))
    ):
        raise ValueError("算子试验环境或设备不一致")
    return trial["f_sha256"] if plan["operator_id"] == "gdn_decode_preprocess" else None


def _probe_chain(root, parent, environment):
    # Exploratory children can invalidate their provenance, never add production calls.
    chain = []
    for child in probe_rounds(root):
        plan, workloads = replay_inputs.load_batch_inputs(child)
        if plan["probe"]["parent_sha256"] != parent:
            raise ValueError("补测父摘要不一致")
        checked = read_probe_evidence(child, plan, workloads)
        if checked.unverified or checked.cost["trial_environment"] != environment:
            raise ValueError("补测批次环境与父批次不一致")
        if artifacts.load_json(child / "selection.json") != checked.selection:
            raise ValueError("补测批次选择不一致")
        parent = probe_parent_sha256(plan, workloads, checked.selection)
        chain.append(parent)
    return chain


def _decisions(root, plan, workloads, source):
    checked = read_probe_evidence(root, plan, workloads)
    if checked.unverified:
        raise ValueError("发现集或留出集的来源或样本无效")
    selection = checked.selection
    if canonical_sha256(artifacts.load_json(root / "selection.json")) != canonical_sha256(
        selection
    ):
        raise ValueError("selection.json 与原始发现集复算不符")
    _check_batches(root, checked.cost)
    baseline = _check_runtime(checked.cost, plan, source)
    routes = selection["decisions"]
    parent = probe_parent_sha256(plan, workloads, selection)
    summary = dict(
        discovery_digest=selection["discovery_digest"],
        policy_sha256=None,
        parent_sha256=parent,
        probe_chain=_probe_chain(root, parent, checked.cost.get("trial_environment")),
    )
    if (root / "policy.json").is_file():
        policy = artifacts.load_json(root / "policy.json")
        routes = policy["routes"]
        summary["policy_sha256"] = policy["policy_sha256"]
    return routes, checked.discovery, baseline, summary


def _read_archive(root, run, source, adapter, planner):
    if root.is_symlink() or any(
        (root / f).is_symlink() for f in ("plan.json", "workloads.jsonl", "selection.json")
    ):
        raise ValueError("算子归档不允许符号链接")
    plan = artifacts.load_json(root / "plan.json")
    _check_plan(root, plan, source, adapter, planner)
    loaded, scenarios = _profiles(run, source, plan, planner)
    frozen, workloads = replay_inputs.load_batch_inputs(root)
    if canonical_sha256(frozen) != canonical_sha256(plan):
        raise ValueError("读取过程中算子计划发生变化")
    if not replay_inputs.requires_gdn_binding(plan, workloads):
        extraction = adapter.extract_workloads(
            loaded, context_id=plan["context_id"], allow_derived_layout=plan["allow_derived_layout"]
        )
        if (
            extraction.source_kind != plan["source_kind"]
            or canonical_sha256(workloads) != canonical_sha256(extraction.workloads)
            or canonical_sha256(plan["route_envelopes"])
            != canonical_sha256(extraction.route_envelopes)
        ):
            raise ValueError("算子 occurrence 或路由与双卡原件复算不一致")
    routes, evals, baseline, summary = _decisions(root, plan, workloads, source)
    summary.update(
        plan_sha256=canonical_sha256(plan),
        workloads_sha256=canonical_sha256(workloads),
        profiles=[
            dict(name=p.name, inputs_sha256=p.inputs_sha256, scenario=scenarios[p.inputs_sha256])
            for p in loaded
        ],
    )
    return _Archive(plan, workloads, scenarios, routes, evals, baseline, summary)


def _observed_graph(workload):
    route = workload["route_key"]
    if (
        workload["source_kind"] == "observed"
        and workload["field_origins"].get("graph_key") == "observed"
        and route["runtime_mode"] == "FULL"
        and route["graph_key"]
    ):
        return canonical_sha256(route["graph_key"])
    return None


def _guard_boundary(workload, envelope):
    if workload["case_id"] in envelope.get("boundary_cases", ()) or workload["role"] == "boundary":
        return True
    return workload["operator_id"] == "gdn_decode_preprocess" and workload["op_rows"] in (
        1,
        MAX_FUSED_DECODE_TOKENS,
        MAX_FUSED_DECODE_TOKENS + 1,
    )


def _priorities(workloads, routes, envelopes, evals):
    tags = defaultdict(set)
    graphs = defaultdict(set)
    conflicts = set()
    for w in workloads:
        cid, rk = w["case_id"], w["route_key_id"]
        graph = _observed_graph(w)
        if graph:
            graphs[graph].add(cid)
        if _guard_boundary(w, envelopes[rk]):
            tags[cid].add("guard_boundary")
        for row in routes[rk]["conflicts"]:
            if row["status"] in ("regression", "incorrect", "inconclusive"):
                conflicts.add(row["case_id"])
        held = routes[rk].get("heldout_cases", {}).get(cid, {})
        if held.get("status") in ("incorrect", "regression"):
            tags[cid].add("counterexample")
    for (cid, _), result in evals.items():
        if result["status"] in ("regression", "incorrect"):
            tags[cid].add("counterexample")
    for cases in graphs.values():
        if len(cases) > 1 and cases.intersection(conflicts):
            for cid in cases:
                tags[cid].add("shared_graph_conflict")
    return tags


@dataclass
class _Case:
    route_key: str
    op_rows: int
    calls: dict[str, int] = field(default_factory=dict)
    scenarios: set[str] = field(default_factory=set)
    tags: set[str] = field(default_factory=set)
    timings: dict[tuple[str, str], float] = field(default_factory=dict)

    def entry(self, cid: str) -> dict:
        median = statistics.median(self.timings.values()) if self.timings else None
        calls = sum(self.calls.values())
        return dict(
            case_id=cid,
            route_key=self.route_key,
            op_rows=self.op_rows,
            priority_tags=sorted(self.tags),
            calls=calls,
            median_ref_us=median,
            baseline_weight_us=median * calls if median else 0.0,
        )


def _merge_cases(cases, archive):
    tags = _priorities(
        archive.workloads, archive.routes, archive.plan["route_envelopes"], archive.evals
    )
    for w in archive.workloads:
        cid = w["case_id"]
        case = cases.setdefault(cid, _Case(w["route_key_id"], w["op_rows"]))
        if (case.route_key, case.op_rows) != (w["route_key_id"], w["op_rows"]):
            raise ValueError("同一 case 的路由身份冲突")
        case.tags.update(tags[cid])
        calls = defaultdict(int)
        for occurrence in w["occurrences"]:
            sha = occurrence["inputs_sha256"]
            calls[sha] += occurrence["calls"]
            if archive.scenarios[sha]:
                case.scenarios.add(archive.scenarios[sha])
        # The extractor records one business call with counts from both ranks.
        case.calls.update(calls)
    for (cid, variant), result in archive.evals.items():
        if result["metrics"]:
            key = archive.summary["discovery_digest"], variant
            cases[cid].timings[key] = result["metrics"]["median_ref_us"]


def _mapping(source, archives, planner):
    cases = {}
    required = set()
    gaps = set()
    for archive in archives:
        _merge_cases(cases, archive)
        for route in archive.routes.values():
            required.update(route["required_cases"])
            gaps.update(route["envelope_reasons"])
    scenarios = defaultdict(list)
    for cid, case in sorted(cases.items()):
        for sid in sorted(case.scenarios):
            scenarios[sid].append(case.entry(cid))
    uncovered = sorted(required.difference(cid for cid, case in cases.items() if case.scenarios))
    context = planner.context_id_for_plan(source)
    return dict(
        context_id=context,
        scenarios=dict(scenarios),
        uncovered_cases=uncovered,
        gaps=sorted(gaps),
        evidence_digest=planner.compute_evidence_digest(context, scenarios, uncovered),
    )


def _roots(runs):
    for pattern in (
        ".operator-lab/*",
        ".pipeline/trial-*/candidate-*/replay",
    ):
        for path in sorted(runs.glob(pattern)):
            if path.resolve().is_relative_to(runs.resolve()) and any(
                (path / name).exists()
                for name in ("selection.json", "policy.json", "policy.sha256")
            ):
                yield path


def collect(
    run: Path, plan: dict, adapter: Any, *, planner: ModuleType, roots: tuple[Path, ...] = ()
) -> Evidence:
    """Read fitted archives now. Named sources must validate. Automatic skips remain visible."""
    if adapter is None:
        if roots:
            raise ValueError("当前候选没有匹配的算子适配器")
        return Evidence(None, [], {})
    skipped = {}
    archives = {}
    for root in roots or _roots(run.parent):
        try:
            archive = _read_archive(root, run, plan, adapter, planner)
        except (OSError, KeyError, ValueError, TypeError, AttributeError, IndexError) as exc:
            if not roots and isinstance(exc, _Incompatible):
                skipped[str(root.relative_to(run.parent))] = str(exc)
                continue
            raise ValueError(f"算子证据 {root.name} 无效，请检查原件和身份。{exc}") from exc
        archives[canonical_sha256(archive.summary)] = archive
    if not archives:
        return Evidence(None, [], skipped)
    ordered = [archives[key] for key in sorted(archives)]
    if (
        len(
            {
                (
                    a.baseline,
                    a.plan["variants"][0].get("role"),
                    a.plan["allow_derived_layout"],
                    a.plan["use_graph"],
                )
                for a in ordered
            }
        )
        != 1
    ):
        raise ValueError(
            "不能混用不同算子基线、布局推导或回放图设置，请用 --evidence-root 指定可比来源"
        )
    return Evidence(_mapping(plan, ordered, planner), [a.summary for a in ordered], skipped)


def selection_digest(batch: dict) -> str:
    """Bind the shared order, graph mode and every candidate's evidence as known before replay."""
    keys = (
        "run",
        "plan_sha256",
        "environment_sha256",
        "flag",
        "target",
        "method",
        "workloads",
        "selection_source",
        "selection_reason",
        "covered_cases",
        "uncovered_cases",
        "covered_baseline_us",
        "evidence_summary",
        "skipped",
        "skipped_evidence",
        "min_e2e_gain",
    )
    entries = [{k: row[k] for k in keys if k in row} for row in batch["candidates"]]
    options = (
        "workloads",
        "fast_start",
        "compact_graphs",
        "skip_replay",
        "overlap_model_info",
        "selection_scripts",
    )
    return canonical_sha256(
        dict(candidates=entries, **{k: batch[k] for k in options if k in batch})
    )


def check_selection(batch: dict, *, planner: ModuleType) -> dict:
    """Verify only the frozen selection. Pre-coverage trials keep their exact historical reports."""
    if "selection_sha256" not in batch and "selection_scripts" not in batch:
        if any("selection_reason" in row for row in batch["candidates"]):
            raise ValueError("缺少冻结的选点摘要")
        return {}
    if selection_digest(batch) != batch.get("selection_sha256"):
        raise ValueError("选点摘要与冻结的场景或算子证据不一致")
    for entry in batch["candidates"]:
        if entry["evidence_summary"]:
            planner.validate_evidence_map(entry["evidence_summary"])
    return {"selection_sha256": batch["selection_sha256"]}
