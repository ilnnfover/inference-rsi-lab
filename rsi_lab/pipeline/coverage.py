"""Rebuild fixed Quick coverage from local Operator Lab archives, without device access."""

from __future__ import annotations

import statistics
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, NamedTuple

import hub
import node
import profile_reuse
from evidence import digest, validate_files
from tools import quick_graphs
from tools.operator_lab import adapters, artifacts, contracts, planner, sources
from tools.operator_lab.adapters.gdn_decode_preprocess import MAX_FUSED_DECODE_TOKENS
from tools.operator_lab.dispatch import audit, selector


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
        raise ValueError("原采集阶段或实测图配置不一致")
    # Compare execution, including the device mapping and capture code, across different workloads.
    workload = hub.canonical_workload(plan)
    expected = dict(source, **workload, profile_rounds=plan["profile_rounds"])
    if not source.get("profile_runtime") or not profile_reuse.same_execution(plan, expected):
        raise ValueError("原采集环境、设备、提交或基线与候选不一致")
    if plan["node"]["hardware_tag"] != plan["environment"]["runtime"]["node"]["hardware_tag"]:
        raise ValueError("采集硬件标识冲突")
    validate_files(profile.path, artifacts.load_json(profile.path / "inputs.json"))
    return planner.fixed_scenario(workload)


def _profiles(run, source, plan):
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
    if plan["profiles"] != expected:
        raise ValueError("算子归档的原采集摘要不一致")
    scenarios = {p.inputs_sha256: _check_profile(p, source, graph) for p in loaded}
    return loaded, scenarios


def _check_plan(root, plan, source, adapter):
    artifacts.check_version_header(plan)
    if (
        type(plan["stats_version"]) is not int
        or plan["stats_version"] != contracts.STATS_VERSION
        or plan["fixture_only"] is not False
        or plan["replay_only"] is not False
        or plan["adapter_version"] != adapter.adapter_version
        or plan["backend"] != adapter.backend
        or plan["operator_id"] != adapter.adapter_id
        or plan["adapter_ids"] != [adapter.adapter_id]
    ):
        raise ValueError("算子身份、版本或来源不兼容")
    if (
        plan["context_id"] != planner.context_id_for_plan(source)
        or plan["context"] != sources.extract_context_signature(source)
        or plan["devices"] != source["devices"]
    ):
        raise ValueError("算子归档环境、设备、提交或基线不一致")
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


def _check_cost(root, manifest, plan, source):
    batch = manifest["batch"]
    if "cost.json" not in manifest["files"] or batch["fixture_only"] is not False:
        raise ValueError("算子批次缺少真实双卡成本")
    cost = artifacts.load_json(root / "batches" / batch["batch_id"] / "cost.json")
    if (
        cost["batch_id"] != batch["batch_id"]
        or cost["stage"] != batch["stage"]
        or cost["status"] != "completed"
        or cost["rank_exit_codes"] != {"0": 0, "1": 0}
    ):
        raise ValueError("算子双卡批次未成功完成")
    if plan["variants"][0].get("role") != "F":
        return None
    trial = cost["trial_environment"]
    runtime = source["environment"]["runtime"]
    devices = [runtime["logical_to_physical"][d] for d in source["devices"].split(",")]
    if (
        trial["runtime"] != source["profile_runtime"]
        or trial["devices"] != devices
        or any(trial[key] != runtime["node"][key] for key in ("node_id", "hardware_tag"))
        or any(trial[key] != runtime[key] for key in ("versions", "extensions"))
    ):
        raise ValueError("GDN 试验环境或设备不一致")
    return trial["f_sha256"]


def _decisions(root, plan, workloads, source):
    # Use the same manifest, sample pairing and slow-rank estimator as fit and audit.
    evals, _, sha, manifests = audit._collect_stage_evals(plan, workloads, root, "discovery")
    if len(manifests) != 1 or audit.verify_experiment_provenance(plan, workloads, manifests):
        raise ValueError("需要唯一且来源一致的发现集")
    baseline = _check_cost(root, manifests[0], plan, source)
    selection = selector.select_discovery(plan, workloads, evals, discovery_digest=sha)
    if artifacts.load_json(root / "selection.json") != selection:
        raise ValueError("selection.json 与原始发现集复算不符")
    if any(e["status"] in ("invalid", "missing_evidence") for e in evals.values()):
        raise ValueError("发现集的来源或样本无效")
    policy_sha = None
    routes = selection["decisions"]
    if any((root / name).exists() for name in ("manifest.json", "policy.json", "policy.sha256")):
        report = audit.audit_experiment(root)
        _, _, _, held = audit._collect_stage_evals(plan, workloads, root, "heldout")
        if len(held) != 1 or _check_cost(root, held[0], plan, source) != baseline:
            raise ValueError("留出集与发现集的算子基线不一致")
        if report["provenance_conflict"]:
            raise ValueError("算子策略来源冲突")
        policy_sha = report["policy_sha256"]
        routes = artifacts.load_json(root / "policy.json")["routes"]
    return routes, evals, baseline, dict(discovery_digest=sha, policy_sha256=policy_sha)


def _read_archive(root, run, source, adapter):
    if root.is_symlink() or any(
        (root / f).is_symlink() for f in ("plan.json", "workloads.jsonl", "selection.json")
    ):
        raise ValueError("算子归档不允许符号链接")
    plan = artifacts.load_json(root / "plan.json")
    _check_plan(root, plan, source, adapter)
    loaded, scenarios = _profiles(run, source, plan)
    extraction = adapter.extract_workloads(
        loaded, context_id=plan["context_id"], allow_derived_layout=plan["allow_derived_layout"]
    )
    workloads = artifacts.load_jsonl(root / "workloads.jsonl")
    if extraction.source_kind != plan["source_kind"] or hub.canonical_sha256(
        workloads
    ) != hub.canonical_sha256(extraction.workloads):
        raise ValueError("算子 occurrence 与双卡原件复算不一致")
    routes, evals, baseline, summary = _decisions(root, plan, workloads, source)
    summary.update(
        plan_sha256=hub.canonical_sha256(plan),
        workloads_sha256=hub.canonical_sha256(workloads),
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
        return hub.canonical_sha256(route["graph_key"])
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
    timings: list[float] = field(default_factory=list)

    def entry(self, cid: str) -> dict:
        median = statistics.median(self.timings) if self.timings else None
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
    for (cid, _), result in archive.evals.items():
        if result["metrics"]:
            cases[cid].timings.append(result["metrics"]["median_ref_us"])


def _mapping(source, archives):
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
        ".operator-lab/*/selection.json",
        ".pipeline/trial-*/candidate-*/replay/selection.json",
    ):
        for path in sorted(runs.glob(pattern)):
            if path.resolve().is_relative_to(runs.resolve()):
                yield path.parent


def collect(
    run: Path, plan: dict, adapter_id: str | None, *, roots: tuple[Path, ...] = ()
) -> Evidence:
    """Read fitted archives now. Named sources must validate. Automatic skips remain visible."""
    if not adapter_id:
        if roots:
            raise ValueError("当前候选没有匹配的算子适配器")
        return Evidence(None, [], {})
    adapter = adapters.get_adapter(adapter_id)
    skipped = {}
    archives = {}
    for root in roots or _roots(run.parent):
        try:
            archive = _read_archive(root, run, plan, adapter)
        except (OSError, KeyError, ValueError, TypeError, AttributeError, IndexError) as exc:
            if roots:
                raise ValueError(f"算子证据 {root.name} 无效，请检查原件和身份。{exc}") from exc
            skipped[str(root.relative_to(run.parent))] = str(exc)
            continue
        archives[hub.canonical_sha256(archive.summary)] = archive
    if not archives:
        return Evidence(None, [], skipped)
    ordered = [archives[key] for key in sorted(archives)]
    if (
        len({(a.baseline, a.plan["allow_derived_layout"], a.plan["use_graph"]) for a in ordered})
        != 1
    ):
        if roots:
            raise ValueError("不能混用不同算子基线、布局推导或回放图设置")
        skipped["archives"] = (
            "归档基线、布局推导或回放图设置不同，请用 --evidence-root 指定可比来源"
        )
        return Evidence(None, [], skipped)
    return Evidence(_mapping(plan, ordered), [a.summary for a in ordered], skipped)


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
    return hub.canonical_sha256(
        dict(candidates=entries, **{k: batch[k] for k in options if k in batch})
    )


def check_selection(batch: dict) -> dict:
    """Verify only the frozen selection. Pre-coverage trials keep their exact historical reports."""
    if "selection_sha256" not in batch and "selection_scripts" not in batch:
        return {}
    if selection_digest(batch) != batch.get("selection_sha256"):
        raise ValueError("选点摘要与冻结的场景或算子证据不一致")
    for entry in batch["candidates"]:
        if entry["evidence_summary"]:
            planner.validate_evidence_map(entry["evidence_summary"])
    return {"selection_sha256": batch["selection_sha256"]}
