"""Local, non-authoritative observations. Never publish or modify a sealed run."""

import json
import math
import os
import re
import sys
import tempfile
from pathlib import Path

from rsi_lab import hub
from rsi_lab.core import experiment_scope, node
from rsi_lab.core.evidence import digest, local_attribution, validate_files
from rsi_lab.runs import review_parent

INVALID = (OSError, ValueError, LookupError, TypeError, AttributeError, OverflowError)
SHA = re.compile("[0-9a-f]{64}")


def sources(base, plan):
    """Only configured read-only sources. Private parent Hubs never federate."""
    yield base
    if base != hub.ROOT / "hub" or plan.get("environment", {}).get("local_parent"):
        return
    seen = {base.resolve()}
    for raw in node.load_config().get("history_hubs", []):
        try:
            path = Path(raw)
            if not path.is_absolute() or not path.is_dir():
                continue
            path = path.resolve()
            if path.name != "hub" or ".local-hubs" in path.parts or path in seen:
                continue
            seen.add(path)
            yield path
        except (OSError, ValueError, TypeError, RuntimeError):
            continue


def _read(file):
    if file.is_symlink():
        raise ValueError("经验来源不能使用符号链接")
    return json.loads(file.read_bytes()) if file.is_file() else {}


def model_key(plan):
    files = plan.get("environment", {}).get("model_files", {})
    return files.get("config.json")


def _identifier(value):
    return value if isinstance(value, str) and re.fullmatch(r"[\w.-]{1,128}", value) else ""


def _brief(value):
    """Only short statements, never arbitrary logs, request arrays or local paths."""
    if (isinstance(value, str) and re.fullmatch(r"[\w .,，。；、()（）%<=>+-]{1,120}", value)
            and not re.search(r"token|trace|密钥", value, re.I)):
        return value.strip() or None


def target_path(target: str) -> str:
    """Return a relative source label, or an empty string for an unsafe path."""
    target = target.removeprefix("vllm_ascend/")
    if not re.fullmatch(r"[\w.-]+(?:/[\w.-]+)*", target) or ".." in target.split("/"):
        return ""
    return target


def lesson(run: Path, plan: dict, *, records=(), measurement=True) -> dict:
    """Describe only this run. A separately profiled hotspot cannot prove a timed hit."""
    manifest = _read(run / "manifest.json") if measurement else {}
    names = ("plan.json", "result.json", "change.json", "diagnosis.json", "profile.json",
             "review.json", "candidate.patch", "arms.json")
    if any((run / k).is_symlink() for k in (*names, "attribution.json", "failures.jsonl")):
        raise ValueError("复盘来源不能使用符号链接")
    if manifest:
        validate_files(run, {k: manifest[k] for k in names if k in manifest})
        if "plan.json" not in manifest or ("result.json" not in manifest and (run / "result.json").exists()):
            raise ValueError("实验计划或结果未绑定")
        sources = {"manifest.json": digest(run / "manifest.json")}
    else:
        sources = {k: digest(run / k) for k in ("plan.json", "diagnosis.json", "failures.jsonl")
                   if (run / k).is_file()}
    diagnosis = _read(run / "diagnosis.json") if "diagnosis.json" in (manifest or sources) else {}
    result = _read(run / "result.json") if "result.json" in manifest else {}
    change = _read(run / "change.json") if "change.json" in manifest else {}
    flag = change.get("flag")
    enabled = hit = None
    if flag and "arms.json" in manifest:
        on = _read(run / "arms.json")["B1"]
        if on["env"].get(flag) in ("0", "1"):
            enabled = on["env"][flag] == "1"
        elif type(on["additional_config"].get(flag)) is bool:
            enabled = on["additional_config"][flag]
    if result and flag and (run / "attribution.json").is_file():
        _, hit = local_attribution(run, result)
        sources["attribution.json"] = digest(run / "attribution.json")
    trigger = ["物理卡、父基线、配置或负载变化时重新核对"]
    if hit is not True:
        trigger.append("逐卡命中未知" if hit is None else "核查未命中及回退条件")
    if result.get("verdict") == "within_noise":
        trigger.append("本轮在噪声内，重试需有新证据或条件变化")
    hypothesis = _brief(diagnosis.get("hypothesis"))
    for record in records:
        choice = record.get("selection") or {}
        if (flag and record["record_sha256"] == change.get("agent_record_sha256")
                and choice.get("flag") == flag):
            sources["record.json"] = record["record_sha256"]
            hypothesis = _brief(choice.get("bottleneck")) or hypothesis
            if retry := _brief(choice.get("retry_when")):
                trigger.append("选题待核对 " + retry)
    if reason := _brief(plan.get("recheck_reason")):
        trigger.append("本轮复查理由 " + reason)
    passed = change.get("numerical_passed")
    facts = dict(measurement=_identifier(result.get("verdict")) or None,
                 numerical_passed=passed if type(passed) is bool else None, enabled=enabled, hit=hit,
                 profile="另采，仅作线索" if "profile.json" in manifest else None,
                 hypothesis=hypothesis)
    return dict(fact_vs_hypothesis=facts, invalidated_when=trigger, source_sha256=sources)


def _metadata(run, plan):
    review = _read(run / "review.json")
    profile = _read(run / "profile.json")
    ops = {
        _identifier(op.get("op_type"))
        for rank in profile.get("ranks", {}).values()
        for op in rank.get("top", [])[:5]
    }
    env = plan["environment"]
    return {
        "run": node.sanitize_id(run.name),
        "plan_sha256": digest(run / "plan.json"),
        "task_id": _identifier(plan.get("task_id")),
        "base_commit": env["commit"],
        "host_commit": env["host_commit"],
        "model_config_sha256": model_key(plan),
        "hardware_tag": _identifier(plan.get("node", {}).get("hardware_tag")),
        "target": target_path(review.get("target", "")),
        "applies_when": experiment_scope.scope(plan),
        "flag": _identifier(review.get("flag")),
        "method": _identifier(review.get("method")),
        "hot_ops": sorted(ops - {""}),
    }


def _record_key(row):
    return hub.canonical_sha256([row["stage"], row["run"], row["evidence_sha256"], row["workload"]])


def _write(store, row):
    # A stable key lets a later L4 update replace the same run's timing-only observation.
    folder = store / ".experience"
    folder.mkdir(mode=0o700, parents=True, exist_ok=True)
    if folder.is_symlink():
        raise ValueError("经验目录不能为符号链接")
    key = _record_key(row)
    row.update(schema_version=1, recorded_at=node.utc_now(), acceptance_passed=None)
    row["binding_sha256"] = hub.canonical_sha256(row)
    with tempfile.NamedTemporaryFile(dir=folder, delete=False) as out:
        try:
            out.write(hub.canonical_bytes(row) + b"\n")
            out.flush()
            os.replace(out.name, folder / (key + ".json"))
        finally:
            Path(out.name).unlink(missing_ok=True)


def remember(
    run, *, result=None, attribution=None, failure=None, quick=None, pipeline=None, hub_root=None, parent=None
):
    """Best effort, after native scoring. Never mask an experiment failure."""
    try:
        evidence = run
        if failure and failure[0] == "quick" and run.parent.parent.name == ".quick":
            run = run.parent.parent.parent / node.sanitize_id(run.parent.name)
        if failure and failure[0] == "pipeline-screen":
            names = _read(run / "runs.json")
            if len(names) != 1:  # A shared setup failure cannot implicate one candidate.
                return
            run = run.parent.parent / node.sanitize_id(names[0])
        plan = _read(run / "plan.json")
        env = plan.get("environment", {})
        if (
            plan.get("mode") != "live"
            or plan.get("combination")
            or run.is_symlink()
            or not env.get("commit")
            or not env.get("host_commit")
            or review_parent(run, plan) != parent
        ):
            return
        # Keep summaries out of Git, even in a bare-bones verification clone.
        base = run.parent
        if parent:
            base = Path(hub_root) if hub_root else hub.HUB
            if ".local-hubs" not in base.parts:
                return
        common = _metadata(run, plan)
        common.update(lesson(run, plan, measurement=result is not None))
        if failure:
            stage, category, exc = failure
            if re.search(r"\boom\b|out of memory|显存不足", str(exc), re.IGNORECASE):
                category = "out_of_memory"
            _write(
                base,
                dict(
                    common,
                    stage="failure",
                    operation=stage,
                    verdict=category,
                    workload=hub.scenario(plan),
                    evidence_sha256=digest(evidence / "failures.jsonl"),
                ),
            )
        elif pipeline:
            trial, report, candidate = pipeline
            if trial.is_symlink() or (trial / "manifest.json").is_symlink():
                return
            proof = digest(trial / "manifest.json")
            if "candidates" in report:
                index = report["candidates"].index(candidate)
                name = f"candidate-{index}/plan.json"
                validate_files(trial, {name: _read(trial / "manifest.json")[name]})
                actual = _read(trial / name)
                if review_parent((trial / name).parent, actual) != parent:
                    return
                common["applies_when"] = experiment_scope.scope(actual)
            for case, workload in zip(candidate["cases"], report["workloads"], strict=True):
                meta = dict(common, trial=node.sanitize_id(trial.name))
                replay = candidate.get("replay", {})
                if case.get("selected_as") == "source" and replay.get("status") == "measured":
                    if "gain_by_rows" in replay:
                        meta["operator_replay_gain_by_rows"] = replay["gain_by_rows"]
                    if replay.get("scope") == "operator_lab":
                        meta["operator_replay_summary"] = {
                            "scope": replay["scope"],
                            "schema_version": replay["schema_version"],
                            "stats_version": replay.get("stats_version", 1),
                            "adapter_id": replay["adapter_id"],
                            "adapter_version": replay.get("adapter_version", "1.0"),
                            "status": replay["status"],
                            "policy_status": replay.get("policy_status", "unknown"),
                            "manifest_sha256": replay.get("manifest_sha256"),
                            "card_minutes": replay.get("card_minutes", 0.0),
                            "cases": replay.get("cases", {}),
                        }
                _quick(base, meta, case, workload, proof, candidate["patch_sha256"], candidate["recommendation"])
        elif quick:
            folder, pair = quick
            actual = _read(folder / "plan.json") or plan
            if folder.is_symlink() or review_parent(folder, actual) != parent:
                return
            if (folder / "plan.json").is_file():
                common["source_sha256"]["quick/plan.json"] = digest(folder / "plan.json")
            common["applies_when"] = experiment_scope.scope(actual)
            _quick(
                base,
                dict(common, trial=node.sanitize_id(folder.name)),
                pair,
                actual,
                digest(folder / "quick.json"),
                digest(folder / "candidate.patch"),
                "",
            )
        else:
            manifest = _read(run / "manifest.json")
            if (result != _read(run / "result.json")
                    or attribution and attribution != _read(run / "attribution.json").get("verdict")):
                raise ValueError("测量或归因与原件不符")
            primary = plan["primary"]
            row = dict(
                common,
                stage="measurement",
                workload=hub.scenario(plan),
                verdict=result["verdict"],
                mismatches_count=len(result["mismatches"]),
                patch_sha256=manifest["candidate.patch"],
                baseline_check_verdict=result.get("baseline_check", {}).get("verdict"),
                evidence_sha256=digest(run / "manifest.json"),
                attribution_verdict=attribution,
                gains={primary: result.get("gains", {}).get(primary)},
                noise={primary: result.get("noise", {}).get(primary)},
            )
            if attribution:
                row["attribution_sha256"] = digest(run / "attribution.json")
            _write(base, row)
    except INVALID as error:
        print(f"跳过本机历史摘要 {run.name} ({type(error).__name__})", file=sys.stderr)


def _quick(base, common, case, workload, proof, patch, recommendation):
    mismatches = len(case["mismatches"])
    complete = case["requests"] == case["planned"] and case.get("order_matched", True)
    if case.get("next") in ("incomparable_order", "incomparable_graph", "unstable_reference"):
        verdict = case["next"]
    else:
        verdict = "reject_tokens" if mismatches else ("screen" if complete else "incomplete")
    gain = case.get("gain_vs_R0") if verdict == "screen" else None
    if gain is not None and not math.isfinite(gain):
        raise ValueError("无效 Quick 增益")
    scenario = hub.scenario(workload)
    scope = dict(common["applies_when"], workload=hub.canonical_sha256(scenario),
                 candidate=patch, protocol=None)
    _write(
        base,
        dict(
            common,
            stage="quick",
            workload=scenario,
            applies_when=scope,
            patch_sha256=patch,
            verdict=verdict,
            mismatches_count=mismatches,
            gain_vs_R0=gain,
            recommendation=recommendation,
            evidence_sha256=proof,
        ),
    )


def observation_store(base: Path) -> Path:
    """Only the main local Hub uses this machine's configured runs directory."""
    if ".local-hubs" in base.parts:
        return base
    if base == hub.ROOT / "hub":
        return Path(node.load_config()["runs_dir"])
    return base.parent / "runs"


def observations(base, phase):
    folder = observation_store(base) / ".experience"
    if folder.is_symlink():
        return
    for path in folder.glob("*.json"):
        try:
            if path.is_symlink() or path.stat().st_size > 16384:
                continue
            row = _read(path)
            binding = row.pop("binding_sha256")
            if (
                binding != hub.canonical_sha256(row)
                or path.stem != _record_key(row)
                or not isinstance(row["recorded_at"], str)
                or row["schema_version"] != 1
                or row["acceptance_passed"] is not None
                or row["workload"]["phase"] != phase
                or not SHA.fullmatch(row["evidence_sha256"])
            ):
                continue
            yield path.stem, row
        except INVALID:
            continue
