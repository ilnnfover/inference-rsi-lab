"""Local, non-authoritative observations. Never publish or modify a sealed run."""

import json
import math
import os
import re
import sys
import tempfile
from pathlib import Path

from rsi_lab import hub
from rsi_lab.core import node
from rsi_lab.core.evidence import digest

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
    return json.loads(file.read_bytes()) if file.is_file() else {}


def model_key(plan):
    files = plan.get("environment", {}).get("model_files", {})
    return files.get("config.json")


def _identifier(value):
    return value if isinstance(value, str) and re.fullmatch(r"[\w.-]{1,128}", value) else ""


def _metadata(run, plan):
    review = _read(run / "review.json")
    target = review.get("target", "").removeprefix("vllm_ascend/")
    if not re.fullmatch(r"[\w.-]+(?:/[\w.-]+)*", target) or ".." in target.split("/"):
        target = ""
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
        "target": target,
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
            or env.get("local_parent") != parent
        ):
            return
        # Keep summaries out of Git, even in a bare-bones verification clone.
        base = run.parent
        if parent:
            base = Path(hub_root) if hub_root else hub.HUB
            if ".local-hubs" not in base.parts:
                return
        common = _metadata(run, plan)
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
            proof = digest(trial / "manifest.json")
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
            _quick(
                base,
                dict(common, trial=node.sanitize_id(folder.name)),
                pair,
                plan,
                digest(folder / "quick.json"),
                digest(folder / "candidate.patch"),
                "",
            )
        else:
            manifest = _read(run / "manifest.json")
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
    _write(
        base,
        dict(
            common,
            stage="quick",
            workload=hub.scenario(workload),
            patch_sha256=patch,
            verdict=verdict,
            mismatches_count=mismatches,
            gain_vs_R0=gain,
            recommendation=recommendation,
            evidence_sha256=proof,
        ),
    )


def observations(base, phase):
    if ".local-hubs" in base.parts:
        store = base
    elif base == hub.ROOT / "hub":
        store = Path(node.load_config()["runs_dir"])
    else:
        store = base.parent / "runs"
    folder = store / ".experience"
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
