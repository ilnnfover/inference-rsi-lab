"""Replay a two-arm screen from bound development runs, without starting an engine."""

import argparse
import json
from pathlib import Path

import lab
from evidence import positive
from tools import startup


def _process_costs(report: dict, first: str) -> dict:
    rows = report["arms"]
    cost = {}
    for row in rows:
        # Startup diagnostics allow zero seconds. History requires positive time on every arm.
        positive(row["process_s"])
        cost[row["arm"]] = row["process_card_min"]
    return {
        "process_card_min": report["observed_process_card_min"],
        "pair_process_card_min": cost["R0"] + cost[first],
        "seconds": {key: sum(r[key] for r in rows) for key in startup.TIMINGS},
    }


def history(run: Path, submission_id: str) -> dict:
    """Read a bound TP2 development run and estimate the cost of a fresh R0 / first B1 pair.

    Return gains as fractions, process costs in card-minutes and phase totals in seconds.
    Other arms ran between these starts, so the gain is a proxy. Missing or invalid
    evidence raises an error without launching, retrying or writing to the run.
    """
    sub, _ = lab.hub.load_submission(submission_id)
    if sub["submission_kind"] != "verified_run" or sub["schema_version"] < 3:
        raise ValueError("需要有证据绑定的开发提交")
    manifest = lab.read(run / "manifest.json")
    bound = lab.hub.collect_evidence_digests(run, manifest)
    if "inline_sha256" in sub["evidence_digests"]:
        documents = {name: lab.read(run / f"{name}.json") for name in lab.hub.SUBMISSION_DOCUMENTS}
        bound["inline_sha256"] = lab.hub.canonical_sha256(documents)
    if bound != sub["evidence_digests"]:
        raise ValueError("本机记录与提交的证据摘要不一致")
    plan = lab.read(run / "plan.json")
    lab._parse_tp2_devices(plan["devices"])
    if (
        plan["mode"] != "live"
        or plan["engine"]["tensor_parallel_size"] != 2
        or plan.get("quick")
        or plan.get("verification_of")
        or plan["order"] != lab.schedule(plan["blocks"])
        or lab.hub.workload_sha256(plan) != sub["workload_sha256"]
    ):
        raise ValueError("需要同负载的完整双卡开发实验")
    arms = lab.read(run / "arms.json")
    for arm in plan["order"]:
        files = [
            arm + suffix
            for suffix in (".command.json", ".timing.json", ".settings.json", ".jsonl")
        ]
        if any(name not in manifest for name in files):
            raise ValueError(f"缺少绑定的运行记录 {arm}")
    result = lab.validate_result(run)
    first = "00-0-B1"
    if (
        lab.read(run / "R0.settings.json") != plan["baseline"]
        or lab.read(run / f"{first}.settings.json") != arms["B1"]
        or lab.read(run / "R0.command.json")["source_kind"] != "clean"
        or lab.read(run / f"{first}.command.json")["source_kind"] != "candidate"
    ):
        raise ValueError("两臂源码或开关不符")
    report = startup.single_report(run)
    rows = report["arms"]
    if [r["arm"] for r in rows] != plan["order"] or any(
        r["status"] != "complete" for r in rows
    ):
        raise ValueError("有缺失、额外或未完成的启动记录")
    pair = lab.compare(run / "R0.jsonl", run / f"{first}.jsonl", plan)
    primary = plan["primary"]
    valid = not pair["mismatches"]
    costs = _process_costs(report, first)
    return {
        "submission_id": submission_id,
        "manifest_sha256": bound["files"]["manifest.json"],
        "primary": primary,
        "floor": plan["noise_floor"],
        "requests": pair["requests"],
        "pair_mismatches": len(pair["mismatches"]),
        "dev_verdict": result["verdict"],
        "dev_gain": result.get("gains", {}).get(primary),
        "proxy_gain": lab.gain(primary, pair["median"][primary]) if valid else None,
        **costs,
    }


def summarize(rows):
    if not rows or len({r["manifest_sha256"] for r in rows}) != len(rows):
        raise ValueError("需要非空且不重复的实验记录")
    # Cost of adding the screen, assuming two fresh starts at the observed durations.
    # Use only screen information for selection. Inspect the later verdict strictly after selection.
    overhead = sum(r["pair_process_card_min"] for r in rows)
    scenarios = {}
    for label, sign in (("at_or_below_negative_floor", -1), ("not_above_floor", 1)):
        deferred = [
            r
            for r in rows
            if r["proxy_gain"] is not None and r["proxy_gain"] <= sign * r["floor"]
        ]
        scenarios[label] = {
            "deferred": [r["submission_id"] for r in deferred],
            "unresolved": [
                r["submission_id"]
                for r in deferred
                if r["dev_verdict"] not in ("review_signal", "regression")
            ],
            "at_risk_dev_signals": [
                r["submission_id"]
                for r in deferred
                if r["dev_verdict"] == "review_signal"
            ],
            "estimated_net_process_card_min_saved_no_audit": sum(
                r["process_card_min"] for r in deferred
            )
            - overhead,
            "estimated_net_process_card_min_saved_audit_all": -overhead,
        }
    return {
        "scope": "retrospective_development_only",
        "acceptance_passed": None,
        "rows": rows,
        "dev_signals": sum(r["dev_verdict"] == "review_signal" for r in rows),
        "process_card_min": sum(r["process_card_min"] for r in rows),
        "estimated_extra_process_card_min": overhead,
        "scenarios": scenarios,
        "formal_miss_rate": None,
        "measured_net_card_min_saved": None,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description=__doc__,
        epilog=(
            "Print one JSON report to stdout. Costs use TP2 process time and exclude gaps. "
            "Each arm must be complete with positive elapsed time. Invalid arguments exit 2, "
            "invalid evidence exits nonzero without a partial report."
        ),
    )
    parser.add_argument(
        "--case",
        nargs=2,
        action="append",
        metavar=("SUBMISSION", "RUN_DIR"),
        required=True,
        help="bound development submission and original run directory (repeat per distinct run)",
    )
    args = parser.parse_args()
    print(
        json.dumps(
            summarize([history(Path(path).resolve(), sid) for sid, path in args.case]),
            ensure_ascii=False,
            indent=2,
            allow_nan=False,
        )
    )
