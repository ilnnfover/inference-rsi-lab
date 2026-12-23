"""Read archived evidence for rejected plans. Never grant eligibility from this report."""

import csv
import json
from pathlib import Path
from types import ModuleType

from evidence import activation_receipts, validate_files

OBSERVATIONS = ("runtime_mode", "graph_key", "tokens", "op_rows", "layout", "unknown")


def _dispatch_counts(run, index, rank, steps, layers):
    """Count distinct dispatch events from both arms of a bound D1 occurrence index."""
    validate_files(run, {index["file"]: index["sha256"]})
    kinds = {"B0": "MoeInitRoutingV3", "B1": "_moe_decode_dispatch"}
    seen = set()
    with (run / index["file"]).open(newline="") as stream:
        for row in csv.DictReader(stream, strict=True):
            arm = row["arm"]
            step, layer = int(row["step"]), int(row["layer_ordinal_zero_based"])
            key = (arm, step, layer)
            if (
                arm not in kinds
                or row["rank"] != rank
                or not 1 <= step <= steps
                or not 0 <= layer < layers
                or key in seen
                or row["dispatch_type"] != kinds.get(arm)
            ):
                raise ValueError("D1 逐步派发事件重复、越界或路径不符")
            seen.add(key)
    if len(seen) != 2 * steps * layers:
        raise ValueError("D1 逐步派发事件不全")


def _dispatch_receipts(lab, run, plan, record):
    for rank, row in record["ranks"].items():
        validate_files(run, {row["file"]: row["sha256"]})
        doc = lab.read(run / row["file"])
        steps, layers = plan["decode_steps"], doc["layers"]
        expected = row["expected"]
        identity = {
            "run": run.name,
            "rank": int(rank),
            "flag": record["flag"],
            "verifier": plan["node"],
            "manifest_sha256": record["manifest_sha256"],
            "patch_sha256": lab.digest(run / "candidate.patch"),
            "model_config_sha256": plan["environment"]["model_files"]["config.json"],
            "event_index": row["event_index"],
            "decode_steps": steps,
            "expected": expected,
        }
        observed = {k: doc[k] for k in identity}
        if json.dumps(observed, sort_keys=True) != json.dumps(identity, sort_keys=True):
            raise ValueError("D1 逐卡身份不一致")
        if type(layers) is not int or layers <= 0 or expected != steps * layers:
            raise ValueError("D1 逐卡分母不一致")
        _dispatch_counts(run, row["event_index"], rank, steps, layers)
        for arm in ("B0", "B1"):
            stats = doc["arms"][arm]
            if (
                stats["matched_chains_per_step"] != [layers] * steps
                or stats["target_hits"] != row[arm]
                or stats["native_hits"] != expected - row[arm]
                or stats["fallback"] != 0
            ):
                raise ValueError("D1 派发计数与归因不一致")


def _missing(docs):
    gaps = []
    for doc in docs:
        for arm in ("B0", "B1"):
            steps = doc[arm]["steps"]
            missing = [k for k in OBSERVATIONS if any(k not in step for step in steps)]
            if missing:
                gaps.append(f"rank {doc['rank']} {arm} 缺少逐步实测 " + ", ".join(missing))
        if not doc.get("boundaries"):
            gaps.append(f"rank {doc['rank']} 缺少相邻回退与数值对照 boundaries")
    return gaps


def inspect_originals(
    lab: ModuleType, run: Path, plan: dict, sub: dict, ticket: dict
) -> tuple[dict, list[str], list[dict]]:
    """Recompute historical results and count receipts. Invalid bindings raise ValueError."""
    record, manifest = lab.bound_verification(run, plan, sub, ticket)
    result = lab.validate_result(run)
    verdict, hit = lab.assess_attribution(
        result,
        record,
        ticket["manifest_sha256"],
        sub["flag"],
        saved_verdict=ticket["attribution_verdict"],
    )
    if not hit or verdict != "verified_faster":
        raise ValueError("原始归因未通过")
    fields = ("shape", "expected", "B0", "B1", "fallback")
    report = {
        "manifest_files": len(manifest),
        "requests": result["requests"],
        "mismatches": len(result["mismatches"]),
        "ranks": {r: {k: row[k] for k in fields} for r, row in record["ranks"].items()},
    }
    if record["flag"] == "qwen35_moe_decode_dispatch":
        _dispatch_receipts(lab, run, plan, record)
        docs = []
        report["source"] = "dispatch_index"
        gaps = ["D1 派发索引仅证明历史计数，缺少逐步数值和实测 " + ", ".join(OBSERVATIONS)]
        gaps.append("缺少相邻回退与数值对照 boundaries")
    else:
        docs = activation_receipts(run, record, run)
        report["source"] = "rank_receipts"
        gaps = _missing(docs)
    try:
        verdict = lab._attribution_verdict(
            run, run / "attribution.json", result, record, sub["flag"]
        )
    except (ValueError, OSError) as exc:
        # A stricter producer may also require the exact original launcher and raw capture.
        gaps.append(f"完整归因复核未通过 {exc}")
        verdict = None
    if verdict is not None and verdict != "verified_faster":
        raise ValueError("完整归因复核与原票不符")
    report["attribution_rechecked"] = verdict == "verified_faster"
    return report, gaps, docs
