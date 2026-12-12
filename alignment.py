"""Rank pairing. Step numbers alone give provisional pairs, never clock synchronization."""

import csv
import hashlib
import json
import math
import statistics
from collections import Counter


def scheduler_anchor(output, graph):
    """Pair TP workers by request progress, even if local profiler ordinals differ."""
    cached = output.scheduled_cached_reqs
    progress = dict(zip(cached.req_ids, cached.num_computed_tokens, strict=True))
    progress.update((req.req_id, req.num_computed_tokens) for req in output.scheduled_new_reqs)
    scheduled = sorted((rid, progress[rid], n) for rid, n in output.num_scheduled_tokens.items())
    key = hashlib.sha256(json.dumps(scheduled).encode()).hexdigest()
    # This runner uses fixed prompts, no prefix caching or speculative decoding.
    phases = {"prefill" if start == 0 or n > 1 else "decode" for _, start, n in scheduled}
    return {
        "logical_step": key,
        "phase": next(iter(phases)) if len(phases) == 1 else "mixed",
        "batch": len(scheduled),
        "tokens": output.total_num_scheduled_tokens,
        "graph": str(graph),
        "request_hash": key,
    }


def percentile(values, q):
    ordered = sorted(values)
    index = (len(ordered) - 1) * q
    lo = int(index)
    return ordered[lo] + (index - lo) * (ordered[math.ceil(index)] - ordered[lo])


def nearest(pairs, value):
    return min(pairs, key=lambda p: abs(p["duration_us"] - value))["logical_step"]


def align(raw, paths):
    mapping = raw / "step_map.json"
    meta = json.loads(mapping.read_text()) if mapping.is_file() else None
    clock = bool(meta and meta.get("clock_aligned") is True)
    if meta is not None and not meta.get("evidence"):
        raise ValueError("step_map 需注明对齐证据来源")
    ranks, excluded = {}, []
    for rank, path in paths.items():
        with path.open(encoding="utf-8-sig", newline="") as f:
            rows = list(csv.DictReader(f))
        counts = Counter(row["Step"].strip() for row in rows)
        candidates = []
        for row in rows:
            step = row["Step"].strip()
            anchor = meta["ranks"][rank].get(step) if meta is not None else None
            if not step or counts[step] != 1 or (meta is not None and not anchor):
                excluded.append({"rank": rank, "step": step, "reason": "duplicate_or_missing_anchor"})
                continue
            logical = str(anchor["logical_step"]) if anchor else step
            if anchor and any(
                type(anchor.get(k)) is not int or anchor[k] <= 0 for k in ("tokens", "batch")
            ):
                excluded.append({"rank": rank, "step": step, "reason": "empty_step"})
                continue
            stats = {"step": step, "samples": len(rows)}
            for key, col in [
                ("stage_us", "Stage"),
                ("computing_us", "Computing"),
                ("exposed_comm_us", "Communication(Not Overlapped)"),
                ("free_us", "Free"),
            ]:
                value = float(row[col])
                if not math.isfinite(value) or value < 0 or (key == "stage_us" and value == 0):
                    raise ValueError(f"rank{rank} Step {step} 无效 {col}")
                stats[key] = value
            if anchor:
                for k in ("phase", "batch", "tokens", "graph", "request_hash"):
                    if anchor.get(k) in (None, ""):
                        raise ValueError(f"缺少逻辑步元数据 {k}")
                if clock and not (
                    math.isfinite(anchor["start_us"])
                    and math.isfinite(anchor["end_us"])
                    and anchor["end_us"] > anchor["start_us"]
                ):
                    raise ValueError("时钟边界无效")
                stats["anchor"] = anchor
            candidates.append((logical, stats))
        counts = Counter(k for k, _ in candidates)
        ranks[rank] = {}
        for k, stats in candidates:
            if counts[k] == 1 and k:
                ranks[rank][k] = stats
            else:
                excluded.append({"rank": rank, "step": stats["step"], "reason": "duplicate_logical_step"})
    a, b = ranks["0"], ranks["1"]
    matched = []
    for key, x in a.items():
        if key not in b:
            continue
        y = b[key]
        if meta and any(
            x["anchor"][k] != y["anchor"][k] for k in ("phase", "batch", "tokens", "graph", "request_hash")
        ):
            excluded.append({"logical_step": key, "reason": "context_mismatch"})
            continue
        if clock:
            duration = max(s["anchor"]["end_us"] for s in (x, y)) - min(
                s["anchor"]["start_us"] for s in (x, y)
            )
        else:
            duration = max(x["stage_us"], y["stage_us"])
        matched.append({"logical_step": key, "duration_us": duration, "ranks": {"0": x, "1": y}})
    report = {
        "status": "unavailable" if not matched else ("anchored" if meta else "step_id_only"),
        "clock_aligned": clock,
        "duration_source": "synchronized_span" if clock else "max_stage_proxy",
        "evidence": meta.get("evidence") if meta else None,
        "matched_steps": len(matched),
        "unmatched": {"0": sorted(a.keys() - b.keys()), "1": sorted(b.keys() - a.keys())},
        "excluded": excluded,
        "pairs": matched,
        "groups": [],
    }
    groups = {}
    for pair in matched:
        anchor = pair["ranks"]["0"].get("anchor", {})
        context = tuple(anchor.get(k) for k in ("phase", "batch", "tokens", "graph"))
        groups.setdefault(context, []).append(pair)
    for context, pairs in groups.items():
        times = [p["duration_us"] for p in pairs]

        report["groups"].append(
            {
                "context": list(context),
                "samples": len(pairs),
                "p50_step": nearest(pairs, statistics.median(times)),
                "p95_step": nearest(pairs, percentile(times, 0.95)),
                "worst_step": nearest(pairs, max(times)),
                "p50_us": statistics.median(times),
                "p95_us": percentile(times, 0.95),
                "worst_us": max(times),
                "small_sample": len(times) < 20,
            }
        )
    return report
