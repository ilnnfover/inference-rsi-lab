"""Rank pairing. Step numbers alone give provisional pairs, never clock synchronization."""

import csv
import hashlib
import json
import math
import statistics
from collections import Counter


def scheduler_anchor(output, graph, prompt_lengths=None):
    """Keep original prompt boundaries across chunks. Never infer phase from width."""
    if prompt_lengths is None:
        prompt_lengths = {}
    for rid in getattr(output, "finished_req_ids", ()):
        prompt_lengths.pop(rid, None)
    cached = output.scheduled_cached_reqs
    progress = dict(zip(cached.req_ids, cached.num_computed_tokens, strict=True))
    for req in output.scheduled_new_reqs:
        progress[req.req_id] = req.num_computed_tokens
        prompt_lengths[req.req_id] = getattr(req, "prompt_len", None)
        if prompt_lengths[req.req_id] is None and getattr(req, "prompt_token_ids", None) is not None:
            prompt_lengths[req.req_id] = len(req.prompt_token_ids)
    drafts = getattr(output, "scheduled_spec_decode_tokens", {})
    scheduled = []
    phases = set()
    for rid, n in sorted(output.num_scheduled_tokens.items()):
        start = progress.get(rid)
        limit = prompt_lengths.get(rid)
        spec = len(drafts.get(rid, ()))
        if start is None or start < 0 or not limit or n <= 0 or spec > n:
            phase = "unknown"
        elif start >= limit:
            phase = "decode"
        elif start + n <= limit and not spec:
            phase = "prefill"
        else:
            phase = "mixed"
        phases.add(phase)
        scheduled.append((rid, start, n, limit, spec))
    if not phases or "unknown" in phases:
        phase = "unknown"
    else:
        phase = next(iter(phases)) if len(phases) == 1 else "mixed"
    key = hashlib.sha256(json.dumps(scheduled).encode()).hexdigest()
    ids = [row[0] for row in scheduled]
    return {
        "logical_step": key,
        "phase": phase,
        "batch": len(scheduled),
        "tokens": output.total_num_scheduled_tokens,
        "graph": str(graph),
        "request_hash": key,
        "cohort_hash": hashlib.sha256(json.dumps(ids).encode()).hexdigest(),
        "kv_lengths": [row[1] for row in scheduled],
        "prompt_lengths": [row[3] for row in scheduled],
        "spec_tokens": sum(row[4] for row in scheduled),
    }


class ProfileWindow:
    """One contiguous Decode interval, or an explicitly Prefill-only capture."""

    def __init__(self, plan):
        self.plan = plan
        self.anchors = {}
        self.prompt_lengths = {}
        self.skipped = Counter()

    def select(self, anchor):
        if self.plan.get("mode") == "dynamic_profile":
            # Bounded trace of the actual arrivals, including cohort changes.
            if len(self.anchors) >= self.plan["trace_steps"]:
                return "stop"
            if not anchor["batch"]:
                self.skipped["empty"] += 1
                return "stop" if self.anchors else "skip"
            self.anchors[str(len(self.anchors) + 1)] = anchor
            return "record"
        if not anchor["batch"]:
            self.skipped["empty"] += 1
            return "skip" if not self.anchors else "stop"
        if self.plan["phase"] == "decode":
            if len(self.anchors) >= self.plan["decode_steps"]:
                return "stop"
            ready = (
                anchor["phase"] == "decode"
                and anchor["batch"] == self.plan["batch"]
                and all(n == self.plan["input_len"] for n in anchor["prompt_lengths"])
            )
            if self.anchors:
                if not ready or anchor["cohort_hash"] != self.anchors["1"]["cohort_hash"]:
                    return "stop"
            elif not ready:
                self.skipped[anchor["phase"]] += 1
                return "skip"
        elif anchor["phase"] != "prefill":
            return "stop"
        self.anchors[str(len(self.anchors) + 1)] = anchor
        return "record"


def validate_capture(plan, ranks):
    """Reject partial or mixed captures before interpreting cumulative operator tables."""
    if plan.get("mode") == "dynamic_profile":
        if (not ranks["0"] or ranks["0"] != ranks["1"] or list(ranks["0"]) != list(ranks["1"])
                or len(ranks["0"]) > plan["trace_steps"]):
            raise ValueError("动态负载的双卡采集窗口不一致或为空")
        for step in ranks["0"].values():
            if (step["phase"] not in ("prefill", "mixed", "decode")
                    or not 0 < step["batch"] <= plan["batch"] or step["tokens"] <= 0):
                raise ValueError("动态负载的调度阶段或批量无效")
        return
    for steps in ranks.values():
        if not steps or any(a["phase"] != plan["phase"] for a in steps.values()):
            raise ValueError("采集窗口为空或包含非目标阶段")
        if plan["phase"] == "decode":
            if len(steps) != plan["decode_steps"] or len({a["cohort_hash"] for a in steps.values()}) != 1:
                raise ValueError("Decode 连续窗口不足或请求集合变化")
            for a in steps.values():
                if (
                    a["batch"] != plan["batch"]
                    or a["prompt_lengths"] != [plan["input_len"]] * plan["batch"]
                    or len(a["kv_lengths"]) != plan["batch"]
                    or min(a["kv_lengths"]) < plan["input_len"]
                ):
                    raise ValueError("Decode 历史 KV 或 batch 不符合计划")
    if [a["logical_step"] for a in ranks["0"].values()] != [a["logical_step"] for a in ranks["1"].values()]:
        raise ValueError("双卡采集窗口不一致")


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
            x["anchor"].get(k) != y["anchor"].get(k)
            for k in (
                "phase",
                "batch",
                "tokens",
                "graph",
                "request_hash",
                "spec_tokens",
                "prompt_lengths",
                "kv_lengths",
            )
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
        if "spec_tokens" in anchor:
            context += (anchor["spec_tokens"],)
        groups.setdefault(context, []).append(pair)
    for context, pairs in groups.items():
        times = [p["duration_us"] for p in pairs]

        lengths = [
            n
            for p in pairs
            for n in p["ranks"]["0"].get("anchor", {}).get("kv_lengths", [])
            if n is not None
        ]
        report["groups"].append(
            {
                "context": list(context),
                "samples": len(pairs),
                "kv_range": [min(lengths), max(lengths)] if lengths else None,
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
