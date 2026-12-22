"""Read paired TP2 GDN Decode profiles without loading the lab, engine or Hub."""

import collections
import csv
import json
import math
import re
from decimal import Decimal, InvalidOperation
from pathlib import Path

import alignment
import catalog
from rsi_lab.runs import digest

ARMS = ("B0", "B1")
RANKS = ("0", "1")
CONV = "CausalConv1d"
CORE = "RecurrentGatedDeltaRule"
FUSED = "_gdn_decode_preprocess"
GATING = "fused_gdn_gating_kernel"
ORIGINAL = ("Slice",) * 3 + ("ConcatD", GATING, "l2norm_fwd_kernel2", "l2norm_fwd_kernel2")
MARKERS = {CONV, CORE, FUSED, GATING}


def _check_layout(rows, batch):
    conv, recur = rows[0], rows[-1]
    model = conv["Model ID"]
    # CANN reports 4294967295 for a Triton kernel with no assigned model.
    if (
        model in ("", "N/A", "4294967295")
        or model != recur["Model ID"]
        or any(r["Model ID"] not in (model, "4294967295") for r in rows[1:-1])
        or any(r["Step Id"] != conv["Step Id"] for r in rows[1:])
    ):
        raise ValueError("GDN 窗口跨模型或步号缺失、不一致")
    prefix = f"{batch},8,128;" * 2 + f"{batch},16,128;{batch},16;"
    tail = rf"([1-9][0-9]*),16,128,128;{batch + 1};{batch};{batch},16"
    match = re.fullmatch(prefix + tail, recur["Input Shapes"].strip('"'))
    if (
        conv["Output Shapes"].strip('"') != f"{batch},4096"
        or conv["Output Data Types"] != "DT_BF16"
        or not match
        or int(match[1]) < batch
        or recur["Input Data Types"] != "DT_BF16;" * 4 + "FLOAT;INT32;INT32;FLOAT"
    ):
        raise ValueError("GDN 卷积与递归的形状或精度不符")


def _serial_rows(rows):
    # Check the entire stream before filtering steps. Blank step IDs can hide a conversion.
    streams = {r["Stream ID"] for r in rows if r["Type"] in MARKERS}
    ends = {}
    for row in rows:
        stream = row["Stream ID"]
        if stream not in streams:
            continue
        try:
            start = Decimal(row["Start Time(us)"])
            duration = Decimal(row["Duration(us)"])
        except InvalidOperation as exc:
            raise ValueError("GDN 窗口时间无效") from exc
        if not start.is_finite() or not math.isfinite(duration) or duration <= 0:
            raise ValueError("GDN 窗口时间或核耗时无效")
        if start < ends.get(stream, 0):
            raise ValueError("GDN 同流事件乱序或时间重叠")
        ends[stream] = start + duration
        yield row


def _window(rows, arm, batch):
    conv, recur = rows[0], rows[-1]
    _check_layout(rows, batch)
    types = tuple(row["Type"] for row in rows[1:-1])
    if types not in (ORIGINAL, (FUSED,)):
        raise ValueError(f"{arm} 未知预处理路径或额外转换 {types}")
    hit = types == (FUSED,)
    if hit and arm == "B0":
        raise ValueError("B0 误入融合路径")
    start = Decimal(conv["Start Time(us)"]) + Decimal(conv["Duration(us)"])
    end = Decimal(recur["Start Time(us)"])
    return {
        "stream": conv["Stream ID"],
        "first_task": conv["Task ID"],
        "last_task": recur["Task ID"],
        "path": "fused" if hit else "original",
        "kernel_us": sum(float(row["Duration(us)"]) for row in rows[1:-1]),
        "window_us": float(end - start),
    }


def _windows(rows, arm, batch):
    pending = {}
    for row in _serial_rows(rows):
        stream, op = row["Stream ID"], row["Type"]
        if op == CONV:
            if stream in pending or not stream or stream == "N/A":
                raise ValueError("卷积与递归边界不成对或缺少流编号")
            pending[stream] = [row]
        elif stream in pending:
            pending[stream].append(row)
            if op == CORE:
                yield row["Step Id"], _window(pending.pop(stream), arm, batch)
        elif op in MARKERS:
            raise ValueError(f"同流窗口外出现 {op}")
    if pending:
        raise ValueError("GDN 缺少递归边界")


def parse_step(rows: list[dict], arm: str, layers: int, *, batch: int = 32) -> dict:
    """Count complete single-rank windows and durations in μs. Reject any unknown path."""
    if arm not in ARMS or layers < 1 or len({(r["Device_id"], r["Step Id"]) for r in rows}) != 1:
        raise ValueError("预处理窗口需要单卡单步记录")
    if not rows[0]["Step Id"]:
        raise ValueError("GDN 缺少步号")
    return _step_summary([w for _, w in _windows(rows, arm, batch)], arm, layers)


def _step_summary(windows, arm, layers):
    if len({(w["stream"], w["first_task"], w["last_task"]) for w in windows}) != len(windows):
        raise ValueError("同一步出现重复的 GDN 窗口")
    if len(windows) != layers:
        raise ValueError(f"{arm} 预期 {layers} 层，实际完整窗口 {len(windows)}")
    hits = sum(w["path"] == "fused" for w in windows)
    return {
        "expected_layers": layers,
        "hits": hits,
        "fallback": layers - hits if arm == "B1" else 0,
        "kernel_us": sum(w["kernel_us"] for w in windows),
        "fused_us": sum(w["kernel_us"] for w in windows if w["path"] == "fused"),
        "window_us": sum(w["window_us"] for w in windows),
        "windows": windows,
    }


def _table(path):
    with path.open(encoding="utf-8-sig", newline="") as source:
        yield from csv.DictReader(source)


def _check_step_order(rows, anchors):
    # Windows are already paired and serial on each stream. On this rank, streams share
    # a clock but their CSV rows may interleave. Only disjoint windows imply an order.
    starts = collections.defaultdict(list)
    ends = collections.defaultdict(list)
    for row in rows:
        step = row["Step Id"]
        if row["Type"] == CONV:
            starts[step].append(Decimal(row["Start Time(us)"]))
        elif row["Type"] == CORE:
            end = Decimal(row["Start Time(us)"]) + Decimal(row["Duration(us)"])
            ends[step].append(end)
    latest_start = Decimal("-Infinity")
    for step in anchors:
        if not ends[step] or min(ends[step]) <= latest_start:
            raise ValueError("GDN 窗口的步序与锚点不一致")
        latest_start = max(latest_start, max(starts[step]))


def _rank(path, arm, rank, anchors, layers):
    rows = list(_table(path))
    for row in rows:
        if row["Device_id"] != rank:
            raise ValueError("kernel_details 来自其他 rank")
        step = row["Step Id"]
        if step not in anchors and (step or row["Type"] in MARKERS):
            raise ValueError("存在未锚定的逻辑步或 GDN 边界")
    batch = next(iter(anchors.values()))["batch"]
    groups = collections.defaultdict(list)
    for step, window in _windows(rows, arm, batch):
        groups[step].append(window)
    _check_step_order(rows, anchors)
    steps = []
    for i, (step, anchor) in enumerate(anchors.items(), 1):
        item = _step_summary(groups[step], arm, layers)
        steps.append(
            dict(
                item,
                step=i,
                source_step=step,
                logical_step=anchor["logical_step"],
                kv_before=anchor["kv_lengths"],
            )
        )
    totals = {
        k: sum(x[k] for x in steps)
        for k in ("hits", "fallback", "kernel_us", "window_us", "fused_us")
    }
    totals["expected"] = len(anchors) * layers
    return {"kernel_details_sha256": digest(path), "steps": steps, "totals": totals}


def _step_table(raw, rank, anchors):
    matches = list(raw.glob(f"*_tp{rank}_*rank{rank}_*/ASCEND_PROFILER_OUTPUT/step_trace_time.csv"))
    if len(matches) != 1:
        raise ValueError(f"GDN 缺少唯一的 rank {rank} 步表")
    if [(x["Device_id"], x["Step"]) for x in _table(matches[0])] != [
        (rank, key) for key in anchors
    ]:
        raise ValueError("GDN 逐步记录与调度锚点不符")
    return matches[0]


def _read(path):
    return json.loads(path.read_bytes())


def _checked_anchors(raw, plan):
    anchors = {r: _read(raw / f"anchors-{r}.json") for r in RANKS}
    alignment.validate_capture(plan, anchors)
    graph = plan["engine"]["compilation_config"]["cudagraph_mode"]
    if (
        _read(raw / "step_map.json")["ranks"] != anchors
        or anchors["0"] != anchors["1"]
        or any(a["spec_tokens"] or a["graph"] != graph for a in anchors["0"].values())
    ):
        raise ValueError("GDN 需要相同的双卡非推测解码窗口")
    # Prefill emits the first output. The final Decode step consumes the penultimate one.
    max_kv = plan["input_len"] + plan["output_len"] - 2
    if any(max(a["kv_lengths"]) > max_kv for a in anchors["0"].values()):
        raise ValueError("GDN 历史 KV 超过本轮请求可达长度")
    return anchors


def _aligned_files(path, plan):
    raw = path / "raw"
    anchors = _checked_anchors(raw, plan)
    steps = {r: _step_table(raw, r, anchors[r]) for r in RANKS}
    aligned = alignment.align(raw, steps)
    aligned["mapping_sha256"] = digest(raw / "step_map.json")
    if (
        aligned != _read(path / "alignment.json")
        or aligned["status"] != "anchored"
        or aligned["excluded"]
        or any(aligned["unmatched"].values())
        or aligned["matched_steps"] != plan["decode_steps"]
    ):
        raise ValueError("GDN 双卡采集对齐失败")
    return anchors, {r: steps[r].with_name("kernel_details.csv") for r in RANKS}


def check_settings(plan: dict, flag: str, arms: dict, change: dict) -> None:
    """Require the measured Decode switch alone, with the other alias disabled."""
    registry = catalog.offline_registry(plan["environment"])
    expected = {
        "reference": catalog.switches(registry=registry),
        "B0": catalog.switches(flag, registry=registry),
        "B1": catalog.switches(flag, True, registry=registry),
    }
    if plan.get("combination"):
        valid = change == {"flags": [flag]}
    else:
        valid = change["flag"] == flag and change["numerical_passed"] is True
    if (
        not valid
        or arms != expected
        or plan["baseline"] != arms["reference"]
        or arms["B0"] == arms["B1"]
    ):
        raise ValueError("GDN 开关组或环境别名与测量不一致")


def _layer_count(plan):
    engine = plan["engine"]
    config = Path(engine["model"]) / "config.json"
    if (
        plan["phase"] != "decode"
        or engine["tensor_parallel_size"] != 2
        or engine["dtype"] != "bfloat16"
        or engine["enable_expert_parallel"]
        or config.parent.name != "Qwen3.5-35B-A3B"
        or digest(config) != plan["environment"]["model_files"]["config.json"]
    ):
        raise ValueError("仅支持 Qwen3.5-35B-A3B BF16 TP2 Decode")
    layers = _read(config)["text_config"]["layer_types"].count("linear_attention")
    if layers != 30:
        raise ValueError("GDN 模型层数不匹配")
    return layers


def observed_ranks(root: Path, plan: dict, inputs: dict) -> list[dict]:
    """Rebuild rank receipts from validated captures, including fallback and kernel time in μs."""
    layers = _layer_count(plan)
    captures = {arm: _aligned_files(root / arm, plan) for arm in ARMS}
    # Separate processes allocate different IDs. Compare the full KV multiset at every step.
    off, on = [[sorted(v["kv_lengths"]) for v in captures[a][0]["0"].values()] for a in ARMS]
    if off != on:
        raise ValueError("B0/B1 的逐步 KV 范围不同")
    ranks = []
    for rank in RANKS:
        blocks = {
            a: _rank(paths[rank], a, rank, anchors[rank], layers)
            for a, (anchors, paths) in captures.items()
        }
        b0, b1 = [blocks[a]["totals"] for a in ARMS]
        summary = {
            "shape": [plan["batch"], 4096],
            "expected": layers * plan["decode_steps"],
            "B0": b0["hits"],
            "B1": b1["hits"],
            "fallback": b1["fallback"],
            "duration_us": b1["fused_us"],
        }
        ranks.append(dict(summary=summary, capture_inputs_sha256=inputs, **blocks))
    return ranks
