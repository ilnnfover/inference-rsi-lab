"""Read paired TP2 GDN Decode profiles without loading the lab, engine or Hub."""

import collections
import csv
import json
import math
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


def _check_layout(conv, recur, batch):
    prefix = f"{batch},8,128;" * 2 + f"{batch},16,128;{batch},16;"
    if (
        conv["Model ID"] != recur["Model ID"]
        or conv["Model ID"] in ("", "N/A", "4294967295")
        or conv["Output Shapes"].strip('"') != f"{batch},4096"
        or conv["Output Data Types"] != "DT_BF16"
        or not recur["Input Shapes"].strip('"').startswith(prefix)
        or not recur["Input Data Types"].startswith("DT_BF16;" * 4)
    ):
        raise ValueError("GDN 卷积与递归的模型、形状或精度不符")


def _timing(rows):
    try:
        times = [Decimal(row["Start Time(us)"]) for row in rows]
        durations = [float(row["Duration(us)"]) for row in rows]
    except InvalidOperation as exc:
        raise ValueError("GDN 窗口时间无效") from exc
    if not all(math.isfinite(d) and d > 0 for d in durations):
        raise ValueError("GDN 核耗时无效")
    if not all(t.is_finite() for t in times) or times != sorted(set(times)):
        raise ValueError("GDN 预处理窗口时间顺序无效")
    width = times[-1] - times[0] - Decimal(rows[0]["Duration(us)"])
    if width <= 0:
        raise ValueError("GDN 预处理窗口不完整")
    return sum(durations[1:-1]), float(width)


def _window(rows, arm, batch):
    conv, recur = rows[0], rows[-1]
    _check_layout(conv, recur, batch)
    types = tuple(row["Type"] for row in rows[1:-1])
    if types not in (ORIGINAL, (FUSED,)):
        raise ValueError(f"{arm} 未知预处理路径或额外转换 {types}")
    hit = types == (FUSED,)
    if hit and arm == "B0":
        raise ValueError("B0 误入融合路径")
    duration, width = _timing(rows)
    return {
        "stream": conv["Stream ID"],
        "first_task": conv["Task ID"],
        "last_task": recur["Task ID"],
        "path": "fused" if hit else "original",
        "kernel_us": duration,
        "window_us": width,
    }


def _windows(rows, arm, batch):
    pending = {}
    for row in rows:
        stream, op = row["Stream ID"], row["Type"]
        if op == CONV:
            if stream in pending or not stream or stream == "N/A":
                raise ValueError("卷积与递归边界不成对或缺少流编号")
            pending[stream] = [row]
        elif stream in pending:
            pending[stream].append(row)
            if op == CORE:
                yield _window(pending.pop(stream), arm, batch)
        elif op in MARKERS:
            raise ValueError(f"同流窗口外出现 {op}")
    if pending:
        raise ValueError("GDN 缺少递归边界")


def parse_step(rows: list[dict], arm: str, layers: int, *, batch: int = 32) -> dict:
    """Count complete single-rank windows and durations in μs. Reject any unknown path."""
    if arm not in ARMS or layers < 1 or len({(r["Device_id"], r["Step Id"]) for r in rows}) != 1:
        raise ValueError("预处理窗口需要单卡单步记录")
    windows = list(_windows(rows, arm, batch))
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


def _rank(path, arm, rank, anchors, layers):
    groups = collections.defaultdict(list)
    for row in _table(path):
        if row["Device_id"] != rank:
            raise ValueError("kernel_details 来自其他 rank")
        step = row["Step Id"]
        if step in anchors:
            groups[step].append(row)
        elif step or row["Type"] in MARKERS:
            raise ValueError("存在未锚定的逻辑步或 GDN 边界")
    steps = []
    for i, (step, anchor) in enumerate(anchors.items(), 1):
        item = parse_step(groups[step], arm, layers, batch=anchor["batch"])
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


def _aligned_files(path, plan):
    raw = path / "raw"
    anchors = {r: _read(raw / f"anchors-{r}.json") for r in RANKS}
    alignment.validate_capture(plan, anchors)
    graph = plan["engine"]["compilation_config"]["cudagraph_mode"]
    if (
        _read(raw / "step_map.json")["ranks"] != anchors
        or anchors["0"] != anchors["1"]
        or any(a["spec_tokens"] or a["graph"] != graph for a in anchors["0"].values())
    ):
        raise ValueError("GDN 需要相同的双卡非推测解码窗口")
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
