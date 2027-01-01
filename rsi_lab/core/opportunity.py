"""Fixed-window counterfactuals, never a dynamic serving forecast."""

import csv
import math
from collections import Counter, defaultdict
from decimal import Decimal
from itertools import pairwise
from pathlib import Path

from rsi_lab.runs import digest

# msModeling fc21a25 ATLAS_800_A2_376T_64G. Scenarios, not a device calibration.
BF16 = 353.9e12
BANDWIDTH = 1.6 * 1024**4


def roofline(name, data):
    """BF16 shapes only. One compulsory pass, vary number of touched experts."""
    if not data or data.get("types", "").split(";")[:2] != ["DT_BF16", "DT_BF16"]:
        return None
    try:
        left, right, *_ = data["shapes"].split(";")
        m, k = map(int, left.split(","))
        weight = list(map(int, right.split(",")))
        if "GroupedMatmul" in name:
            experts, inner, n = weight
        elif name.startswith("aclnnMatmul"):
            experts = 1
            n, inner = weight
        else:
            return None
    except (KeyError, ValueError):
        return None
    if k != inner or min(m, n, k, experts) <= 0:
        return None
    # A routing histogram isn't recoverable from tensor shapes.
    flops = 2 * m * n * k
    traffic = [2 * (m * (k + n) + e * n * k) for e in (1, min(m, experts))]
    return dict(
        model="msModeling fc21a25 A2_376T BF16 353.9 TFLOP/s, 1.6 TiB/s (uncalibrated)",
        assumption="权重从显存读取一次，最少/最多活跃专家。inconsistent 为逐卡假设下界超过实测均值。",
        compute_us=round(flops / BF16 * 1e6, 4),
        memory_us=[round(b / BANDWIDTH * 1e6, 4) for b in traffic],
        flops=flops,
        bytes=traffic,
        floor_us=[round(max(flops / BF16, b / BANDWIDTH) * 1e6, 4) for b in traffic],
    )


def replay(events, cut):
    """(start, end, stream, selected, confirmed predecessors), ordered by start.
    Preserve gaps after the last causal predecessor. Units supplied by caller.
    """
    if not events or not 0 <= cut <= 1:
        raise ValueError("empty graph or invalid reduction")
    ends, parents, streams = [], [], {}
    origin = events[0][0]
    for i, (start, end, lane, selected, edges) in enumerate(events):
        deps = list(edges)
        if lane in streams:
            deps.append(streams[lane])
        if (
            start < origin
            or end < start
            or not math.isfinite(end - start)
            or any(not 0 <= j < i or events[j][1] > start for j in deps)
        ):
            raise ValueError("invalid timing or dependency")
        latest = max((events[j][1] for j in deps), default=origin)
        parent = max(deps, key=ends.__getitem__, default=None)
        ready = ends[parent] if parent is not None else 0
        ends.append(ready + (start - latest) + (end - start) * (1 - cut if selected else 1))
        parents.append(parent)
        streams[lane] = i
    i = max(range(len(events)), key=ends.__getitem__)
    duration = ends[i]
    path = []
    while i is not None:
        path.append(i)
        i = parents[i]
    return duration, path[::-1]


def synchronizations(path, start, end, devices):
    """Only unique device event IDs identify a producer, never task IDs or proximity."""
    tasks = path.with_name(path.name.replace("op_summary", "task_time", 1))
    if tasks == path or not tasks.is_file():
        return {"status": "no_task_time"}, []
    if len(devices) != 1 or not str(next(iter(devices))).isdecimal():
        return {"status": "unknown_device"}, []
    records, waits = defaultdict(list), []
    with tasks.open(newline="") as f:
        reader = csv.DictReader(f)
        columns = set(reader.fieldnames or [])
        required = {"Device_id", "kernel_type", "stream_id", "task_stop(us)"}
        if required - columns:
            return {"status": "missing_columns", "missing": sorted(required - columns)}, []
        for row in reader:
            kind = row.get("kernel_type")
            if kind not in ("EVENT_RECORD", "EVENT_WAIT"):
                continue
            lane = row["stream_id"]
            t = int(Decimal(row["task_stop(us)"]) * 1000)
            key = (row["Device_id"], (row.get("event_id") or "").strip())
            if kind == "EVENT_RECORD":
                records[key].append((t, lane))
            else:
                waits.append((key, t, lane))
    links = []
    for key, t, lane in waits:
        if devices != {key[0]} or not key[1].isdecimal() or len(records[key]) != 1:
            continue
        stamp, source = records[key][0]
        if (
            source != lane
            and source in start
            and lane in start
            and start[source] <= stamp <= end[source]
            and start[lane] <= t <= end[lane]
            and stamp < t
        ):
            links.append((stamp, source, t, lane))
    return dict(
        status=(
            "no_event_id"
            if "event_id" not in columns
            else "unpaired"
            if not links
            else "partial"
            if len(links) < len(waits)
            else "paired"
        ),
        waits=len(waits),
        confirmed=len(links),
        unresolved=len(waits) - len(links),
        sha256=digest(tasks),
    ), links


def linked_graph(tasks, links, op):
    # Markers at completion preserve the recorded wait as a precedence constraint.
    events = [(t, finish, lane, name == op, None) for t, finish, lane, name in tasks]
    for stamp, source in {(t, s) for t, s, _, _ in links}:
        events.append((stamp, stamp, source, False, "record"))
    for stamp, source, t, lane in links:
        events.append((t, t, lane, False, (stamp, source)))
    markers, graph = {}, []
    for t, finish, lane, selected, marker in sorted(events, key=lambda e: (e[0], e[1])):
        if marker == "record":
            markers[t, lane] = len(graph)
        deps = [markers[marker]] if isinstance(marker, tuple) else []
        graph.append((t, finish, lane, selected, deps))
    return graph


def streams(path, targets, reductions=None):
    """Replay verified edges. Collapse each independent lane when there are none."""
    # start timestamps near 1e15 us cannot be subtracted as binary floats.
    boundaries, tasks = [], []
    start, end = {}, {}
    hits = Counter()
    work = defaultdict(Counter)
    devices = set()
    skipped = 0
    with path.open(newline="") as f:
        reader = csv.DictReader(f)
        if not {"Stream ID", "Task Start Time(us)"}.issubset(reader.fieldnames or []):
            return None
        for r in reader:
            devices.add(r.get("Device_id"))
            lane = r.get("Stream ID")
            ts = int(Decimal(r["Task Start Time(us)"]) * 1000)
            ns = int(Decimal(r["Task Duration(us)"]) * 1000)
            if ns < 0:
                raise ValueError("negative duration")
            ticket = len(boundaries)
            boundaries.extend([(ts, 1, None), (ts + ns, -1, None)])
            if lane in (None, "", "N/A"):
                skipped += 1
                continue
            if ts + 1 < end.get(lane, ts):
                return None
            start.setdefault(lane, ts)
            end[lane] = ts + ns
            tasks.append((ts, ts + ns, lane, None))
            op = r["Op Name"]
            if op not in targets:
                continue
            data = targets[op]
            if all(
                (r.get("Input " + label) or "").strip('"') == data[key]
                for label, key in (
                    ("Shapes", "shapes"),
                    ("Data Types", "types"),
                    ("Formats", "formats"),
                )
            ):
                tasks[-1] = (ts, ts + ns, lane, op)
                hits[op] += 1
                work[op][lane] += ns
                boundaries[ticket : ticket + 2] = [(ts, 1, op), (ts + ns, -1, op)]
    if not end or max(end.values()) <= min(start.values()):
        return None
    # Alternate scenario: shorten intervals exclusively occupied by this shape.
    # Overlap with communication or unrelated work is left untouched.
    active = Counter()
    exclusive = Counter()
    earlier = min(start.values())
    for t, delta, op in sorted(boundaries, key=lambda x: x[0]):
        if len(active) == 1:
            exclusive[next(iter(active))] += t - earlier
        active[op] += delta
        if not active[op]:
            del active[op]
        earlier = t
    origin = min(start.values())
    span = max(end.values()) - origin
    sync, links = synchronizations(path, start, end, devices)
    estimates = {}
    for op, lanes in work.items():
        nodes = [(origin, end[s] - lanes[s], s, False, []) for s in end]
        nodes.extend((end[s] - v, end[s], s, True, []) for s, v in lanes.items())
        if links:
            nodes = linked_graph(tasks, links, op)
        _, critical = replay(nodes, 0)
        critical_lanes = [nodes[i][2] for i in critical]
        estimates[op] = dict(
            synchronization=sync,
            calls=hits[op],
            span_us=span / 1000,
            exclusive_us=exclusive[op] / 1000,
            skipped=skipped,
            last_stream=critical_lanes[-1],
            critical_stream_changes=sum(a != b for a, b in pairwise(critical_lanes)),
            critical_target_us=sum(nodes[i][1] - nodes[i][0] for i in critical if nodes[i][3])
            / 1000,
            serialized_pct=round(100 * sum(lanes.values()) / span, 5),
            saved_pct={
                str(p): round(100 * (span - replay(nodes, p / 100)[0]) / span, 5)
                for p in (10, 30, 50, 100, *(reductions or {}).get(op, ()))
            },
        )
    return estimates


def enrich(plan, profile, trials=None):
    targets = {row["target"]: row["input"] for row in plan["plan"] if "input" in row}
    for row in plan["plan"]:
        row["window_scope"] = "没有可匹配的完整形状，窗口收益未知"
    if not targets:
        return plan
    reductions = {}
    for row in plan["plan"]:
        name = row["target"]
        if name in targets and row.get("action") == "confirm" and trials and name in trials:
            trial = trials[name]  # validated by r11_plan.allocate
            net = 100 * (trial["gain_us"] - trial["noise_us"]) / trial["native_us"]
            row["pilot_net_pct"] = round(net, 5)
            reductions[name] = (row["pilot_net_pct"],)
    try:
        files = {digest(p): p for p in Path(profile["run"] + "-traces").rglob("op_summary*.csv")}
        estimates = [
            streams(files[profile["ranks"][rank]["sha256"]], targets, reductions)
            for rank in ("0", "1")
        ]
    except (KeyError, ValueError, ArithmeticError, OSError):
        estimates = [None, None]
    for row in plan["plan"]:
        name = row["target"]
        if name not in targets:
            continue
        data = targets[name]
        row["roofline"] = roofline(name, data)
        row["window_scope"] = "轨迹缺失、流时间异常或命中数不匹配，窗口收益未知"
        pair = [(rank or {}).get(name) for rank in estimates]
        if all(pair) and [v["calls"] for v in pair] == data["calls"]:
            row["window_scope"] = (
                "键为局部降幅%，值为设备窗口降幅%。pilot_net_pct 为初测扣噪声后的降幅。saved_pct 固定同流间隙，exclusive_scenario_pct 假设独占时间可压缩。仅采用唯一配对的跨流事件，未配对依赖未知，不预测动态服务。"
            )
            row["fixed_window"] = pair
            span = max(v["span_us"] for v in pair)
            row["exclusive_scenario_pct"] = {
                str(p): round(
                    100
                    * (1 - max(v["span_us"] - v["exclusive_us"] * p / 100 for v in pair) / span),
                    5,
                )
                for p in (10, 30, 50, 100, *reductions.get(name, ()))
            }
            if row["roofline"]:
                means = [
                    round(t / n, 4) for t, n in zip(row["rank_us"], data["calls"], strict=True)
                ]
                row["roofline"]["mean_us"] = means
                row["roofline"]["inconsistent"] = [
                    [f > mean for f in row["roofline"]["floor_us"]] for mean in means
                ]
    plan["prediction_scope"] = (
        "分卡回放，保留依赖后的间隙。exclusive_scenario_pct 假定仅独占区间按比例缩短，取双卡较长窗口。saved_pct 对应局部耗时降幅，serialized_pct 为串行暴露。跨流同步、请求补位、服务收益未知。Roofline 仅供假设检查。"
    )
    return plan
