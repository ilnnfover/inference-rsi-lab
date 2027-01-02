"""R11 service traces. Only compare the named component on matching shapes."""

import csv
import json
import math
import re
import statistics
from collections import Counter, defaultdict
from pathlib import Path

from rsi_lab.core import r11
from rsi_lab.core import r11_window as window
from rsi_lab.core.r11_screen import KERNEL as KERNEL
from rsi_lab.core.r11_screen import NATIVE as NATIVE
from rsi_lab.core.r11_screen import Events, gate, rule_for
from rsi_lab.core.workload import canonical_sha256
from rsi_lab.paths import ROOT
from rsi_lab.runs import digest


def read(path):
    return json.loads(path.read_bytes())


def rank_stats(path, device, rule=None):
    events = Events(rule) if rule else None
    total = Counter()
    times = defaultdict(list)
    previous = None
    with path.open(newline="") as stream:
        for row in csv.DictReader(stream):
            op = row["Op Name"]
            duration = float(row["Task Duration(us)"])
            if row["Device_id"] != str(device) or not math.isfinite(duration) or duration < 0:
                raise ValueError("设备或耗时无效")
            total[op] += duration
            if events:
                if result := events.observe(row, duration):
                    n, name, us = result
                    times[n, name].append(us)
            elif n := gate(row, previous):
                times[n, op].append(duration)
            previous = row
    if events and events.pending:
        raise ValueError("轨迹结尾缺少后继")
    if not total:
        raise ValueError("空设备轨迹")
    summary = dict(
        sha256=digest(path),
        hotspots_us=[(name, round(t, 3)) for name, t in total.most_common(10)],
        gate=[
            dict(rows=n, op=op, count=len(samples), median_us=statistics.median(samples))
            for (n, op), samples in sorted(times.items())
        ],
    )

    if events:
        summary["events"] = summary.pop("gate")
        summary["unattributed_native"] = events.unknown
    return summary


def _mapping(run):
    try:
        mapping = read(Path(run) / "device-mapping.json")
    except (OSError, ValueError) as exc:
        raise ValueError("无法读取 device-mapping.json") from exc
    if not isinstance(mapping, dict):
        raise ValueError("无效的双卡设备映射")
    for key in ("logical_cards", "physical_cards"):
        cards = mapping.get(key)
        if (
            not isinstance(cards, list)
            or len(cards) != 2
            or any(type(d) is not int or d < 0 for d in cards)
            or cards[0] == cards[1]
        ):
            raise ValueError(f"无效的双卡设备映射 {key}")
    return mapping


def traces(run, rule=None):
    return _traces(run, rule, _mapping(run)["logical_cards"])


def _traces(run, rule, devices):
    paths = sorted(Path(str(run) + "-traces").rglob("op_summary*.csv"))
    if len(paths) != 2:
        raise ValueError("需要且仅允许两个 Worker 的 op_summary")
    # msprof records the logical device, not the worker's TP rank.
    result = {}
    for path in paths:
        match = re.search(r"_rank([01])_(\d+)_", path.relative_to(str(run) + "-traces").parts[0])
        if not match or match[1] in result:
            raise ValueError("Worker rank 缺失或重复")
        result[match[1]] = dict(pid=int(match[2]), **rank_stats(path, devices[int(match[1])], rule))
    return result


def profile(folder, run, expected=None):
    run = Path(run).resolve()
    runtime = r11.identity(folder)
    cmd = read(folder / "launch-command.json")["command"]
    record = run / "window.json"
    legacy = not record.exists()
    if legacy and not (run / "window-1.json").is_file():
        raise ValueError("采集未完成，保留失败现场。请使用新目录重试")
    saved = {} if legacy else read(record)
    scenario = saved.get("scenario", "short")
    if scenario not in window.SCENARIOS or (expected and expected != scenario):
        raise ValueError("请求场景与采集不一致")
    config = read(folder / "r11.json") if legacy else None
    measured = r11.identity(run, config=config, capture_port=cmd[cmd.index("--port") + 1])
    if runtime != measured:
        raise ValueError("采集与工作区基座、MOD 或启动参数不一致")
    mapping = _mapping(run)
    env = read(run / "runtime-environment.json")
    for k, key in (
        ("physical_cards", "VLLM_HUST_PHYSICAL_DEVICES"),
        ("logical_cards", "ASCEND_RT_VISIBLE_DEVICES"),
    ):
        if ",".join(map(str, mapping[k])) != env[key]:
            raise ValueError("两卡映射不匹配")
    rule = rule_for(folder, runtime)
    if legacy and rule:
        raise ValueError("旧窗口只支持历史门控")
    ranks = _traces(run, rule, mapping["logical_cards"])
    key = "events" if rule else "gate"
    kernel = rule["candidate"] if rule else KERNEL
    if (
        any(e["op"] == kernel for rank in ranks.values() for e in rank[key])
        and not runtime["enabled"]
        and not (not rule and any(m["id"] == r11.GATE for m in runtime.get("verified", [])))
    ):
        raise ValueError("关闭组意外命中候选内核")
    if legacy:
        # The original ON arm predates r11.json. Only the pinned demonstration is admitted.
        evidence = read(ROOT / "examples/r11_gate/evidence.json")
        arm = evidence["service_replay"]["on" if runtime["enabled"] else "off"]
        hashes = [window.output(read(run / f"window-{i}.json")) for i in (0, 1)]
        if (
            runtime != evidence["enabled" if runtime["enabled"] else "disabled"]
            or digest(run / "launch-command.json") != arm["launch_sha256"]
            or digest(run / "runtime-environment.json") != arm["runtime_sha256"]
            or hashes != [arm["text_sha256_0"], arm["text_sha256_1"]]
            or any(ranks[r][k] != arm[r][k] for r in ranks for k in ("pid", "sha256"))
        ):
            raise ValueError("历史采集未匹配归档，拒绝复用")
    else:
        hashes = saved["outputs"]
        if (
            saved["runtime"] != runtime
            or saved["requests"] != window.requests(scenario)
            or saved["traces"] != {r: v["sha256"] for r, v in ranks.items()}
            or len(hashes) != 2
            or not all(re.fullmatch("[a-f0-9]{64}", h) for h in hashes)
        ):
            raise ValueError("窗口或设备证据已变化")
    length, generation = window.SCENARIOS[scenario]
    return dict(
        **({"scenario": scenario} if scenario != "short" else {}),
        run=str(run),
        runtime=runtime,
        physical=mapping["physical_cards"],
        ranks=ranks,
        outputs=hashes,
        historical=legacy,
        scope=f"合成请求 8×{length}，输出 {generation}。设备热点按累计微秒排序，包含重叠。",
    )


def check_pair(control, candidate):
    a, b = r11.identity(control), r11.identity(candidate)
    if (
        a["enabled"]
        or not b["enabled"]
        or not b["mod"]
        or a["mod"] not in (None, b["mod"])
        or (a["mod"] and a["plugins"] != b["plugins"])
    ):
        raise ValueError("要求关闭组和同一候选的启用组")

    if b["mod"]["id"] != r11.GATE and not a["mod"]:
        raise ValueError("新候选需要同包关闭组")
    rule_for(candidate, b)

    def base(folder, runtime):
        env = read(folder / "runtime-environment.json")
        env.pop(b["mod"].get("flag", r11.FLAG), None)
        env["VLLM_PLUGINS"] = [
            p for p in env["VLLM_PLUGINS"].split(",") if p != b["mod"].get("plugin", r11.PLUGIN)
        ]
        return {
            **runtime,
            "enabled": False,
            "mod": None,
            "plugins": env["VLLM_PLUGINS"],
            "environment_sha256": canonical_sha256(r11.stable_env(env)),
        }

    if base(control, a) != base(candidate, b):
        raise ValueError("除候选开关外，父组合或配置不同")


def screen(control, candidate, before, after, expected=None):
    check_pair(control, candidate)
    a = profile(control, before, expected)
    b = profile(candidate, after, a.get("scenario", "short"))
    if (
        a["physical"] != b["physical"]
        or a["outputs"] != b["outputs"]
        or a["historical"] != b["historical"]
    ):
        raise ValueError("设备、采集来源或请求输出不一致")
    rule = rule_for(candidate, b["runtime"])
    key = "events" if rule else "gate"
    kernel = rule["candidate"] if rule else KERNEL
    coverage = {}
    comparisons = {}
    fallback = {}
    unpaired = {}
    for rank in ("0", "1"):
        off = a["ranks"][rank][key]
        on = b["ranks"][rank][key]
        if not rule and any(e["op"] == kernel and not 1 <= e["rows"] <= 32 for e in on):
            raise ValueError("候选越界命中")
        if any(e["op"] == kernel for e in off) or not any(e["op"] == kernel for e in on):
            raise ValueError(f"rank {rank} 未验证关闭和真实命中")
        hits = sum(e["count"] for e in on if e["op"] == kernel)
        total = sum(e["count"] for e in on)
        coverage[rank] = dict(hits=hits, attributed=total, hit_fraction=hits / total)
        ref = {e["rows"]: e for e in off}
        pairs = []
        fallback[rank] = []
        unpaired[rank] = []
        for event in on:
            other = ref.get(event["rows"])
            if other and other["median_us"] > 0 and event["median_us"] > 0:
                target = pairs if event["op"] == kernel else fallback[rank]
                target.append(
                    dict(
                        **event,
                        native_us=other["median_us"],
                        native_count=other["count"],
                        saved_us=round(other["median_us"] - event["median_us"], 4),
                    )
                )
            elif event["op"] != kernel:
                unpaired[rank].append(event)
        if not pairs:
            raise ValueError("没有同形状候选对照")
        comparisons[rank] = pairs
    return dict(
        **({"coverage": coverage, "unmatched_fallback": unpaired} if rule else {}),
        control=a,
        candidate=b,
        matched=comparisons,
        fallback=fallback,
        schedule_changed=any(
            [(e["rows"], e["count"]) for e in a["ranks"][r][key]]
            != [(e["rows"], e["count"]) for e in b["ranks"][r][key]]
            for r in comparisons
        ),
        service_gain=None,
        decision="仅作局部预筛，保持候选关闭",
    )
