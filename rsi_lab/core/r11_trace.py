"""R11 service traces. Only compare the named component on matching shapes."""

import csv
import json
import math
import re
import statistics
from collections import Counter, defaultdict
from pathlib import Path

from examples.r11_gate import window
from rsi_lab.core import r11
from rsi_lab.core.workload import canonical_sha256
from rsi_lab.paths import ROOT
from rsi_lab.runs import digest

KERNEL = "_gate_mul_kernel"
NATIVE = "aclnnMul_MulAiCore_Mul"


def read(path):
    return json.loads(path.read_bytes())


def rank_stats(path, rank):
    total = Counter()
    times = defaultdict(list)
    previous = None
    with path.open(newline="") as stream:
        for row in csv.DictReader(stream):
            op = row["Op Name"]
            duration = float(row["Task Duration(us)"])
            if row["Device_id"] != str(rank) or not math.isfinite(duration) or duration < 0:
                raise ValueError("设备或耗时无效")
            total[op] += duration
            shape = re.fullmatch(r'"?(\d+),1;\1,2048"?', row["Input Shapes"])
            if op == KERNEL or (op == NATIVE and shape):
                n = int(row["Block Num"] if op == KERNEL else shape[1])
                if (
                    not previous
                    or not previous["Op Name"].startswith("aclnnSigmoid_")
                    or previous["Input Shapes"].strip('"') != f"{n},1"
                ):
                    raise ValueError("门控事件缺少同形状 sigmoid，无法归因")
                times[n, op].append(duration)
            previous = row
    if not total:
        raise ValueError("空设备轨迹")
    return dict(
        sha256=digest(path),
        hotspots_us=[(name, round(t, 3)) for name, t in total.most_common(10)],
        gate=[
            dict(rows=n, op=op, count=len(samples), median_us=statistics.median(samples))
            for (n, op), samples in sorted(times.items())
        ],
    )


def traces(run):
    paths = sorted(Path(str(run) + "-traces").rglob("op_summary*.csv"))
    if len(paths) != 2:
        raise ValueError("需要且仅允许两个 Worker 的 op_summary")
    result = {}
    for path in paths:
        match = re.search(r"_rank([01])_(\d+)_", path.relative_to(str(run) + "-traces").parts[0])
        if not match or match[1] in result:
            raise ValueError("Worker rank 缺失或重复")
        result[match[1]] = dict(pid=int(match[2]), **rank_stats(path, match[1]))
    return result


def profile(folder, run):
    run = Path(run).resolve()
    runtime = r11.identity(folder)
    cmd = read(folder / "launch-command.json")["command"]
    record = run / "window.json"
    legacy = not record.exists()
    if legacy and not (run / "window-1.json").is_file():
        raise ValueError("采集未完成，保留失败现场。请使用新目录重试")
    config = read(folder / "r11.json") if legacy else None
    measured = r11.identity(run, config=config, capture_port=cmd[cmd.index("--port") + 1])
    if runtime != measured:
        raise ValueError("采集与工作区基座、MOD 或启动参数不一致")
    mapping = read(run / "device-mapping.json")
    env = read(run / "runtime-environment.json")
    for k, key in (
        ("physical_cards", "VLLM_HUST_PHYSICAL_DEVICES"),
        ("logical_cards", "ASCEND_RT_VISIBLE_DEVICES"),
    ):
        cards = mapping[k]
        if len(set(cards)) != 2 or len(cards) != 2 or ",".join(map(str, cards)) != env[key]:
            raise ValueError("两卡映射不匹配")
    ranks = traces(run)
    if (
        any(e["op"] == KERNEL for rank in ranks.values() for e in rank["gate"])
        and not runtime["enabled"]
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
        saved = read(record)
        hashes = saved["outputs"]
        if (
            saved["runtime"] != runtime
            or saved["requests"] != [window.request(i) for i in (0, 1)]
            or saved["traces"] != {r: v["sha256"] for r, v in ranks.items()}
            or len(hashes) != 2
            or not all(re.fullmatch("[a-f0-9]{64}", h) for h in hashes)
        ):
            raise ValueError("窗口或设备证据已变化")
    return dict(
        run=str(run),
        runtime=runtime,
        physical=mapping["physical_cards"],
        ranks=ranks,
        outputs=hashes,
        historical=legacy,
        scope="合成请求 8×512，输出 12。设备热点按累计微秒排序，包含重叠。",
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
        raise ValueError("要求关闭组和同一门控候选的启用组")

    def base(folder, runtime):
        env = read(folder / "runtime-environment.json")
        env.pop(r11.FLAG, None)
        env["VLLM_PLUGINS"] = [p for p in env["VLLM_PLUGINS"].split(",") if p != r11.PLUGIN]
        return {
            **runtime,
            "enabled": False,
            "mod": None,
            "plugins": env["VLLM_PLUGINS"],
            "environment_sha256": canonical_sha256(r11.stable_env(env)),
        }

    if base(control, a) != base(candidate, b):
        raise ValueError("除候选开关外，父组合或配置不同")


def screen(control, candidate, before, after):
    check_pair(control, candidate)
    a, b = profile(control, before), profile(candidate, after)
    if (
        a["physical"] != b["physical"]
        or a["outputs"] != b["outputs"]
        or a["historical"] != b["historical"]
    ):
        raise ValueError("设备、采集来源或请求输出不一致")
    comparisons = {}
    fallback = {}
    for rank in ("0", "1"):
        off = a["ranks"][rank]["gate"]
        on = b["ranks"][rank]["gate"]
        if any(e["op"] == KERNEL and not 1 <= e["rows"] <= 32 for e in on):
            raise ValueError("候选越界命中")
        if any(e["op"] == KERNEL for e in off) or not any(e["op"] == KERNEL for e in on):
            raise ValueError(f"rank {rank} 未验证关闭和真实命中")
        ref = {e["rows"]: e for e in off}
        pairs = []
        fallback[rank] = []
        for event in on:
            other = ref.get(event["rows"])
            if other and other["median_us"] > 0 and event["median_us"] > 0:
                target = pairs if event["op"] == KERNEL else fallback[rank]
                target.append(
                    dict(
                        **event,
                        native_us=other["median_us"],
                        native_count=other["count"],
                        saved_us=round(other["median_us"] - event["median_us"], 4),
                    )
                )
        if not pairs:
            raise ValueError("没有同形状候选对照")
        comparisons[rank] = pairs
    return dict(
        control=a,
        candidate=b,
        matched=comparisons,
        fallback=fallback,
        schedule_changed=any(
            [(e["rows"], e["count"]) for e in a["ranks"][r]["gate"]]
            != [(e["rows"], e["count"]) for e in b["ranks"][r]["gate"]]
            for r in comparisons
        ),
        service_gain=None,
        decision="仅作局部预筛，保持候选关闭",
    )
