"""Export the exact tested R11 Wheel with a small, local research receipt."""

import itertools
import json
import math
import re
import shutil
import statistics
import subprocess
import sys
import tempfile
from pathlib import Path

from rsi_lab.core import r11, r11_inputs, r11_screen
from rsi_lab.delivery.ops import destination
from rsi_lab.runs import digest


def _positive(value):
    return type(value) in (int, float) and math.isfinite(value) and value > 0


def _gdn(folder, evidence, after):
    root, replay = evidence
    hashes, _ = r11_inputs.validate(folder, root.resolve(), after)
    data = r11._read(replay)
    if data["candidate"] != after or data["inputs"] != hashes or data["service_gain"] is not None:
        raise ValueError("回放与受测 MOD 或输入不一致")
    expected = {
        (r, n, n, branch) for r in (0, 1) for n, branch in [(3, "fallback"), (24, "candidate")]
    }
    cycle = [list(p) for p in itertools.permutations(range(3))]
    iterations = r11_inputs.TIMED_CYCLES * len(cycle)
    rows = []
    order = None
    for sample in data["samples"]:
        rank, n = sample["rank"], sample["rows"]
        key = (rank, n, sample["live"], sample["branch"])
        if type(rank) is not int or type(n) is not int or key not in expected:
            raise ValueError("两卡的行数、有效行或命中分支不符")
        expected.remove(key)
        # Read only the metadata of the already verified safetensors input.
        path = root / f"rank{rank}-{n}.safetensors"
        with path.open("rb") as stream:
            size = int.from_bytes(stream.read(8), "little")
            if not 0 < size <= path.stat().st_size - 8:
                raise ValueError("输入头长度错误")
            meta = json.loads(stream.read(size))["__metadata__"]
        if sample["strides"] != json.loads(meta["strides"]):
            raise ValueError("回放与原输入布局不一致")
        if not rows:
            order = sample.get("order_cycle")
        if order != sample.get("order_cycle") or (order is not None and order != cycle):
            raise ValueError("缺少完整的三图轮换")
        times = sample["samples_us"]
        if (
            [len(group) for group in times] != [iterations] * 3
            or not all(_positive(t) for group in times for t in group)
            or [statistics.median(t) for t in times] != sample["median_us"]
        ):
            raise ValueError("回放耗时无效或轮数不足")
        rows.append({k: sample[k] for k in ("rank", "rows", "live", "branch", "median_us")})
    if expected:
        raise ValueError("回放缺少两卡的 24 行命中或 3 行回退")
    return dict(
        sha256=digest(replay),
        inputs=data["inputs"],
        samples=rows,
        iterations_per_graph=iterations,
        graphs=["native A", "enabled", "native B"],
        order_cycle=order,
        scope="一层预处理与递归注意力，3 行单请求仅生成 2 token",
    )


def _gate_gain(point):
    aa, ab = point["aa"], point["ab"]
    for pairs in (aa, ab):
        if len(pairs) != 8 or not all(
            len(pair) == 2 and all(map(_positive, pair)) for pair in pairs
        ):
            raise ValueError("门控计时对缺失或无效")
    # probe.py writes eight paired measurements. The shipped evidence keeps six decimals.
    gain = round(statistics.median(1 - b / a for a, b in ab), 6)
    if (
        gain != point["gain"]
        or point["wins"] != sum(a > b for a, b in ab)
        or not math.isclose(point["us"], statistics.median(a - b for a, b in ab), abs_tol=1.5e-6)
        or not math.isclose(point["noise"], max(abs(a - b) for a, b in aa), abs_tol=1.5e-6)
    ):
        raise ValueError("门控结果与逐对计时不符")
    return gain


def _gate_arm(records, arm, sizes):
    enabled = arm in ("on", "fallback_recheck")
    recheck = arm == "fallback_recheck"
    gains = []
    if [r["shard"] for r in records] != [0, 1]:
        raise ValueError("门控组件两卡分片不匹配")
    for rank, record in enumerate(records):
        if record["status"] != f"PASS {rank} {enabled}" or len(record["results"]) != len(sizes):
            raise ValueError("门控验证未完成或缺少复核方向")
        expected, fallback = [], []
        for i, (n, point) in enumerate(zip(sizes, record["results"], strict=True)):
            if point["rank"] != rank or point["n"] != n:
                raise ValueError("门控组件卡号或行数不匹配")
            gain = _gate_gain(point)
            # The initial probe recorded two captures. Recheck adds a second native graph.
            reverse = bool(rank)
            branches = ["native 0"]
            if recheck:
                reverse ^= bool(i % 2)
                if point["reverse"] is not reverse:
                    raise ValueError("门控回退复核方向不匹配")
                branches.append("native 0")
                if n == 48:
                    fallback.append(gain)
            branches.append(("kernel 40" if n <= 32 else "fallback 0") if enabled else "native 0")
            if reverse:
                branches.reverse()
            expected.extend(f"actual_branch {rank} {n} {b}" for b in branches)
        if [b for b in record["branches"] if b.startswith("actual_branch ")] != expected:
            raise ValueError("门控实际分支不符")
        gains.append(fallback)
    return gains


def _component(folder, replay, before, after):
    if replay:
        return _gdn(folder, replay, after)

    if not (record := r11.component_evidence(after)):
        raise ValueError("没有同一配置的组件证据，GDN 请提供 --replay，普通交接可用 handoff")
    path = r11.ROOT / record
    data = r11._read(path)
    if data["disabled"] != before:
        raise ValueError("门控组件关闭组不匹配")
    for arm in ("before", "restored"):
        _gate_arm(data[arm], arm, [24])
    _gate_arm(data["on"], "on", [24, 8, 32, 33, 48])
    fallback = _gate_arm(data["fallback_recheck"], "fallback_recheck", [48, 40, 33, 48])
    return dict(
        sha256=digest(path),
        fallback_48_gain=fallback,
        scope="40 层共享专家组件，回退增益按卡记录，负数表示变慢，0.01 表示快 1%",
    )


def _measurements(folder, path, control, runtime):
    """Verify an independent per-rank component report. Never import the producer."""
    if runtime["mod"]["id"] in (r11.GATE, r11_inputs.GDN):
        raise ValueError("已有门控与 GDN 继续使用专用的组件证据")
    rule = r11_screen.rule_for(folder, runtime)
    report = r11._read(path)
    if (
        not rule
        or len(rule["native"]) != 1
        or report["kernel"] != rule["candidate"]
        or report["candidate"] != runtime
        or report["control"] != control
        or report["service_gain"] is not None
        or not re.fullmatch("[a-f0-9]{64}", report["producer_sha256"])
    ):
        raise ValueError("单内核组件记录与同包开关或采集条件不匹配")

    # The plan lists expected branches, independently from measured launch records.
    shapes = {"matched": set(), "fallback": set()}
    for key, label in report["expected"].items():
        n = int(key)
        if n <= 0 or str(n) != key or not re.fullmatch(r"[\w.-]+", label):
            raise ValueError("无效的组件测点")
        if label != "native" and not rule["min_rows"] <= n <= rule["max_rows"]:
            raise ValueError("组件越界命中")
        shapes["fallback" if label == "native" else "matched"].add(n)
    if not all(shapes.values()):
        raise ValueError("组件计划必须含命中和回退")
    pending = {(rank, n) for rank in (0, 1) for n in shapes["matched"] | shapes["fallback"]}
    rounds = 20
    summary, repeats = [], {}
    for case in report["samples"]:
        rank, n, rep = case["rank"], case["n"], case["rep"]
        if (
            not all(type(v) is int for v in (rank, n, rep))
            or (rank, n) not in pending
            or rep <= 0
            or repeats.setdefault(n, rep) != rep
        ):
            raise ValueError("已测分片、行数或重复次数与计划不符")
        pending.remove((rank, n))
        label = report["expected"][str(n)]
        arms = {"native": "native", "control": "native", "new": label}
        if case["exact"] is not True or any(case["actual"][k] != b for k, b in arms.items()):
            raise ValueError("组件实际分支或正确性不符")
        times = [case["samples"][k] for k in arms]
        if any(len(group) != rounds or not all(map(_positive, group)) for group in times):
            raise ValueError(f"组件缺少完整的 {rounds} 轮有效计时")
        # Keep negative savings, including the cost of falling back. Ignore supplied scores.
        saved = statistics.median((a + b) / 2 - c for a, b, c in zip(*times, strict=True))
        gap = statistics.median(abs(a - b) for a, b in zip(*times[:2], strict=True))
        summary.append(
            dict(
                rank=rank,
                n=n,
                branch=label,
                rep=rep,
                paired_saved_us=round(saved, 6),
                control_gap_us=round(gap, 6),
            )
        )
    if pending:
        raise ValueError("组件记录缺少计划中的双卡测点")
    return shapes, dict(
        sha256=digest(path),
        producer_sha256=report["producer_sha256"],
        kernel=rule["candidate"],
        samples=summary,
        rounds=rounds,
    )


def _single_kernel(folder, path, screen):
    shapes, component = _measurements(
        folder, path, screen["control"]["runtime"], screen["candidate"]["runtime"]
    )
    shared = {}
    for kind, rows in shapes.items():
        common = rows.copy()
        for rank in ("0", "1"):
            common.intersection_update(e["rows"] for e in screen[kind][rank])
        shared[kind] = sorted(common)
    if not shared["matched"]:
        raise ValueError("组件和两卡同形状预筛没有共同命中")

    return dict(
        **component,
        shared_with_screen=shared,
        scope="单内核所在组件，负值表示变慢。两卡预筛均有同形状对照的交集见 shared_with_screen",
    )


def _rehearse(folder, wheel, tmp, before, after):
    """Only use the local launcher. Never start a service or run collected commands."""
    plugin = tmp / "lib"
    subprocess.run(
        [
            sys.executable,
            "-m",
            "pip",
            "--isolated",
            "install",
            "--no-index",
            "--no-deps",
            "--no-compile",
            "--no-cache-dir",
            str(wheel),
            "--target",
            str(plugin),
        ],
        check=True,
        stdout=subprocess.DEVNULL,
    )
    config = r11._read(folder / "r11.json")
    env = r11._read(folder / "runtime-environment.json")
    cmd = r11._read(folder / "launch-command.json")["command"]
    base = [
        sys.executable,
        "-m",
        "rsi_lab.lab.r11_serve",
        config["installation"],
        "--dry-run",
        "--model",
        cmd[3],
        "--port",
        cmd[cmd.index("--port") + 1],
        "--physical-devices",
        env["VLLM_HUST_PHYSICAL_DEVICES"],
        "--devices",
        env["ASCEND_RT_VISIBLE_DEVICES"],
        "--wheel",
        str(wheel),
        "--plugin",
        str(plugin),
    ]
    for parent in config.get("verified", []):
        base.extend(["--verified", parent["wheel"], parent["plugin"]])
    for arm, expected, flags in (("on", after, ["--enable"]), ("off", before, [])):
        out = tmp / arm
        subprocess.run([*base, *flags, "--out", str(out)], check=True, stdout=subprocess.DEVNULL)
        if r11.identity(out) != expected:
            raise ValueError("隔离重装后的开关计划与实测不一致")


def pack(args, folder, screen):
    before = screen["control"]["runtime"]
    after = screen["candidate"]["runtime"]
    if not after["mod"] or before["mod"] != after["mod"]:
        raise ValueError("交付需要同包关闭组")
    try:
        if getattr(args, "component", None):
            component = _single_kernel(folder, args.component, screen)
        else:
            component = _component(folder, args.replay, before, after)
    except (TypeError, KeyError, IndexError, AttributeError, OverflowError) as exc:
        raise ValueError("组件证据格式错误") from exc
    wheel = Path(r11._read(folder / "r11.json")["wheel"])
    if wheel.suffix != ".whl":
        raise ValueError("需要原始 Wheel")
    out = args.out.absolute()
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out.parent) as temp:
        tmp = Path(temp)
        stage = tmp / "bundle"
        stage.mkdir()
        copied = Path(shutil.copyfile(wheel, stage / wheel.name))
        if digest(copied) != after["mod"]["wheel_sha256"]:
            raise ValueError("交付 Wheel 与实测不一致")
        _rehearse(folder, copied, tmp, before, after)
        summary = {k: v for k, v in screen.items() if k not in {"control", "candidate"}}
        for arm in ("control", "candidate"):
            run = screen[arm]
            summary[arm] = dict(
                runtime=run["runtime"],
                ranks={
                    r: {
                        k: v[k]
                        for k in ("sha256", "gate", "events", "unattributed_native")
                        if k in v
                    }
                    for r, v in run["ranks"].items()
                },
            )
        receipt = dict(
            status="research",
            promoted=False,
            wheel=wheel.name,
            rsi_ops=destination(after["mod"]),
            component=component,
            scenario=screen["candidate"].get("scenario", "short"),
            screen=summary,
            activation="同包开关已干跑，实际启用需 --enable 并重启捕图",
            rollback="移除 --enable 后重启捕图，完整卸载需恢复原来的工作区",
        )
        path = stage / "handoff.json"
        path.write_text(json.dumps(receipt, ensure_ascii=False, allow_nan=False, indent=2))
        sha = digest(path)
        stage.rename(out)
    return dict(
        status="research",
        promoted=False,
        bundle=str(out),
        handoff_sha256=sha,
        wheel_sha256=after["mod"]["wheel_sha256"],
    )
