"""Read-only allocation of the next local probes. Never approve or run an experiment."""

import csv
import math
from collections import Counter, defaultdict
from pathlib import Path

from rsi_lab.core.workload import canonical_sha256
from rsi_lab.runs import digest


def _minutes(value, *, allow_zero=False):
    if type(value) is not int or value < (0 if allow_zero else 1):
        raise ValueError("预算、预留和成本须为整数卡分钟，单项成本必须为正")
    return value


def _trial_score(exposure_us, trial):
    native, gain, noise = (trial.get(k) for k in ("native_us", "gain_us", "noise_us"))
    if (
        any(type(v) not in (int, float) or not math.isfinite(v) for v in (native, gain, noise))
        or native <= 0
        or gain >= native
        or noise < 0
    ):
        raise ValueError("初测需给出有效的原生耗时、节省和同实现波动，单位为微秒")
    return exposure_us * ((gain - noise) / native)


def allocate(targets, trials, *, budget, reserve, probe):
    """Spend only on positive pilot margins, then try unmeasured hotspots."""
    _minutes(budget, allow_zero=True)
    _minutes(reserve, allow_zero=True)
    _minutes(probe)
    if reserve > budget:
        raise ValueError("最后复核预留不能超过剩余预算")
    free = budget - reserve
    queue, planned, skipped = [], [], []
    if not isinstance(trials, dict) or trials.keys() - targets.keys():
        raise ValueError("实验记录含本次窗口外的方向")
    for name, times in sorted(targets.items()):
        trial = trials.get(name, {})
        if not isinstance(trial, dict):
            raise ValueError("实验记录格式错误")
        state = trial.get("state", "new")
        expected = {"state", "cost", "source"}
        if state == "pilot":
            expected.update(("native_us", "gain_us", "noise_us"))
        if state not in ("new", "pilot", "done", "failed") or trial.keys() - expected:
            raise ValueError("实验状态或字段无效")
        if state != "new" and not (
            isinstance(trial.get("source"), str) and trial["source"].strip()
        ):
            raise ValueError("请注明初测、完成或失败的证据来源")
        cost = _minutes(trial.get("cost", probe))
        item = dict(target=name, rank_us=times)
        if state != "new":
            item["source"] = trial["source"]
        if state in ("done", "failed"):
            skipped.append(dict(item, reason=state))
            continue
        amount = min(times)
        if state == "pilot":
            amount = _trial_score(amount, trial)
            item["pilot"] = {k: trial[k] for k in ("native_us", "gain_us", "noise_us")}
            item["net_exposure_us"] = round(amount, 4)
        if amount <= 0:
            skipped.append(dict(item, reason="below_noise" if state == "pilot" else "no_time"))
            continue
        item.update(action="confirm" if state == "pilot" else "probe", card_minutes=cost)
        queue.append((state == "new", -amount / cost, name, item))
    for _, score, _, item in sorted(queue):
        if item["card_minutes"] > free:
            skipped.append(dict(item, reason="budget"))
            continue
        free -= item["card_minutes"]
        planned.append(dict(item, priority_us_per_card_min=round(-score, 4)))
    return dict(
        budget=budget,
        reserve=reserve,
        allocated=budget - reserve - free,
        unassigned=free,
        plan=planned,
        skipped=skipped,
    )


def _hotspots(profile, ranks, excluded, review):
    """A generic name alone does not identify a shape to replay."""
    left, right = (dict(rank["hotspots_us"]) for rank in ranks)
    for op in sorted((left.keys() ^ right.keys()) - excluded):
        review[op] = "仅一侧进入前十，先核对两卡"
    ops = (left.keys() & right.keys()) - excluded
    paths = list(Path(profile["run"] + "-traces").rglob("op_summary*.csv"))
    checked = {digest(path): path for path in paths}
    if len(paths) != 2 or checked.keys() != {rank["sha256"] for rank in ranks}:
        raise ValueError("预筛后设备轨迹变化")
    groups, counts, following = [], [], defaultdict(set)
    for rank in ranks:
        pending, calls = {}, Counter()
        times = defaultdict(Counter)
        with checked[rank["sha256"]].open(newline="") as stream:
            for row in csv.DictReader(stream):
                op = row["Op Name"]
                lane = row.get("Stream ID")
                if prev := pending.pop(lane, None):
                    following[prev].add(op)
                if op not in ops:
                    continue
                key = tuple(
                    (row.get("Input " + k) or "").strip('"')
                    for k in ("Shapes", "Data Types", "Formats")
                )
                if all(v and v != "N/A" for v in key):
                    times[op][key] += float(row["Task Duration(us)"])
                    calls[op, key] += 1
                    if lane and lane != "N/A":
                        pending[lane] = (op, key)
                    else:
                        following[op, key].add(None)
        for unfinished in pending.values():
            following[unfinished].add(None)
        counts.append(calls)
        groups.append(times)
    targets, details = {}, {}
    for op in sorted(ops):
        a, b = (group[op] for group in groups)
        common = a.keys() & b.keys()
        if not common:
            review[op] = "无可识别的共同形状、类型和格式，先查调用点与等待"
            continue
        key = min(common, key=lambda k: (-min(a[k], b[k]), k))
        targets[op] = [round(a[key], 3), round(b[key], 3)]
        details[op] = dict(
            shapes=key[0],
            types=key[1],
            formats=key[2],
            op_us=[left[op], right[op]],
            calls=[c[op, key] for c in counts],
        )
        # Only a locator. Consecutive launches need not have a data dependency.
        successors = following[op, key]
        if len(successors) == 1 and not successors.intersection({None, "", "N/A"}):
            details[op]["next_on_stream"] = next(iter(successors))
    return targets, details


def plan(profile, rule, screen=None, history=None, **budget):
    if profile["runtime"]["enabled"]:
        raise ValueError("请使用已验证组合或同包关闭组的采集")
    scenario = profile.get("scenario", "short")
    ranks = [profile["ranks"][rank] for rank in ("0", "1")]
    key = canonical_sha256(
        [
            profile["runtime"],
            profile["physical"],
            scenario,
            profile["outputs"],
            [r["sha256"] for r in ranks],
        ]
    )
    trials = {}
    if history is not None:
        if (
            not isinstance(history, dict)
            or history.keys() != {"profile_id", "trials"}
            or history["profile_id"] != key
            or not isinstance(history["trials"], dict)
        ):
            raise ValueError("记录与窗口不匹配，请核对采集、设备和组合")
        trials = history["trials"]
    # A linked component is narrower than its generic native kernel. Do not book both.
    field = "events" if rule else "gate"
    lo, hi = (rule["min_rows"], rule["max_rows"]) if rule else (1, 32)
    rows = [{e["rows"]: e for e in rank[field]} for rank in ranks]
    if not (profile["runtime"].get("mod") or rule or screen):
        rows = [{}, {}]  # A stock profile alone makes no assumptions about the gate MOD.
    review = {}
    natives = set(rule["native"]) if rule else {e["op"] for r in rows for e in r.values()}
    targets, details = _hotspots(profile, ranks, natives, review)
    for n in sorted(rows[0].keys() | rows[1].keys()):
        name = f"{(rows[0].get(n) or rows[1][n])['op']}@{n}"
        if not all(n in r for r in rows):
            review[name] = "缺少另一个分片的配对事件"
        elif not lo <= n <= hi:
            review[name] = "超出当前候选分派范围，单列回退"
        elif screen:
            matched = all(any(e["rows"] == n for e in s) for s in screen["matched"].values())
            review[name] = "已预筛，先复核整链与回退" if matched else "未配对，先查调度"
        else:
            targets[name] = [r[n]["count"] * r[n]["median_us"] for r in rows]
    if screen:
        for events in screen.get("unmatched_fallback", {}).values():
            for event in events:
                review[f"{event['op']}@{event['rows']}"] = "开启组回退缺对照，先查调度"
    result = allocate(targets, {k: v for k, v in trials.items() if k not in review}, **budget)
    for item in result["plan"]:
        if item["target"] in details:
            item["input"] = details[item["target"]]
    return dict(
        profile_id=key,
        scenario=scenario,
        review=review,
        **result,
        unattributed_native=[r.get("unattributed_native", 0) for r in ranks],
        service_gain=None,
        scope="只读建议。优先复核，再试新方向。卡分钟是估算，设备时间可能重叠。每测一项后重新规划。",
    )
