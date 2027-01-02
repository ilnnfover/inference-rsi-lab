"""Read-only Markdown view of the existing autonomous checkpoint."""

import math
from collections import Counter

from rsi_lab.lab.learning import QUESTIONS, navigation

STATUS = {
    "ready": "准备中",
    "running": "执行中",
    "budget": "剩余预算不足",
    "busy": "设备忙",
    "blocked": "暂停，需排查",
    "exhausted": "无可安排的实验",
    "selection_pending": "选题待审",
    "veto": "选题未通过",
    "review_pending": "实验后审查待重试",
    "interrupted": "执行中断",
    "error": "执行出错",
    "reviewing": "审查中",
    "unreviewed": "到期未审结",
    "revise": "需修改",
    "done": "已收尾",
    "failed": "实验失败或退化",
    "pilot": "初测完成",
}


def label(value):
    return f"{STATUS.get(value, '未知状态')}（{value}）"


def pilot(row):
    if row["state"] != "pilot":
        return "—"
    return "超过波动" if row["gain_us"] > row["noise_us"] else "未超过波动"


METRICS = {
    "kernel": "算子耗时",
    "chain": "算子链耗时",
    "step": "整步耗时",
    "ttft": "首字延迟",
    "tpot": "后续每词元耗时",
    "throughput": "吞吐",
}
RESULTS = {
    "confirmed": "复验通过（自报）",
    "low_gain": "低收益终止",
    "incorrect": "正确性失败",
    "regression": "性能退化",
}


def finding(data, action):
    """Optional report data. Ignore inconsistent claims without changing scheduler state."""
    item = data.get("finding")
    if not isinstance(item, dict):
        return {}
    result = item.get("result")
    state = data["state"]
    if result == "incorrect" and state in ("failed", "blocked"):
        return {"result": result}
    if not (
        (state == "done" and result in ("confirmed", "low_gain"))
        or (state == "failed" and result == "regression")
    ):
        return {}
    metric, gain, noise = (item.get(key) for key in ("metric", "gain_pct", "noise_pct"))
    if (
        not isinstance(metric, str)
        or metric not in METRICS
        or item.get("correct") is not True
        or any(
            type(n) not in (int, float) or (type(n) is float and not math.isfinite(n))
            for n in (gain, noise)
        )
        or noise < 0
        or (metric != "throughput" and gain >= 100)
        or (metric == "throughput" and gain < -100)
    ):
        return {}
    if result == "confirmed" and (action != "confirm" or gain <= noise):
        return {}
    if result == "regression" and gain >= -noise:
        return {}
    if result == "low_gain" and abs(gain) > noise:
        return {}
    return dict(result=result, metric=metric, gain_pct=gain, noise_pct=noise, correct=True)


def visible(row):
    if row["state"] == "blocked" and "candidate" in row:
        return {}
    return finding(row, row.get("action"))


def summary_text(row):
    if row["state"] in {"reviewing", "revise", "unreviewed", "blocked"} and "candidate" in row:
        return "审查尚未通过，暂不展示候选结论。"
    return row.get("summary", "")


def conclusion(row):
    state = row["state"]
    if visible(row):
        return RESULTS[row["finding"]["result"]]
    if state == "pilot":
        return "初测待复核" if pilot(row) == "超过波动" else "初测未超过波动"
    return {"done": "收尾，结论未分类", "failed": "失败，原因待核对"}.get(state, label(state))


def reading(latest):
    # Reserve a place for each of results, counterexamples and next actions.
    groups = [[], [], []]
    for r in latest.values():
        state = r["state"]
        if state == "done":
            groups[0].append(
                (
                    r,
                    "核对复验依据与适用范围"
                    if r.get("finding", {}).get("result") == "confirmed"
                    else "核对收尾依据和未测范围",
                )
            )
        elif state == "failed" or (state == "blocked" and visible(r)):
            groups[1].append((r, "看哪个假设失效及如何复现"))
        elif state in {"blocked", "error", "revise", "unreviewed", "reviewing", "interrupted"}:
            groups[2].append((r, "排查中断、审查意见或证据缺口"))
        elif state == "pilot":
            groups[2].append(
                (r, "核对初测原件和复验条件" if pilot(r) == "超过波动" else "了解停止原因")
            )
    groups[0].sort(key=lambda pair: pair[0].get("finding", {}).get("result") != "confirmed")
    groups[1].sort(key=lambda pair: pair[0].get("finding", {}).get("result") != "incorrect")
    return [g[0] for g in groups if g] + [p for g in groups for p in g[1:]]


def overview(latest):
    lines = [
        "",
        "## 各方向最新结论",
        "",
        "仅列本次任务各方向最近一轮的主指标。正值表示耗时降低或吞吐提高。— 表示无可展示的复验数据，初测见逐轮对照。",
        "",
        "| 方向 | 结论 | 正确性 | 指标 | 改善 | 波动 | 依据 |",
        "|---|---|---|---|---:|---:|---|",
    ]
    for target, r in latest.items():
        info = visible(r)
        correct = (
            "失败" if info.get("result") == "incorrect" else "通过" if info.get("correct") else "—"
        )
        metric = METRICS.get(info.get("metric"), "—")
        values = " | ".join(f"{info[k]}%" if k in info else "—" for k in ("gain_pct", "noise_pct"))
        name = " ".join(target.split()).replace("|", r"\|")
        lines.append(
            f"| {name} | {conclusion(r)} | {correct} | {metric} | {values} | [{r['dir']}](#{r['dir']}) |"
        )
    return lines


def render(state):
    identity, rows = state["identity"], state["rounds"]
    elapsed = [r["elapsed_seconds"] for r in rows if "elapsed_seconds" in r]
    counts = Counter(r["state"] for r in rows)
    lines = [
        "# R11 自主优化记录",
        "",
        f"**{label(state['status'])}** · {len(rows)} 轮 · {len({r['target'] for r in rows})} 个方向",
        "",
        f"工作区 {identity['workspace']} · 场景 {identity['scenario']} · 执行 {identity['model']} · "
        f"实验后审查 {identity['review_model'] or '未启用'}",
        "",
        " / ".join(f"{label(k)} {n} 轮" for k, n in counts.items()) or "暂无实验轮次。",
        "",
        f"已记录 {len(elapsed)} 轮执行耗时，合计 {sum(elapsed):.1f} 秒。仅统计执行会话，不代表卡时或任务总时长。",
        "",
        "> 结论为 Agent 自报，需复核原件。收尾不代表验收通过。局部节省不能直接推算服务加速。",
    ]
    if state["status"] == "veto":
        lines.extend(["", state["last_selection"]["reason"]])
    if state.get("selection_error"):
        lines.extend(["", state["selection_error"]])
    latest = {}
    for r in reversed(rows):
        latest.setdefault(r["target"], r)
    picks = reading(latest)[:3]
    if picks:
        lines.extend(["", "## 建议先读", ""])
        for r, why in picks:
            summary = " ".join(summary_text(r).split())
            if len(summary) > 120:
                summary = summary[:120] + "…"
            lines.append(f"- [{r['dir']} · {r['target']}](#{r['dir']}) — {why}。{summary}")
    if rows:
        lines.extend(overview(latest))
        lines.extend(
            [
                "",
                "## 阅读路线与十问",
                "",
                "A 看结果，B 理解改动，C 复算并核对机制，D 设计反证。每轮下方有分层入口。",
                "待核表示有答复和依据，仍需人工核实。缺口表示作者说明了未知，缺项表示缺字段或格式不符。两者都不代表性能失败。",
                "",
                "<details><summary>展开十个验收问题</summary>",
                "",
            ]
        )
        lines.extend(f"- Q{n} {question}" for n, question in QUESTIONS.items())
        lines.extend(["", "</details>"])
        lines.extend(
            [
                "",
                "## 逐轮对照",
                "",
                "原生、节省和同条件波动均为局部初测值（μs）。— 表示未记录或不适用。审查未通过或未完成的数字不展示。",
                "",
                "| 轮次 | 方向 | 阶段 | 状态 | 原生 | 节省 | 波动 | 初测判断 | 执行秒数 |",
                "|---|---|---|---|---:|---:|---:|---|---:|",
            ]
        )
    for r in rows:
        phase = {"probe": "探索", "confirm": "复核"}.get(r.get("action"), "—")
        target = " ".join(r["target"].split()).replace("|", r"\|")
        values = r if r["state"] == "pilot" else {}
        metrics = " | ".join(str(values.get(k, "—")) for k in ("native_us", "gain_us", "noise_us"))
        lines.append(
            f"| [{r['dir']}](#{r['dir']}) | {target} | {phase} | {label(r['state'])} | "
            f"{metrics} | {pilot(r)} | {r.get('elapsed_seconds', '—')} |"
        )
    for r in rows:
        folder = r["dir"]
        lines.extend(
            [
                "",
                f"## {folder}",
                "",
                f"**{r['target']}** · {label(r['state'])}",
                "",
                summary_text(r) or "尚无本轮结论。",
            ]
        )
        if r.get("selection"):
            lines.extend(["", f"[选题依据]({folder}/selection.json) · {r['selection']['reason']}"])
        if "review" in r:
            lines.extend(["", f"审查意见 · {r['review']}"])
        if "source" in r:
            lines.extend(["", f"[实验记录与原件位置]({folder}/evidence.md)"])
            lines.extend(navigation(r))
    return "\n".join(lines) + "\n"
