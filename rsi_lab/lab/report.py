"""Read-only Markdown view of the existing autonomous checkpoint."""

import math

ARTICLE_STATUS = {
    "queued": "待写作",
    "draft": "待审稿",
    "revise": "待改稿",
    "manual": "需人工核对",
    "approved": "审稿通过",
}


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
    return STATUS.get(value, f"未知状态（{value}）")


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
    results, failures, pending = [], [], []
    for row in latest.values():
        if row["state"] == "done":
            results.append(row)
        elif row["state"] == "failed" or (row["state"] == "blocked" and visible(row)):
            failures.append(row)
        elif row["state"] not in ("running", "ready"):
            pending.append(row)
    results.sort(key=lambda r: visible(r).get("result") != "confirmed")
    failures.sort(key=lambda r: visible(r).get("result") != "incorrect")
    groups = [results, failures, pending]
    return [g[0] for g in groups if g] + [r for g in groups for r in g[1:]]


def overview(latest):
    lines = [
        "",
        "## 各方向最新结论",
        "",
        "每个方向只列最近一轮。正值表示耗时降低或吞吐提高。横线表示没有可用的复验数据。",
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
    lines = [
        "# R11 自主优化记录",
        "",
        f"**{label(state['status'])}** · {len(rows)} 轮 · {len({r['target'] for r in rows})} 个方向",
        "",
        f"工作区 {identity['workspace']} · 场景 {identity['scenario']} · 执行 {identity['model']} · "
        f"实验后审查 {identity['review_model'] or '未启用'}",
        "",
        f"{len(elapsed)} 轮执行会话共用时 {sum(elapsed):.1f} 秒，不含选题和审查。"
        if rows
        else "暂无实验轮次。",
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
        for r in picks:
            summary = " ".join(summary_text(r).split())
            if len(summary) > 120:
                summary = summary[:120] + "…"
            link = f"{r['dir']}/evidence.md" if "source" in r else f"#{r['dir']}"
            if r.get("article", {}).get("status") == "approved":
                link = f"{r['dir']}/article.md"
            lines.append(f"- [{r['target']}]({link})　{summary or conclusion(r)}")
    if rows:
        lines.extend(overview(latest))
        lines.extend(
            [
                "",
                "以上为执行者自报，收尾不代表验收通过。局部节省不能直接推算服务加速。",
                "",
                "<details><summary>查看逐轮计时与初测对照</summary>",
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
    if rows:
        lines.extend(["", "</details>"])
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
        if "article" in r:
            article = r["article"]
            if article["status"] == "approved":
                lines.extend(["", f"[阅读完整技术报告]({folder}/article.md)"])
            else:
                note = article.get("error", "仍可查阅实验原件")
                lines.extend(["", f"技术报告 · {ARTICLE_STATUS[article['status']]}，{note}"])
        if r.get("selection"):
            lines.extend(["", f"[选题依据]({folder}/selection.json) · {r['selection']['reason']}"])
        if "review" in r:
            lines.extend(["", f"审查意见 · {r['review']}"])
        if "source" in r:
            lines.extend(["", f"[实验记录与原件位置]({folder}/evidence.md)"])

    return "\n".join(lines) + "\n"
