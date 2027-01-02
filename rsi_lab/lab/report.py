"""Read-only Markdown view of the existing autonomous checkpoint."""

from collections import Counter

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
    "done": "已收尾（含低收益）",
    "failed": "实验失败或退化",
    "pilot": "初测完成",
}


def label(value):
    return f"{STATUS.get(value, '未知状态')}（{value}）"


def pilot(row):
    if row["state"] != "pilot":
        return "—"
    return "超过波动" if row["gain_us"] > row["noise_us"] else "未超过波动"


def reading(rows):
    # One entry per topic. A later failure must not look like a pending positive pilot.
    latest = {r["target"]: r for r in rows}
    for r in reversed(rows):
        if latest[r["target"]] is not r:
            continue
        if r["state"] in {"blocked", "failed", "error", "revise", "unreviewed"}:
            yield r, "排查失败、审查意见或证据缺口"
        elif r["state"] == "done":
            yield r, "核对收尾依据和未测范围"
        elif r["state"] == "pilot":
            yield r, "核对初测原件和复验条件" if pilot(r) == "超过波动" else "了解停止原因"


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
    picks = list(reading(rows))[:3]
    if picks:
        lines.extend(["", "## 建议先读", ""])
        for r, why in picks:
            summary = " ".join(r.get("summary", "").split())
            if len(summary) > 120:
                summary = summary[:120] + "…"
            lines.append(f"- [{r['dir']} · {r['target']}](#{r['dir']}) — {why}。{summary}")
    if rows:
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
                r.get("summary") or "尚无本轮结论。",
            ]
        )
        if r.get("selection"):
            lines.extend(["", f"[选题依据]({folder}/selection.json) · {r['selection']['reason']}"])
        if "review" in r:
            lines.extend(["", f"审查意见 · {r['review']}"])
        if "source" in r:
            lines.extend(["", f"[实验记录与原件位置]({folder}/evidence.md)"])
    return "\n".join(lines) + "\n"
