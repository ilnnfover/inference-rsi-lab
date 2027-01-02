"""Reading map for evidence.md. Never grades performance or changes scheduling."""

import re

LEVELS = {
    "A 实验报告": (1, 8),
    "B 技术讲解": (2, 3, 4, 5, 7, 9),
    "C 深度技术教程": (6,),
    "D 研究型教程": (10,),
}

QUESTIONS = {
    1: "本轮最重要的成果是什么？",
    2: "为什么选择这个方向？",
    3: "它位于模型推理流程的哪里？",
    4: "原来的代码如何执行？",
    5: "优化后的代码改变了什么？",
    6: "为什么理论上能加速，怎样独立复现？",
    7: "为什么这样设计实验？",
    8: "实际收益是多少，是否可信？",
    9: "哪些场景适用，哪些不适用？",
    10: "继续研究从哪里开始，怎样推翻当前解释？",
}


def outline():
    lines = []
    for title, numbers in LEVELS.items():
        lines.append(f"## {title}")
        for n in numbers:
            lines.append(f"### Q{n} {QUESTIONS[n]}")
    return "\n".join(lines)


def substantive(text):
    return bool(
        re.sub(r"待补充?|待填写?|待定|暂无|未测|未知|略|同上|todo|tbd|[\W_]", "", text, flags=re.I)
    )


def coverage(text):
    """Record only structural signals. Never copy unreviewed prose into REPORT.md."""
    sections = {}
    current = None
    fence = None
    level = None
    duplicates = set()
    for line in text.splitlines():
        if line.startswith(("```", "~~~")):
            if fence is None:
                fence = line[:3]
            elif line.startswith(fence):
                fence = None
            continue
        if fence:
            continue
        if line.startswith("## "):
            level = line[3:].strip()
            current = None
        elif line.startswith("### "):
            current = None
            for n in LEVELS.get(level, ()):
                if line.strip() == f"### Q{n} {QUESTIONS[n]}":
                    current = str(n)
                    if current in sections:
                        duplicates.add(current)
                    sections[current] = []
        elif current and line.strip():
            sections[current].append(line.strip())
    result = {}
    for key, lines in sections.items():
        if key in duplicates:
            continue
        fields = dict(line.split("：", 1) for line in lines if "：" in line)
        if substantive(fields.get("缺口", "")):
            result[key] = "缺口"
            continue
        required = ["回答", "依据"]
        if key == "6":
            required += ["复现", "预期"]
        if key == "10":
            required += ["替代解释", "判别实验", "新方案"]
        if all(substantive(fields.get(k, "")) for k in required):
            result[key] = "待核"
    return result


def navigation(row):
    if "coverage" not in row:
        return ["", "未记录十问，参见本轮原件。"]
    lines = ["", "#### 分层阅读", ""]
    for title, numbers in LEVELS.items():
        links = []
        for n in numbers:
            status = row["coverage"].get(str(n))
            if status:
                links.append(
                    f"[Q{n} {status}]({row['dir']}/evidence.md#q{n}-{QUESTIONS[n][:-1].replace('，', '')})"
                )
            else:
                links.append(f"Q{n} 缺项")
        lines.append(f"- **{title}**　" + " · ".join(links))
    return lines
