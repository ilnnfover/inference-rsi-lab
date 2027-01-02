"""Private editorial checks. No requirements on Markdown layout."""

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


def checklist():
    return "\n".join(
        title + " · " + " ".join(f"Q{n} {QUESTIONS[n]}" for n in numbers)
        for title, numbers in LEVELS.items()
    )


def coverage(text, references):
    """Locate short quotes in prose. A match never certifies the claim."""
    if not isinstance(references, dict):
        return {}
    result = {}
    lines = []
    fence = None
    for number, line in enumerate(text.splitlines(), 1):
        line = line.strip()
        if line.startswith(("```", "~~~")):
            if fence is None:
                fence = line[:3]
            elif line.startswith(fence):
                fence = None
        elif not fence and line and not line.startswith(("#", "<!--")):
            lines.append((number, line))
    for n in QUESTIONS:
        key = f"Q{n}"
        quote = references.get(key)
        if not isinstance(quote, str) or not 8 <= len(quote.strip()) <= 120:
            continue
        if re.search(r"待补|待填|TODO|TBD", quote, re.I):
            continue
        matches = [number for number, line in lines if quote.strip() in line]
        if len(matches) == 1:
            result[key] = matches[0]
    return result
