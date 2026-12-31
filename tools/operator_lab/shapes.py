"""Fixed shape labels used by Operator Lab when reading historical evidence."""

import re

FIXED = {
    "P1": (1, 1024),
    "P2": (32, 1024),
    "P3": (8, 4096),
    "D1": (1, 1024),
    "D2": (8, 1024),
    "D3": (16, 1024),
    "D4": (32, 1024),
    "D5": (128, 512),
    "D6": (200, 512),
    "D7": (16, 4096),
}


def scenarios(prefix, cases, engine):
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,60}", prefix):
        raise ValueError("矩阵编号需以字母或数字起始，仅使用字母、数字、下划线、短横线，最长 61")
    if not cases or len(cases) != len(set(cases)):
        raise ValueError("场景为空或重复")
    plans = []
    for case in cases:
        row = {"case": case, "run": f"{prefix}-{case}"}
        batch, prompt = FIXED[case]
        decode = case.startswith("D")
        row.update(
            phase="decode" if decode else "prefill",
            batch=batch,
            input_len=prompt,
            output_len=128 if decode else 1,
        )
        if decode:
            row["decode_steps"] = 32
        longest = prompt + row["output_len"]
        if row["batch"] > engine["max_num_seqs"] or longest > engine["max_model_len"]:
            raise ValueError(f"{case} 超出序列数或上下文限制")
        if row["phase"] == "decode" and row["batch"] > engine["max_num_batched_tokens"]:
            raise ValueError(f"{case} 无法在一个 Decode 步调度整个批次")
        plans.append(row)
    return plans
