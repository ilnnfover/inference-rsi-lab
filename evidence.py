"""Read profiler evidence and evaluate paired in-process diagnostics."""

import csv
import hashlib
import json
import math
import re
import statistics as stats
import subprocess
from pathlib import Path


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def save(path, data):
    with path.open("x") as f:
        json.dump(data, f, ensure_ascii=False, indent=2, allow_nan=False)
        f.write("\n")


def table(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def positive(x):
    if type(x) not in (int, float) or not math.isfinite(x) or x <= 0:
        raise ValueError(f"无效测量值 {x!r}")
    return x


def analyze(raw, run, mcp_python):
    paths = sorted(raw.resolve().rglob("op_statistic.csv"))
    if len(paths) != 2:
        raise ValueError(f"请传入一次 TP2 采集，发现 {len(paths)} 份 op_statistic.csv")
    reports = None
    if mcp_python:
        client = Path(__file__).with_name("msprof.py")
        reports = json.loads(subprocess.check_output([mcp_python, client, *paths], timeout=120))
        save(run / "mcp.json", reports)
    ranks = {}
    for i, path in enumerate(paths):
        match = re.search(r"(?:^|[/_])rank([01])(?:[/_]|$)", str(path.relative_to(raw.resolve())))
        if not match or match[1] in ranks:
            raise ValueError(f"无法确认唯一 rank0/1 目录 {path}")
        rows = table(path)
        if reports:
            top = reports[i]["top_operators"][:5]
        else:
            top = sorted(
                [
                    {
                        "op_type": r["OP Type"],
                        "count": int(r["Count"]),
                        "total_time": positive(float(r["Total Time(us)"])),
                        "ratio": float(r["Ratio(%)"]),
                    }
                    for r in rows
                ],
                key=lambda r: -r["total_time"],
            )[:5]
        if not top:
            raise ValueError(f"空算子表 {path}")
        rank = ranks[match[1]] = {"csv": str(path), "sha256": digest(path), "top": top}
        step = path.with_name("step_trace_time.csv")
        if step.exists() and (steps := table(step)):
            median = stats.median(positive(float(s["Stage"])) for s in steps)
            s = min(steps, key=lambda x: abs(float(x["Stage"]) - median))
            rank["typical_step"] = {
                "step": s["Step"],
                "samples": len(steps),
                "sha256": digest(step),
                "stage_us": float(s["Stage"]),
                "computing_us": float(s["Computing"]),
                "exposed_comm_us": float(s["Communication(Not Overlapped)"]),
                "free_us": float(s["Free"]),
            }
    save(
        run / "profile.json",
        {
            "backend": "msprof-mcp" if reports else "local-csv",
            "scope": "逐 rank 整次累计算子时间 (us)，占比 (%) 不等于关键路径占比",
            "raw": str(raw.resolve()),
            "ranks": ranks,
        },
    )


def compare(a, b, plan):
    batch, rounds, length = (plan[k] for k in ("batch", "rounds", "output_len"))
    if rounds < 3 or batch < 1 or length < 1:
        raise ValueError("至少需要三轮有效配对")
    arms = []
    for path in (a, b):
        rows = [json.loads(line) for line in path.read_text().splitlines()]
        early = path == b and plan["mode"] == "live" and 0 < len(rows) < rounds
        if not early and len(rows) != rounds:
            raise ValueError(f"轮次不完整 {path}")
        for i, row in enumerate(rows):
            if (row["batch"], row["round"], len(row["requests"])) != (batch, i, batch):
                raise ValueError(f"请求数或次序错误 {path} round={i}")
            for req in row["requests"]:
                tokens = req["tokens"]
                if (
                    not isinstance(tokens, list)
                    or len(tokens) != length
                    or any(type(t) is not int or t < 0 for t in tokens)
                ):
                    raise ValueError("输出 token 无效")
        arms.append(rows)
    pairs = list(zip(*arms))
    mismatches = []
    for i, (left, right) in enumerate(pairs):
        if plan["mode"] == "live" and (
            not left["prompt_sha256"] or left["prompt_sha256"] != right["prompt_sha256"]
        ):
            raise ValueError("两臂输入不一致")
        for j, (x, y) in enumerate(zip(left["requests"], right["requests"], strict=True)):
            if x["tokens"] != y["tokens"]:
                mismatches.append([i, j])
    result = {
        "scope": "in_process_diagnostic",
        "mode": plan["mode"],
        "requests": len(pairs) * batch,
        "planned": rounds * batch,
        "mismatches": mismatches,
        "acceptance_passed": None,
        "default_on": False,
    }
    if mismatches:
        return dict(result, verdict="reject_tokens")

    if len(pairs) != rounds:
        raise ValueError("候选未完成且未发现 token 差异")

    def metrics(row):
        reqs = row["requests"]
        out = {
            "output_tokens_per_s": positive(row["output_tokens_per_s"]),
            "ttft_s": stats.mean(positive(r["ttft_s"]) for r in reqs),
        }
        if length > 1:
            out["tpot_s"] = stats.mean(positive(r["e2e_s"] - r["ttft_s"]) / (length - 1) for r in reqs)
        return out

    values = [(metrics(x), metrics(y)) for x, y in pairs]
    ratios = {key: [y[key] / x[key] for x, y in values] for key in values[0][0]}
    med = {k: stats.median(v) for k, v in ratios.items()}
    signal = (
        med["output_tokens_per_s"] >= 1.10
        and med["ttft_s"] <= 0.95
        and (length == 1 or med["tpot_s"] <= 0.95)
    )
    return dict(
        result, ratios_b1_over_b0=ratios, median=med, verdict="review_signal" if signal else "no_signal"
    )
