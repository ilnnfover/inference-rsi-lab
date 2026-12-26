"""Summarize one rank-0 B0 schedule and suggest fixed-shape Lab previews."""

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

import lab
from tools.matrix.profile_matrix import FIXED

BUCKET = 1024
DECODE_STEPS = 32


def _rows(path):
    last_ns = 0
    with path.open(encoding="utf-8") as stream:
        for i, line in enumerate(stream, 1):
            try:
                if not line.endswith("\n"):
                    raise ValueError("末行截断")
                r = json.loads(line)
                for key in ("step", "time_ns", "batch", "tokens"):
                    if type(r[key]) is not int or r[key] < 0:
                        raise ValueError(key)
                if r["step"] != i or r["time_ns"] < last_ns:
                    raise ValueError("步序或时间异常")
                last_ns = r["time_ns"]
                if not isinstance(r["graph"], str) or not r["graph"]:
                    raise ValueError("graph")
                if r["phase"] not in ("prefill", "decode", "mixed", "unknown"):
                    raise ValueError("phase")
                if r["tokens"] < r["batch"] or (not r["batch"] and r["tokens"]):
                    raise ValueError("batch/tokens")
                if r["batch"] and r["phase"] != "unknown":
                    for key, lower in (("kv", 0), ("prompt", 1)):
                        lo, hi = r[key + "_min"], r[key + "_max"]
                        if type(lo) is not int or type(hi) is not int or not lower <= lo <= hi:
                            raise ValueError(key)
            except (KeyError, TypeError, ValueError) as exc:
                raise ValueError(f"调度日志第 {i} 行无效：{exc}") from exc
            yield r


def _preview(r, engine):
    phase, batch, prompt = r["phase"], r["batch"], r["prompt_min"]
    if phase == "mixed":
        return None, "混合调度，仅可参考 M1/M2"
    if prompt != r["prompt_max"]:
        return None, "异长 prompt，无法用固定长度表示"
    decode = phase == "decode"
    if (batch > engine["max_num_seqs"] or r["tokens"] > engine["max_num_batched_tokens"]
            or prompt + (64 if decode else 1) > engine["max_model_len"]):
        return None, "超出当前 Lab 容量"
    if decode:
        if r["tokens"] != batch or not prompt <= r["kv_min"] <= r["kv_max"] < prompt + DECODE_STEPS:
            return None, "推测步或 KV 超出起始 Decode 窗口"
        args = f"--kv-lens {prompt} --decode-steps {DECODE_STEPS}"
    else:
        if r["kv_max"] or r["tokens"] != batch * prompt:
            return None, "分块 Prefill，不能用分块长度代替 prompt"
        args = f"--input-len {prompt}"
    name = f"rec-{phase[0]}{batch}-{prompt}"
    return (f"python lab.py profile {name} --phase {phase} --batch {batch} {args} --preview",
            "按实测步的 Batch 和原 prompt 长度近似，需复核实际调度")


def summarize(path: Path, *, start_ns=0, end_ns=None, top_k=3) -> dict:
    """Rank by nonempty step count in [start_ns, end_ns), including unknowns in the denominator."""
    if top_k < 1 or start_ns < 0 or (end_ns is not None and end_ns <= start_ns):
        raise ValueError("需要正整数 top-k 和有效的时间窗口")
    counts, preview_counts, examples = Counter(), defaultdict(Counter), {}
    total = unknown = 0
    engine = lab.engine_config()
    for r in _rows(path):
        if r["time_ns"] < start_ns or (end_ns is not None and r["time_ns"] >= end_ns) or not r["batch"]:
            continue
        total += 1
        if r["phase"] == "unknown":
            unknown += 1
            continue
        key = (r["phase"], r["batch"], r["tokens"], r["kv_min"] // BUCKET, r["kv_max"] // BUCKET)
        counts[key] += 1
        # A single KV bucket can contain both early and deep Decode steps.
        preview, reason = _preview(r, engine)
        examples.setdefault((key, preview), (r, reason))
        if preview:
            preview_counts[key][preview] += 1
    if not total:
        raise ValueError("窗口内没有非空调度步")
    distribution, recommendations, seen = [], [], set()
    for key in sorted(counts, key=lambda k: (-counts[k], k)):
        phase, batch, tokens, lo, hi = key
        group = dict(phase=phase, batch=batch, tokens=tokens, kv_bucket=[lo * BUCKET, (hi + 1) * BUCKET],
                     steps=counts[key], share=counts[key] / total)
        distribution.append(group)
        if len(recommendations) == top_k:
            continue
        # Among viable shapes prefer the most frequent, breaking ties by first observation.
        best = preview_counts[key].most_common(1)
        preview, preview_steps = best[0] if best else (None, 0)
        r, reason = examples[key, preview]
        case = None
        if preview:
            if preview in seen:
                continue
            seen.add(preview)
            case = next((name for name, shape in FIXED.items()
                         if name[0].lower() == phase[0] and shape == (batch, r["prompt_min"])), None)
        example = {k: r[k] for k in ("step", "prompt_min", "prompt_max", "kv_min", "kv_max", "graph")}
        recommendations.append(dict(group, example=example, preview=preview, preview_steps=preview_steps,
                                    reason=reason, matrix_case=case))
    return dict(steps=total, unknown_steps=unknown, kv_bucket_size=BUCKET, distribution=distribution,
                recommendations=recommendations, acceptance_passed=None)


def main():
    parser = argparse.ArgumentParser(description="只读汇总一次 B0 调度日志，向 stdout 输出 JSON，不执行推荐命令")
    parser.add_argument("log", type=Path)
    parser.add_argument("--start-ns", type=int, default=0, help="同机 perf_counter_ns 起点（含），默认从头")
    parser.add_argument("--end-ns", type=int, help="同机 perf_counter_ns 终点（不含），默认到末尾")
    parser.add_argument("--top-k", type=int, default=3, help="最多推荐的工况数，默认 3")
    args = parser.parse_args()
    try:
        data = summarize(args.log, start_ns=args.start_ns, end_ns=args.end_ns, top_k=args.top_k)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    print(json.dumps(data, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
