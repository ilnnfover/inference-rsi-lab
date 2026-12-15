"""Report TP2 load-order comparisons separately from amortization estimates."""

import argparse
import json
import math
import re
import statistics
from pathlib import Path


def order(log, offset):
    hits = re.findall(r"RSI TP2 order rank=(\d+) offset=(\d+) tensors=(\d+)", log.read_text(errors="replace"))
    if sorted((rank, mode) for rank, mode, _ in hits) != [("0", str(int(offset))), ("1", str(int(offset)))]:
        raise ValueError("缺少每个 rank 的 TP2 读取顺序证据")
    counts = {rank: int(n) for rank, _, n in hits}
    if not min(counts.values()) or len(set(counts.values())) != 1:
        raise ValueError("双卡读取张量数量不一致")
    return counts


def projection(base, fill, reuse):
    saving = base - reuse
    extra = fill - base
    values = {}
    for n in (2, 4, 8):
        direct = n * base
        with_shards = fill + (n - 1) * reuse
        values[str(n)] = {"original_s": direct, "sharded_s": with_shards,
                          "saved_card_minutes": (direct - with_shards) / 30}
    return {"process_s_saved": saving, "fill_extra_s": extra,
            "break_even_starts": 1 + math.ceil(max(extra, 0) / saving) if saving > 0 else None,
            "estimates": values}


def report(summary):
    rows = summary["arms"]
    variants = [r["variant"] for r in rows]
    old = ["start", "fill", "reuse-1", "reuse-2", "end"]
    paired = ["start", "fill", "reuse-key-1", "reuse-offset-1", "reuse-offset-2", "reuse-key-2", "end"]
    if variants not in (old, paired) or any(r["status"] != "complete" for r in rows):
        raise ValueError("需要完整的 TP2 分片对照")
    baseline = [rows[0]["process_s"], rows[-1]["process_s"]]
    result = {"scope": "process_only_estimates", "acceptance_passed": None,
              "observed_card_minutes": summary["card_minutes"],
              "control_spread_s": abs(baseline[0] - baseline[1])}
    if variants == paired and len({tuple(sorted(r["tensors"].items())) for r in rows[2:-1]}) != 1:
        raise ValueError("分片数量变化")
    for name, group in (("key", [rows[2], rows[-2]]), ("offset", rows[3:5] if variants == paired else [])):
        if not group:
            continue
        times = [r["process_s"] for r in group]
        result[name] = {
            "process_s": times, "load_model_s": [r["load_model_s"] for r in group],
            "mean": projection(statistics.mean(baseline), rows[1]["process_s"], statistics.mean(times)),
            "conservative": projection(min(baseline), rows[1]["process_s"], max(times)),
        }
    if "offset" in result:
        result["paired_load_model_saved_s"] = [
            a - b for a, b in zip(result["key"]["load_model_s"], result["offset"]["load_model_s"], strict=True)
        ]
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("summary", type=Path)
    args = parser.parse_args()
    print(json.dumps(report(json.loads(args.summary.read_text())), indent=2, allow_nan=False))
