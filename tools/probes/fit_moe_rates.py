"""Summarize native two-projection MoE replay rates. Never estimate physical peak bandwidth."""
import argparse
import csv
import hashlib
import json
import math
import statistics
from pathlib import Path


def fit(path, identity):
    if (identity.get("phase") != "decode" or identity.get("tp") != 2 or identity.get("ep") is not False
            or identity.get("dtype") != "bfloat16" or identity.get("batch") != 32 or identity.get("output_len") != 512
            or not all(identity.get(k) for k in ("hardware", "model_sha256", "base", "host", "input_len"))):
        raise ValueError("需要与双投影测量匹配的 BF16 TP2 路由工况")
    with path.open() as stream:
        rows = list(csv.DictReader(stream))
    if len(rows) != 481 or [int(row["index"]) for row in rows] != list(range(481)):
        raise ValueError("需要 481 个有序解码位置")
    # One read of each active BF16 matrix; logical FLOPs exclude tile padding.
    size = 2048 * 512 + 256 * 2048
    samples = []
    for row in rows:
        active = int(row["active_experts"])
        times = [float(row["us" + str(i)]) for i in (1, 2, 3)]
        us = statistics.median(times)
        if (not all(math.isfinite(t) and t > 0 for t in times)
                or not 40 <= active <= 40 * 256 or us != float(row["median_us"])):
            raise ValueError("专家数或重复测量无效")
        samples.append((active * size * 2, 40 * 256 * size * 2, us))
    return dict(identity, samples=len(samples), source_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                shape="40x256x2048x256-top8", op="GroupedMatmul",
                mean_bytes=statistics.mean(b for b, _, _ in samples),
                flops=samples[0][1], mean_us=statistics.mean(u for _, _, u in samples),
                observed_gbps=max(b / u / 1e3 for b, _, u in samples),
                observed_tflops=max(f / u / 1e6 for _, f, u in samples))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv", type=Path)
    parser.add_argument("identity", type=Path, help="Verified runtime and workload identity JSON")
    args = parser.parse_args()
    print(json.dumps(fit(args.csv, json.loads(args.identity.read_text())), indent=2, allow_nan=False))
