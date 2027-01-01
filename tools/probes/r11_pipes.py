"""Read a sealed R11 window, optionally cross-check launches with CANNBot."""

import argparse
import csv
import json
import math
import re
import statistics
import subprocess
import sys
import tempfile
from collections import Counter, defaultdict
from decimal import Decimal
from pathlib import Path

from rsi_lab.runs import digest

METRICS = ("aic_mac", "aic_mte2", "aiv_vec", "aiv_mte2", "aiv_mte3")


def launch(row):
    key = (int(row["Stream ID"]), int(row["Task ID"]), Decimal(row["Task Start Time(us)"]))
    us = float(row["Task Duration(us)"])
    if min(key[:2]) < 0 or not key[2].is_finite() or not math.isfinite(us) or us <= 0:
        raise ValueError("无效的设备计时")
    return (*key, us)


def crosscheck(prof, csv_path, name, rank, pid, expected):
    proc = subprocess.run(
        [
            sys.executable,
            "-I",
            str(prof.resolve()),
            "inspect",
            str(csv_path),
            "--view",
            "launches",
            "--name",
            name,
            "--limit",
            str(len(expected)),
        ],
        check=True,
        text=True,
        stdout=subprocess.PIPE,
        timeout=120,
    )
    data = json.loads(proc.stdout, parse_float=Decimal)
    if (
        data["status"] != "ok"
        or data["provider"] != "msprof"
        or data["issues"]
        or data["truncated"]
        or data["total"] != len(expected)
        or data["matched"] != len(expected)
    ):
        raise ValueError("CANNBot 返回不完整，不能仅根据退出码判定成功")
    actual = []
    for item in data["launches"]:
        if (item["device"], item["pid"], item["name"]) != (int(rank), pid, name):
            raise ValueError("CANNBot 返回了不同的卡、进程或内核")
        actual.append(
            (item["stream"], item["task"], Decimal(item["start_us"]), float(item["duration_us"]))
        )
    if Counter(actual) != Counter(expected):
        raise ValueError("CANNBot 的调用或耗时与原始记录不同")


def counters(rows):
    result = {}
    for key in METRICS:
        values = []
        missing = 0
        for row in rows:
            v = row.get(key + "_time(us)")
            if v in ("", None, "N/A", "NA"):
                missing += 1
                continue
            value = float(v)
            if not math.isfinite(value) or value < 0:
                raise ValueError("非法流水线计数")
            if value:
                values.append(value)
        result[key] = dict(
            column_present=key + "_time(us)" in rows[0],
            missing=missing,
            positive=len(values),
            positive_median_us=statistics.median(values) if values else None,
        )
    return result


def analyze(run, types, prof=None):
    traces = Path(str(run) + "-traces")
    expected = json.loads((run / "window.json").read_bytes())["traces"]
    result = {}
    paths = sorted(traces.rglob("op_summary*.csv"))
    if len(paths) != 2 or set(expected) != {"0", "1"}:
        raise ValueError("需要双卡原件")
    for source in paths:
        match = re.search(r"_rank([01])_(\d+)_", source.relative_to(traces).parts[0])
        if not match or match[1] in result or digest(source) != expected[match[1]]:
            raise ValueError("轨迹摘要或卡号不匹配")
        rank, pid = match.groups()
        root = source.parents[1]
        if (
            int(json.loads((root / "host/info.json").read_bytes())["pid"]) != int(pid)
            or not (root / f"device_{rank}").is_dir()
        ):
            raise ValueError("设备目录或进程不匹配")
        groups = defaultdict(list)
        with source.open(newline="") as stream:
            reader = csv.DictReader(stream)
            fields = reader.fieldnames or []
            if len(fields) != len(set(fields)):
                raise ValueError("重复列")
            for row in reader:
                if row["Device_id"] != rank or None in row or None in row.values():
                    raise ValueError("错卡或残缺行")
                if row["OP Type"] in types:
                    key = tuple(
                        row[k].strip('"')
                        for k in (
                            "OP Type",
                            "Op Name",
                            "Input Shapes",
                            "Input Data Types",
                            "Input Formats",
                        )
                    )
                    groups[key].append(row)
        if set(types) != {k[0] for k in groups}:
            raise ValueError("缺少指定算子")
        seen = set()
        result[rank] = []
        for (op, name, shape, dtype, layout), rows in groups.items():
            calls = [launch(row) for row in rows]
            for call in calls:
                if call[:3] in seen:
                    raise ValueError("重复调用")
                seen.add(call[:3])
            if prof:
                with tempfile.TemporaryDirectory() as temp:
                    folder = Path(temp)
                    (folder / "host").mkdir()
                    (folder / "host/info.json").write_text(json.dumps(dict(pid=int(pid))))
                    (folder / f"device_{rank}").mkdir()
                    path = folder / "op_summary.csv"
                    with path.open("w", newline="") as out:
                        writer = csv.DictWriter(out, fieldnames=fields)
                        writer.writeheader()
                        writer.writerows(rows)
                    crosscheck(prof, path, name, rank, int(pid), calls)
            result[rank].append(
                dict(
                    op=op,
                    name=name,
                    shape=shape,
                    dtype=dtype,
                    layout=layout,
                    count=len(rows),
                    median_us=statistics.median(c[-1] for c in calls),
                    pipes=counters(rows),
                )
            )
    return dict(traces=expected, checked_by_cannbot=bool(prof), ranks=result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("types", nargs="+")
    parser.add_argument("--prof", type=Path, help="可信 CANNBot prof.py，仅核对调用")
    args = parser.parse_args()
    print(json.dumps(analyze(args.run, args.types, args.prof), indent=2))
