"""Read-only per-step kernel diagnostics from the existing TP2 CSV exports."""

import argparse
import csv
import json
import math
import re
import statistics
import tempfile
from collections import defaultdict
from pathlib import Path

from rsi_lab.core import alignment, profile_reuse
from rsi_lab.core.evidence import validate_files
from rsi_lab.runs import digest, read_record

RANKS = ("0", "1")
METRICS = ("stage_us", "computing_us", "exposed_comm_us", "free_us")


class MissingTables(ValueError):
    """An archive may retain the paired stage summary but omit its original CSVs."""


def _bindings(run: Path) -> dict | None:
    """Only validate consumed files. Full-run validation would read unrelated large traces."""
    manifest = run / "manifest.json"
    inputs = run / "inputs.json"
    files = read_record(manifest) if manifest.exists() else None
    if inputs.exists():
        if files is not None and "inputs.json" in files:
            validate_files(run, {"inputs.json": files["inputs.json"]})
        captured = read_record(inputs)
        if files is not None:
            # Only retain usable bindings. A conflict fails when this file is consumed.
            return {k: sha for k, sha in captured.items() if files.get(k, sha) == sha}
        return captured
    return files


def _check(root, path, bindings, *, expected=None):
    if path.resolve() != path or not path.is_relative_to(root):
        raise ValueError(f"无效证据路径 {path.name}")
    sha = digest(path)
    if bindings is not None and bindings.get(path.relative_to(root).as_posix()) != sha:
        raise ValueError(f"采集清单不匹配 {path.name}")
    if expected is not None and sha != expected:
        raise ValueError(f"摘要不匹配 {path.name}")
    return sha


def _sources(run, saved, files, gaps):
    """Resolve local captures, bound reused runs, or external lab.py analyze exports."""
    profile = read_record(run / "profile.json")
    plan = read_record(run / "plan.json")
    for name in ("profile.json", "plan.json"):
        if (run / name).exists():
            _check(run, run / name, files)
    source = run
    if "profile_source" in plan:
        source = profile_reuse.bound_source(run, plan)
        files = _bindings(source)
        validate_files(run, {"alignment.json": files.get("alignment.json")})
    raw = source / "raw"
    if files is None:
        gaps.append("无采集清单，Kernel CSV 仅按当前文件复算")
        if not raw.is_symlink() and not raw.exists() and profile.get("raw"):
            ext = Path(profile["raw"])
            if ext.is_symlink():
                raise ValueError("无效的原始 CSV 目录")
            raw = ext.resolve()
            source = raw
    if raw.resolve() != raw or (raw.exists() and not raw.is_dir()):
        raise ValueError("无效的原始 CSV 目录")
    if not raw.exists():
        raise MissingTables("缺少原始 CSV 目录")
    # Locate the rank from the same directory component used by evidence.analyze.
    steps, origins = {}, {}
    for path in sorted(raw.rglob("step_trace_time.csv")):
        name = path.relative_to(raw).as_posix()
        matches = re.findall(r"(?:^|[/_])rank([01])(?=[/_]|$)", name)
        if len(matches) != 1 or matches[0] in steps:
            raise ValueError(f"无法确定唯一 rank {name}")
        rank = matches[0]
        steps[rank] = path
        ref = profile.get("ranks", {}).get(rank, {})
        sha = _check(source, path, files, expected=ref.get("step_sha256"))
        origins[rank] = {"step_csv": name, "step_sha256": sha}
        kernel = path.with_name("kernel_details.csv")
        if kernel.is_symlink():
            raise ValueError("无效 Kernel CSV 路径")
        if not kernel.exists():
            gaps.append(f"rank{rank} 缺少 kernel_details.csv")
            continue
        origins[rank].update(
            kernel_csv=kernel.relative_to(raw).as_posix(),
            kernel_sha256=_check(source, kernel, files),
        )
    if set(steps) != set(RANKS):
        raise MissingTables("缺少双卡 step_trace_time.csv")
    mapping = raw / "step_map.json"
    if mapping.exists():
        _check(source, mapping, files, expected=saved.get("mapping_sha256"))
        replay = alignment.align(raw, steps)
    else:
        # Portable offline copies may contain only the embedded alignment anchors.
        gaps.append("仅使用 alignment.json 内嵌锚点")
        meta = dict(evidence="alignment", clock_aligned=saved.get("clock_aligned", False), ranks={
            r: {p["ranks"][r]["step"]: p["ranks"][r]["anchor"] for p in saved["pairs"]}
            for r in RANKS
        })
        with tempfile.TemporaryDirectory() as folder:
            (Path(folder) / "step_map.json").write_text(json.dumps(meta))
            replay = alignment.align(Path(folder), steps)
    if not replay["pairs"] or any(
        saved.get(field) != replay[field]
        for field in ("status", "pairs", "groups", "matched_steps", "duration_source")
    ) or saved.get("clock_aligned", False) != replay["clock_aligned"]:
        raise ValueError("逐步 CSV 或调度锚点与双卡对齐记录冲突")
    if replay["excluded"] or any(replay["unmatched"].values()):
        gaps.append("仅统计已配对的逻辑步，存在未配对或被排除的步")
    return raw, origins


def _kernels(path: Path, steps: dict) -> dict:
    skipped = {reason: {"rows": 0, "duration_us": 0.0} for reason in ("no_step", "unmatched")}
    with path.open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.reader(handle)
        header = next(reader, [])
        fields = ("Step Id", "Type", "Duration(us)")
        if any(header.count(name) != 1 for name in fields):
            raise ValueError("kernel_details.csv 缺列")
        step_idx, op_idx, time_idx = map(header.index, fields)
        shape_cols = {k: header.index(k) for k in ("Input Shapes", "Output Shapes") if k in header}
        for row in reader:
            if len(row) != len(header):
                raise ValueError(f"kernel_details.csv 第 {reader.line_num} 行列数不匹配")
            step = row[step_idx].strip()
            op = row[op_idx].strip()
            duration = float(row[time_idx])
            if not op or not math.isfinite(duration) or duration < 0:
                raise ValueError(f"kernel_details.csv 第 {reader.line_num} 行类型或耗时无效")
            if step not in steps:
                item = skipped["unmatched" if step else "no_step"]
                item["rows"] += 1
                item["duration_us"] += duration
                continue
            kernel = steps[step]["kernels"].setdefault(op, dict(calls=0, duration_us=0.0, lines=[]))
            kernel["calls"] += 1
            kernel["duration_us"] += duration
            kernel["lines"].append(reader.line_num)
            for column, idx in shape_cols.items():
                shape = row[idx].strip()
                if shape and shape != "N/A":
                    counts = kernel.setdefault("shapes", {}).setdefault(column, {})
                    counts[shape] = counts.get(shape, 0) + 1
    return skipped


def _delta(current: dict, baseline: dict) -> dict:
    """Signed differences. An op absent on either side has no comparable delta."""
    result = {key: current[key] - baseline[key] for key in METRICS}
    a, b = current["kernels"], baseline["kernels"]
    result["kernels"] = {
        op: {k: a[op][k] - b[op][k] for k in ("calls", "duration_us")}
        for op in sorted(a.keys() & b.keys())
    }
    result["unpaired_types"] = sorted(a.keys() ^ b.keys())
    return result


def _statistics(rows: list[dict]) -> dict:
    by_type = defaultdict(list)
    for row in rows:
        for op, kernel in row["kernels"].items():
            by_type[op].append((kernel["duration_us"], row["stage_us"]))
    result = {}
    for op, samples in by_type.items():
        times, stages = zip(*samples, strict=True)
        stats = dict(samples=len(times), total_us=sum(times), stdev_us=None, stage_pearson=None)
        if len(times) >= 2:
            stats["stdev_us"] = statistics.stdev(times)
        if len(times) < len(rows):
            stats["reason"] = "部分步缺少该类型"
        elif len(times) < 3:
            stats["reason"] = "样本不足 3 步"
        elif min(times) == max(times) or min(stages) == max(stages):
            stats["reason"] = "算子或 Stage 耗时无方差"
        else:
            try:
                stats["stage_pearson"] = statistics.correlation(times, stages)
            except statistics.StatisticsError:
                stats["reason"] = "算子或 Stage 耗时无方差"
        result[op] = stats
    return result


def _group(group: dict, steps: list[dict]) -> dict:
    representatives = {s["logical_step"]: s["ranks"] for s in steps}
    base = representatives[group["p50_step"]]
    for step in steps:
        ranks = step["ranks"]
        step["rank1_minus_rank0"] = _delta(ranks["1"], ranks["0"])
    return {
        **group,
        "steps": steps,
        "statistics": {r: _statistics([s["ranks"][r] for s in steps]) for r in RANKS},
        "vs_p50": {
            kind: {r: _delta(representatives[group[kind + "_step"]][r], base[r]) for r in RANKS}
            for kind in ("p95", "worst")
        },
    }


def build_report(run: Path) -> dict:
    """Return diagnostic observations in us, without changing any capture or bound report.

    Missing kernel exports give partial results. Conflicting evidence is rejected.
    """
    run = run.resolve()
    files = _bindings(run)
    saved = read_record(run / "alignment.json")
    if saved.get("status") != "anchored":
        raise ValueError("缺少已锚定的双卡逻辑步")
    sha = _check(run, run / "alignment.json", files)
    gaps = []
    raw, origins = _sources(run, saved, files, gaps)
    grouped = defaultdict(list)
    local = {r: {} for r in RANKS}
    for pair in saved["pairs"]:
        anchor = pair["ranks"]["0"]["anchor"]
        # Use align's grouping, including older records without speculative decoding.
        context = tuple(anchor[k] for k in ("phase", "batch", "tokens", "graph", "spec_tokens")
                        if k in anchor)
        grouped[context].append(pair)
        for r, row in pair["ranks"].items():
            row["kernels"] = {}
            local[r][row["step"]] = row
    for rank, origin in origins.items():
        if "kernel_csv" in origin:
            origin["skipped"] = _kernels(raw / origin["kernel_csv"], local[rank])
            missing = [step for step, row in local[rank].items() if not row["kernels"]]
            if missing:
                gaps.append(f"rank{rank} 有 {len(missing)} 步无 Kernel 行")
    return dict(
        schema_version=1, acceptance_passed=None, alignment_sha256=sha,
        duration_source=saved["duration_source"], sources=origins, gaps=gaps,
        groups=[_group(g, grouped[tuple(g["context"])]) for g in saved["groups"]],
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="只读复算双卡逐步热点，输出 JSON（μs）")
    parser.add_argument("run", type=Path, help="含 alignment.json 的实验目录")
    args = parser.parse_args()
    try:
        print(json.dumps(build_report(args.run), ensure_ascii=False, allow_nan=False))
    except (OSError, ValueError, TypeError, KeyError, AttributeError, csv.Error) as error:
        parser.error(f"无法复算双卡 CSV 热点，请检查原始采集与绑定。{error}")
