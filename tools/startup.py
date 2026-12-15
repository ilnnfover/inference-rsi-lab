"""Read-only startup report for explicit verify or probe directories."""

import argparse
import datetime as dt
import json
import math
import re
import statistics
from pathlib import Path

ARM = re.compile(r"^(R[01]|AA[01]|\d+-[01]-B[01]|B[01])\.(?:command\.json|timing\.json|log)$")
SECONDS = r"(\d+(?:\.\d+)?)\s*s(?:ec(?:ond)?s?)?\b"
PATTERNS = {
    name: re.compile(prefix + SECONDS, re.IGNORECASE)
    for name, prefix in {
        "registry_inspect_s": r"Registry inspect model class: Elapsed time\s+",
        "mm_warmup_s": r"(?<!readonly )multi-modal warmup completed in\s+",
        "readonly_mm_warmup_s": r"readonly multi-modal warmup completed in\s+",
        "weights_s": r"loading weights took\s+",
        "load_model_s": r"(?:model loading took\s+(?:.*?and\s+)?|model runner load_model total time:\s+)",
        "compile_s": r"torch\.compile (?:takes|took)\s+",
        "init_engine_log_s": r"init engine.*?took\s+",
        "capture_s": r"graph captur(?:e|ing) finished in\s+",
        "warmup_log_s": r"warmup (?:model )?took\s+",
    }.items()
}
TIMINGS = ("engine_init_s", "warmup_s", "measurement_s")
ANSI = re.compile(r"\x1b\[[0-9;]*m")
MODEL_INFO_RESULT = re.compile(
    r"Loaded model info for class vllm\.model_executor\.models\.qwen3_5\."
    r"Qwen3_5MoeForConditionalGeneration( from cache)?$"
)


def read(path):
    try:
        data = json.loads(path.read_text())
        return data if isinstance(data, dict) else {}
    except (FileNotFoundError, ValueError):
        return {}


def seconds(value):
    if type(value) in (int, float) and math.isfinite(value) and value >= 0:
        return value


def timestamp(value):
    if isinstance(value, str):
        try:
            stamp = dt.datetime.fromisoformat(value)
            if stamp.tzinfo:
                return stamp.timestamp()
        except ValueError:
            pass


def parse_log(path):
    values = dict.fromkeys(PATTERNS)
    values["broadcast_warning"] = None
    values["model_info_hit"] = None
    values["compile_cache_enabled"] = None
    values["aot_save_failures"] = None
    if not path.is_file():
        return values
    values["broadcast_warning"] = False
    values["aot_save_failures"] = 0
    with path.open(errors="replace") as lines:
        for line in lines:
            line = ANSI.sub("", line)
            if "No available shared memory broadcast block" in line:
                values["broadcast_warning"] = True
            if hit := MODEL_INFO_RESULT.search(line):
                values["model_info_hit"] = bool(hit[1])
            if "vLLM's torch.compile cache is disabled" in line:
                values["compile_cache_enabled"] = False
            elif "Using cache directory:" in line and "for vLLM's torch.compile" in line:
                values["compile_cache_enabled"] = True
            if "unable to save AOT compiled function" in line:
                values["aot_save_failures"] += 1
            for key, regex in PATTERNS.items():
                match = regex.search(line)
                if match and (value := seconds(float(match[1]))) is not None:
                    # Both ranks can report the same phase. Never sum these.
                    values[key] = max(value, values[key] or 0)
    return values


def single_report(folder):
    plan = read(folder / "plan.json")
    present = {m[1] for path in folder.iterdir() if (m := ARM.fullmatch(path.name))}
    order = plan.get("order", [])
    labels = [arm for arm in order if arm in present] + sorted(present.difference(order))
    if not order:
        labels.sort(key=lambda a: timestamp(read(folder / f"{a}.command.json").get("start")) or math.inf)
    rows = []
    previous_end = None
    for label in labels:
        cmd = read(folder / f"{label}.command.json")
        timing = read(folder / f"{label}.timing.json")
        start = timestamp(cmd.get("start"))
        end = timestamp(cmd.get("end"))
        elapsed = seconds(cmd.get("process_s"))
        status = "incomplete"
        if cmd.get("exit_code") == 0:
            if timing.get("rounds") is not None and timing["rounds"] != plan.get("rounds"):
                status = "early_stop"
            elif elapsed is not None and all(seconds(timing.get(k)) is not None for k in TIMINGS):
                status = "complete"
        elif type(cmd.get("exit_code")) is int:
            status = "failed"
        gap = seconds(start - previous_end) if start is not None and previous_end is not None else None
        previous_end = end
        row = {
            "arm": label, "status": status, "process_s": elapsed, "gap_s": gap,
            "process_card_min": elapsed / 30 if elapsed is not None else None,
            **{key: seconds(timing.get(key)) for key in (*TIMINGS, "before_engine_s", "shutdown_s")},
            **parse_log(folder / f"{label}.log"),
        }
        row["outside_worker_timers_s"] = None
        if elapsed is not None and all(row[k] is not None for k in TIMINGS):
            row["outside_worker_timers_s"] = seconds(elapsed - sum(row[k] for k in TIMINGS))
        rows.append(row)

    metrics = {}
    for key in rows[0] if rows else ():
        if not key.endswith(("_s", "_min")):
            continue
        values = [r[key] for r in rows if r["status"] == "complete" and r[key] is not None]
        metrics[key] = {"n": len(values)}
        if values:
            metrics[key].update(min=min(values), median=statistics.median(values), max=max(values))
    summary = {
        "run": folder.name,
        "workload": {k: plan.get(k) for k in ("phase", "batch", "input_len", "output_len", "rounds")},
        "arms": rows, "unobserved": [arm for arm in order if arm not in present],
        "complete_arm_stats": metrics,
        "observed_process_card_min": sum(r["process_card_min"] or 0 for r in rows),
        "missing_process_count": sum(r["process_s"] is None for r in rows),
    }
    if plan.get("quick") and plan.get("screen_workloads"):
        workloads = plan["screen_workloads"]
        summary["workload"] = workloads
        if order != ["R0", "00-0-B1"]:
            return summary
        complete = (
            [r["arm"] for r in rows] == ["R0", "00-0-B1"]
            and all(r["status"] == "complete" for r in rows)
        )
        # Counterfactual only. Count repeated construction, not warmup,
        # imports or request time, and never extrapolate from a partial pair.
        summary["resident_screen"] = {
            "observed_processes": len(rows),
            "separate_quick_starts": 2 * len(workloads),
            "estimated_avoided_init_s": (
                (len(workloads) - 1) * sum(r["engine_init_s"] for r in rows) if complete else None
            ),
        }
    return summary


def report(folder):
    """Report a shared Quick batch in launch order, with the optional control charged once."""
    if not (folder / "batch.json").is_file():
        summary = single_report(folder)
        if read(folder / "default/plan.json").get("quick_compile_cache") is True:
            summary["compile_cache_check"] = read(folder / "compile_cache_check.json") or None
            summary["control"] = single_report(folder / "default")
            summary["total_card_minutes"] = read(folder / "quick.json").get("total_card_minutes")
        return summary
    batch = read(folder / "batch.json")
    groups = batch.get("groups")
    if not groups or groups != [f"candidate-{i:02d}" for i in range(len(groups))]:
        raise ValueError("预筛分组清单无效")
    order = [("baseline", "R0"), *((name, "00-0-B1") for name in groups), ("baseline", "R1")]
    has_control = batch["text_check"] or batch.get("compile_cache_check", False)
    if has_control:
        order.insert(0, ("default", "R0"))
    reports = {name: single_report(folder / name) for name in dict.fromkeys(name for name, _ in order)}
    rows, missing = [], []
    previous_end = None
    for name, label in order:
        row = next((r for r in reports[name]["arms"] if r["arm"] == label), None)
        if row is None:
            missing.append(f"{name}/{label}")
            previous_end = None
            continue
        cmd = read(folder / name / f"{label}.command.json")
        start = timestamp(cmd.get("start"))
        gap = seconds(start - previous_end) if start is not None and previous_end is not None else None
        rows.append(dict(row, folder=name, gap_s=gap))
        previous_end = timestamp(cmd.get("end"))
    quick = read(folder / "quick.json")
    refs = [r for r in rows if r["folder"] == "baseline"]
    complete = not missing and all(r["status"] == "complete" for r in rows)
    avoided = None
    if complete:
        if refs[1]["model_info_hit"] and refs[0]["model_info_hit"] is False:
            # Separate screens pay for a cold R0 each. Shared adds one warm R1.
            avoided = (len(groups) - 1) * refs[0]["engine_init_s"] - refs[1]["engine_init_s"]
        else:
            avoided = (len(groups) - 2) * statistics.mean(r["engine_init_s"] for r in refs)
    return {
        "run": folder.name, "workload": reports["baseline"]["workload"],
        "arms": rows, "unobserved": missing,
        "observed_process_card_min": sum(r["process_card_min"] or 0 for r in rows),
        "missing_process_count": sum(r["process_s"] is None for r in rows),
        "shared_screen": {
            "groups": len(groups), "grouped_starts": 2 * len(groups),
            "shared_starts": len(groups) + 2, "extra_control_starts": int(has_control),
            "estimated_avoided_init_s": avoided,
            "screen_wall_s": quick.get("pair_wall_s"), "total_wall_s": quick.get("total_wall_s"),
            "total_card_minutes": quick.get("total_card_minutes"),
        },
        "text_check": read(folder / "text_check.json") or None,
        "compile_cache_check": read(folder / "compile_cache_check.json") or None,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", nargs="+", type=Path)
    args = parser.parse_args()
    print(json.dumps([report(p) for p in args.runs], indent=2, allow_nan=False))
