"""Observe CPython collection during the worker's first memory profile."""

import gc
import json
import math
import resource
import time
from contextlib import contextmanager

MARKER = "RSI_COMPILE_GC "
YOUNG_LIMIT = 32768


@contextmanager
def profile_collections(tune):
    """Keep explicit collections and restore the worker's policy on every exit."""
    before = gc.get_threshold()
    enabled = gc.isenabled()
    active = before
    if tune and enabled and 0 < before[0] < YOUNG_LIMIT:
        active = (YOUNG_LIMIT, *before[1:])
    seconds = [0.0] * 3
    count = [0] * 3
    collected = [0] * 3
    since = None

    def observe(phase, info):
        nonlocal since
        if phase == "start":
            since = time.perf_counter()
        elif phase == "stop" and since is not None:
            gen = info["generation"]
            seconds[gen] += time.perf_counter() - since
            count[gen] += 1
            collected[gen] += info["collected"]
            since = None

    row = {"enabled": enabled, "before": before, "active": active}
    gc.callbacks.append(observe)
    start = time.perf_counter()
    try:
        if active != before:
            gc.set_threshold(*active)
        yield row
    finally:
        if active != before:
            gc.set_threshold(*before)
        gc.callbacks.remove(observe)
        row.update(profile_s=time.perf_counter() - start, restored=gc.get_threshold(),
                   gc_s=sum(seconds), generation_s=seconds, collections=count, collected=collected,
                   peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)


def _valid(row, tune):
    def valid_group(key, check):
        values = row.get(key)
        return isinstance(values, list) and len(values) == 3 and all(check(n) for n in values)

    def integer(value):
        return type(value) is int and value >= 0

    def seconds(value):
        return type(value) in (int, float) and math.isfinite(value) and value >= 0

    if (not isinstance(row, dict) or not integer(row.get("rank")) or row.get("enabled") is not True
            or not all(valid_group(key, integer) for key in ("before", "active", "restored", "collections", "collected"))
            or not valid_group("generation_s", seconds)
            or not all(seconds(row.get(key)) for key in ("gc_s", "profile_s"))
            or not all(integer(row.get(key)) and row[key] > 0 for key in ("kv_bytes", "peak_rss_kib"))):
        return False
    before = row["before"]
    expected = [YOUNG_LIMIT, *before[1:]] if tune else before
    return (0 < before[0] < YOUNG_LIMIT and row["active"] == expected and row["restored"] == before
            and row["profile_s"] > 0 and row["gc_s"] <= row["profile_s"]
            and math.isclose(sum(row["generation_s"]), row["gc_s"]))


def read_profiles(log, tune):
    rows = {}
    with log.open(errors="replace") as stream:
        for line in stream:
            if MARKER not in line:
                continue
            row = json.loads(line.split(MARKER, 1)[1])
            if not _valid(row, tune) or row["rank"] in rows:
                raise ValueError("编译期 GC 设置、计时或恢复记录不符")
            rows[row["rank"]] = row
    if set(rows) != {0, 1}:
        raise ValueError("缺少双卡编译期 GC 记录")
    return [rows[0], rows[1]]


def compare(folder, arms, workloads):
    """Compare the same two policies in either order. Rank and phase times overlap."""
    from tools.quick_submissions import compare_files

    by_name = {arm["variant"]: arm for arm in arms}
    if len(arms) != 2 or set(by_name) != {"default", "tuned"}:
        raise ValueError("需要默认与调高阈值的两次独立启动")
    base, tuned = by_name["default"], by_name["tuned"]
    if base["capture_sizes"] != tuned["capture_sizes"]:
        raise ValueError("两次实测图档位不一致")
    ranks = []
    for left, right in zip(base["compile_gc"], tuned["compile_gc"], strict=True):
        if left["rank"] != right["rank"] or left["before"] != right["before"]:
            raise ValueError("对照的 rank 或原始 GC 设置不一致")
        ranks.append({"rank": left["rank"], "gc_saved_s": left["gc_s"] - right["gc_s"],
                      "profile_saved_s": left["profile_s"] - right["profile_s"],
                      "kv_delta_bytes": right["kv_bytes"] - left["kv_bytes"],
                      "peak_rss_delta_kib": right["peak_rss_kib"] - left["peak_rss_kib"]})
    changes = []
    # Recompute in a fixed direction. With even rounds, the median of
    # reciprocals need not be the reciprocal of the paired median.
    for i, wl in enumerate(workloads):
        path = f"{i}/R0.jsonl"
        pair = compare_files(folder / "default" / path, folder / "tuned" / path, wl)
        if pair["mismatches"] or pair["requests"] != pair["planned"]:
            raise ValueError("编译期 GC 对照的输出未通过逐请求核对")
        ratio = pair["median"][wl["primary"]]
        changes.append({"primary": wl["primary"], "tuned_to_default": ratio,
                        "within_noise": abs(ratio - 1) <= wl["noise_floor"] + 1e-12})
    saved = {field: base[field] - tuned[field] for field in (
        "compile_s", "frontend_to_ready_s", "engine_init_s", "process_s")}
    return {"saved": saved, "ranks": ranks, "workloads": changes}
