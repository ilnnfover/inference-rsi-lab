"""Read compile-cache evidence from explicit logs and an optional VLLM_CACHE_ROOT."""

import argparse
import hashlib
import json
import re
from collections import Counter
from pathlib import Path

from tools.probes import startup

# A manager "Directly load" also occurs when AscendCompiler.load recompiles
# an absent file. Only the backend knows whether it read a graph from disk.
EVENTS = {
    "root": r"^probe VLLM_CACHE_ROOT=(.+)$",
    "directory": r"Using cache directory: (.+) for vLLM's torch\.compile$",
    "disabled": r"vLLM's torch\.compile cache is disabled",
    "aot_save_failed": r"unable to save AOT compiled function to (.+?): ",
    "aot_saved": r"saved AOT compiled function to (.+)$",
    "aot_loaded": r"Directly load AOT compilation from path (.+)$",
    "aot_load_failed": r"Compiling model again due to a load failure from (.+?), reason:",
    "backend_saved": r"Saved compiled graph to cache: (.+)$",
    "backend_loaded": r"Loaded npugraph_ex compilation cache from (.+)$",
    "backend_miss": r"npugraph_ex cache miss for key ",
    "backend_skipped_triton": r"Skipping npugraph_ex cache for graph containing Triton kernels",
    "manager_load": r"Directly load the compiled graph\(s\) for compile range .* from the cache",
    "manager_store": r"Cache the graph of compile range .* for later use",
    "generic_hit": r"(?:^|\] )compile cache hit$",
    "index_error": r"Kernel index \d+ not found in id_to_kernel|Constant args index \d+ not found in constant_args",
}
PATTERNS = {name: re.compile(pattern, re.IGNORECASE) for name, pattern in EVENTS.items()}
RANK = re.compile(r"Worker_TP(\d+)\b|/rank_(\d+)_\d+/")
NPU_GRAPH = re.compile(r"""['"]enable_npugraph_ex['"]:\s*(True|False)""")
LOADS = {"aot_loaded", "backend_loaded"}


def inspect_log(log):
    events = []
    phases = {k: startup.PATTERNS[k] for k in ("init_engine_log_s", "engine_compile_s", "capture_s")}
    timings = dict.fromkeys(phases)
    times = {}
    with log.open(errors="replace") as lines:
        for line in lines:
            line = startup.ANSI.sub("", line).strip()
            startup.update_timings(timings, line, phases)
            rank_match = RANK.search(line)
            rank = int(rank_match[1] or rank_match[2]) if rank_match else None
            if match := startup.PATTERNS["compile_s"].search(line):
                key = str(rank) if rank is not None else "unknown"
                times[key] = max(times.get(key, 0), float(match[1]))
            if "AscendCompiler hash factors:" in line and (flag := NPU_GRAPH.search(line)):
                events.append({"kind": "npugraph_ex_" + flag[1].lower(), "rank": rank})
            for name, pattern in PATTERNS.items():
                if match := pattern.search(line):
                    event = {"kind": name, "rank": rank}
                    if match.groups():
                        event["path"] = match[1]
                    # An AOT load warning can contain the index assertion on
                    # the same line even if the worker recovered by recompiling.
                    events.append(event)
    kinds = {event["kind"] for event in events}
    command = startup.read(log.with_suffix(".command.json"))
    return {
        "process_s": startup.seconds(command.get("process_s")),
        "exit_code": command.get("exit_code"),
        "compile_s": max(times.values(), default=None),
        **timings,
        "compile_by_rank_s": times,
        "cache_hit_log": True if kinds & (LOADS | {"generic_hit"}) else None,
        "events": events,
    }


def fingerprint(path):
    """Look for process-local references without importing code or unpickling."""
    sha = hashlib.sha256()
    markers = (b"triton_kernel_wrapper", b"kernel_idx", b"constant_args_idx")
    found = False
    tail = b""
    with path.open("rb") as stream:
        while chunk := stream.read(1024 * 1024):
            sha.update(chunk)
            if not found:
                data = tail + chunk
                found = any(marker in data for marker in markers)
                tail = data[-max(map(len, markers)):]
    return sha.hexdigest(), found


def inventory(root):
    """Identify files written by this revision of vLLM and AscendCompiler."""
    if root.is_symlink() or not root.is_dir():
        raise ValueError(f"无效缓存目录 {root}")
    folder = root / "torch_compile_cache"
    if folder.is_symlink() or (folder.exists() and not folder.is_dir()):
        raise ValueError(f"编译缓存目录不能是文件或链接 {folder}")
    files = {}
    for path in sorted(folder.rglob("*")):
        if path.is_symlink() or not (path.is_file() or path.is_dir()):
            raise ValueError(f"缓存目录不接受链接或特殊文件 {path}")
        if path.is_dir():
            continue
        name = path.relative_to(root)
        kind = "other"
        if path.name == "model" and "torch_aot_compile" in name.parts:
            kind = "aot"
        elif path.name.startswith("artifact_compile_range_"):
            kind = "backend"
        elif path.name == "computation_graph.py":
            kind = "graph_dump"
        elif path.name == "vllm_compile_cache.py":
            kind = "manager_index"
        digest, marker = fingerprint(path)
        files[name.as_posix()] = {
            "kind": kind,
            "sha256": digest,
            "bytes": path.stat().st_size,
            "index_marker": marker,
        }
    return files


def summarize(files):
    counts = Counter()
    marked = Counter()
    artifacts = []
    blocked = []
    for name, info in files.items():
        kind = info["kind"]
        counts[kind] += 1
        if info["index_marker"]:
            marked[kind] += 1
        # computation_graph.py is only a debug dump, never a cache handle.
        if kind not in ("aot", "backend") or not info["bytes"]:
            continue
        if info["index_marker"]:
            blocked.append(name)
        index = Path(name).with_name("vllm_compile_cache.py").as_posix()
        if kind == "aot" or files.get(index, {}).get("bytes"):
            artifacts.append(name)
    return {"counts": counts, "index_markers": marked, "artifacts": artifacts, "blocked": blocked}


def audit(logs, root=None):
    rows = {str(log): inspect_log(log) for log in logs}
    event_logs = Counter()
    for row in rows.values():
        event_logs.update({event["kind"] for event in row["events"]})
    result = {"logs": rows, "logs_with_event": event_logs}
    if root is not None:
        result["cache"] = {"root": str(root), **summarize(inventory(root))}
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("logs", nargs="*", type=Path)
    parser.add_argument("--cache-root", type=Path, help="parent of torch_compile_cache")
    args = parser.parse_args()
    if not args.logs and not args.cache_root:
        parser.error("需要至少一个日志或 --cache-root")
    print(json.dumps(audit(args.logs, args.cache_root), indent=2, sort_keys=True))
