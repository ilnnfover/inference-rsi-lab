"""Trace the pinned vLLM CompilerManager without supplying any cache keys."""

import hashlib
import json
import re
import time
from collections import Counter, defaultdict
from functools import wraps
from unittest.mock import patch

from tools import startup

MARKER = "RSI_SUBGRAPH "
PHASES = {
    "dynamo_s": re.compile("Dynamo bytecode transform time: " + startup.SECONDS),
    "profile_s": re.compile("Initial profiling/warmup run took " + startup.SECONDS),
    "compile_s": startup.PATTERNS["compile_s"],
    "capture_s": startup.PATTERNS["capture_s"],
}


def trace(original, autograd_cache, stop_compiling, rank, emit):
    """Observe the real key function before vLLM temporarily wraps it.

    CompilerManager increments num_backend_compilations even on hits. A hit
    raises StopCompiling inside compiler.compile and is handled by the manager.
    """

    @wraps(original)
    def traced(manager, graph, example_inputs, additional_inductor_config, compilation_config,
               compile_range, graph_index=0, num_graphs=1, is_encoder=False):
        event = {
            "rank": rank,
            "range": [compile_range.start, compile_range.end],
            "index": graph_index,
            "count": num_graphs,
            "encoder": is_encoder,
            "key_calls": 0,
            "key": None,
            "outcome": "manager_load",
            "backend_s": None,
        }
        original_key = autograd_cache.autograd_cache_key
        backend = manager.compiler.compile

        def observe_key(*args, **kwargs):
            result = original_key(*args, **kwargs)
            event["key_calls"] += 1
            if result is not None:
                event["key"] = hashlib.sha256(result[0].encode()).hexdigest()
            return result

        def observe_backend(*args, **kwargs):
            start = time.perf_counter()
            try:
                result = backend(*args, **kwargs)
            except stop_compiling:
                event["outcome"] = "memory_hit"
                raise
            event["backend_s"] = time.perf_counter() - start
            event["outcome"] = "compiled"
            return result

        with (
            patch.object(autograd_cache, "autograd_cache_key", observe_key),
            patch.object(manager.compiler, "compile", observe_backend),
        ):
            result = original(manager, graph, example_inputs, additional_inductor_config,
                              compilation_config, compile_range, graph_index, num_graphs, is_encoder)
        emit(event)
        return result

    return traced


def summarize(events, ranks):
    groups = defaultdict(list)
    if {e["rank"] for e in events} != set(ranks):
        raise ValueError("子图记录缺失或 rank 不匹配")
    for event in events:
        groups[event["rank"], tuple(event["range"]), event["encoder"]].append(event)
    results = []
    for (rank, bounds, encoder), rows in sorted(groups.items()):
        indices = defaultdict(Counter)
        for row in rows:
            indices[row["count"]][row["index"]] += 1
        for count, seen in indices.items():
            if len(seen) != count or min(seen) != 0 or max(seen) != count - 1 or len(set(seen.values())) != 1:
                raise ValueError("子图编号不完整")
        outcomes = Counter(r["outcome"] for r in rows)
        results.append({
            "rank": rank,
            "range": list(bounds),
            "encoder": encoder,
            "submitted": len(rows),
            "unique_keys": len({r["key"] for r in rows if r["key"] is not None}),
            "no_key": sum(r["key"] is None for r in rows),
            "key_not_called": sum(r["key_calls"] == 0 for r in rows),
            "memory_hits": outcomes["memory_hit"],
            "manager_loads": outcomes["manager_load"],
            "backend_compiles": outcomes["compiled"],
            "backend_s": sum(r["backend_s"] for r in rows if r["outcome"] == "compiled"),
        })
    return results


def report(log, ranks):
    events = []
    phases = dict.fromkeys(PHASES)
    with log.open(errors="replace") as stream:
        for line in stream:
            line = startup.ANSI.sub("", line)
            if MARKER in line:
                events.append(json.loads(line.split(MARKER, 1)[1]))
            for name, pattern in PHASES.items():
                if match := pattern.search(line):
                    phases[name] = max(phases[name] or 0, float(match[1]))
    return {"groups": summarize(events, ranks), "phases": phases, "events": events}
