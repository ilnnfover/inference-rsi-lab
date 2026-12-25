"""Trace the pinned vLLM CompilerManager without supplying any cache keys."""

import hashlib
import json
import re
import time
from collections import Counter, defaultdict
from functools import wraps
from unittest.mock import patch

from tools.probes import startup

MARKER = "RSI_SUBGRAPH "
PHASES = {
    "dynamo_s": re.compile("Dynamo bytecode transform time: " + startup.SECONDS),
    "profile_s": re.compile("Initial profiling/warmup run took " + startup.SECONDS),
    "compile_s": startup.PATTERNS["compile_s"],
    "capture_s": startup.PATTERNS["capture_s"],
}


def fingerprints(graph, inputs, options):
    """Evidence for choosing a region to investigate. Never used as a cache key."""
    import torch

    def digest(value):
        return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()

    def dim(value):
        # Casting symbolic sizes to int can introduce guards in the observed run.
        return value if type(value) is int else str(value)

    storage = {}
    inputs_meta = []
    for x in inputs:
        if isinstance(x, torch.Tensor) and x.layout == torch.strided:
            address = x.untyped_storage()._cdata
            inputs_meta.append([str(x.dtype), str(x.device), list(map(dim, x.shape)), list(map(dim, x.stride())),
                                dim(x.storage_offset()), storage.setdefault(address, len(storage))])
        else:
            inputs_meta.append([type(x).__name__, dim(x) if isinstance(x, (int, torch.SymInt)) else None])
    indices = {node: i for i, node in enumerate(graph.graph.nodes)}

    def argument(value):
        if isinstance(value, torch.fx.Node):
            return ["node", indices[value]]
        if isinstance(value, (tuple, list)):
            return [argument(x) for x in value]
        if isinstance(value, dict):
            return {str(k): argument(v) for k, v in value.items()}
        if isinstance(value, (str, int, float, bool, type(None))):
            return value
        return type(value).__qualname__

    ops = []
    args = []
    triton = []
    for node in indices:
        target = node.target
        label = getattr(target, "__qualname__", str(target))
        ops.append([node.op, label if node.op != "placeholder" else None])
        args.append(argument((node.args, node.kwargs)))
        if "triton_kernel_wrapper" in label or "kernel_idx" in node.kwargs:
            triton.append(argument([node.kwargs.get("kernel_idx"), node.kwargs.get("constant_args_idx")]))
    return {"operations": digest(ops), "arguments": digest(args), "input_layout": digest(inputs_meta),
            "options": digest(argument(options)), "triton_calls": len(triton), "triton_indices": digest(triton)}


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
        if hasattr(graph, "graph"):
            event["diagnostic"] = fingerprints(graph, example_inputs, additional_inductor_config)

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


def repeated_regions(rows):
    """Locate matching observations, never a proof of graph equivalence."""
    patterns = defaultdict(list)
    for row in rows:
        meta = row.get("diagnostic")
        if row["outcome"] == "compiled" and meta and meta["triton_calls"] == 0:
            patterns[row["count"], tuple(sorted(meta.items()))].append(row)
    return [
        {"indices": [r["index"] for r in group],
         "backend_s": sum(r["backend_s"] for r in group),
         "after_first_s": sum(r["backend_s"] for r in group[1:])}
        for group in patterns.values() if len({r["index"] for r in group}) > 1
    ]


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
        diagnostics = [r["diagnostic"] for r in rows if "diagnostic" in r]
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
            "operation_patterns": len({d["operations"] for d in diagnostics}) if diagnostics else None,
            "metadata_patterns": len({tuple(sorted(d.items())) for d in diagnostics}) if diagnostics else None,
            "graphs_with_triton": sum(d["triton_calls"] > 0 for d in diagnostics) if diagnostics else None,
            "repeated_non_triton": repeated_regions(rows),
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
