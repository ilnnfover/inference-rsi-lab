"""Plan or run comparable Quick batches without adding candidate workloads."""

import argparse
import json
import time
from contextlib import nullcontext

import lab
from rsi_lab.core.evidence import matching_graphs
from tools.quick import quick_graphs, quick_requests, quick_value
from tools.quick import quick_submissions as quick


def _augment(graph, source, sink):
    """Send one unit along the cheapest negative-cost path in a residual graph."""
    distance = [float("inf")] * len(graph)
    distance[source] = 0
    previous = {}
    for _ in range(len(graph) - 1):
        changed = False
        for u, edges in enumerate(graph):
            for v, cost in edges.items():
                if distance[u] + cost < distance[v]:
                    distance[v] = distance[u] + cost
                    previous[v] = u
                    changed = True
        if not changed:
            break
    if distance[sink] >= 0:
        return False
    v = sink
    while v != source:
        u = previous[v]
        graph[v][u] = -graph[u].pop(v)
        v = u
    return True


def partition(keys, rounds):
    """Minimize engine starts, then total reference rounds, with indivisible patch groups.

    A shared group must be a prefix of the reference workload list. Such an
    ordering exists exactly for chains of nested sets, with no duplicates.
    Starting from separate screens, a chain replaces one R0 per member with
    two references covering its largest set. Find disjoint profitable chains
    by unit-capacity min-cost flow. Residual edges allow earlier choices to
    be revised, unlike greedily selecting the longest chain.
    """
    n = len(keys)
    source, sink = 2 * n, 2 * n + 1
    graph = [{} for _ in range(2 * n + 2)]
    sets = [set(row) for row in keys]
    unique = [i for i in range(n) if len(keys[i]) == len(sets[i])]
    links = []
    # Even two references per workload cannot outweigh one startup.
    start = 2 * sum(rounds) + 1
    for i in unique:
        enter, leave = 2 * i, 2 * i + 1
        graph[source][enter] = 0
        graph[enter][leave] = -(start + rounds[i])
        graph[leave][sink] = 2 * (start + rounds[i])
        for j in unique:
            if sets[i] < sets[j] or (sets[i] == sets[j] and i < j):
                graph[leave][2 * j] = 0
                links.append((i, j))
    while _augment(graph, source, sink):
        pass

    # An edge missing from the residual graph is in use.
    successor = {i: j for i, j in links if 2 * j not in graph[2 * i + 1]}
    starts = set(range(n)) - set(successor.values())
    chains = []
    for first in sorted(starts):
        chain = [first]
        while chain[-1] in successor:
            chain.append(successor[chain[-1]])
        chains.append(chain)
    return sorted(chains, key=min)


def order_conflicts(groups):
    """Replay the shared reference's first-occurrence order, without launching."""
    reference = list(dict.fromkeys(s["workload_sha256"] for group in groups for s in group))
    conflicts = []
    for group in groups:
        for i, sub in enumerate(group):
            if i >= len(reference) or sub["workload_sha256"] != reference[i]:
                conflicts.extend(s["submission_id"] for s in group[i:])
                break
    return conflicts


def plan(ids, *, compact_graphs=False):
    batches, _ = quick.load_groups(ids, shared=True)
    groups = [subs for subs, _ in batches]
    keys = [[s["workload_sha256"] for s in group] for group in groups]
    rounds = [sum(lab.hub.canonical_workload(s["workload"])["rounds"] for s in group) for group in groups]
    specs = []
    for chain in partition(keys, rounds):
        shared = len(chain) > 1
        ordered = [groups[i] for i in sorted(chain)]
        if shared:
            reference = dict.fromkeys(key for i in chain for key in keys[i])
            position = {key: i for i, key in enumerate(reference)}
            ordered = [sorted(group, key=lambda s: position[s["workload_sha256"]]) for group in ordered]
            if order_conflicts(ordered):
                raise ValueError("排批后的候选负载顺序与共享基线不一致")
        subs = [s for group in ordered for s in group]
        spec = {
            "submissions": [s["submission_id"] for s in subs],
            "shared_baseline": shared,
            "engine_starts": len(chain) + 1 + int(shared),
            "reference_rounds": rounds[chain[-1]] * (2 if shared else 1),
        }
        if compact_graphs:
            engine = dict(lab.engine_config(), language_model_only=True)
            cfg = quick_graphs.compact_engine(engine, [s["workload"] for s in subs])
            spec["capture_sizes"] = cfg["compilation_config"]["cudagraph_capture_sizes"]
        specs.append(spec)
    return {
        "scope": "quick_batch_plan", "acceptance_passed": None,
        "separate_starts": 2 * len(ids), "grouped_starts": 2 * len(groups),
        "as_given_shared": {"engine_starts": len(groups) + 2, "order_conflicts": order_conflicts(groups)},
        "planned_starts": sum(b["engine_starts"] for b in specs),
        "grouped_reference_rounds": sum(rounds),
        "planned_reference_rounds": sum(b["reference_rounds"] for b in specs),
        "batches": specs,
    }


def run(ids, devices, *, fast_start=False, compact_graphs=False, request_id=None):
    """Use the ordinary screen and its evidence replay for every planned batch."""
    started = time.monotonic()
    if compact_graphs and not fast_start:
        raise ValueError("--compact-graphs 需要 --fast-start")
    lab._parse_tp2_devices(devices)
    with quick_requests.request_lock(request_id) if request_id is not None else nullcontext() as root:
        schedule = plan(ids, compact_graphs=compact_graphs)
        request = None
        if root is not None:
            request = quick_requests.Request(root, ids, devices, fast_start, compact_graphs, schedule)
        print(json.dumps(schedule, indent=2), flush=True)
        return _execute(schedule, devices, fast_start, compact_graphs, started, request)


def _execute(schedule, devices, fast_start, compact_graphs, started, request):
    results = []
    for index, batch in enumerate(schedule["batches"]):
        folder = request.folder(index) if request else None
        reused = folder is not None
        if not reused:
            folder = quick.screen(batch["submissions"], devices, shared=batch["shared_baseline"],
                                  fast_start=fast_start, compact_graphs=compact_graphs)
        digest = request.evidence(index, folder) if request else None
        result = quick_value.load_batch(folder)
        if (result["starts"] != batch["engine_starts"]
                or [row["submission_id"] for row in result["rows"]] != batch["submissions"]):
            raise ValueError("实测启动次数或提交顺序与排批计划不一致")
        # Ordinary single-patch trials can lack a graph digest. Apply the same
        # check as confirmation, without changing the archived request evidence.
        graphs_match = batch["shared_baseline"] or matching_graphs(
            folder / "R0.graph.json", folder / "00-0-B1.graph.json")
        if request:
            request.verify(index, folder, result, digest)
            result["reused"] = reused
        if not graphs_match:
            result["rows"] = [
                dict(row, next="incomparable_graph", gain=None) if row["next"] == "needs_full_verify" else row
                for row in result["rows"]
            ]
        results.append(dict(result, elapsed_to_result_s=time.monotonic() - started))
    comparable = sum(row["next"] == "needs_full_verify" for b in results for row in b["rows"])
    minutes = sum(b["card_minutes"] for b in results)
    report = {
        "scope": "quick_batch_results", "acceptance_passed": None, "batches": results,
        "engine_starts": sum(b["starts"] for b in results),
        "card_minutes": minutes, "comparable": comparable,
        "card_minutes_per_comparable": minutes / comparable if comparable else None,
        "time_to_first_batch_s": results[0]["elapsed_to_result_s"],
        "submissions": sum(len(b["rows"]) for b in results), "time_to_result_s": time.monotonic() - started,
    }
    if request:
        fresh = [b for b in results if not b["reused"]]
        report["request_id"] = request.path.parent.name
        report["this_invocation"] = {
            "reused_batches": len(results) - len(fresh),
            "engine_starts": sum(b["starts"] for b in fresh),
            "card_minutes": sum(b["card_minutes"] for b in fresh),
        }
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("submissions", nargs="*")
    parser.add_argument("--pending", action="store_true", help="preview the current verification queue")
    parser.add_argument("--run", action="store_true", help="execute the plan for explicit submission IDs")
    parser.add_argument("--devices", help="two logical NPU IDs for --run")
    parser.add_argument("--request-id", help="retry a named local run, replaying only its completed batches")
    parser.add_argument("--fast-start", action="store_true")
    parser.add_argument("--compact-graphs", action="store_true")
    args = parser.parse_args(argv)
    if args.pending == bool(args.submissions):
        parser.error("请指定 --pending 或明确列出提交编号")
    if args.compact_graphs and not args.fast_start:
        parser.error("--compact-graphs 需要 --fast-start")
    if args.run:
        if args.pending or not args.devices:
            parser.error("执行预筛需要明确列出提交编号并指定 --devices")
        result = run(args.submissions, args.devices, fast_start=args.fast_start, compact_graphs=args.compact_graphs,
                     request_id=args.request_id)
    else:
        if args.devices or args.request_id is not None:
            parser.error("--devices 和 --request-id 仅用于 --run")
        ids = args.submissions
        if args.pending:
            ids = [row["submission_id"] for row in lab.hub.board()["mode_c_verification_queue"]]
        result = plan(ids, compact_graphs=args.compact_graphs) if ids else {
            "scope": "quick_batch_plan", "acceptance_passed": None, "planned_starts": 0, "batches": [],
        }
    print(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
