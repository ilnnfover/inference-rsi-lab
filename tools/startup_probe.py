"""Compare compilation and checkpoint loading on fresh, unpatched Quick engines."""

import argparse
import json
import tempfile
import time
from contextlib import nullcontext
from pathlib import Path

import lab
from tools import quick_graphs, startup
from tools import quick_submissions as quick

GC_PROBES = ("compile-gc", "compile-gc-reverse")
SHUTDOWN_PROBES = ("shutdown", "shutdown-gc", "shutdown-runtime")
INSPECTION_PROBES = ("overlap-model-info", "overlap-model-info-reverse")
GRAPH_PROBES = ("compact-graphs", *INSPECTION_PROBES)
GRAPH_PROBES += GC_PROBES


def variants(engine, threads, shards=None, diagnostic=None, *, workloads=None):
    if engine.get("enforce_eager") or engine.get("enable_prefix_caching"):
        raise ValueError("探测需要图编译和关闭前缀缓存")
    if engine.get("safetensors_load_strategy") or engine.get("model_loader_extra_config"):
        raise ValueError("探测需要默认权重加载配置")
    if not 0 <= threads <= 8:
        raise ValueError("权重读取线程数须为 0 到 8")
    base = dict(engine, language_model_only=True)
    lazy = dict(base, safetensors_load_strategy="lazy")
    if diagnostic == "tp2-order" and shards is None:
        raise ValueError("读取顺序对照需要封存分片")
    if diagnostic and diagnostic != "tp2-order":
        if threads or shards is not None or engine.get("worker_cls"):
            raise ValueError("单项启动诊断不能组合加载器或自定义 worker")
        if diagnostic in ("shutdown", "shutdown-gc"):
            original = dict(lazy, worker_cls="tools.exit_worker.ExitWorker")
            yield "start", "aot", original
            if diagnostic == "shutdown-gc":
                for name in ("freeze-1", "freeze-2"):
                    yield name, "aot", dict(lazy, worker_cls="tools.exit_worker.FreezeExitWorker")
            yield "end", "aot", original
        elif diagnostic == "shutdown-runtime":
            yield "runtime", "aot", dict(lazy, worker_cls="tools.exit_worker.RuntimeExitWorker")
        elif diagnostic in GC_PROBES:
            compact = quick_graphs.compact_engine(lazy, workloads)
            order = ("tuned", "default") if diagnostic.endswith("-reverse") else ("default", "tuned")
            for name in order:
                worker = "TunedWorker" if name == "tuned" else "ProfileWorker"
                yield name, "aot", dict(compact, worker_cls=f"tools.compile_gc_worker.{worker}")
        elif diagnostic == "compact-graphs":
            yield "start", "aot", lazy
            yield "compact", "aot", quick_graphs.compact_engine(lazy, workloads)
        elif diagnostic in INSPECTION_PROBES:
            compact = quick_graphs.compact_engine(lazy, workloads)
            order = ("overlap", "serial") if diagnostic.endswith("-reverse") else ("serial", "overlap")
            for name in order:
                yield name, "aot", compact
        elif diagnostic == "tp2-cpu":
            yield "start", "aot", lazy
            for name in ("serial", "parallel", "again"):
                yield name, "aot", dict(lazy, worker_cls="tools.tp2_ready.PreparedWorker")
            yield "end", "aot", lazy
        elif diagnostic == "tp2-native":
            yield "native", "aot", dict(lazy, worker_cls="tools.tp2_native.NativeAuditWorker")
        elif diagnostic == "subgraphs":
            yield "start", "aot", lazy
            yield "trace", "aot", dict(lazy, worker_cls="tools.subgraph_worker.SubgraphWorker")
        else:
            raise ValueError("未知诊断")
        return
    if shards is not None:
        if threads:
            raise ValueError("TP2 分片与多线程探测不能同时启用")
        reuse = dict(base, model_weights=str(shards.root), load_format="sharded_state")
        yield "start", "aot", lazy
        yield "fill", "aot", dict(lazy, worker_cls="tools.tp2_export.ExportWorker")
        if diagnostic == "tp2-order":
            native = dict(reuse, worker_cls="tools.tp2_order.OrderWorker")
            offset = dict(reuse, worker_cls="tools.tp2_order.OffsetWorker")
            yield "reuse-key-1", "aot", native
            yield "reuse-offset-1", "aot", offset
            yield "reuse-offset-2", "aot", offset
            yield "reuse-key-2", "aot", native
        else:
            yield "reuse-1", "aot", reuse
            yield "reuse-2", "aot", reuse
        yield "end", "aot", lazy
        return
    yield "start", "aot", base
    yield "lazy", "aot", lazy
    if threads:
        extra = {"enable_multithread_load": True, "num_threads": threads}
        yield "threaded", "aot", dict(base, model_loader_extra_config=extra)
    yield "jit-lazy", "jit", lazy
    yield "jit", "jit", base
    yield "end", "aot", base


def metrics(trial, first):
    arm, = startup.single_report(trial.folder)["arms"]
    if (arm["status"] != "complete" or arm["compile_cache_enabled"] is not trial.plan["quick_compile_cache"]
            or not arm["capture_s"]):
        raise ValueError("缺少完整轮次、指定编译缓存策略或图捕获的证据")
    # The pinned host includes the initial profiling pass in the JIT timer only.
    if trial.plan.get("startup_compiler", "aot") == "aot":
        if arm["compile_s"] is None or arm["initial_run_s"] is None:
            raise ValueError("缺少 AOT 编译或首次运行计时")
        combined = arm["compile_s"] + arm["initial_run_s"]
    else:
        combined = arm["compile_with_initial_run_s"]
    if combined is None or arm["load_model_s"] is None or arm["weights_s"] is None:
        raise ValueError("缺少编译或加载计时")
    pairs = []
    for i, wl in enumerate(first.workloads):
        path = Path(str(i)) / "R0.jsonl"
        pair = quick.compare_files(first.folder / path, trial.folder / path, wl)
        if pair["requests"] != pair["planned"] or pair["mismatches"]:
            raise ValueError(f"{trial.folder.name} {wl['phase']} 请求未完成或输出分歧，停止探测")
        pairs.append({"phase": wl["phase"], "requests": pair["requests"],
                      "tokens": pair["requests"] * wl["output_len"],
                      "primary": wl["primary"], "ratio": pair["median"][wl["primary"]]})
    return dict(arm, variant=trial.folder.name, compile_and_first_run_s=combined, workloads=pairs)


def check_inspection(trial, first, row):
    overlap = trial.plan.get("overlap_model_info", False)
    if (row["model_info_hit"] is not overlap or (row["model_info_wait_s"] is not None) != overlap
            or row["before_engine_s"] is None):
        raise ValueError("模型描述检查与计划不符或缺少启动计时")
    digest = lab.digest(trial.folder / "R0.modelinfo.json")
    if digest != lab.digest(first.folder / "R0.modelinfo.json"):
        raise ValueError("并行检查生成的模型描述与串行基线不一致")
    row.update(model_info_sha256=digest, frontend_to_ready_s=row["before_engine_s"] + row["engine_init_s"])


def load_workloads(source, tasks):
    """Inherit only canonical workloads, never settings or code, from another node."""
    if bool(source) == bool(tasks):
        raise ValueError("指定 Quick 计划目录或 --tasks 两个任务")
    if tasks:
        workloads = []
        for task_id in tasks:
            task = lab.hub.get_task(task_id)
            lab.hub.check_baseline(task)
            wl = lab.hub.canonical_workload(task["workload"])
            if lab.hub.workload_sha256(wl) != task["workload_sha256"]:
                raise ValueError(f"任务负载摘要不匹配 {task_id}")
            workloads.append(wl)
        if [wl["phase"] for wl in workloads] != ["prefill", "decode"]:
            raise ValueError("按 Prefill、Decode 顺序传入两个任务")
        return workloads
    original = lab.read(source / "plan.json")
    if not original.get("quick") or not original.get("screen_workloads"):
        raise ValueError("请指定包含多负载 Quick 计划的目录")
    return [lab.hub.canonical_workload(w) for w in original["screen_workloads"]]


def probe(source, devices, threads=0, *, tp2_shards=False, tasks=None, diagnostic=None, cpu_reference=None,
          dense_control=False):
    if dense_control and diagnostic != "compact-graphs":
        raise ValueError("--dense-control 仅用于 --diagnostic compact-graphs")
    ids = lab._parse_tp2_devices(devices)
    workloads = load_workloads(source, tasks)
    engine = lab.engine_config()
    if cpu_reference is not None:
        if diagnostic or tp2_shards or threads:
            raise ValueError("CPU 分片对照不能与其他探测组合")
        return run(engine, workloads, ids, devices, 0, None, "tp2-cpu", cpu_reference=cpu_reference)
    if tp2_shards or diagnostic == "tp2-order":
        from tools.tp2_cache import temporary_shards

        with temporary_shards(engine) as shards:
            return run(engine, workloads, ids, devices, threads, shards, diagnostic)
    return run(engine, workloads, ids, devices, threads, None, diagnostic, dense_control=dense_control)


def run(engine, workloads, ids, devices, threads, shards, diagnostic=None, *, cpu_reference=None, dense_control=False):
    conditions = list(variants(engine, threads, shards, diagnostic, workloads=workloads))
    if dense_control:
        from tools.quick_graphs import compact_engine

        _, mode, control = conditions[0]
        conditions[0] = ("dense", mode, compact_engine(control, workloads, legacy=True))
    env = lab.snapshot({"engine": engine})
    pin = lab.catalog.read("baseline")
    if env["commit"] != pin["development"] or env["host_commit"] != pin["host"]:
        raise ValueError("未使用当前固定基线")
    cfg = lab.NODE_CFG
    root = lab.RUNS / ".startup-probes"
    root.mkdir(parents=True, exist_ok=True)
    folder = Path(tempfile.mkdtemp(dir=root, prefix="trial-"))
    print(folder, flush=True)
    common = {
        "mode": "live", "quick": True, "node": lab.node.identity(cfg), "devices": devices,
        "sweep": folder.name, "baseline": lab.catalog.switches(), "quick_compile_cache": False,
        "screen_script_sha256": lab.digest(Path(quick.__file__)),
        "runtime_env_sha256": lab.digest(Path(cfg["runtime_env"])),
    }
    scripts = [Path(__file__), Path(startup.__file__)]
    if diagnostic in GRAPH_PROBES:
        scripts.extend([Path(quick_graphs.__file__), Path(__file__).with_name("quick_graph_worker.py")])
    if diagnostic in GC_PROBES:
        from tools import compile_gc

        scripts.extend([Path(compile_gc.__file__), Path(__file__).with_name("compile_gc_worker.py")])
    preparation = nullcontext()
    if diagnostic == "tp2-cpu":
        from tools import tp2_pipeline

        records = tp2_pipeline.reference(cpu_reference, engine, devices, env, workloads)
        scripts.extend(Path(__file__).with_name(name) for name in tp2_pipeline.SCRIPTS)
        scripts.append(Path(engine["model"]) / "model.safetensors.index.json")
        scripts.append(cpu_reference / "summary.json")
        common["tp2_reference"] = cpu_reference.name
        common["cpu_runtime"] = tp2_pipeline.cpu_runtime()
        preparation = tp2_pipeline.Pipeline(engine, records, workers=8)
    if diagnostic == "tp2-native":
        scripts.extend(Path(__file__).with_name(name) for name in ("tp2_native.py", "tp2_cpu.py", "tp2_slices.py"))
        scripts.append(Path(engine["model"]) / "model.safetensors.index.json")
    if diagnostic in SHUTDOWN_PROBES:
        from tools import exit_trace

        scripts.extend([Path(exit_trace.__file__), Path(__file__).with_name("exit_worker.py")])
    if diagnostic == "subgraphs":
        from tools import cache_audit, subgraphs

        common.update(quick_compile_cache=True, startup_inventory=True)
        scripts.extend([Path(subgraphs.__file__), Path(__file__).with_name("subgraph_worker.py"),
                        Path(cache_audit.__file__)])
    if shards is not None:
        scripts.extend(Path(__file__).with_name(name) for name in ("tp2_cache.py", "tp2_export.py", "tp2_slices.py"))
    if diagnostic == "tp2-order":
        from tools import tp2_cost

        scripts.extend([Path(tp2_cost.__file__), Path(__file__).with_name("tp2_order.py")])
    hashes = {p.name: lab.digest(p) for p in scripts}
    lab.save(folder / "probe.json", {"order": [name for name, _, _ in conditions],
                                     "scripts": hashes, "workloads": workloads})
    rows = []
    owner = dict(common["node"], run=folder.name, sweep=folder.name, stage="startup-probe", scope="experiment")
    with lab.record_failure(folder, "startup-probe"), lab.reference_source({"environment": env}) as clean:
        trials = []
        for name, mode, config in conditions:
            settings = dict(common, engine=config)
            if diagnostic != "subgraphs":
                settings["startup_compiler"] = mode
            if diagnostic in INSPECTION_PROBES:
                settings.update(reuse_model_info=True, overlap_model_info=name == "overlap")
            trials.append(quick.reference(folder / name, settings, clean, workloads, ["R0"]))
        frozen = lab.evidence_files(folder)

        def check(trial):
            if trial.plan["environment"] != dict(env, source=str(clean)) or any(
                lab.digest(p) != hashes[p.name] for p in scripts
            ):
                raise ValueError("探测环境或脚本发生变化")
            trial.check()
            lab.validate_files(folder, frozen)

        with lab.node.acquire_devices(ids, owner, cfg["locks_dir"]), preparation as pipeline:
            started = time.monotonic()
            for trial in trials:
                check(trial)
                print(lab.now(), trial.folder.name, flush=True)
                fill = trial.folder.name == "fill"
                reuse = trial.folder.name.startswith("reuse-")
                if reuse:
                    shards.check()
                context = shards.exporting() if fill else nullcontext()
                use_cpu = pipeline is not None and trial.folder.name in ("serial", "parallel", "again")
                if use_cpu:
                    context = pipeline.arm(trial.folder)
                if diagnostic in SHUTDOWN_PROBES:
                    context = exit_trace.watch(trial.folder)
                if diagnostic == "tp2-native":
                    from tools.tp2_cpu import capture_directory

                    context = capture_directory(trial.folder)
                with (tp2_pipeline.memory_sample() if pipeline is not None else nullcontext()) as memory:
                    arm_start = time.monotonic()
                    with context:
                        lab.execute(trial.folder, "R0", trial.plan, source=clean)
                    arm_wall = time.monotonic() - arm_start
                log = trial.folder / "R0.log"
                if fill:
                    stats = shards.seal(log)
                if reuse:
                    shards.check()
                    if "[sharded_state_loader.py:" not in log.read_text(errors="replace"):
                        raise ValueError("缺少 sharded_state 分片加载证据")
                check(trial)
                row = metrics(trial, trials[0])
                if diagnostic in GRAPH_PROBES:
                    graph = lab.read(trial.folder / "R0.graph.json")
                    quick_graphs.check_resolved(trial.plan["engine"], graph)
                    row["capture_sizes"] = graph["cudagraph_capture_sizes"]
                if diagnostic in INSPECTION_PROBES:
                    check_inspection(trial, trials[0], row)
                if diagnostic in GC_PROBES:
                    row["compile_gc"] = compile_gc.read_profiles(log, trial.folder.name == "tuned")
                    row["frontend_to_ready_s"] = row["before_engine_s"] + row["engine_init_s"]
                if pipeline is not None:
                    row["arm_wall_s"] = arm_wall
                    row["cgroup_memory"] = memory
                    if use_cpu:
                        row["cpu_shards"] = pipeline.results[trial.folder.name]
                if diagnostic == "tp2-native":
                    row["manifest"] = {
                        str(rank): lab.digest(trial.folder / f"rank-{rank}.json") for rank in (0, 1)
                    }
                if diagnostic in SHUTDOWN_PROBES:
                    row["exit"] = lab.read(trial.folder / "shutdown.json")
                    exit_trace.validate_exit(row["exit"], freeze=trial.folder.name.startswith("freeze-"),
                                             runtime=diagnostic == "shutdown-runtime")
                if diagnostic == "tp2-order" and reuse:
                    row["tensors"] = tp2_cost.order(log, "offset" in trial.folder.name)
                if diagnostic == "subgraphs":
                    row["inventory"] = lab.read(trial.folder / "R0.inventory.json")
                    row["cache_events"] = cache_audit.inspect_log(log)["events"]
                if diagnostic == "subgraphs" and trial.folder.name == "trace":
                    report = subgraphs.report(log, ranks=(0, 1))
                    lab.save(trial.folder / "subgraphs.json", report)
                    row["groups"] = report["groups"]
                if fill:
                    row["shards"] = stats
                rows.append(row)
                lab.save(trial.folder / "metrics.json", row)
                frozen.update({f"{trial.folder.name}/{k}": v for k, v in lab.evidence_files(trial.folder).items()})
                print(json.dumps(row), flush=True)
            elapsed = time.monotonic() - started
    summary = {"scope": "startup_probe", "acceptance_passed": None,
               "wall_s": elapsed, "card_minutes": elapsed / 30, "arms": rows}
    if diagnostic in GC_PROBES:
        summary["compile_gc"] = compile_gc.compare(folder, rows, workloads)
    if "cpu_runtime" in common:
        summary["cpu_runtime"] = common["cpu_runtime"]
    lab.save(folder / "summary.json", summary)
    return folder


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, nargs="?", help="Quick plan directory, e.g. a shared batch's baseline/")
    parser.add_argument("--tasks", nargs=2, metavar=("PREFILL", "DECODE"))
    parser.add_argument("--devices", required=True)
    parser.add_argument("--dense-control", action="store_true",
                        help="compare compact graphs with the earlier dense Quick grid instead of the full grid")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--threads", type=int, default=0, help="also test a threaded safetensors loader per rank")
    group.add_argument("--tp2-shards", action="store_true", help="probe sealed, temporary TP2 checkpoints")
    group.add_argument("--cpu-reference", type=Path, help="compare CPU preparation against a tp2-native probe")
    group.add_argument("--diagnostic", choices=(*SHUTDOWN_PROBES, *GRAPH_PROBES, "subgraphs", "tp2-order", "tp2-native"))
    args = parser.parse_args()
    probe(args.source, args.devices, args.threads, tp2_shards=args.tp2_shards, tasks=args.tasks,
          diagnostic=args.diagnostic, cpu_reference=args.cpu_reference, dense_control=args.dense_control)
