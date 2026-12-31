"""Compare compilation and checkpoint loading on fresh, unpatched Quick engines."""


from tools.quick import quick_graphs

PIPELINE_INSPECTION = ("pipeline-model-info", "pipeline-model-info-reverse")
INSPECTION_PROBES = ("overlap-model-info", "overlap-model-info-reverse", *PIPELINE_INSPECTION)
GRAPH_PROBES = ("compact-graphs", *INSPECTION_PROBES)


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
        if diagnostic == "compact-graphs":
            yield "start", "aot", lazy
            yield "compact", "aot", quick_graphs.compact_engine(lazy, workloads)
        elif diagnostic in INSPECTION_PROBES:
            # Development Quick must match the original profiling grid.
            config = lazy if diagnostic in PIPELINE_INSPECTION else quick_graphs.compact_engine(lazy, workloads)
            order = ("overlap", "serial") if diagnostic.endswith("-reverse") else ("serial", "overlap")
            for name in order:
                yield name, "aot", config
        elif diagnostic == "tp2-cpu":
            yield "start", "aot", lazy
            for name in ("serial", "parallel", "again"):
                yield name, "aot", dict(lazy, worker_cls="tools.tp2.tp2_ready.PreparedWorker")
            yield "end", "aot", lazy
        elif diagnostic == "tp2-native":
            yield "native", "aot", dict(lazy, worker_cls="tools.tp2.tp2_native.NativeAuditWorker")
        elif diagnostic == "subgraphs":
            yield "start", "aot", lazy
            yield "trace", "aot", dict(lazy, worker_cls="tools.replay.subgraph_worker.SubgraphWorker")
        else:
            raise ValueError("未知诊断")
        return
    if shards is not None:
        if threads:
            raise ValueError("TP2 分片与多线程探测不能同时启用")
        reuse = dict(base, model_weights=str(shards.root), load_format="sharded_state")
        yield "start", "aot", lazy
        yield "fill", "aot", dict(lazy, worker_cls="tools.tp2.tp2_export.ExportWorker")
        if diagnostic == "tp2-order":
            native = dict(reuse, worker_cls="tools.tp2.tp2_order.OrderWorker")
            offset = dict(reuse, worker_cls="tools.tp2.tp2_order.OffsetWorker")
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
