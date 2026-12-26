"""Opt-in capture sizes for fixed text Quick on the pinned Ascend TP2 engine."""

from rsi_lab.core.graphs import DEFAULT as DEFAULT
from rsi_lab.core.graphs import _last_prompt_step as _last_prompt_step
from rsi_lab.core.graphs import check_resolved as check_resolved
from rsi_lab.core.graphs import check_step as check_step
from rsi_lab.core.graphs import compact_sizes as compact_sizes

WORKER = "tools.quick.quick_graph_worker.CompactGraphWorker"


def compact_engine(engine, workloads, *, legacy=False):
    config = engine.get("compilation_config")
    if (
        config != {"cudagraph_mode": "FULL_AND_PIECEWISE"}
        or engine.get("tensor_parallel_size") != 2
        or engine.get("max_num_seqs") != 1024
        or engine.get("max_num_batched_tokens") != 8192
        or not engine.get("language_model_only")
        or engine.get("enable_prefix_caching") is not False
        or not engine.get("enable_chunked_prefill")
        or engine.get("enforce_eager")
        or engine.get("speculative_config")
        or engine.get("worker_cls")
        or engine.get("performance_mode")
        or not workloads
    ):
        raise ValueError("精简图档位仅支持默认 TP2 配置的固定纯文本 Quick")
    sizes = compact_sizes(workloads, max_model_len=engine["max_model_len"], legacy=legacy)
    return dict(
        engine,
        worker_cls=WORKER,
        compilation_config=dict(config, cudagraph_capture_sizes=sizes),
    )
