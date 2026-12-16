"""Opt-in capture sizes for fixed text Quick on the pinned Ascend TP2 engine."""

from bisect import bisect_left

# Default grid of the pinned host with the Ascend 512-token ceiling. Keep
# the ceiling itself so larger prefills still follow the original path.
DEFAULT = [1, 2, 4, *range(8, 256, 8), *range(256, 513, 16)]
WORKER = "tools.quick_graph_worker.CompactGraphWorker"


def compact_engine(engine, workloads):
    config = engine.get("compilation_config")
    if (config != {"cudagraph_mode": "FULL_AND_PIECEWISE"}
            or engine.get("tensor_parallel_size") != 2 or engine.get("max_num_seqs") != 1024
            or engine.get("max_num_batched_tokens") != 8192 or not engine.get("language_model_only")
            or engine.get("enable_prefix_caching") is not False or not engine.get("enable_chunked_prefill")
            or engine.get("enforce_eager") or engine.get("speculative_config") or engine.get("worker_cls")
            or engine.get("performance_mode") or not workloads):
        raise ValueError("精简图档位仅支持默认 TP2 配置的固定纯文本 Quick")
    limit = 1
    for wl in workloads:
        batch, length = wl["batch"], wl["input_len"]
        if (wl["phase"] not in ("prefill", "decode") or type(batch) is not int or batch < 1
                or type(length) is not int or length < 512 or length % 512):
            raise ValueError("精简图档位需要固定负载且输入长度为 512 的正整数倍")
        # Reserve room for decode tokens interleaved with chunked prompt
        # processing. The worker checks the actual schedule on every step.
        chunks = (batch * length + 8191) // 8192 if wl["output_len"] > 1 else 1
        limit = max(limit, batch * chunks)
    end = bisect_left(DEFAULT, limit)
    if end >= len(DEFAULT) - 2:
        raise ValueError("负载需要完整图档位，请移除 --compact-graphs")
    sizes = DEFAULT[:end + 1] + [DEFAULT[-1]]
    return dict(engine, worker_cls=WORKER, compilation_config=dict(config, cudagraph_capture_sizes=sizes))


def check_resolved(engine, graph):
    expected = engine["compilation_config"].get("cudagraph_capture_sizes", DEFAULT)
    if graph != {"cudagraph_mode": "FULL_AND_PIECEWISE", "cudagraph_capture_sizes": expected,
                 "max_cudagraph_capture_size": DEFAULT[-1]}:
        raise ValueError("实测图档位与启动计划不符")


def check_step(tokens, sizes):
    if sizes[-2] < tokens <= DEFAULT[-2]:
        raise ValueError(f"实际调度 {tokens} 个 token 需要已省略的图档位，请移除 --compact-graphs")
