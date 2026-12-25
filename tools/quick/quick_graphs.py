"""Opt-in capture sizes for fixed text Quick on the pinned Ascend TP2 engine."""

from bisect import bisect_left

# Default grid of the pinned host with the Ascend 512-token ceiling. Keep
# the ceiling itself so larger prefills still follow the original path.
DEFAULT = [1, 2, 4, *range(8, 256, 8), *range(256, 513, 16)]
WORKER = "tools.quick.quick_graph_worker.CompactGraphWorker"


def _last_prompt_step(batch, length, output):
    """Pack a fixed, pre-enqueued batch into 8192-token steps, including ongoing decodes."""
    prompts = batch * length
    consumed = 0
    completed = [0]
    while True:
        # A prompt's last token already produces its first output token.
        decoding = completed[-1] - completed[max(0, len(completed) - output)]
        available = 8192 - decoding
        if prompts - consumed <= available:
            return prompts - consumed + decoding
        consumed += available
        completed.append(consumed // length)


def compact_engine(engine, workloads, *, legacy=False):
    config = engine.get("compilation_config")
    if (config != {"cudagraph_mode": "FULL_AND_PIECEWISE"}
            or engine.get("tensor_parallel_size") != 2 or engine.get("max_num_seqs") != 1024
            or engine.get("max_num_batched_tokens") != 8192 or not engine.get("language_model_only")
            or engine.get("enable_prefix_caching") is not False or not engine.get("enable_chunked_prefill")
            or engine.get("enforce_eager") or engine.get("speculative_config") or engine.get("worker_cls")
            or engine.get("performance_mode") or not workloads):
        raise ValueError("精简图档位仅支持默认 TP2 配置的固定纯文本 Quick")
    sizes = compact_sizes(workloads, max_model_len=engine["max_model_len"], legacy=legacy)
    return dict(engine, worker_cls=WORKER, compilation_config=dict(config, cudagraph_capture_sizes=sizes))


def compact_sizes(workloads, *, max_model_len=8192, legacy=False):
    """Compute capture requirements without constructing an engine or importing vLLM."""
    if not workloads:
        raise ValueError("精简图档位需要固定负载")
    limit = 1
    tails = set()
    for wl in workloads:
        batch, length, output = wl["batch"], wl["input_len"], wl["output_len"]
        if (wl["phase"] not in ("prefill", "decode") or type(batch) is not int or not 1 <= batch <= 1024
                or type(length) is not int or not 512 <= length <= max_model_len or length % 512
                or type(output) is not int or output < 1):
            raise ValueError("精简图档位需要固定负载且输入长度为 512 的正整数倍")
        if legacy:
            # Reconstruct archived plans that reserved a dense grid through batch × chunks.
            chunks = (batch * length + 8191) // 8192 if output > 1 else 1
            limit = max(limit, batch * chunks)
            continue
        # All full prompt steps exceed the capture ceiling. Keep every pure decode
        # bucket and the original padding target of each workload's final prompt step.
        limit = max(limit, batch)
        tail = _last_prompt_step(batch, length, output)
        if tail <= DEFAULT[-1]:
            tails.add(DEFAULT[bisect_left(DEFAULT, tail)])
    end = bisect_left(DEFAULT, limit)
    sizes = sorted(set(DEFAULT[:end + 1]) | tails | {DEFAULT[-1]})
    if len(sizes) >= len(DEFAULT):
        raise ValueError("负载需要完整图档位，请移除 --compact-graphs")
    return sizes


def check_resolved(engine, graph):
    """An archived source profile always uses the pinned default grid."""
    expected = DEFAULT if engine is None else engine["compilation_config"].get("cudagraph_capture_sizes", DEFAULT)
    target = {"cudagraph_mode": "FULL_AND_PIECEWISE", "cudagraph_capture_sizes": expected,
              "max_cudagraph_capture_size": DEFAULT[-1]}
    if (graph != target or type(graph["max_cudagraph_capture_size"]) is not int
            or any(type(n) is not int for n in graph["cudagraph_capture_sizes"])):
        raise ValueError("实测图档位与启动计划不符")


def check_step(tokens, sizes):
    if 0 < tokens <= DEFAULT[-1] and DEFAULT[bisect_left(DEFAULT, tokens)] not in sizes:
        raise ValueError(f"实际调度 {tokens} 个 token 需要已省略的图档位，请移除 --compact-graphs")
