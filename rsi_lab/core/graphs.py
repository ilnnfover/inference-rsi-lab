"""Pure Ascend TP2 CUDA/ACL graph capture grid specification and validation."""

from bisect import bisect_left
from typing import Any

# Default grid of the pinned host with the Ascend 512-token ceiling. Keep
# the ceiling itself so larger prefills still follow the original path.
DEFAULT: list[int] = [1, 2, 4, *range(8, 256, 8), *range(256, 513, 16)]


def _last_prompt_step(batch: int, length: int, output: int) -> int:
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


def compact_sizes(
    workloads: list[dict[str, Any]],
    *,
    max_model_len: int = 8192,
    legacy: bool = False,
) -> list[int]:
    """Compute capture requirements without constructing an engine or importing vLLM."""
    if not workloads:
        raise ValueError("精简图档位需要固定负载")
    limit = 1
    tails: set[int] = set()
    for wl in workloads:
        batch, length, output = wl["batch"], wl["input_len"], wl["output_len"]
        if (
            wl["phase"] not in ("prefill", "decode")
            or type(batch) is not int
            or not 1 <= batch <= 1024
            or type(length) is not int
            or not 512 <= length <= max_model_len
            or length % 512
            or type(output) is not int
            or output < 1
        ):
            raise ValueError("精简图档位需要固定负载且输入长度为 512 的正整数倍")
        if legacy:
            # Reconstruct archived plans that reserved a dense grid through batch * chunks.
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
    sizes = sorted(set(DEFAULT[: end + 1]) | tails | {DEFAULT[-1]})
    if len(sizes) >= len(DEFAULT):
        raise ValueError("负载需要完整图档位，请移除 --compact-graphs")
    return sizes


def check_resolved(engine: dict[str, Any] | None, graph: dict[str, Any]) -> None:
    """An archived source profile always uses the pinned default grid."""
    expected = (
        DEFAULT
        if engine is None
        else engine["compilation_config"].get("cudagraph_capture_sizes", DEFAULT)
    )
    target = {
        "cudagraph_mode": "FULL_AND_PIECEWISE",
        "cudagraph_capture_sizes": expected,
        "max_cudagraph_capture_size": DEFAULT[-1],
    }
    if (
        graph != target
        or type(graph["max_cudagraph_capture_size"]) is not int
        or any(type(n) is not int for n in graph["cudagraph_capture_sizes"])
    ):
        raise ValueError("实测图档位与启动计划不符")


def check_step(tokens: int, sizes: list[int]) -> None:
    """Reject a scheduled step whose padded bucket was omitted from compact capture sizes."""
    if 0 < tokens <= DEFAULT[-1] and DEFAULT[bisect_left(DEFAULT, tokens)] not in sizes:
        raise ValueError(f"实际调度 {tokens} 个 token 需要已省略的图档位，请移除 --compact-graphs")
