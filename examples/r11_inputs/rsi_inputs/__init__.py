"""Opt-in, untimed first-layer R11 GDN input snapshot. Only for synthetic requests."""

import os
from pathlib import Path

_installed = False


def register():
    global _installed
    if _installed or os.getenv("VLLM_HUST_RSI_INPUTS") != "1":
        return
    root = Path(os.environ["RSI_INPUTS_DIR"])
    import torch
    from betterscale.models.qwen35 import decode_kv, preprocess
    from safetensors.torch import save_file

    graph = torch.npu.NPUGraph
    begin, end, replay = graph.capture_begin, graph.capture_end, graph.replay
    original = preprocess.preprocess
    recurrent = decode_kv.fused_recurrent_gated_delta_rule_fwd
    capturing = None
    saved = set()

    def start(self, *args, **kwargs):
        nonlocal capturing
        begin(self, *args, **kwargs)
        capturing = self

    def stop(self):
        nonlocal capturing
        capturing = None
        return end(self)

    def process(x, a, b, log, bias, token_map=None, *, q_head_major=False):
        # Allocate once in the graph. The copy nodes run on each real replay.
        if (
            capturing is not None
            and not hasattr(capturing, "_gdn")
            and token_map is None
            and not q_head_major
            and x.shape[0] in (3, 24)
        ):
            values = dict(x=x, a=a, b=b, log=log, bias=bias)
            capturing._gdn = {k: t.clone() for k, t in values.items()}
            capturing._strides = {k: list(t.stride()) for k, t in values.items()}
        return original(x, a, b, log, bias, token_map, q_head_major=q_head_major)

    def attend(q, k, v, g, beta, scale, initial_state, **kw):
        data = getattr(capturing, "_gdn", None)
        if data and "slots" not in data:
            slots = kw["ssm_state_indices"]
            # Only referenced slots, never copy the complete state pool.
            indices = slots.reshape(-1).clamp(0, initial_state.shape[0] - 1)
            data.update(
                slots=slots.clone(),
                cu=kw["cu_seqlens"].clone(),
                accepted=kw["num_accepted_tokens"].clone(),
                state=initial_state.index_select(0, indices),
            )
            capturing._pool = initial_state.shape[0]
            capturing._scale = scale
            result = recurrent(q, k, v, g, beta, scale, initial_state, **kw)
            data["output"] = result[0].clone()
            return result
        return recurrent(q, k, v, g, beta, scale, initial_state, **kw)

    def record(self):
        result = replay(self)
        data = getattr(self, "_gdn", None)
        if data and "output" in data and (root / "armed").is_file():
            n = data["x"].shape[0]
            if n not in saved:
                import json

                rank = torch.distributed.get_rank()
                cpu = {k: v.detach().cpu().contiguous() for k, v in data.items()}
                if (cpu["slots"][:, 0] >= 0).any():
                    path = root / f"rank{rank}-{n}.safetensors"
                    save_file(
                        cpu,
                        str(path),
                        metadata={
                            "strides": json.dumps(self._strides),
                            "pool": str(self._pool),
                            "scale": str(self._scale),
                        },
                    )
                    saved.add(n)
        return result

    graph.capture_begin, graph.capture_end, graph.replay = start, stop, record
    preprocess.preprocess = process
    decode_kv.fused_recurrent_gated_delta_rule_fwd = attend
    _installed = True
