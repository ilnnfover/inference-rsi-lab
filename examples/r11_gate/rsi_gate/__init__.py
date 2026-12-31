"""Opt-in R11 part2 experiment. No host files or global Torch operators are replaced."""

import hashlib
import inspect
import os

_HOST = "3ac7c9607514e3f616b1b66c36325d966f90a5a0eabba1a8101427db6c63f94e"


def _part2(self, hidden_states, shared_act):
    from .kernel import multiply

    out, _ = self.layer.down_proj(shared_act)
    gate = getattr(self.layer, "expert_gate", None)
    if gate is None:
        return out
    value, _ = gate(hidden_states)
    return multiply(value.sigmoid(), out)


def register():
    if os.getenv("VLLM_HUST_RSI_GATE") != "1" or os.getenv("VLLM_HUST_RSI_GATE_KILL") == "1":
        return
    from vllm_ascend.ops.fused_moe.shared_experts import AscendSharedExperts

    original = AscendSharedExperts.part2
    if original is _part2:
        return
    if (original.__module__ != AscendSharedExperts.__module__
            or hashlib.sha256(inspect.getsource(original).encode()).hexdigest() != _HOST):
        raise RuntimeError("Unexpected R11 shared expert implementation or another MOD already owns part2")
    from . import kernel  # noqa: F401  register before graph capture

    AscendSharedExperts.part2 = _part2
