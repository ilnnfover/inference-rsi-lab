"""Fixed-shape R11 component probe, one process per TP weight shard."""

import json
import os
import statistics as st
import sys
from pathlib import Path
from types import SimpleNamespace

from corrected_service_entry import compose_environment

if not __debug__:
    raise RuntimeError("Numerical and branch assertions require a normal Python interpreter")
os.environ.update(compose_environment(os.environ))
from vllm_hust_ext.discovery import discover_bundles

bundles = discover_bundles()
assert sum(b.bundle_id == "org.vllm-hust.rsi-r11-gate" for b in bundles) == 1
import torch
import torch_npu
from safetensors import safe_open

torch.npu.set_device(0)
assert torch.npu.device_count() == 1
from vllm_ascend.ops.fused_moe import shared_experts as se

native = se.AscendSharedExperts.part2
from vllm.plugins import load_general_plugins

load_general_plugins()
import rsi_gate

enabled = os.environ["VLLM_HUST_RSI_GATE"] == "1"
candidate = se.AscendSharedExperts.part2
assert candidate is (rsi_gate._part2 if enabled else native)
rank = int(sys.argv[1])
assert os.environ["ASCEND_RT_VISIBLE_DEVICES"] == sys.argv[2]
fallback = "--fallback" in sys.argv
print(
    "WORKER",
    os.getpid(),
    rank,
    torch.npu.get_device_name(0),
    se.__file__,
    rsi_gate.__file__,
    candidate,
    os.environ["VLLM_PLUGINS"],
    os.environ["VLLM_HUST_EXT_CONFIG"],
)
if enabled:
    from rsi_gate import kernel as m


class Count:
    def __init__(self, k):
        self.k = k
        self.n = 0

    def __getitem__(self, i):
        def call(*a, **kw):
            r = self.k[i](*a, **kw)
            self.n += 1
            return r

        return call


counter = Count(None)
if enabled:
    counter = m._gate_mul_kernel = Count(m._gate_mul_kernel)
mode = "hold" if rank else "first"
rev = mode == "hold"
torch.manual_seed(22119 if rev else 52119)
bf = torch.bfloat16


def rand(*s):
    return torch.randn(*s, dtype=bf).npu()


def check(g, o, expected):
    ref = g * o
    before = counter.n
    fn = m.multiply
    assert torch.equal(fn(g, o), ref)
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph):
        y = fn(g, o)
    assert counter.n - before == 2 * expected
    y.fill_(float("nan"))
    graph.replay()
    assert torch.equal(y, ref)
    print(
        "branch",
        list(g.shape),
        g.stride(),
        o.stride(),
        "actual_branch",
        ("kernel" if expected else "fallback"),
        "exact",
    )


def linear(w):
    return lambda x: (torch.nn.functional.linear(x, w), None)


def layers(rank):
    model = Path(os.environ["RSI_MODEL"])
    idx = json.load(open(model / "model.safetensors.index.json"))["weight_map"]
    names = set(v for k, v in idx.items() if "shared_expert" in k)
    assert len(names) == 1
    result = []
    with safe_open(str(model / next(iter(names))), framework="pt", device="cpu") as f:
        for i in range(40):

            def wt(key, dim=None, i=i):
                x = f.get_tensor(f"model.language_model.layers.{i}.mlp.shared_expert{key}.weight")
                assert x.dtype == bf
                return x if dim is None else x.chunk(2, dim)[rank].contiguous()

            up = torch.cat([wt(".gate_proj", 0), wt(".up_proj", 0)]).npu()
            down = wt(".down_proj", 1).npu()
            gate = wt("_gate").npu()
            assert [list(t.shape) for t in (up, down, gate)] == [
                [512, 2048],
                [2048, 256],
                [1, 2048],
            ]
            result.append(
                SimpleNamespace(
                    layer=SimpleNamespace(
                        gate_up_proj=linear(up),
                        act_fn=torch_npu.npu_swiglu,
                        down_proj=linear(down),
                        expert_gate=linear(gate),
                    )
                )
            )
    return result


def point(rank, blocks, n):
    data = [(rand(n, 2048), rand(n, 2048)) for _ in blocks]

    def run(opt):
        fn = candidate if opt is True else native
        out = []
        for block, (x, routed) in zip(blocks, data, strict=True):
            s = se.AscendSharedExperts
            act = s.apply_activation(block, s.part1(block, x))
            y = fn(block, x, act)
            out.append((y, y + routed))
        return out

    def same(out, ref):
        for (a, b), (c, d) in zip(out, ref, strict=True):
            assert torch.equal(a, c) and torch.equal(b, d)

    ref = run(False)
    for _, b in ref:
        assert torch.isfinite(b).all().item()
    graphs = {}
    outputs = {}
    for opt in [True, "control", False] if rev else [False, "control", True]:
        start = counter.n
        same(run(opt), ref)
        assert counter.n - start == 40 * (opt is True and enabled and n <= 32)
        gr = torch.npu.NPUGraph()
        start = counter.n
        with torch.npu.graph(gr):
            outputs[opt] = run(opt)
        assert counter.n - start == 40 * (opt is True and enabled and n <= 32)
        graphs[opt] = gr
        print(
            "actual_branch",
            rank,
            n,
            "kernel"
            if counter.n > start
            else ("fallback" if opt is True and enabled else "native"),
            counter.n - start,
        )
    for x, y in data:
        x.copy_(rand(*x.shape))
        y.copy_(rand(*y.shape))
    ref = run(False)
    for opt, gr in graphs.items():
        for a, b in outputs[opt]:
            a.fill_(float("nan"))
            b.fill_(float("nan"))
        for _ in range(8):
            gr.replay()
        torch.npu.synchronize()
        same(outputs[opt], ref)
    start, end = [torch.npu.Event(enable_timing=True) for _ in range(2)]

    def duration(opt):
        start.record()
        for _ in range(12):
            graphs[opt].replay()
        end.record()
        end.synchronize()
        return start.elapsed_time(end) * 1000 / 12

    def pairs(b):
        ret = []
        for j in range(8):
            flip = (j % 2 == 1) ^ rev
            t = [duration(i) for i in ([b, False] if flip else [False, b])]
            ret.append(t[::-1] if flip else t)
        return ret

    if not rev:
        aa = pairs("control")
    ab = pairs(True)
    if rev:
        aa = pairs("control")
    for opt in graphs:
        same(outputs[opt], ref)
    delta = [a - b for a, b in ab]
    noise = max(abs(a - b) for a, b in aa)
    print(
        "RESULT",
        json.dumps(
            dict(
                reverse=rev,
                rank=rank,
                n=n,
                aa=aa,
                ab=ab,
                us=st.median(delta),
                noise=noise,
                wins=sum(v > 0 for v in delta),
                gain=st.median(1 - b / a for a, b in ab),
            )
        ),
    )


with torch.inference_mode():
    if enabled and not fallback:
        for n in (1, 8, 24, 32, 33, 48):
            check(torch.sigmoid(rand(n, 1)), rand(n, 2048), n <= 32)
        check(rand(8, 2)[:, :1], rand(8, 2048), False)
        check(rand(8, 1), rand(8, 4096)[:, ::2], False)
    blocks = layers(rank)
    rows = [24, 8, 32, 33, 48] if enabled else [24]
    for n in [48, 40, 33, 48] if fallback else rows:
        point(rank, blocks, n)
        rev = not rev
print("PASS", rank, enabled)
