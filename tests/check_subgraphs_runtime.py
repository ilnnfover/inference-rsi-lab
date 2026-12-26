"""Opt-in CPU exercise for the pinned vLLM and Ascend stack. See docs/probes/cache_probe.md."""

import json
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch
from torch._functorch._aot_autograd import autograd_cache
from vllm.compilation import backends
from vllm_ascend.compilation import compiler_interface as ascend
from vllm_ascend_split_batch import aot_cache_guard_plugin

from tools.replay import subgraphs


def region(x):
    return torch.sin(x) + 1


class RuntimeSubgraphs(unittest.TestCase):
    def test_diagnostic_fingerprints(self):
        x = torch.randn(4, 4)
        gm = torch.fx.symbolic_trace(lambda a: a + 1)
        first = subgraphs.fingerprints(gm, [x, x], {"fusion": True})
        for other in ([x, x.T], [x, x.clone()]):
            changed = subgraphs.fingerprints(gm, other, {"fusion": True})
            self.assertNotEqual(first["input_layout"], changed["input_layout"])
        gm2 = torch.fx.symbolic_trace(lambda a: a + 2)
        second = subgraphs.fingerprints(gm2, [x, x], {"fusion": False})
        self.assertEqual(first["operations"], second["operations"])
        self.assertNotEqual(first["arguments"], second["arguments"])
        self.assertNotEqual(first["options"], second["options"])

    @torch.inference_mode()
    def test_repeated_region_and_stride_guard(self):
        root = Path(__file__).resolve().parents[1]
        self.assertTrue(Path(ascend.__file__).resolve().is_relative_to((root / "engine").resolve()))
        self.assertTrue(aot_cache_guard_plugin.install())
        settings = SimpleNamespace(ascend_compilation_config=SimpleNamespace(enable_npugraph_ex=False))
        config = SimpleNamespace(use_inductor_graph_partition=False)
        with patch.object(backends, "make_compiler", return_value=ascend.AscendCompiler()):
            manager = backends.CompilerManager(config)
        events = []
        passes = []

        def identity(gm):
            # Independently check how often the backend reaches its graph pass.
            passes.append(1)
            return gm

        def backend(gm, inputs):
            return manager.compile(gm, list(inputs), {ascend.COMPILATION_PASS_KEY: identity},
                                   config, backends.Range(1, 8192))

        observed = subgraphs.trace(backends.CompilerManager.compile, autograd_cache,
                                   backends.StopCompiling, 0, events.append)
        graph = torch.fx.symbolic_trace(lambda x: (region(x),))
        samples = [torch.randn(4, 4) for _ in range(4)]
        with (
            patch.object(ascend, "get_ascend_config", return_value=settings),
            patch.object(backends.CompilerManager, "compile", observed),
        ):
            regional = torch.compile(region, backend=backend, fullgraph=True, dynamic=False)
            for name, expected in (("direct", 4), ("regional", 1), ("stride_change", 1)):
                events.clear()
                passes.clear()
                for sample in samples:
                    x = sample.T if name == "stride_change" else sample
                    result = backend(graph, [x])(x)[0] if name == "direct" else regional(x)
                    torch.testing.assert_close(result, region(x))
                group, = subgraphs.summarize(events, [0])
                print(json.dumps({"case": name, **group}), flush=True)
                self.assertEqual(len(passes), expected)
                self.assertEqual(group["backend_compiles"], expected)


if __name__ == "__main__":
    unittest.main()
