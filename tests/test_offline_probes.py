"""Standalone cache and MoE diagnostics need neither the old worker nor a queue."""

import tempfile
import unittest
from pathlib import Path

from tools.probes import cache_audit, fit_moe_rates


class OfflineProbes(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))

    def test_moe_rates_require_a_complete_matching_replay(self):
        data = self.root / "moe.csv"
        header = "index,active_experts,us1,us2,us3,median_us\n"
        rows = [f"{i},80,4,6,5,5\n" for i in range(481)]
        identity = dict(
            phase="decode",
            tp=2,
            ep=False,
            dtype="bfloat16",
            batch=32,
            output_len=512,
            hardware="910B2",
            model_sha256="m",
            base="b",
            host="h",
            input_len=1024,
        )
        data.write_text(header + "".join(rows))
        result = fit_moe_rates.fit(data, identity)
        self.assertEqual(result["samples"], 481)
        self.assertEqual(result["mean_us"], 5)
        with self.assertRaises(ValueError):
            fit_moe_rates.fit(data, dict(identity, ep=True))
        data.write_text(header + "".join(rows[:-1]))
        with self.assertRaises(ValueError):
            fit_moe_rates.fit(data, identity)

    def test_inventory_distinguishes_graph_dump_from_artifact(self):
        folder = self.root / "torch_compile_cache/hash/rank_0_0/backbone"
        folder.mkdir(parents=True)
        (folder / "computation_graph.py").write_text("triton_kernel_wrapper_mutation(kernel_idx=0)")
        (folder / "vllm_compile_cache.py").write_text("raise RuntimeError('do not execute')")
        graph = folder / "artifact_compile_range_1_8192_subgraph_0"
        graph.write_bytes(b"data")
        result = cache_audit.audit([], self.root)["cache"]
        self.assertEqual(result["index_markers"], {"graph_dump": 1})
        self.assertFalse(result["blocked"])
        self.assertEqual(result["artifacts"], [graph.relative_to(self.root).as_posix()])
        graph.write_bytes(b"x" * (1024 * 1024 - 1) + b"kernel_idx")
        self.assertEqual(cache_audit.audit([], self.root)["cache"]["blocked"], result["artifacts"])
        (folder / "alias").symlink_to(graph)
        with self.assertRaisesRegex(ValueError, "链接"):
            cache_audit.inventory(self.root)
