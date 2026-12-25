"""Exercise rank-local reconstruction and file traversal on CPU tensors."""

import tempfile
import threading
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest.mock import patch

import torch
from safetensors import safe_open

from tools.tp2 import tp2_cache, tp2_cpu, tp2_pack, tp2_pipeline
from tools.tp2 import tp2_slices as slices
from tools.tp2.tp2_cache import write_safetensors


class Slices(unittest.TestCase):
    def test_rank_threads_use_the_controller_limit(self):
        previous = torch.get_num_threads()
        self.addCleanup(torch.set_num_threads, previous)
        threads = tp2_pipeline.cpu_runtime()["threads"]
        barrier = threading.Barrier(2, timeout=10)

        def rank(_):
            barrier.wait()
            return torch.get_num_threads()

        with ThreadPoolExecutor(max_workers=2) as pool:
            self.assertEqual(list(pool.map(rank, (0, 1))), [threads, threads])
        self.assertLessEqual(threads, 4)

    def test_sealed_readback_and_different_content(self):
        engine = {"tensor_parallel_size": 2, "dtype": "bfloat16"}
        items = [("z", torch.arange(12).reshape(3, 4).T.bfloat16()), ("a", torch.tensor(1.0))]
        reference = {k: {**tp2_cpu.describe(t), "aliases": [k], "exact_aliases": True} for k, t in items}
        refs = [{"rank": rank, "complete": True, "tensors": reference} for rank in (0, 1)]
        with tempfile.TemporaryDirectory() as folder:
            engine["model"] = folder
            (Path(folder) / "sample.safetensors").write_bytes(b"sample")
            with (
                patch.object(tp2_cache, "memory_available", return_value=20 * tp2_cache.GIB),
                tp2_cache.temporary_shards(engine, parts=2) as shards,
            ):
                root = shards.root
                counts = {r: tp2_pack.write_rank(shards, items, r, refs[r], max_bytes=64) for r in (0, 1)}
                self.assertEqual(counts, {0: 1, 1: 1})
                self.assertEqual(shards.seal_parts(counts)["parts"], 2)
                checks = tp2_pack.verify_parts(shards, counts, refs, 2)
                self.assertEqual([x["checked"] for x in checks], [2, 2])
                reference["z"]["sha256"] = "b" * 64
                with self.assertRaisesRegex(ValueError, "内容不符"):
                    tp2_pack.verify_parts(shards, counts, refs, 2)
                next(iter(shards.sizes)).unlink()
                with self.assertRaisesRegex(ValueError, "目录发生变化"):
                    shards.check()
            self.assertFalse(root.exists())

    def test_reject_incomplete_and_reshaped_state(self):
        tensor = torch.zeros(2, 3)
        ref = {"tensors": {"x": tp2_cpu.describe(tensor)}}
        for items in ([], [("x", tensor.T)], [("x", tensor.bfloat16())], [("y", tensor)]):
            with self.assertRaises(ValueError):
                tp2_pack.write_rank(None, items, 0, ref)

    def test_streamed_digest_order_and_aliases(self):
        first = torch.arange(48).reshape(4, 12).bfloat16()
        items = [("a", first[:, ::2]), ("b", first.T), ("c", torch.zeros(2))]
        sequential, size = tp2_cpu.fingerprint(items)
        for count in (2, 3, 4):
            actual, actual_size = tp2_cpu.fingerprint(iter(items), count)
            self.assertEqual(list(actual), ["a", "b", "c"])
            self.assertEqual(actual, sequential)
            self.assertEqual(actual_size, size)
        self.assertEqual(size, sum(t.nbytes for _, t in items))
        self.assertEqual(sequential["a"]["sha256"], slices.describe(first[:, ::2])["sha256"])
        with self.assertRaisesRegex(ValueError, "重复"):
            tp2_cpu.fingerprint(items + [items[0]], 3)
        with self.assertRaisesRegex(ValueError, "BF16"):
            tp2_cpu.fingerprint([("a", torch.ones(2, dtype=torch.int32))], 2)
        with self.assertRaisesRegex(ValueError, "并发"):
            tp2_cpu.fingerprint(items, 0)

    def test_unpacked_moe_and_conv(self):
        class Tiny:
            layers = ("linear_attention", "full_attention")
            projections = (2, 2, 4)

            def read(self, name):
                if name.endswith("experts.gate_up_proj"):
                    return torch.arange(48).bfloat16().reshape(2, 8, 3)
                if name.endswith("experts.down_proj"):
                    return torch.arange(24).bfloat16().reshape(2, 3, 4)
                if name.endswith("conv1d.weight"):
                    return torch.arange(24).bfloat16().reshape(8, 1, 3)
                return torch.arange(32).bfloat16().reshape(8, 4)

        state = [dict(tp2_cpu.reconstruct(Tiny(), rank)) for rank in range(2)]
        name = slices.PREFIX + "0.linear_attn.conv1d.weight"
        self.assertEqual(state[0][name][:, 0, 0].tolist(), [0, 6, 12, 15])
        self.assertEqual(state[1][name][:, 0, 0].tolist(), [3, 9, 18, 21])
        self.assertEqual(state[0][slices.GATE][0, :, 0].tolist(), [0, 3, 12, 15])
        self.assertEqual(state[1][slices.GATE][1, :, 0].tolist(), [30, 33, 42, 45])
        self.assertEqual(state[1][slices.DOWN][0, 0, :].tolist(), [2, 3])
        for name in ("k", "v", "q", "prob"):
            scale = state[0][slices.PREFIX + f"1.self_attn.attn._{name}_scale"]
            self.assertEqual((scale.shape, scale.dtype, scale.item()), ((), torch.float32, 1.0))
        self.assertIn(slices.PREFIX + "0.mlp.experts.routed_experts.w13_weight", state[0])

    def test_projection_order_and_aliases(self):
        q, k, v = (torch.arange(n * 3).reshape(n, 3).bfloat16() + i for i, n in enumerate((8, 4, 4)))
        partitions = [slices.merged([q, k, v], r).split([4, 2, 2]) for r in (0, 1)]
        for a, b, original in zip(*partitions, (q, k, v), strict=True):
            self.assertTrue(torch.equal(torch.cat((a, b)), original))
        state = {slices.QKV: q, "part": q[:1], "same": q.clone()}
        self.assertEqual(slices.aliases(state)[slices.QKV], ["part"])
        self.assertNotEqual(slices.describe(q), slices.describe(q + 1))
        for dim in (1, 2):
            w = torch.randn(5, 4, 6).bfloat16()
            self.assertTrue(torch.equal(torch.cat([slices.divided(w, r, dim) for r in (0, 1)], dim), w))

    def test_real_safetensors_order(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "probe.safetensors"
            with path.open("xb") as out:
                write_safetensors(out.fileno(), {"z": ("BF16", [1], memoryview(b"12")),
                                                  "a": ("BF16", [1], memoryview(b"34"))})
            with safe_open(path, framework="pt") as f:
                self.assertEqual(f.keys(), ["a", "z"])
                self.assertEqual(f.offset_keys(), ["z", "a"])
                self.assertEqual({n: slices.describe(f.get_tensor(n)) for n in f.keys()},  # noqa: SIM118
                                 {n: slices.describe(f.get_tensor(n)) for n in f.offset_keys()})


if __name__ == "__main__":
    unittest.main()
