"""Exercise rank-local reconstruction and file traversal on CPU tensors."""

import tempfile
import unittest
from pathlib import Path

import torch
from safetensors import safe_open

from tools import tp2_slices as slices
from tools.tp2_cache import write_safetensors


class Slices(unittest.TestCase):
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
