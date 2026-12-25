import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from tools.probes import startup_probe
from tools.tp2 import tp2_cpu


class TP2CpuTest(unittest.TestCase):
    def test_audit_isolated_from_shard_loading(self):
        variants = list(startup_probe.variants({}, 0, diagnostic="tp2-native"))
        self.assertEqual(variants, [("native", "aot", {
            "language_model_only": True, "safetensors_load_strategy": "lazy",
            "worker_cls": "tools.tp2.tp2_native.NativeAuditWorker",
        })])
        with self.assertRaises(ValueError):
            list(startup_probe.variants({}, 0, shards=object(), diagnostic="tp2-native"))

    def setUp(self):
        self.record = {"shape": [2, 3], "dtype": "torch.bfloat16", "sha256": "a" * 64}
        self.native = {"complete": True, "tensors": {
            "a": {**self.record, "exact_aliases": True, "aliases": ["a", "alias"]},
        }}

    def test_missing_extra_and_same_shape_different_value(self):
        result = tp2_cpu.compare({"alias": self.record}, self.native)
        self.assertEqual(result, {"checked": 1, "native": 1, "aliases": 1, "differences": []})
        for key, value in (("shape", [3, 2]), ("dtype", "torch.float32"), ("sha256", "b" * 64)):
            result = tp2_cpu.compare({"a": {**self.record, key: value}}, self.native)
            self.assertEqual(result["differences"], [["a", key]])
        changes = tp2_cpu.compare({"b": self.record}, self.native)
        self.assertEqual(changes["differences"], [["a", "missing"], ["b", "extra"]])

    def test_no_missing_or_ambiguous_aliases(self):
        values = {"a": self.record}
        with self.assertRaises(ValueError):
            tp2_cpu.compare({"alias": self.record, **values}, self.native)
        with self.assertRaises(ValueError):
            tp2_cpu.compare(values, dict(self.native, complete=False))
        for change in ({"exact_aliases": False}, {"aliases": ["alias"]}, {"aliases": ["a", "a"]}):
            invalid = {**self.native["tensors"]["a"], **change}
            with self.assertRaises(ValueError):
                tp2_cpu.compare(values, {"complete": True, "tensors": {"a": invalid}})

    def test_capture_cleans_up_and_refuses_nested_use(self):
        with tempfile.TemporaryDirectory() as directory, patch.dict(os.environ, {}, clear=True):
            root = Path(directory)
            with self.assertRaisesRegex(RuntimeError, "interrupted"), tp2_cpu.capture_directory(root):
                self.assertEqual(Path(os.environ[tp2_cpu.ENV]), root.resolve())
                with self.assertRaises(ValueError), tp2_cpu.capture_directory(root):
                    self.fail("nested capture")
                raise RuntimeError("interrupted")
            self.assertNotIn(tp2_cpu.ENV, os.environ)

    def test_checkpoint_requires_supported_architecture(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "model.safetensors.index.json").write_text(json.dumps({"weight_map": {}}))
            (root / "config.json").write_text(json.dumps({"architectures": ["unknown"], "text_config": {}}))
            with self.assertRaisesRegex(ValueError, "Qwen3.5"):
                tp2_cpu.Checkpoint(root)
