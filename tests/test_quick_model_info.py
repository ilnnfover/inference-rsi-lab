import json
import logging
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import worker
from tools.quick_submissions import can_reuse_model_info


class QuickModelInfo(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.seed = self.root / "R0.modelinfo.json"
        self.plan = {
            "quick": True, "reuse_model_info": True, "screen_workloads": [{"phase": "decode"}],
            "order": ["R0", "00-0-B1", "R1"],
        }
        self.data = json.dumps({"hash": "abc", "modelinfo": {"architecture": worker.MODEL_CLASS}})

    def test_one_way_seed_only(self):
        for arm in self.plan["order"]:
            root = self.root / arm
            root.mkdir()
            cache = root / "modelinfos" / worker.MODEL_INFO
            with (
                patch.dict("os.environ", VLLM_CACHE_ROOT=str(root)),
                worker.model_info_cache(self.root, arm, self.plan),
            ):
                if arm == "R0":
                    self.assertFalse(cache.exists())
                    cache.parent.mkdir()
                    cache.write_text(self.data)
                    (cache.parent / "other.json").touch()
                    (root / "torch_compile_cache").mkdir()
                else:
                    self.assertEqual(list(root.iterdir()), [cache.parent])
                    self.assertEqual(list(cache.parent.iterdir()), [cache])
                    self.assertEqual(cache.read_text(), self.data)
                    # Simulate vLLM regenerating stale metadata in a candidate process.
                    cache.write_text("changed")
            self.assertEqual(self.seed.read_text(), self.data)

    def test_no_export_on_failure_and_no_cache_fallback(self):
        logger = logging.getLogger("vllm.model_executor.models.registry")
        previous = (logger.level, list(logger.handlers))
        with patch.dict("os.environ", VLLM_CACHE_ROOT=str(self.root)):
            with self.assertRaisesRegex(RuntimeError, "init failed"), worker.model_info_cache(self.root, "R0", self.plan):
                raise RuntimeError("init failed")
            self.assertEqual(previous, (logger.level, logger.handlers))
            for arm in self.plan["order"]:
                with worker.model_info_cache(self.root, arm, self.plan):
                    self.assertFalse((self.root / "modelinfos").exists())
            self.assertFalse(self.seed.exists())

    def test_refuses_foreign_or_unsafe_model_info(self):
        for contents in ("{}", "x" * 16385, self.data.replace(worker.MODEL_CLASS, "OtherModel")):
            self.seed.write_text(contents)
            with self.assertRaises(ValueError):
                worker.read_model_info(self.seed)
        target = self.root / "other"
        target.write_text(self.data)
        self.seed.unlink()
        self.seed.symlink_to(target)
        with self.assertRaises(ValueError):
            worker.read_model_info(self.seed)

    def test_explicit_quick_only(self):
        with worker.model_info_cache(self.root, "profile", {}):
            self.assertFalse(self.seed.exists())
        for changed in ({"quick": False}, {"cache_probe": True}, {"screen_workloads": []}, {"order": ["R1"]}):
            with self.assertRaises(ValueError), worker.model_info_cache(self.root, "R0", self.plan | changed):
                self.fail("expected Quick scope check")

    def test_patch_scope_and_environment(self):
        settings = {"env": {"VLLM_HUST_TEST": "0"}}
        self.assertFalse(can_reuse_model_info(self.root, settings, {"env": {"VLLM_HUST_TEST": "1"}}))
        files = b"vllm_ascend/ops/linear.py\0tests/test_op.py\0vllm_ascend/ascend_config.py\0"
        with patch("lab.git", return_value=files):
            self.assertTrue(can_reuse_model_info(self.root, settings, settings))
        for path in (b"models/qwen.py", b"platform.py", b"ops/__init__.py", b"ops/plugin.so"):
            with patch("lab.git", return_value=files + b"vllm_ascend/" + path + b"\0"):
                self.assertFalse(can_reuse_model_info(self.root, settings, settings))
