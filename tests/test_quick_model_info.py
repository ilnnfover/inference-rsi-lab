import json
import logging
import subprocess
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import worker
from tools.probes import startup, startup_probe
from tools.quick.quick_submissions import can_reuse_model_info, screen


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
        files = b"vllm_ascend/ops/linear.py\0tests/test_op.py\0vllm_ascend/envs.py\0"
        with patch("lab.git", return_value=files):
            self.assertTrue(can_reuse_model_info(self.root, settings, settings))
            envs_file = self.root / "vllm_ascend/envs.py"
            envs_file.parent.mkdir(parents=True, exist_ok=True)
            envs_file.write_text(
                'import os\nenv_variables = {\n    "VLLM_HUST_NEW": lambda: os.getenv("VLLM_HUST_NEW", "0") == "1",\n}\n'
            )
            added = {"env": {"VLLM_HUST_TEST": "0", "VLLM_HUST_NEW": "1"}}
            self.assertTrue(can_reuse_model_info(self.root, settings, added))
            envs_file.write_text(
                'import os\nenv_variables = {\n    "VLLM_HUST_NEW": lambda: os.getenv("VLLM_HUST_NEW", "1") == "1",\n}\n'
            )
            self.assertFalse(can_reuse_model_info(self.root, settings, added))
        for path in (b"models/qwen.py", b"platform.py", b"ops/__init__.py", b"ops/plugin.so"):
            with patch("lab.git", return_value=files + b"vllm_ascend/" + path + b"\0"):
                self.assertFalse(can_reuse_model_info(self.root, settings, settings))


class OverlapModelInfo(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.dest = self.root / "modelinfos" / worker.MODEL_INFO
        self.enterContext(patch.dict("os.environ", VLLM_CACHE_ROOT=str(self.root)))
        self.plan = {"quick": True, "screen_workloads": [{"phase": "decode"}], "order": ["R0", "00-0-B1"],
                     "engine": {"language_model_only": True}, "quick_compile_cache": False,
                     "overlap_model_info": True, "reuse_model_info": False}
        self.spawn = self.enterContext(patch.object(worker.subprocess, "Popen"))
        self.child = self.spawn.return_value
        self.child.wait.return_value = 0
        self.child.poll.return_value = 0

    def prepare_cache(self):
        root = Path(self.spawn.call_args.kwargs["env"]["VLLM_CACHE_ROOT"])
        self.assertNotEqual(root, self.root)
        folder = root / "modelinfos"
        folder.mkdir()
        record = folder / worker.MODEL_INFO
        record.write_text(json.dumps({"hash": "native", "modelinfo": {"architecture": worker.MODEL_CLASS}}))
        (folder / "unrelated").touch()
        return record

    def test_only_r0_imports_the_isolated_record_even_if_candidate_cannot_reuse_it(self):
        with worker.overlap_model_info(self.plan, "R0"):
            self.assertEqual(self.spawn.call_args.args[0][-1], "--inspect-model-info")
            self.child.wait.assert_not_called()
            record = self.prepare_cache()
            expected = record.read_bytes()
            self.assertFalse(self.dest.exists())
        self.assertFalse(record.exists())
        self.assertEqual(list(self.dest.parent.iterdir()), [self.dest])
        self.assertEqual(self.dest.read_bytes(), expected)
        with worker.model_info_cache(self.root, "R0", self.plan):
            pass
        self.assertEqual((self.root / "R0.modelinfo.json").read_bytes(), expected)
        for arm in ("00-0-B1", "R1"):
            with worker.overlap_model_info(self.plan, arm):
                pass
        self.spawn.assert_called_once()

    def test_pipeline_prepares_only_live_fast_start_r0_with_default_worker(self):
        engine = dict(self.plan["engine"], safetensors_load_strategy="lazy")
        plan = dict(self.plan, engine=engine, mode="live", pipeline=True)
        for change in ({"mode": "replay"}, {"compact_graphs": {}}, {"engine": self.plan["engine"]},
                       {"engine": dict(engine, compilation_config={"cudagraph_capture_sizes": [1, 2]})},
                       {"engine": dict(engine, worker_cls="custom")}):
            with self.assertRaisesRegex(ValueError, "开发预筛"), worker.overlap_model_info(plan | change, "R0"):
                self.fail("expected invalid pipeline configuration")
        for arm in ("00-0-B1", "R1"):
            with worker.overlap_model_info(plan, arm):
                pass
        self.spawn.assert_not_called()
        with worker.overlap_model_info(plan, "R0"):
            expected = self.prepare_cache().read_bytes()
        self.assertEqual(self.dest.read_bytes(), expected)
        self.spawn.assert_called_once()

    def test_scope_config_and_default(self):
        with worker.overlap_model_info({}, "R0"):
            pass
        for change in ({"quick": False}, {"cache_probe": True}, {"pipeline": True},
                       {"quick_compile_cache": True}, {"engine": {"language_model_only": False}}):
            with self.assertRaises(ValueError), worker.overlap_model_info(self.plan | change, "R0"):
                self.fail("expected scope rejection")
        for options in ({}, {"fast_start": True, "tp2_reference": self.root}):
            with self.assertRaisesRegex(ValueError, "overlap-model-info"):
                screen([], "0,1", overlap_model_info=True, **options)
        self.spawn.assert_not_called()

    def test_import_failure_and_timeout_reap_child_without_seed(self):
        self.child.poll.return_value = None
        with self.assertRaises(ImportError), worker.overlap_model_info(self.plan, "R0"):
            record = self.prepare_cache()
            raise ImportError
        self.assertFalse(record.exists())
        self.child.kill.assert_called_once()
        self.child.wait.assert_called_once_with()
        self.child.wait.side_effect = [subprocess.TimeoutExpired("inspect", 120), -9]
        with self.assertRaises(subprocess.TimeoutExpired), worker.overlap_model_info(self.plan, "R0"):
            self.prepare_cache()
        self.assertEqual(self.child.kill.call_count, 2)
        self.assertEqual(self.child.wait.call_count, 3)
        self.assertFalse(self.dest.exists())

    def test_reject_child_failure_bad_metadata_and_preexisting_seed(self):
        self.child.wait.return_value = 1
        with self.assertRaises(RuntimeError), worker.overlap_model_info(self.plan, "R0"):
            self.prepare_cache()
        self.child.wait.return_value = 0
        with self.assertRaises(ValueError), worker.overlap_model_info(self.plan, "R0"):
            self.prepare_cache().write_text("{}")
        self.assertFalse(self.dest.exists())
        self.dest.parent.mkdir()
        self.dest.write_text("existing")
        with self.assertRaises(FileExistsError), worker.overlap_model_info(self.plan, "R0"):
            self.prepare_cache()
        self.assertEqual(self.dest.read_text(), "existing")

    def test_probe_checks_cache_use_bytes_and_inclusive_time(self):
        first = SimpleNamespace(folder=self.root, plan={})
        second = SimpleNamespace(folder=self.root / "overlap", plan=self.plan)
        second.folder.mkdir()
        for trial in (first, second):
            (trial.folder / "R0.modelinfo.json").write_text("same")
            hit = " from cache" if trial is second else ""
            log = trial.folder / "R0.log"
            log.write_text(("Quick model info wait 2.5 s\n" if hit else "") +
                           f"Loaded model info for class vllm.model_executor.models.qwen3_5.{worker.MODEL_CLASS}{hit}\n")
            row = dict(startup.parse_log(log), before_engine_s=24, engine_init_s=180)
            startup_probe.check_inspection(trial, first, row)
            self.assertEqual(row["frontend_to_ready_s"], 204)
        self.assertEqual(row["model_info_wait_s"], 2.5)
        for bad in ({"model_info_hit": False}, {"model_info_wait_s": None}, {"before_engine_s": None}):
            with self.assertRaises(ValueError):
                startup_probe.check_inspection(second, first, row | bad)
        (second.folder / "R0.modelinfo.json").write_text("changed")
        with self.assertRaisesRegex(ValueError, "串行基线不一致"):
            startup_probe.check_inspection(second, first, row)
