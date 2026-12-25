import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import lab
import worker
from tools.quick import quick_submissions
from tools.probes import startup, startup_probe


class QuickCompileCache(unittest.TestCase):
    def setUp(self):
        self.plan = {
            "quick": True, "quick_compile_cache": False, "engine": {"enforce_eager": False},
            "screen_workloads": [{"phase": "prefill"}], "order": ["R0", "00-0-B1", "R1"],
        }

    def test_opt_in_keeps_aot_for_all_arms(self):
        for enabled in (False, True):
            for arm in self.plan["order"]:
                with patch.dict(os.environ, {}, clear=True):
                    worker.configure_compile_cache(dict(self.plan, quick_compile_cache=enabled), arm)
                    self.assertEqual(os.environ["VLLM_USE_AOT_COMPILE"], "1")
                    self.assertEqual(os.environ["VLLM_DISABLE_COMPILE_CACHE"], "0" if enabled else "1")

    def test_startup_probe_compiler_scope(self):
        plan = dict(self.plan, shared_reference=True, order=["R0"], startup_compiler="jit")
        with patch.dict(os.environ, {}, clear=True):
            worker.configure_compile_cache(plan, "R0")
            self.assertEqual(os.environ["VLLM_USE_AOT_COMPILE"], "0")
            self.assertEqual(os.environ["VLLM_DISABLE_COMPILE_CACHE"], "1")
        for change in ({"shared_reference": False}, {"order": ["R0", "R1"]}, {"startup_compiler": "unknown"},
                       {"quick_compile_cache": True}, {"quick": False}):
            with self.assertRaises(ValueError):
                worker.configure_compile_cache(plan | change, "R0")
        with self.assertRaises(ValueError):
            worker.configure_compile_cache(plan, "00-0-B1")

    def test_startup_probe_variants(self):
        config = {"enforce_eager": False, "enable_prefix_caching": False}
        runs = list(startup_probe.variants(config, 4))
        self.assertEqual(runs[0][1:], runs[-1][1:])
        self.assertEqual(runs[1][2], runs[3][2])
        self.assertEqual(runs[4][2], runs[0][2])
        self.assertEqual(runs[2][2]["model_loader_extra_config"]["num_threads"], 4)
        self.assertEqual(len(list(startup_probe.variants(config, 0))), 5)
        self.assertNotIn("language_model_only", config)
        for bad in ({"enforce_eager": True}, {"enable_prefix_caching": True}, {"safetensors_load_strategy": "eager"}):
            with self.assertRaises(ValueError):
                list(startup_probe.variants(bad, 0))

    def test_default_untouched_and_non_screen_rejected(self):
        with patch.dict(os.environ, {"VLLM_USE_AOT_COMPILE": "0"}, clear=True):
            worker.configure_compile_cache({}, "profile")
            self.assertEqual(dict(os.environ), {"VLLM_USE_AOT_COMPILE": "0"})
            with self.assertRaisesRegex(ValueError, "冲突"):
                worker.configure_compile_cache(self.plan, "R0")
        with (
            patch.dict(os.environ, {"VLLM_FORCE_AOT_LOAD": "1"}, clear=True),
            self.assertRaisesRegex(ValueError, "冲突"),
        ):
            worker.configure_compile_cache(self.plan, "R0")
        for change in ({"quick": False}, {"screen_workloads": []}, {"cache_probe": True},
                       {"engine": {"enforce_eager": True}}, {"quick_compile_cache": "0"}):
            with self.assertRaises(ValueError):
                worker.configure_compile_cache(self.plan | change, "R0")
        with self.assertRaisesRegex(ValueError, "仅限 Quick"):
            worker.configure_compile_cache(self.plan, "00-0-B0")
        with self.assertRaisesRegex(ValueError, "只对照一项"):
            quick_submissions.screen([], "0,1", check_text=True, compile_cache="check")

    def test_log_signals_and_standalone_control(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            control = root / "default"
            control.mkdir()
            lab.save(control / "plan.json", dict(self.plan, order=["R0"], quick_compile_cache=True))
            lab.save(root / "plan.json", dict(self.plan, order=["R0", "00-0-B1"]))
            lab.save(root / "quick.json", {"total_card_minutes": 27.5})
            lab.save(root / "compile_cache_check.json", {"tokens_match": True})
            for folder, arm in ((control, "R0"), (root, "R0"), (root, "00-0-B1")):
                lab.save(folder / f"{arm}.command.json", {"exit_code": 0, "process_s": 270})
            (control / "R0.log").write_text(
                "Using cache directory: /tmp/example for vLLM's torch.compile\n"
                "unable to save AOT compiled function to rank_0\n"
                "unable to save AOT compiled function to rank_1\n"
            )
            (root / "R0.log").write_text("vLLM's torch.compile cache is disabled.\n")
            (root / "00-0-B1.log").write_text("Quick AOT compile enabled, compile cache enabled False\n")
            summary = startup.report(root)
            self.assertEqual(summary["resident_screen"]["total_card_minutes"], 27.5)
            self.assertEqual(summary["resident_screen"]["extra_control_starts"], 1)
            self.assertEqual(summary["observed_process_card_min"], 27)
            self.assertTrue(summary["compile_cache_check"]["tokens_match"])
            self.assertNotIn("control", summary)
            before, after, unknown = summary["arms"]
            self.assertEqual(before["folder"], "default")
            self.assertIs(before["compile_cache_enabled"], True)
            self.assertIs(after["compile_cache_enabled"], False)
            self.assertIsNone(unknown["compile_cache_enabled"])
            self.assertEqual([before["aot_save_failures"], after["aot_save_failures"]], [2, 0])
