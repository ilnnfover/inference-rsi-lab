"""The compilation probe must not change worker policy outside the memory profile."""

import gc
import io
import json
import runpy
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import lab
from tools import compile_gc, quick_graphs, startup_probe


class CompileGC(unittest.TestCase):
    def setUp(self):
        self.before = (700, 10, 10)
        self.tuned = (compile_gc.YOUNG_LIMIT, 10, 10)
        self.addCleanup(gc.set_threshold, *gc.get_threshold())
        self.addCleanup(gc.enable if gc.isenabled() else gc.disable)
        gc.enable()
        gc.set_threshold(*self.before)
        self.callbacks = gc.callbacks.copy()

    def test_threshold_is_scoped_even_on_profile_error(self):
        for tune, expected in ((False, self.before), (True, self.tuned)):
            with (self.assertRaisesRegex(RuntimeError, "profile failed"),
                  compile_gc.profile_collections(tune) as row):
                self.assertEqual(gc.get_threshold(), expected)
                self.assertTrue(gc.isenabled())
                gc.collect(0)
                raise RuntimeError("profile failed")
            self.assertEqual(self.before, gc.get_threshold())
            self.assertEqual(gc.callbacks, self.callbacks)
            self.assertGreaterEqual(row["collections"][0], 1)
            self.assertAlmostEqual(sum(row["generation_s"]), row["gc_s"])
            self.assertGreaterEqual(row["profile_s"], row["gc_s"])

    def test_never_overrides_disabled_or_higher_threshold(self):
        for enabled, limit in ((False, 700), (True, 0), (True, 65536)):
            if enabled:
                gc.enable()
            else:
                gc.disable()
            gc.set_threshold(limit, 17, 25)
            with compile_gc.profile_collections(True) as row:
                self.assertEqual(gc.get_threshold(), (limit, 17, 25))
                self.assertEqual(gc.isenabled(), enabled)
            self.assertEqual(row["before"], row["active"])
            self.assertEqual(row["restored"], row["before"])
            self.assertEqual(self.callbacks, gc.callbacks)

    def test_variants_change_only_worker_and_order(self):
        wl = [{"phase": "decode", "batch": 32, "input_len": 1024, "output_len": 64}]
        engine = lab.engine_config()

        def conditions(suffix):
            return list(startup_probe.variants(engine, 0, diagnostic="compile-gc" + suffix, workloads=wl))

        forward = conditions("")
        self.assertEqual(conditions("-reverse"), forward[::-1])
        self.assertEqual([item[:2] for item in forward], [("default", "aot"), ("tuned", "aot")])
        expected = quick_graphs.compact_engine(
            dict(engine, language_model_only=True, safetensors_load_strategy="lazy"), wl)
        for (_, _, config), worker in zip(forward, ("ProfileWorker", "TunedWorker"), strict=True):
            self.assertEqual(config, dict(expected, worker_cls=f"tools.compile_gc_worker.{worker}"))
        self.assertNotIn("worker_cls", engine)

    def test_comparison_is_always_tuned_over_default(self):
        path = Path("diagnostic")
        workloads = [{"primary": "tpot_s", "noise_floor": .01}]
        ranks = [{"before": list(self.before), "rank": i, "gc_s": 3., "profile_s": 50.,
                  "peak_rss_kib": 888, "kv_bytes": 777} for i in (0, 1)]
        base = {"variant": "default", "compile_gc": ranks, "capture_sizes": [1, 512],
                "compile_s": 47., "frontend_to_ready_s": 222., "engine_init_s": 200., "process_s": 270.}
        tuned = dict(base, variant="tuned", compile_s=46., process_s=272.,
                     compile_gc=[dict(row, gc_s=1., peak_rss_kib=999) for row in ranks])
        pair = {"requests": 4, "planned": 4, "mismatches": [], "median": {"tpot_s": 1.02}}
        with patch("tools.quick_submissions.compare_files", return_value=pair) as check:
            for arms in ([base, tuned], [tuned, base]):
                result = compile_gc.compare(path, arms, workloads)
                check.assert_called_with(path / "default/0/R0.jsonl", path / "tuned/0/R0.jsonl", workloads[0])
                self.assertEqual(result["saved"]["process_s"], -2.)
                self.assertEqual(result["saved"]["compile_s"], 1.)
                self.assertFalse(result["workloads"][0]["within_noise"])
                self.assertEqual(result["ranks"][0]["peak_rss_delta_kib"], 111)
            pair["mismatches"] = [[0, 0]]
            with self.assertRaisesRegex(ValueError, "逐请求"):
                compile_gc.compare(path, [base, tuned], workloads)

    def test_worker_restores_before_first_capture_and_log_requires_two_ranks(self):
        class Stub:
            def determine_available_memory(self):
                self.observed = gc.get_threshold()
                gc.collect(0)
                return 123456

            def execute_model(self, output):
                return gc.get_threshold()

        modules = {"vllm_ascend.worker.worker": SimpleNamespace(NPUWorker=Stub)}
        with patch.dict(sys.modules, modules):
            sys.modules.pop("tools.quick_graph_worker", None)
            workers = runpy.run_path(str(Path(compile_gc.__file__).with_name("compile_gc_worker.py")))
        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        path = root / "R0.log"
        stream = io.StringIO()
        for rank in (0, 1):
            worker = workers["TunedWorker"]()
            worker.rank = rank
            worker.vllm_config = SimpleNamespace(compilation_config=SimpleNamespace(cudagraph_capture_sizes=[1, 512]))
            with redirect_stdout(stream):
                self.assertEqual(worker.determine_available_memory(), 123456)
            self.assertEqual(worker.observed, self.tuned)
            self.assertEqual(worker.execute_model(SimpleNamespace(total_num_scheduled_tokens=1)), self.before)
            with self.assertRaisesRegex(ValueError, "图档位"):
                worker.execute_model(SimpleNamespace(total_num_scheduled_tokens=32))
        path.write_text(stream.getvalue())
        rows = compile_gc.read_profiles(path, True)
        self.assertEqual([r["rank"] for r in rows], [0, 1])
        with self.assertRaises(ValueError):
            compile_gc.read_profiles(path, False)
        for bad in (rows[:1], [*rows, rows[0]], [rows[0], dict(rows[1], restored=list(self.tuned))],
                    [rows[0], dict(rows[1], gc_s=999)]):
            path.write_text("".join("rank " + compile_gc.MARKER + json.dumps(r) + "\n" for r in bad))
            with self.assertRaises(ValueError):
                compile_gc.read_profiles(path, True)
