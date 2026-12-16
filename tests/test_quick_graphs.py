import runpy
import sys
import unittest
from bisect import bisect_left
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import lab
from tools import quick_graphs as graphs
from tools import quick_submissions, startup_probe


class CompactGraphs(unittest.TestCase):
    def setUp(self):
        self.engine = dict(lab.engine_config(), language_model_only=True)
        self.prefill = {"phase": "prefill", "batch": 32, "input_len": 1024, "output_len": 1}
        self.decode = dict(self.prefill, phase="decode", output_len=64)

    def test_union_covers_chunked_prompt_and_decode_without_changing_defaults(self):
        self.assertEqual(len(graphs.DEFAULT), 51)
        for workloads, expected in [
            ([self.prefill], 32),
            ([dict(self.decode, batch=9, input_len=512)], 16),
            ([dict(self.decode, batch=9)], 24),
            ([dict(self.decode, batch=8, input_len=4096)], 32),
            ([self.prefill, self.decode], 128),
            ([self.decode, self.prefill], 128),
        ]:
            with self.subTest(workloads=workloads):
                engine = graphs.compact_engine(self.engine, workloads)
                sizes = engine["compilation_config"]["cudagraph_capture_sizes"]
                self.assertEqual(sizes, [n for n in graphs.DEFAULT if n <= expected] + [512])
                self.assertEqual(engine["worker_cls"], graphs.WORKER)
        self.assertEqual(self.engine["compilation_config"], {"cudagraph_mode": "FULL_AND_PIECEWISE"})
        self.assertNotIn("worker_cls", self.engine)

    def test_guard_rejects_every_changed_padding_target(self):
        engine = graphs.compact_engine(self.engine, [self.decode])
        sizes = engine["compilation_config"]["cudagraph_capture_sizes"]
        for n in range(1, 513):
            default_size = graphs.DEFAULT[bisect_left(graphs.DEFAULT, n)]
            if sizes[bisect_left(sizes, n)] == default_size:
                graphs.check_step(n, sizes)
            else:
                with self.assertRaisesRegex(ValueError, "实际调度"):
                    graphs.check_step(n, sizes)
        for n in (0, 513, 8192):
            graphs.check_step(n, sizes)

    def test_worker_checks_before_forward(self):
        calls = []

        class Worker:
            def execute_model(self, scheduler_output):
                calls.append(scheduler_output.total_num_scheduled_tokens)
                return "done"

        modules = {"vllm_ascend.worker.worker": SimpleNamespace(NPUWorker=Worker)}
        with patch.dict(sys.modules, modules):
            module = runpy.run_path(str(Path(graphs.__file__).with_name("quick_graph_worker.py")))
        worker = module["CompactGraphWorker"]()
        engine = graphs.compact_engine(self.engine, [self.prefill])
        worker.vllm_config = SimpleNamespace(compilation_config=SimpleNamespace(**engine["compilation_config"]))
        self.assertEqual(worker.execute_model(SimpleNamespace(total_num_scheduled_tokens=32)), "done")
        with self.assertRaisesRegex(ValueError, "实际调度"):
            worker.execute_model(SimpleNamespace(total_num_scheduled_tokens=33))
        self.assertEqual(calls, [32])

    def test_refuse_unsupported_configs_and_empty_savings(self):
        for changes in (
            {"worker_cls": "other"}, {"tensor_parallel_size": 1}, {"enable_prefix_caching": True},
            {"enforce_eager": True}, {"compilation_config": {"cudagraph_mode": "FULL"}},
            {"speculative_config": {"num_speculative_tokens": 1}}, {"language_model_only": False},
            {"max_num_batched_tokens": 4096}, {"enable_chunked_prefill": False},
            {"compilation_config": dict(self.engine["compilation_config"], cudagraph_capture_sizes=[8])},
        ):
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                graphs.compact_engine(self.engine | changes, [self.decode])
        for changes in ({"batch": 0}, {"phase": "dynamic"}, {"input_len": 513}, {"batch": 128}):
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                graphs.compact_engine(self.engine, [self.decode | changes])
        for options in ({}, {"fast_start": True, "tp2_reference": "other"}):
            with self.assertRaisesRegex(ValueError, "compact-graphs"):
                quick_submissions.screen([], "0,1", compact_graphs=True, **options)

    def test_inspection_probe_changes_only_order_on_reverse(self):
        def variants(name):
            return list(startup_probe.variants(lab.engine_config(), 0, diagnostic=name,
                                               workloads=[self.prefill, self.decode]))

        forward = variants("overlap-model-info")
        self.assertEqual([arm[0] for arm in forward], ["serial", "overlap"])
        self.assertEqual(forward[0][1:], forward[1][1:])
        self.assertEqual(forward[0][1:], variants("compact-graphs")[1][1:])
        self.assertEqual(variants("overlap-model-info-reverse"), forward[::-1])

    def test_probe_pairs_fresh_engines_and_requires_the_resolved_grid(self):
        first, second = startup_probe.variants(
            lab.engine_config(), 0, diagnostic="compact-graphs", workloads=[self.prefill, self.decode])
        self.assertEqual(first[:2], ("start", "aot"))
        self.assertEqual(second[:2], ("compact", "aot"))
        self.assertEqual(second[2], graphs.compact_engine(first[2], [self.prefill, self.decode]))
        self.assertEqual(len(second[2]["compilation_config"]["cudagraph_capture_sizes"]), 20)
        default = {"cudagraph_mode": "FULL_AND_PIECEWISE", "cudagraph_capture_sizes": graphs.DEFAULT,
                   "max_cudagraph_capture_size": 512}
        compact = dict(second[2]["compilation_config"], max_cudagraph_capture_size=512)
        graphs.check_resolved(first[2], default)
        graphs.check_resolved(second[2], compact)
        for wrong in (default, dict(compact, cudagraph_mode="NONE"), dict(compact, max_cudagraph_capture_size=128)):
            with self.assertRaisesRegex(ValueError, "实测图档位"):
                graphs.check_resolved(second[2], wrong)
