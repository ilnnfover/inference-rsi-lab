import runpy
import sys
import tempfile
import unittest
from bisect import bisect_left
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import lab
from tools.quick import quick_graphs as graphs
from tools.quick import quick_submissions, quick_value
from tools.probes import startup_probe


class CompactGraphs(unittest.TestCase):
    def setUp(self):
        self.engine = dict(lab.engine_config(), language_model_only=True)
        self.prefill = {"phase": "prefill", "batch": 32, "input_len": 1024, "output_len": 1}
        self.decode = dict(self.prefill, phase="decode", output_len=64)

    def test_union_covers_chunked_prompt_and_decode_without_changing_defaults(self):
        self.assertEqual(len(graphs.DEFAULT), 51)
        for workloads, limit, tails in [
            ([self.prefill], 32, []),
            ([dict(self.decode, batch=9, input_len=512)], 16, []),
            ([dict(self.decode, batch=9)], 16, []),
            ([dict(self.decode, batch=8, input_len=4096)], 8, [24]),
            ([self.prefill, self.decode], 32, [80]),
            ([self.decode, self.prefill], 32, [80]),
            ([self.decode, dict(self.decode, input_len=512), dict(self.decode, input_len=2048)], 32, [48, 80, 144]),
            ([dict(self.decode, batch=128)], 128, []),
        ]:
            with self.subTest(workloads=workloads):
                engine = graphs.compact_engine(self.engine, workloads)
                sizes = engine["compilation_config"]["cudagraph_capture_sizes"]
                self.assertEqual(sizes, [n for n in graphs.DEFAULT if n <= limit] + tails + [512])
                self.assertEqual(engine["worker_cls"], graphs.WORKER)
        self.assertEqual(self.engine["compilation_config"], {"cudagraph_mode": "FULL_AND_PIECEWISE"})
        self.assertNotIn("worker_cls", self.engine)

    def test_tail_tracks_expiring_decodes_and_rounds_up_to_original_bucket(self):
        # With 1024 tokens per prompt the first four full steps finish 8, 15, 23
        # and 31 prompts. Their interleaved decodes leave 46 prompt tokens.
        for output, tail in [(1, 8192), (2, 31), (3, 54), (4, 69), (5, 77), (64, 77)]:
            self.assertEqual(graphs._last_prompt_step(32, 1024, output), tail)
        for length, target in [(512, 48), (1024, 80), (2048, 144), (4096, 272)]:
            engine = graphs.compact_engine(self.engine, [dict(self.decode, input_len=length)])
            self.assertEqual(engine["compilation_config"]["cudagraph_capture_sizes"][-2], target)

    def test_grid_covers_fifo_steps_for_fixed_requests(self):
        # Independent, request-by-request simulation. Each finished prompt
        # produces one output immediately and can then decode once per step.
        for batch in (1, 7, 16, 21, 32, 64, 96, 128):
            for length in (512, 1024, 1536, 2048, 3584, 4096):
                for output in (1, 2, 3, 7, 64):
                    workload = dict(self.decode, batch=batch, input_len=length, output_len=output)
                    engine = graphs.compact_engine(self.engine, [workload])
                    sizes = engine["compilation_config"]["cudagraph_capture_sizes"]
                    prompts = [length] * batch
                    decode = [0] * batch
                    while any(prompts):
                        budget = 8192
                        for i in range(batch):
                            if decode[i]:
                                budget -= 1
                                decode[i] -= 1
                            elif prompts[i]:
                                count = min(prompts[i], budget)
                                prompts[i] -= count
                                budget -= count
                                if not prompts[i]:
                                    decode[i] = output - 1
                        graphs.check_step(8192 - budget, sizes)
                    self.assertEqual(8192 - budget, graphs._last_prompt_step(batch, length, output))

    def test_archived_grid_is_selected_by_planner_digest(self):
        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        legacy = graphs.compact_engine(self.engine, [self.decode], legacy=True)
        sizes = legacy["compilation_config"]["cudagraph_capture_sizes"]
        self.assertEqual(sizes, [n for n in graphs.DEFAULT if n <= 128] + [512])
        base = {"engine": legacy, "screen_workloads": [self.decode],
                "compact_graphs": {"quick_graphs.py": quick_value.DENSE_GRAPH_PLANNER}}
        hashes = {}
        for arm in ("R0", "00-0-B1"):
            path = root / f"{arm}.graph.json"
            lab.save(path, dict(legacy["compilation_config"], max_cudagraph_capture_size=512))
            hashes[path.name] = lab.digest(path)
        summary = {"fast_start": True, "compact_graphs": sizes, "graph_sha256": hashes}
        quick_value.check_graphs(root, summary, base, [root])
        base["compact_graphs"]["quick_graphs.py"] = lab.digest(Path(graphs.__file__))
        with self.assertRaisesRegex(ValueError, "精简图档位"):
            quick_value.check_graphs(root, summary, base, [root])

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
        for changes in ({"batch": 0}, {"phase": "dynamic"}, {"input_len": 513}, {"batch": 512},
                        {"batch": 1025}, {"input_len": 16384}, {"output_len": 0}, {"output_len": True}):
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
        development = variants("pipeline-model-info")
        self.assertEqual([arm[0] for arm in development], ["serial", "overlap"])
        self.assertEqual(development[0][1:], development[1][1:])
        self.assertEqual(development[0][1:], variants("compact-graphs")[0][1:])
        self.assertEqual(variants("pipeline-model-info-reverse"), development[::-1])

    def test_probe_pairs_fresh_engines_and_requires_the_resolved_grid(self):
        first, second = startup_probe.variants(
            lab.engine_config(), 0, diagnostic="compact-graphs", workloads=[self.prefill, self.decode])
        self.assertEqual(first[:2], ("start", "aot"))
        self.assertEqual(second[:2], ("compact", "aot"))
        self.assertEqual(second[2], graphs.compact_engine(first[2], [self.prefill, self.decode]))
        self.assertEqual(len(second[2]["compilation_config"]["cudagraph_capture_sizes"]), 9)
        with self.assertRaisesRegex(ValueError, "dense-control"):
            startup_probe.probe(None, "0,1", dense_control=True)
        default = {"cudagraph_mode": "FULL_AND_PIECEWISE", "cudagraph_capture_sizes": graphs.DEFAULT,
                   "max_cudagraph_capture_size": 512}
        compact = dict(second[2]["compilation_config"], max_cudagraph_capture_size=512)
        graphs.check_resolved(first[2], default)
        graphs.check_resolved(second[2], compact)
        for wrong in (default, dict(compact, cudagraph_mode="NONE"), dict(compact, max_cudagraph_capture_size=128)):
            with self.assertRaisesRegex(ValueError, "实测图档位"):
                graphs.check_resolved(second[2], wrong)
