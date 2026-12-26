"""Exercise the opt-in TP worker without loading vLLM or a device."""
import json
import os
import sys
import tempfile
import unittest
from importlib import import_module
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import patch

from tests.test_capture import step


class Probe(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.enterContext(patch.dict(os.environ, RSI_MOE_ROUTE_DIR=str(self.root),
                                     VLLM_HUST_MOE_DECODE_DISPATCH="1", VLLM_HUST_GMM_ROUTE_TRACE_DIR=""))
        self.ctx = NS(batch_descriptor="one", cudagraph_runtime_mode=NS(name="FULL"))
        self.active = True
        self.rows = 1
        self.branch = 2
        self.calls = 2

        class Dispatcher:
            @property
            def use_decode_dispatch(worker):
                return self.active

            def token_dispatch(worker, token_dispatch_input):
                return NS(group_list_type=self.branch)

        class Graph:
            pass

        class Wrapper:
            runtime_mode = self.ctx.cudagraph_runtime_mode

            def __init__(worker):
                worker.concrete_aclgraph_entries = {}

            def __call__(worker):
                key = self.ctx.batch_descriptor
                entries = worker.concrete_aclgraph_entries
                if self.ctx.cudagraph_runtime_mode != worker.runtime_mode or key not in entries:
                    for _ in range(self.calls):
                        inputs = NS(hidden_states=NS(shape=(self.rows, 2048)))
                        Dispatcher().token_dispatch(token_dispatch_input=inputs)
                    if self.ctx.cudagraph_runtime_mode == worker.runtime_mode:
                        entries[key] = NS(aclgraph=Graph())
                return "ok"

        class Worker:
            profiler_config = None
            model_config = NS(hf_text_config=NS(num_hidden_layers=2))
            rank = 1

            def compile_or_warm_up_model(worker):
                return self.graph()

            def execute_model(worker, scheduler_output):
                return self.graph()

            def shutdown(worker):
                pass

        self.graph = Wrapper()
        self.dispatcher = Dispatcher
        self.original = Dispatcher.token_dispatch
        self.enterContext(patch.dict(sys.modules, {
            "vllm_ascend.worker.worker": NS(NPUWorker=Worker),
            "vllm_ascend.ops.fused_moe.token_dispatcher": NS(
                TokenDispatcherWithAllGather=Dispatcher,
                EXPERT_TOKEN_NUMS_TYPE_COUNT=1, EXPERT_TOKEN_NUMS_TYPE_SPARSE=2),
            "vllm_ascend.compilation.acl_graph": NS(ACLGraphWrapper=Wrapper),
            "vllm.forward_context": NS(get_forward_context=lambda: self.ctx),
        }))
        self.worker = import_module("tools.probes.moe_route").RouteWorker()
        self.addCleanup(self.worker.shutdown)

    def logs(self):
        return [json.loads(row) for row in (self.root / "rank1.jsonl").read_text().splitlines()]

    def test_replay_counts_tail_and_decode_separately(self):
        self.assertEqual(self.worker.compile_or_warm_up_model(), "ok")
        self.assertEqual(self.logs(), [])
        self.branch = 1
        rid = "0:0-0-01234567"
        self.worker.execute_model(step(7, prompt=8, rid=rid))
        self.worker.execute_model(step(8, rid=rid))
        tail, decode = self.logs()
        self.assertEqual([tail["phase"], decode["phase"]], ["prefill", "decode"])
        self.assertEqual([tail["step"], decode["step"]], [1, 2])
        for row in (tail, decode):
            self.assertTrue(row["replayed"])
            self.assertEqual((row["mode"], row["rows"], row["rank"]), ("FULL", 1, 1))
            self.assertEqual(row["request_ids"], ["0:0-0"])
            self.assertEqual(row["scheduled"], [1])
            self.assertEqual((row["hit"], row["unknown"], row["expected"]), (2, 0, 2))
        self.graph.concrete_aclgraph_entries["one"].aclgraph = type("NewGraph", (), {})()
        self.worker.execute_model(step(9, rid=rid))
        self.assertEqual(self.logs()[-1]["unknown"], 2)

    def test_eager_fallback_missing_call_and_no_private_id(self):
        self.ctx.cudagraph_runtime_mode = NS(name="NONE")
        self.branch = 1
        self.rows = 2
        self.worker.compile_or_warm_up_model()
        self.worker.execute_model(step(0, prompt=1, rid="private"))
        self.calls = 1
        self.active = False
        self.worker.execute_model(step(1, rid="private"))
        native, partial = self.logs()
        self.assertEqual(native["fallback"], {"multi": 2})
        self.assertEqual(native["request_ids"], ["unknown"])
        self.assertFalse(native["replayed"])
        self.assertEqual((partial["hit"], partial["unknown"], partial["expected"]), (0, 1, 2))
        self.assertEqual(partial["fallback"], {"config": 1})
        self.assertIs(self.dispatcher.token_dispatch, self.original)

    def test_disabled_arm_and_rollback_keep_observed_dispatch(self):
        os.environ["VLLM_HUST_MOE_DECODE_DISPATCH"] = "0"
        self.active = False
        self.branch = 1
        self.worker.compile_or_warm_up_model()
        self.worker.execute_model(step(0, prompt=1, rid="3:-1-0"))
        self.ctx.cudagraph_runtime_mode = NS(name="NONE")
        self.branch = 2  # Unexpected sparse output must still be visible to the checker.
        self.worker.execute_model(step(1, rid="3:-1-0"))
        off, broken = self.logs()
        self.assertFalse(off["enabled"])
        self.assertEqual(off["request_ids"], ["3:-1-0"])
        self.assertEqual(off["fallback"], {"disabled": 2})
        self.assertEqual(broken["hit"], 2)
        self.assertFalse(broken["enabled"])

    def test_exclusive_log_and_conflicting_instrumentation(self):
        with patch.dict(os.environ, VLLM_HUST_GMM_ROUTE_TRACE_DIR=str(self.root)):
            with self.assertRaisesRegex(ValueError, "GMM"):
                self.worker.compile_or_warm_up_model()
        with patch.object(self.worker, "profiler_config", NS(profiler="torch")):
            with self.assertRaisesRegex(ValueError, "profiler"):
                self.worker.compile_or_warm_up_model()
        self.assertEqual(list(self.root.iterdir()), [])
        path = self.root / "rank1.jsonl"
        path.write_text("old")
        with self.assertRaises(FileExistsError):
            self.worker.compile_or_warm_up_model()
        self.assertEqual(path.read_text(), "old")

    def test_failure_restores_both_methods_and_does_not_publish_step(self):
        original = type(self.graph).__call__
        self.worker.compile_or_warm_up_model()
        self.ctx.cudagraph_runtime_mode = NS(name="NONE")
        with patch.object(self.dispatcher, "token_dispatch", side_effect=RuntimeError("dispatcher")):
            with self.assertRaisesRegex(RuntimeError, "dispatcher"):
                self.worker.execute_model(step(0, prompt=1))
        self.assertIs(self.dispatcher.token_dispatch, self.original)
        self.assertIs(type(self.graph).__call__, original)
        self.assertEqual(self.logs(), [])

    def test_capture_failure_restores_hooks_and_retains_empty_log(self):
        original = type(self.graph).__call__
        with patch.object(self.dispatcher, "token_dispatch", side_effect=RuntimeError("capture")):
            with self.assertRaisesRegex(RuntimeError, "capture"):
                self.worker.compile_or_warm_up_model()
        self.assertIs(type(self.graph).__call__, original)
        self.assertIs(self.dispatcher.token_dispatch, self.original)
        self.assertEqual(self.logs(), [])

    def test_mixed_requests_align_prompt_progress_scheduled_and_route(self):
        self.ctx.cudagraph_runtime_mode = NS(name="PIECEWISE")
        self.branch = 1
        self.rows = 4
        self.worker.compile_or_warm_up_model()
        first = "4:0-0"
        second = "4:0-1"
        self.worker.execute_model(step(0, n=8, prompt=8, rid=first))
        mixed = step(0, n=3, prompt=12, rid=second)
        mixed.scheduled_cached_reqs = NS(req_ids=[first], num_computed_tokens=[8])
        mixed.num_scheduled_tokens[first] = 1
        mixed.total_num_scheduled_tokens = 4
        self.worker.execute_model(mixed)
        result = self.logs()[1]
        self.assertEqual(result["request_ids"], [first, second])
        self.assertEqual(result["prompt_lengths"], [8, 12])
        self.assertEqual(result["kv_lengths"], [8, 0])
        self.assertEqual(result["scheduled"], [1, 3])
        self.assertEqual((result["phase"], result["mode"]), ("mixed", "PIECEWISE"))
        self.assertEqual(result["fallback"], {"multi": 2})

    def test_single_row_layout_fallback_and_new_native_output_stay_distinct(self):
        self.ctx.cudagraph_runtime_mode = NS(name="NONE")
        self.branch = 1
        self.worker.compile_or_warm_up_model()
        self.worker.execute_model(step(0, prompt=1))
        self.branch = 3
        self.worker.execute_model(step(1))
        layout, changed = self.logs()
        self.assertEqual(layout["fallback"], {"layout": 2})
        self.assertEqual(changed["fallback"], {})
        self.assertEqual(changed["unknown"], 2)
