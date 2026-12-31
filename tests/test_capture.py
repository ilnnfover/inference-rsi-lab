import json
import sys
import tempfile
import unittest
from contextlib import nullcontext
from importlib import import_module
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import lab
from rsi_lab.core.alignment import ProfileWindow, scheduler_anchor, validate_capture


def step(start, n=1, prompt=None, spec=0, rid="a"):
    cached = SimpleNamespace(req_ids=[rid], num_computed_tokens=[start])
    new = []
    if prompt is not None:
        cached = SimpleNamespace(req_ids=[], num_computed_tokens=[])
        new = [SimpleNamespace(req_id=rid, prompt_len=prompt, num_computed_tokens=start)]
    return SimpleNamespace(
        scheduled_cached_reqs=cached,
        scheduled_new_reqs=new,
        num_scheduled_tokens={rid: n},
        total_num_scheduled_tokens=n,
        scheduled_spec_decode_tokens={rid: [1] * spec},
        finished_req_ids=set(),
    )


class Capture(unittest.TestCase):
    def test_phase_uses_boundaries(self):
        limits = {}

        def anchor(output):
            return scheduler_anchor(output, "full", limits)

        self.assertEqual(anchor(step(0, 7, 8))["phase"], "prefill")
        self.assertEqual(anchor(step(7))["phase"], "prefill")
        self.assertEqual(anchor(step(7, 2))["phase"], "mixed")
        self.assertEqual(anchor(step(8, 4))["phase"], "decode")
        spec = anchor(step(12, 4, spec=3))
        self.assertEqual(spec["phase"], "decode")
        self.assertEqual(spec["spec_tokens"], 3)
        finished = step(13)
        finished.finished_req_ids = {"a"}
        self.assertEqual(anchor(finished)["phase"], "unknown")

    def test_contiguous_decode_only(self):
        plan = {"phase": "decode", "decode_steps": 2, "batch": 1, "input_len": 8}
        window = ProfileWindow(plan)

        def select(output):
            return window.select(scheduler_anchor(output, "full", window.prompt_lengths))

        self.assertEqual(select(step(0, 7, 8)), "skip")
        self.assertEqual(select(step(7)), "skip")
        self.assertEqual(select(step(8)), "record")
        self.assertEqual(select(step(9)), "record")
        self.assertEqual(select(step(10)), "stop")
        self.assertEqual([a["kv_lengths"] for a in window.anchors.values()], [[8], [9]])
        ranks = dict.fromkeys(("0", "1"), window.anchors)
        validate_capture(plan, ranks)
        with self.assertRaises(ValueError):
            validate_capture(dict(plan, decode_steps=3), ranks)
        with self.assertRaises(ValueError):
            validate_capture(dict(plan, input_len=7), ranks)
        window.anchors["2"]["phase"] = "mixed"
        with self.assertRaises(ValueError):
            validate_capture(plan, ranks)

    def test_decode_rejects_gaps_stalls_and_rewinds_on_both_ranks(self):
        plan = dict(phase="decode", batch=1, input_len=128, decode_steps=3)
        for starts in ([128, 130, 132], [128, 129, 129], [130, 131, 129]):
            anchors = {str(i): scheduler_anchor(step(n), "full", {"a": 128})
                       for i, n in enumerate(starts, 1)}
            with self.subTest(starts=starts), self.assertRaisesRegex(ValueError, "KV 不连续"):
                validate_capture(plan, dict.fromkeys(("0", "1"), anchors))

    def test_decode_drafts_only_extend_the_offering_request(self):
        plan = dict(phase="decode", batch=2, input_len=8, decode_steps=2)

        def anchor(a, b, drafts=0):
            out = step(a, 1 + drafts, spec=drafts)
            out.scheduled_cached_reqs = SimpleNamespace(req_ids=["b", "a"], num_computed_tokens=[b, a])
            out.num_scheduled_tokens["b"] = 1
            out.total_num_scheduled_tokens += 1
            return scheduler_anchor(out, "full", {"a": 8, "b": 8})

        first = anchor(10, 8, 2)
        for end in (11, 12, 13):
            validate_capture(plan, dict.fromkeys(("0", "1"), {"1": first, "2": anchor(end, 9)}))
        for second in (anchor(14, 9), anchor(11, 10)):
            with self.assertRaisesRegex(ValueError, "KV 不连续"):
                validate_capture(plan, dict.fromkeys(("0", "1"), {"1": first, "2": second}))

    def test_prefill_rejects_paired_but_truncated_capture_before_export(self):
        plan = dict(phase="prefill", batch=32, input_len=1024, profile_rounds=5)
        out = step(0, 1024, 1024)
        out.scheduled_new_reqs = [
            SimpleNamespace(req_id=str(i), prompt_len=1024, num_computed_tokens=0) for i in range(8)
        ]
        out.num_scheduled_tokens = {str(i): 1024 for i in range(8)}
        out.total_num_scheduled_tokens = 8192
        with self.assertRaisesRegex(ValueError, "8/160.*8192/163840"):
            validate_capture(plan, {str(i): {"1": scheduler_anchor(out, "full")} for i in range(2)})

    def test_prefill_continues_across_empty_steps_and_checks_each_chunk(self):
        plan = dict(phase="prefill", batch=1, input_len=8, profile_rounds=5)
        window = ProfileWindow(plan)
        for i in range(5):
            rid = f"request-{i}"
            for output in (step(0, 3, 8, rid=rid), step(3, 5, rid=rid)):
                self.assertEqual(window.select(scheduler_anchor(output, "full", window.prompt_lengths)), "record")
            self.assertEqual(window.select({"batch": 0}), "skip" if i < 4 else "stop")
        steps = window.anchors
        ranks = dict.fromkeys(("0", "1"), steps)
        self.assertEqual(validate_capture(plan, ranks), {
            "planned_rounds": 5, "completed_rounds": 5, "planned_requests": 5,
            "completed_requests": 5, "planned_tokens": 40, "captured_tokens": 40,
        })
        # Equal token totals can hide a replayed chunk, a gap, or a different request.
        for changes in ({"kv_lengths": [2]}, {"kv_lengths": [4]}, {"prefill_chunks": [["other", 5]]},
                        {"tokens": 6}, {"prompt_lengths": [9]}, {"prefill_chunks": []}):
            with self.subTest(changes=changes), patch.dict(steps["2"], changes), self.assertRaises(ValueError):
                validate_capture(plan, ranks)
        with self.assertRaisesRegex(ValueError, "双卡"):
            validate_capture(plan, {"0": steps, "1": {**steps, "2": dict(steps["2"], tokens=4)}})
        # L4 captures a single batch, even if the original experiment requested five.
        first = {"1": steps["1"], "2": steps["2"]}
        coverage = validate_capture(dict(plan, profile_rounds=1), dict.fromkeys(("0", "1"), first))
        self.assertEqual(coverage["completed_rounds"], 1)



    def test_window_never_restarts_on_replacement(self):
        plan = {"phase": "decode", "decode_steps": 2, "batch": 1, "input_len": 8}
        window = ProfileWindow(plan)
        first = scheduler_anchor(step(8, 1, 8), "full", window.prompt_lengths)
        self.assertEqual(window.select(first), "record")
        other = scheduler_anchor(step(8, 1, 8, rid="b"), "full", window.prompt_lengths)
        self.assertEqual(window.select(other), "stop")
        with self.assertRaises(ValueError):
            validate_capture(plan, dict.fromkeys(("0", "1"), window.anchors))




    def test_profiler_start_and_stop_are_inside_the_same_cohort(self):
        calls = []

        class Worker:
            def profile(self, is_start, profile_prefix):
                calls.append("start" if is_start else "stop")

            def execute_model(self, out):
                calls.append(out.total_num_scheduled_tokens)

        fake = {
            "torch_npu": SimpleNamespace(npu=SimpleNamespace(synchronize=lambda: calls.append("sync"))),
            "torch.autograd.profiler": SimpleNamespace(record_function=lambda _: nullcontext()),
            "vllm_ascend.worker.worker": SimpleNamespace(NPUWorker=Worker),
        }
        with tempfile.TemporaryDirectory() as root, patch.dict(sys.modules, fake):
            worker = import_module("rsi_lab.core.step_worker").StepWorker()
            plan = {"phase": "decode", "batch": 1, "input_len": 8, "decode_steps": 2}
            (Path(root) / "plan.json").write_text(json.dumps(plan))
            worker.profiler_config = SimpleNamespace(torch_profiler_dir=str(Path(root) / "raw"))
            worker.vllm_config = SimpleNamespace(compilation_config=SimpleNamespace(cudagraph_mode="full"))
            controller = SimpleNamespace(on_trace_ready=lambda: None)
            worker.profiler = SimpleNamespace(profiler=SimpleNamespace(action_controller=controller))
            worker.rank = 0
            worker.profile(True)
            for out in (step(0, 7, 8), step(7), step(8), step(9), step(10), step(11)):
                worker.execute_model(out)
            worker.profile(False)
            self.assertEqual(calls, [7, 1, "sync", "start", 1, 1, "sync", "stop", 1, 1])
            self.assertIsNone(controller.on_trace_ready)
            self.assertEqual(len(lab.read(Path(root) / "raw/anchors-0.json")), 2)
