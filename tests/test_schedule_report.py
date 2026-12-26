"""Exercise the service worker without NPU libraries and the offline CLI as a user."""
import json
import os
import subprocess
import sys
import tempfile
import unittest
from importlib import import_module
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from tests.test_capture import step


def row(**overrides):
    return dict(phase="decode", batch=9, tokens=9, kv_min=1024, kv_max=1024,
                prompt_min=1024, prompt_max=1024, graph="FULL") | overrides


class ScheduleReport(unittest.TestCase):
    def setUp(self):
        self.path = Path(self.enterContext(tempfile.TemporaryDirectory())) / "steps.jsonl"

    def record(self, *rows):
        self.path.write_text("".join(json.dumps(dict(r, step=i, time_ns=i * 100)) + "\n"
                                    for i, r in enumerate(rows, 1)))

    def cli(self, *args):
        return subprocess.run([sys.executable, "-m", "tools.matrix.schedule_report", self.path, *args],
                              text=True, capture_output=True)

    def test_rank_zero_only_buffered_and_no_profiler(self):
        class Worker:
            profiler_config = None

            def __init__(self, rank):
                self.rank = rank
                self.vllm_config = SimpleNamespace(compilation_config=SimpleNamespace(cudagraph_mode="FULL"))

            def execute_model(self, out):
                return out.total_num_scheduled_tokens

            def shutdown(self):
                pass

        fake = {
            "torch_npu": SimpleNamespace(),
            "torch.autograd.profiler": SimpleNamespace(record_function=None),
            "vllm_ascend.worker.worker": SimpleNamespace(NPUWorker=Worker),
        }
        with patch.dict(sys.modules, fake), patch.dict(os.environ, RSI_SCHEDULE_LOG=str(self.path)):
            cls = import_module("rsi_lab.core.step_worker").ScheduleWorker
            with patch.object(Worker, "profiler_config", SimpleNamespace(profiler="torch")):
                with self.assertRaisesRegex(ValueError, "Profiler"):
                    cls(rank=0)
            for rank in (1, 0):
                worker = cls(rank=rank)
                for out in (step(0, 8, 8, rid="private"), step(8, rid="private"), step(8, rid="missing")):
                    self.assertEqual(worker.execute_model(out), out.total_num_scheduled_tokens)
                worker.shutdown()
            with self.assertRaises(FileExistsError):
                cls(rank=0)
        data = self.path.read_text()
        self.assertNotIn("private", data)
        self.assertNotIn("hash", data)
        rows = list(map(json.loads, data.splitlines()))
        self.assertEqual([r["phase"] for r in rows], ["prefill", "decode", "unknown"])
        self.assertEqual([r["step"] for r in rows], [1, 2, 3])
        self.assertEqual(rows[1]["prompt_min"], 8)
        self.assertEqual(json.loads(self.cli().stdout)["unknown_steps"], 1)

    def test_window_frequency_and_preview(self):
        self.record(row(batch=16, tokens=16), row(), row(kv_max=1028),
                    row(phase="unknown", prompt_min=None, prompt_max=None),
                    row(batch=0, tokens=0, phase="unknown"), row(batch=8, tokens=8), row())
        result = self.cli("--start-ns", "200", "--end-ns", "700")
        self.assertEqual(result.returncode, 0, result.stderr)
        data = json.loads(result.stdout)
        self.assertEqual((data["steps"], data["unknown_steps"]), (4, 1))
        first, second = data["recommendations"]
        self.assertEqual((first["batch"], first["share"], first["example"]["step"]), (9, .5, 2))
        self.assertIn("--batch 9 --kv-lens 1024 --decode-steps 32 --preview", first["preview"])
        self.assertIsNone(first["matrix_case"])
        self.assertEqual(second["matrix_case"], "D2")
        self.assertEqual(list(self.path.parent.iterdir()), [self.path])

    def test_tie_break_dedup_and_coverage(self):
        self.record(row(phase="prefill", batch=1, tokens=1024, kv_min=0, kv_max=0),
                    row(batch=1, tokens=1, prompt_min=1023, prompt_max=1023, kv_min=1023, kv_max=1023),
                    row(batch=1, tokens=1, prompt_min=1023, prompt_max=1023),
                    row(batch=8, tokens=8), row(batch=16, tokens=16))
        data = json.loads(self.cli().stdout)
        self.assertEqual(len(data["distribution"]), 5)
        self.assertEqual([r["batch"] for r in data["recommendations"]], [1, 8, 16])
        all_cases = self.cli("--top-k", "10")
        self.assertEqual(self.cli("--top-k", "10").stdout, all_cases.stdout)
        cases = json.loads(all_cases.stdout)["recommendations"]
        self.assertEqual([r["matrix_case"] for r in cases], [None, "D2", "D3", "P1"])
        self.assertIn("--input-len 1024 --preview", cases[-1]["preview"])

    def test_no_fixed_command_for_dynamic_deep_or_infeasible_steps(self):
        self.record(row(phase="prefill", batch=1, tokens=512, kv_min=0, kv_max=0),
                    row(phase="mixed", batch=2, tokens=513, kv_min=0),
                    row(kv_min=2048, kv_max=2048),
                    row(kv_min=16384, kv_max=16384, prompt_min=16384, prompt_max=16384),
                    row(batch=2, tokens=2, prompt_min=512),
                    row(batch=8, tokens=9))
        recs = json.loads(self.cli("--top-k", "9").stdout)["recommendations"]
        self.assertEqual(len(recs), 6)
        self.assertTrue(all(not r["preview"] and r["reason"] for r in recs))
        self.assertIn("M1/M2", next(r["reason"] for r in recs if r["phase"] == "mixed"))

    def test_empty_corrupt_or_truncated_input_never_returns_partial_results(self):
        self.record(row())
        line = self.path.read_text()
        for content in ("", line + "{", line[:-1], line + line, line.replace('"batch": 9', '"batch": true')):
            with self.subTest(content=content):
                self.path.write_text(content)
                result = self.cli()
                self.assertNotEqual(result.returncode, 0)
                self.assertIn("调度", result.stderr)
                self.assertEqual(result.stdout, "")
        self.record(row())
        self.assertNotEqual(self.cli("--top-k", "0").returncode, 0)
        self.assertNotEqual(self.cli("--start-ns", "200").returncode, 0)

    def test_bucket_share_does_not_claim_deep_steps_match_the_preview(self):
        self.record(row(), row(kv_min=1055, kv_max=1055), row(kv_min=1056, kv_max=1056),
                    row(kv_min=1160, kv_max=1200), row(kv_min=2048, kv_max=2048))
        primary, deep = json.loads(self.cli().stdout)["recommendations"]
        self.assertEqual(primary["kv_bucket"], [1024, 2048])
        self.assertEqual((primary["steps"], primary["preview_steps"]), (4, 2))
        self.assertIsNone(deep["preview"])
        self.assertEqual(deep["preview_steps"], 0)

    def test_deep_first_step_does_not_hide_the_most_frequent_preview(self):
        self.record(row(kv_min=1199, kv_max=1200), row(),
                    row(prompt_min=1100, prompt_max=1100, kv_min=1100, kv_max=1101),
                    row(prompt_min=1100, prompt_max=1100, kv_min=1102, kv_max=1103))
        rec, = json.loads(self.cli().stdout)["recommendations"]
        self.assertEqual((rec["steps"], rec["preview_steps"], rec["example"]["step"]), (4, 2, 3))
        self.assertIn("--kv-lens 1100", rec["preview"])
