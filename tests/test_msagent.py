import json
import os
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from rsi_lab.agent import analyst
from rsi_lab.core.evidence import save


class BatchAgentTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.run = self.root / "sample"
        self.run.mkdir()
        self.engine = self.root / "engine"
        src = self.engine / "vllm_ascend/ops"
        src.mkdir(parents=True)
        (src / "test.py").touch()
        self.hub = self.root / "hub"
        save(self.run / "profile.json", {"raw": "raw"})
        save(self.run / "alignment.json", {"pairs": [{"ranks": {
            "0": {"step": "3", "stage_us": 29999}, "1": {"step": "9", "stage_us": 30001}
        }}]})
        analyst.prepare(self.run, self.engine, hub_root=self.hub)
        self.original = (self.run / "diagnosis.json").read_bytes()
        self.enterContext(patch.dict(os.environ, MSAGENT_EVIDENCE_MODE="inline"))
        self.enterContext(patch("rsi_lab.agent.analyst.binary", return_value="msagent"))
        self.enterContext(patch("rsi_lab.agent.analyst.subprocess.run", side_effect=self.cli))
        self.publish = self.enterContext(patch("rsi_lab.hub.publish_opportunities_batch"))
        self.events = []
        self.log = ""
        self.complete = {"type": "session_finished", "exit_code": 0}

    def cli(self, args, **kwargs):
        self.assertEqual(args[args.index("--execute-approval-mode") + 1], "manual")
        self.assertEqual(args[args.index("--approval-mode") + 1], "active")
        self.assertEqual(kwargs["stdin"], subprocess.DEVNULL)
        self.assertIn("29999", args[1])
        self.assertIn("30001", args[1])
        trace = Path(args[args.index("--trace-jsonl") + 1])
        self.assertEqual((trace.parent / "prompt.txt").read_text(), args[1])
        kwargs["stdout"].write(self.log)
        trace.write_text("\n".join(json.dumps(e) for e in self.events))
        return subprocess.CompletedProcess(args, 0)

    def discover(self, publish=True):
        return analyst.discover(self.run, self.engine, publish=publish, hub_root=self.hub)

    def test_numeric_approximations_do_not_become_msagent_home_references(self):
        prompt = "~7.5-8.5ms/step 29999 30001\n ~2% ~-0.3ms 8~9 ~/a ~user/b ~123/file"
        attempt, _ = analyst._invoke_msagent("msagent", prompt, self.run, "msagent-")
        self.assertEqual(
            (attempt / "prompt.txt").read_text(),
            "≈7.5-8.5ms/step 29999 30001\n ≈2% ≈-0.3ms 8~9 ~/a ~user/b ~123/file",
        )

    def test_interrupt_with_zero_exit_blocks_both_paths_and_retry_works(self):
        self.log = "Error handling interrupt:"
        self.events = [{"type": "error", "error_type": "TypeError"}, self.complete]
        for fn in [self.discover, lambda: analyst.diagnose(self.run, self.engine)]:
            with self.assertRaisesRegex(ValueError, "审批.*session.log.*重试"):
                fn()
        self.assertEqual((self.run / "diagnosis.json").read_bytes(), self.original)
        self.assertFalse((self.run / "opportunities.json").exists())
        self.log = ""
        self.events = [{"type": "assistant_message", "content": json.dumps({
            "opportunities": [], "missing": "need more data"
        })}, self.complete]
        result = self.discover(False)
        self.assertEqual(result["published"], [])
        self.assertEqual(result["missing"], "need more data")
        self.publish.assert_not_called()

    def test_no_stale_or_partial_publication(self):
        item = dict.fromkeys(analyst.OPP_REQUIRED, "test")
        item.update(phase="decode", target="ops/test.py")
        good = {"type": "assistant_message", "content": json.dumps({"opportunities": [item]})}
        for failure in [
            {"type": "error"}, {"type": "tool_call"}, dict(good, tool_call_count=1),
            dict(good, content_truncated=True), dict(good, content="{"),
            dict(good, content=json.dumps({"opportunities": [item, {}]})),
        ]:
            with self.subTest(failure=failure):
                self.events = [good, failure, self.complete]
                with self.assertRaises(ValueError):
                    self.discover()
                self.assertFalse((self.run / "opportunities.json").exists())
        self.publish.assert_not_called()
        self.events = [good, self.complete]
        self.assertEqual(len(self.discover(False)["opportunities"]), 1)
        self.publish.assert_not_called()

    def test_damaged_trace_and_files_mode(self):
        with patch.dict(os.environ, MSAGENT_EVIDENCE_MODE="files"):
            self.assertEqual(analyst._batch_prompt(self.run, "original", self.engine), "original")
        trace = self.run / "trace.jsonl"
        trace.write_text('{"type":')
        with self.assertRaisesRegex(ValueError, "损坏.*trace.jsonl"):
            analyst.parse(trace)
