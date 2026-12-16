import contextlib
import io
import json
from pathlib import Path
import subprocess
from unittest.mock import patch

import analyst
import hub
import lab
from tools import matrix_discover as discovery, matrix_report as report
if __package__:
    from .test_matrix_report import MatrixFixture
else:
    from test_matrix_report import MatrixFixture


class MatrixDiscovery(MatrixFixture):
    def setUp(self):
        super().setUp()
        self.collect(0, 1)
        self.collect(1, 2)
        engine = self.runs / "engine"
        target = engine / "vllm_ascend/ops/test.py"
        target.parent.mkdir(parents=True)
        target.touch()
        self.enterContext(patch.object(lab, "ENGINE", engine))
        self.enterContext(patch.object(lab, "git", side_effect=lambda path, op, *_: b"clean" if op == "rev-parse" else b""))
        self.enterContext(patch.object(analyst, "binary", return_value="msagent"))
        self.enterContext(patch.object(hub, "HUB", self.runs / "hub"))
        self.publish = self.enterContext(patch.object(hub, "publish_opportunities_batch"))
        self.cli = self.enterContext(patch.object(analyst.subprocess, "run", side_effect=self.fake_cli))
        self.replies = []
        self.item = dict(opportunity_id="opp", phase="prefill", title="first", target="ops/test.py",
                         method="pack", observation="row 1", hypothesis="reduce copies", priority="medium",
                         expected_impact="TTFT", risk="rounding", falsifier="duration unchanged")

    def fake_cli(self, args, **kwargs):
        self.assertEqual(args[args.index("--execute-approval-mode")+1], "manual")
        self.assertEqual(kwargs["stdin"], subprocess.DEVNULL)
        trace = Path(args[args.index("--trace-jsonl")+1])
        reply = self.replies.pop(0)
        if reply is None:
            kwargs["stdout"].write("Error handling interrupt")
            events = [{"type": "error"}]
        else:
            events = [{"type": "assistant_message", "content": json.dumps(reply)}]
        events.append({"type": "session_finished", "exit_code": 0})
        trace.write_text("\n".join(map(json.dumps, events)))
        return subprocess.CompletedProcess(args, 0)

    def discover(self, **kwargs):
        data = report.build("sample")
        self.folder = report.write(data)
        return discovery.discover(data, self.folder, **kwargs)

    def test_local_two_pass_dedup_rank_and_retain_provenance(self):
        second = dict(self.item, opportunity_id="other", method="fusion", hypothesis="reduce launches")
        self.replies = [
            {"opportunities": [self.item, second], "missing": "timeline"},
            {"opportunities": [dict(self.item, hypothesis="Reduce   copies", observation="row 2")]},
            {"groups": [dict(members=["C2"], priority="low", reason="unclear"),
                        dict(members=["C1"], priority="high", reason="two batches")]},
        ]
        existing = dict(self.item, target="vllm_ascend/ops/test.py", status="claimed", opportunity_id="old")
        with patch.object(hub, "list_opportunities", return_value=[existing]):
            result = self.discover(maximum=1)
        self.assertEqual(self.cli.call_count, 3)
        self.assertIn("input_tokens_per_s", self.cli.call_args_list[0].args[0][1])
        self.assertIn("right_over_left", self.cli.call_args_list[-1].args[0][1])
        self.assertEqual(result["missing_cases"], ["D3"])
        self.assertEqual(result["missing"], {"P1": "timeline"})
        self.assertEqual(len(result["deferred"]), 1)
        best, = result["opportunities"]
        self.assertEqual(best["cases"], ["P1", "P2"])
        self.assertEqual(best["related_hub"], [{"id": "old", "status": "claimed"}])
        self.assertEqual([s["observation"] for s in best["sources"]], ["row 1", "row 2"])
        self.assertEqual(lab.read(self.folder / "opportunities.json"), result)
        self.assertFalse((self.runs / "sample-P1/opportunities.json").exists())
        self.publish.assert_not_called()

    def test_preview_and_empty_findings_skip_agent_or_synthesis(self):
        with contextlib.redirect_stdout(io.StringIO()):
            discovery.main(["sample"])
        self.cli.assert_not_called()
        self.assertFalse(list(self.root.glob("report-*")))
        self.replies = [{"opportunities": [], "missing": "insufficient evidence"}] * 2
        result = self.discover()
        self.assertEqual(len(result["missing"]), 2)
        self.assertEqual(self.cli.call_count, 2)
        self.assertEqual(result["opportunities"], [])

    def test_fail_closed_on_approval_invalid_source_or_cross_case_invention(self):
        good = {"opportunities": [self.item]}
        for invalid in [None, {"opportunities": [dict(self.item, phase="decode")]},
                        {"opportunities": [dict(self.item, target="../escape.py")]},
                        {"opportunities": [dict(self.item, risk=" ")]}]:
            self.replies = [invalid]
            with self.assertRaises(ValueError):
                self.discover()
            self.assertFalse((self.folder / "opportunities.json").exists())
        for ids in [["C2"], ["C1", "C1"], []]:
            self.replies = [good, good, {"groups": [dict(members=ids, reason="x", priority="high")]}]
            with self.assertRaises(ValueError):
                self.discover()
            self.assertFalse((self.folder / "opportunities.json").exists())
        self.publish.assert_not_called()
