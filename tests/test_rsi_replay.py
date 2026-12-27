import hashlib
import io
import json
import tarfile
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from tests import rsi_replay as replay


class RsiReplay(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        buffer = io.BytesIO()
        with tarfile.open(fileobj=buffer, mode="w") as archive:
            for path in (replay.ROOT / "rsi_lab").rglob("*.py"):
                archive.add(path, arcname=path.relative_to(replay.ROOT))
        cls.tree = buffer.getvalue()

    def setUp(self):
        self.extra = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.labels = json.loads((replay.DATA / "labels.json").read_bytes())["cases"]
        (self.extra / "inputs").mkdir()

    def extra_case(self, case):
        row = next(x for x in self.labels if x["id"] == case)
        raw = (replay.DATA / "inputs" / f"{case}.json").read_bytes()
        row.update(id="extra", group="holdout", seen=False)
        return row, json.loads(raw)

    def save(self, row, data):
        raw = json.dumps(data).encode()
        row["sha256"] = hashlib.sha256(raw).hexdigest()
        (self.extra / "inputs/extra.json").write_bytes(raw)
        (self.extra / "labels.json").write_text(json.dumps({"schema_version": 1, "cases": [row]}))

    def test_reserved_holdout_rejects_reused_family_source_or_regression(self):
        row, data = self.extra_case("F2")
        for change in (
            dict(family="new"),
            dict(sources=["independent"]),
            dict(family="new", sources=["independent"]),
        ):
            self.save(row | change, data | {"task": "rephrased"})
            with self.assertRaisesRegex(ValueError, "overlap"):
                replay.cases(self.extra)
        row.update(family="new", sources=["independent"], seen=True)
        data["tests"][0]["output_tail"] = "FAILED demo.py::test_distinct - AssertionError"
        self.save(row, data)
        with self.assertRaisesRegex(ValueError, "holdout"):
            replay.cases(self.extra)
        self.save(row | {"seen": False}, data)
        self.assertEqual(replay.cases(self.extra)[-1][0]["group"], "holdout")

    def test_missing_inputs_label_leak_and_version_mismatch_are_rejected(self):
        row, data = self.extra_case("R1")
        for field in ("plan", "pool"):
            self.save(row, {k: v for k, v in data.items() if k != field})
            with self.assertRaises(ValueError):
                replay.cases(self.extra)
        self.save(row, data | {"expected": "future answer"})
        with self.assertRaises(ValueError):
            replay.cases(self.extra)
        with patch.object(replay, "git", return_value=b"wrong"):
            with self.assertRaisesRegex(ValueError, "version"):
                replay.archives("194")

    def test_extra_cases_reject_future_observations_and_invalid_types(self):
        row, data = self.extra_case("R1")
        row.update(family="different", sources=["independent"], cutoff_utc="2000-01-01T00:00:00Z")
        self.save(row, data)
        with self.assertRaisesRegex(ValueError, "future record"):
            replay.cases(self.extra)
        row, data = self.extra_case("F2")
        for key, value in (("passed", 0), ("elapsed_s", True), ("timed_out", "false")):
            record = data["tests"][0] | {key: value}
            self.save(row, data | {"tests": [record]})
            with self.assertRaisesRegex(ValueError, "incomplete test"):
                replay.cases(self.extra)

    def test_same_input_reformatted_cannot_appear_as_a_new_task(self):
        row, data = self.extra_case("F2")
        row.update(family="different", sources=["independent"])
        self.save(row, data)
        with self.assertRaisesRegex(ValueError, "source overlap"):
            replay.cases(self.extra)

    def test_current_real_commands_and_scoring(self):
        # A shallow checkout can run the live entry points with the current sources.
        for row, raw in replay.cases():
            result = replay.run_arm(self.tree, raw)
            self.assertNotIn("error", result)
            output = result["output"]
            score = replay.score(row, json.loads(raw), output, output)
            self.assertEqual(score["problems"], [], row["id"])
            if row["trigger"]:
                self.assertEqual(score["hits"][1], score["denominator"])
                if row["issue"] == "194":
                    broken = output | {"history_refs": []}
                else:
                    broken = json.loads(json.dumps(output))
                    prompts = broken["prompts"]
                    prompts[-1]["text"] = prompts[-1]["text"].replace("code1/answer", "code2/answer")
                self.assertTrue(replay.score(row, json.loads(raw), output, broken)["problems"])

    def test_early_stop_retains_failures_without_blocking_other_issue(self):
        live_arm = replay.run_arm
        with patch.object(replay, "archives", return_value=(self.tree, self.tree)), patch.object(
            replay, "run_arm", side_effect=lambda tree, raw: {"error": "timeout"}
            if "pool" in json.loads(raw) else live_arm(tree, raw)
        ):
            report = replay.compare(replay.cases())
        self.assertEqual(report["194"]["decision"], "STOP")
        self.assertIn("timeout", report["194"]["reason"])
        self.assertEqual(report["194"]["cases"]["R2"]["status"], "UNRUN")
        feedback = report["201"]
        self.assertEqual(feedback["decision"], "INCONCLUSIVE")
        self.assertEqual(feedback["dev"]["negative_opportunities"], 6)
        self.assertEqual(feedback["holdout"]["n"], 0)
        self.assertEqual(feedback["control"]["hits"], [1, 1])
