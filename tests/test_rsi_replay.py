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

    def test_target_alias_cannot_move_a_regression_to_holdout(self):
        row, data = self.extra_case("R1")
        row.update(family="new-family", sources=["new-source"])
        data["diagnosis"]["target"] = "ops/fused_moe/token_dispatcher.py"
        self.save(row, data)
        with self.assertRaisesRegex(ValueError, "group overlap"):
            replay.cases(self.extra)
        data["diagnosis"]["target"] = "ops/other.py"
        self.save(row, data)
        self.assertEqual(replay.cases(self.extra)[-1][0]["group"], "holdout")

    def test_long_feedback_preserves_only_the_budgeted_tail(self):
        row, raw = next(pair for pair in replay.cases() if pair[0]["id"] == "CF")
        data = json.loads(raw)
        for test in data["tests"]:
            test["output_tail"] = "z" * 2440 + "\n" + test["output_tail"]
        output = replay.run_arm(self.tree, json.dumps(data).encode())["output"]
        last = output["prompts"][-1]
        self.assertIn("…zzz", last["text"])
        self.assertFalse(replay.score(row, data, output, output)["problems"])
        last["text"] = last["text"].replace("…zzz", "…zXz")
        self.assertIn("latest evidence lost", replay.score(row, data, output, output)["problems"])

    def test_history_cutoff_applies_to_edited_notes(self):
        row, raw = next(pair for pair in replay.cases() if pair[0]["id"] == "R1")
        data = json.loads(raw)
        data["pool"]["notes/N2.json"]["updated_at"] = "2099-01-01T00:00:00Z"
        with self.assertRaisesRegex(ValueError, "future record"):
            replay.validate(row, data)

    def test_reference_labels_use_history_source_names(self):
        row, raw = next(pair for pair in replay.cases() if pair[0]["id"] == "CR")
        data = json.loads(raw)
        replay.validate(row | {"context": ["submissions/S3"]}, data)
        with self.assertRaisesRegex(ValueError, "bad reference labels"):
            replay.validate(row | {"context": ["submissions/S3/submission"]}, data)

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
