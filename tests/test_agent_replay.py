import io
import json
import shutil
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import execution
import hub
import lab
import node
import replay
from tools import replay_runner

CFG = dict(node_id="dev", agent_id="coder", model_name="alpha", model_provider="lab",
           agent_harness="one", reasoning_effort="max", harness_version="1")


class ReplayTest(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.runs = self.root / "runs"
        self.out = self.root / "pack"
        self.answers = self.root / "answers"
        self.answers.mkdir()
        self.devices = self.enterContext(patch.object(node, "acquire_devices"))
        self.enterContext(patch.object(lab, "RUNS", self.runs))
        self.enterContext(patch.object(lab, "NODE_CFG", CFG.copy()))
        self.store = replay.folder(self.runs, "a")
        self.cli("replay", "prepare", "a", "--out", str(self.out))
        self.plan = replay.load_plan(self.store)

    def tearDown(self):
        self.devices.assert_not_called()

    def cli(self, *args):
        with patch("sys.stdout", new_callable=io.StringIO) as stdout:
            lab._main(list(args))
        return json.loads(stdout.getvalue())

    def answer(self, trial, wrong=None):
        rule = self.plan["data"]["grading"][trial["case"]]
        reply = dict(zip(replay.FIELDS, rule["key"]), ticket=trial["ticket"],
                     receipts=list(trial["receipts"].values()))
        if wrong:
            reply["action"] = rule[wrong]
        path = self.out / (trial["ticket"] + ".txt")
        with patch("builtins.input", return_value=json.dumps(reply)), patch("sys.stdout", io.StringIO()):
            record = replay_runner.run_one(path, None)
        record["seconds"] = 2.0
        return record

    def put(self, trial, record):
        (self.answers / (trial["ticket"] + ".json")).write_text(json.dumps(record))

    def test_blind_prompts_and_fixed_controls(self):
        self.assertEqual(len(list(self.out.iterdir())), 24)
        self.assertEqual(len(self.plan["data"]["tasks"]), 8)
        per_case = {}
        for trial in self.plan["trials"]:
            text = (self.out / (trial["ticket"] + ".txt")).read_text()
            self.assertEqual(execution.sha(text), trial["prompt_sha256"])
            self.assertNotIn("hub/", text)
            self.assertNotIn("grading", text)
            self.assertNotIn(trial["case"], text)
            for r in self.plan["data"]["grading"].values():
                self.assertNotIn(r["source"], text)
            self.assertIn(self.plan["modules"]["base"]["skills/base.md"], text)
            self.assertEqual("先还原执行顺序" in text, trial["arm"] == "skill")
            self.assertEqual(bool(trial["history_refs"]), trial["arm"] == "history")
            for ref in trial["history_refs"]:
                self.assertIn(ref["excerpt"], text)
                self.assertNotIn(ref["source"], text)
            per_case.setdefault(trial["case"], set()).add(trial["input_sha256"])
        self.assertTrue(all(len(v) == 1 for v in per_case.values()))
        with self.assertRaises(ValueError):
            replay.prepare(self.runs, "b", replay.ROOT / "unused-test-dir", CFG)
        with self.assertRaises(FileExistsError):
            replay.prepare(self.runs, "a", self.root / "other", CFG)

    def test_split_leak_and_injected_answer_field(self):
        root = self.root / "dataset"
        shutil.copytree(replay.DATA, root)
        with patch.object(replay, "DATA", root):
            original = replay.read(root / "history.json")
            for change in (dict(source="deadend-split-qkv-rope"), dict(root="cache_registration"),
                           dict(source="deadend-gdn-merge-inproj-low-roi")):
                data = [dict(original[0], **change), *original[1:]]
                (root / "history.json").write_text(json.dumps(data))
                with self.assertRaises(ValueError):
                    replay.dataset()
            (root / "history.json").write_text(json.dumps(original))
            tasks = replay.read(root / "tasks.json")
            tasks["t01"]["key"] = [1, 1, 1]
            (root / "tasks.json").write_text(json.dumps(tasks))
            with self.assertRaises(ValueError):
                replay.dataset()

    def test_paired_results_and_reproducible_import(self):
        for t in self.plan["trials"]:
            error = {("baseline", "t01"): "repeat", ("skill", "t02"): "exclude"}.get((t["arm"], t["case"]))
            self.put(t, self.answer(t, error))
        report = self.cli("replay", "score", "a", "--answers", str(self.answers))
        history, skill = report["paired"]["history"], report["paired"]["skill"]
        self.assertEqual(history["improved"], 1)
        self.assertEqual(history["delta"]["success"], 1 / 8)
        self.assertEqual(history["delta"]["repeat_failure"], -1 / 8)
        self.assertEqual(skill["delta"]["false_exclusion"], 1 / 8)
        self.assertEqual((skill["improved"], skill["regressed"], skill["tied"]), (1, 1, 6))
        self.assertEqual(report["by_topic"]["activation"]["skill"]["pairs"], 2)
        self.assertEqual(self.cli("replay", "score", "a", "--answers", str(self.answers)), report)
        with patch.object(replay, "DATA", self.root / "moved"):
            self.assertEqual(replay.score(self.runs, "a"), report)
        self.assertIsNone(report["performance"])
        self.assertEqual(report["npu_minutes"], 0)

    def test_missing_records_and_unconfirmed_exposure(self):
        self.assertIsNone(replay.score(self.runs, "a")["arms"]["baseline"]["rates"]["success"])
        for t in self.plan["trials"]:
            if t["case"] not in ("t01", "t02", "t03", "t04"):
                continue
            record = self.answer(t)
            if t["arm"] == "skill":
                if t["case"] == "t01":
                    record["reply"]["receipts"] = [t["receipts"]["base"]]
                elif t["case"] == "t02":
                    record["reported"]["revision"] = "changed"
                elif t["case"] == "t03":
                    record["seconds"] = 181
            self.put(t, record)
        report = replay.score(self.runs, "a", self.answers)
        skill = report["paired"]["skill"]
        self.assertEqual(skill["unknown"], ["t01", "t02"])
        self.assertIn("t03", skill["missing"])
        self.assertEqual(skill["pairs"], 1)
        self.assertEqual(skill["status"], "insufficient_evidence")
        self.assertEqual(report["arms"]["skill"]["unknown"], 5)
        self.assertEqual(report["paired"]["history"]["pairs"], 4)

    def test_mixed_versions_never_pool_valid_pairs(self):
        for trial in self.plan["trials"]:
            record = self.answer(trial)
            if trial["case"] == "t01":
                record["reported"]["revision"] = "rev-2"
            self.put(trial, record)
        paired = replay.score(self.runs, "a", self.answers)["paired"]["history"]
        self.assertTrue(paired["mixed_settings"])
        self.assertEqual(paired["pairs"], 0)
        self.assertIsNone(paired["delta"]["success"])

    def test_wrong_ticket_duplicate_and_tamper(self):
        t, other = self.plan["trials"][:2]
        record = self.answer(t)
        self.put(t, self.answer(other))
        with self.assertRaisesRegex(ValueError, "摘要"):
            replay.score(self.runs, "a", self.answers)
        self.put(t, dict(record, reply=dict(record["reply"], ticket=other["ticket"])))
        with self.assertRaisesRegex(ValueError, "串题"):
            replay.score(self.runs, "a", self.answers)
        self.put(t, record)
        replay.score(self.runs, "a", self.answers)
        self.put(t, dict(record, seconds=7))
        with self.assertRaisesRegex(ValueError, "覆盖"):
            replay.score(self.runs, "a", self.answers)
        path = next((self.store / "answers").glob("*.json"))
        path.write_text(path.read_text().replace('"seconds": 2.0', '"seconds": 1.0'))
        with self.assertRaisesRegex(ValueError, "答卷被修改"):
            replay.score(self.runs, "a")
        self.plan["trials"][0]["history_refs"] = ["leak"]
        (self.store / "plan.json").write_text(json.dumps(self.plan))
        with self.assertRaisesRegex(ValueError, "清单"):
            replay.score(self.runs, "a")

    def test_profiles_separate_stack_instance_and_live_records(self):
        for i, attrs in enumerate((dict(agent_harness="two"), dict(model_name="beta"),
                                   dict(node_id="elsewhere")), 1):
            replay.prepare(self.runs, str(i), self.root / str(i), dict(CFG, **attrs))
        def groups(by):
            out = hub.agent_capability_profiles(self.root / "hub", group_by=by, runs_dir=self.runs,
                                               replays=["a", "1", "2", "3", "a"])
            self.assertEqual(out["comparison"], "descriptive_only")
            self.assertEqual(sum(len(p["offline_replays"]) for p in out["profiles"]), 4)
            return out["profiles"]
        models = groups("model")
        self.assertEqual(len(models), 2)
        self.assertEqual(models[0]["observed_harnesses"], ["one", "two"])
        self.assertEqual(len(groups("agent_instance")), 4)
        self.assertEqual(len(groups("model_harness")), 3)
        self.assertEqual(models[0]["local_experiments"]["runs"], 0)

    def test_reference_version_and_legacy(self):
        root = self.root / ".agents/skills/ascend-inference-loop"
        root.mkdir(parents=True)
        (root / "SKILL.md").write_text("base")
        ref = root / "guide.md"
        fields = dict(CFG, skill_files=["ascend-inference-loop/guide.md"], reported_model="alpha-v1")
        with patch.object(execution, "ROOT", self.root):
            with self.assertRaises(FileNotFoundError):
                node.identity(fields)
            ref.write_text("first")
            a = node.identity(fields)["execution"]
            ref.write_text("second")
            b = node.identity(fields)["execution"]
            self.assertNotEqual(a["skills"][0]["sha256"], b["skills"][0]["sha256"])
            self.assertEqual(a["skills"][0]["status"], "declared")
            self.assertEqual(a["reported"]["model"], "alpha-v1")
            self.assertIsNone(a["reported"]["effort"])
            self.assertEqual(a["reasoning_effort"], "max")
            self.assertNotIn("execution", node.identity(fields, agent="different"))
        legacy = node.identity(dict(node_id="n", agent_id="a"))
        self.assertEqual(legacy["identity_key"], "n/a")
        self.assertNotIn("execution", legacy)

    def test_node_switch_discards_previous_claims(self):
        path = self.root / "node.json"
        node.save_config(CFG, path)
        node.save_config({"model_name": "beta"}, path)
        self.assertNotIn("reasoning_effort", replay.read(path))
        self.assertNotIn("harness_version", replay.read(path))

    def test_standalone_runner_never_keeps_model_prose(self):
        path = next(self.out.iterdir())
        with patch("builtins.input", return_value="extra text"), patch("sys.stdout", io.StringIO()):
            result = replay_runner.run_one(path, None)
        self.assertEqual(result["status"], "invalid")
        self.assertIsNone(result["reply"])
