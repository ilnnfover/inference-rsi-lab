import argparse
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import lab
from evidence import analyze, compare
from worker import prompts


class Loop(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.run = Path(temp.name)
        self.plan = {"mode": "live", "batch": 1, "rounds": 3, "input_len": 32, "output_len": 2}
        self.a = self.run / "B0.jsonl"
        self.b = self.run / "B1.jsonl"

    def arm(self, path, rate=100, ttft=1, tpot=1, tokens=(1, 2), n=3, prompt="abc"):
        with path.open("w") as f:
            for i in range(n):
                req = {"tokens": tokens, "ttft_s": ttft, "e2e_s": ttft + tpot}
                row = {
                    "round": i,
                    "batch": 1,
                    "prompt_sha256": prompt,
                    "output_tokens_per_s": rate,
                    "requests": [req],
                }
                print(json.dumps(row), file=f)

    def test_demo_and_skill(self):
        lab.start(self.run, argparse.Namespace(cmd="demo", csv=True, rounds=7, batch=32))
        result = lab.read(self.run / "result.json")
        self.assertEqual(result["verdict"], "reject_tokens")
        self.assertEqual(result["mismatches"], [[1, 0]])
        self.assertEqual(result["requests"], 6)
        self.assertNotIn("median", result)
        rank = lab.read(self.run / "profile.json")["ranks"]["0"]
        self.assertEqual(rank["typical_step"]["step"], "10")
        self.assertEqual(rank["top"][0]["op_type"], "GroupedMatmul")
        with patch.object(lab, "SKILL", self.run):
            (self.run / "references").mkdir()
            lab.learn(self.run, "check tokens")
            with self.assertRaises(FileExistsError):
                lab.learn(self.run, "overwrite")
            self.b.write_text("")
            with self.assertRaises(ValueError):
                lab.learn(self.run, "tampered")

    def test_decode_independent_gates(self):
        self.arm(self.a)
        self.arm(self.b, 120, 0.90, 1.1)
        self.assertEqual(compare(self.a, self.b, self.plan)["verdict"], "no_signal")
        self.arm(self.b, 120, 0.90, 0.90)
        result = compare(self.a, self.b, self.plan)
        self.assertEqual(result["verdict"], "review_signal")
        self.assertIsNone(result["acceptance_passed"])
        self.assertFalse(result["default_on"])

    def test_missing_and_invalid(self):
        self.arm(self.a)
        for args in [
            {"n": 1},
            {"n": 4},
            {"prompt": "different"},
            {"rate": float("nan")},
            {"tokens": [1]},
            {"tokens": [1, -1]},
            {"tpot": 0},
        ]:
            self.arm(self.b, **args)
            with self.subTest(args=args), self.assertRaises(ValueError):
                compare(self.a, self.b, self.plan)

    def test_stop_on_first_divergence(self):
        self.arm(self.a)
        self.arm(self.b, n=1, tokens=[2, 3])
        result = compare(self.a, self.b, self.plan)
        self.assertEqual(result["mismatches"], [[0, 0]])
        self.assertEqual(result["planned"], 3)
        self.assertEqual(result["requests"], 1)

    def test_rank_and_prompt(self):
        with self.assertRaises(ValueError):
            analyze(lab.EXAMPLE / "rank0", self.run, None)
        self.assertEqual(prompts(self.plan, 1), prompts(self.plan, 1))
        self.assertNotEqual(prompts(self.plan, 1), prompts(self.plan, 2))

    def test_single_flag_handoff(self):
        src = self.run / "src"
        pkg = src / "vllm_ascend"
        pkg.mkdir(parents=True)
        (pkg / "ascend_config.py").write_text("qwen35_trial: bool = False\n")
        (pkg / "candidate.py").touch()

        def fake_execute(run, arm, plan):
            if arm == "profile":
                return
            self.arm(run / (arm + ".jsonl"), tokens=[1])

        def fake_handoff(run, raw, csv_only):
            analyze(lab.EXAMPLE, run, None)

        with (
            patch.object(lab, "ENGINE", src),
            patch.object(lab, "snapshot", return_value={}),
            patch.object(lab, "git", return_value=b""),
            patch.object(lab, "execute", fake_execute),
            patch.object(lab, "handoff", fake_handoff),
        ):
            lab.start(
                self.run, argparse.Namespace(cmd="profile", phase="prefill", batch=1, rounds=3, csv=True)
            )
            (self.run / "diagnosis.json").write_text(
                json.dumps(
                    dict(lab.read(lab.EXAMPLE / "diagnosis.json"), target="vllm_ascend/candidate.py")
                )
            )
            for flag in ["VLLM_HUST_other", "qwen35_unknown", "qwen35_trial"]:
                (self.run / "change.json").write_text(
                    json.dumps({"flag": flag, "change": "test", "test": "ok"})
                )
                if flag != "qwen35_trial":
                    with self.assertRaises(ValueError):
                        lab.verify(self.run)
            lab.verify(self.run)
            self.assertEqual(
                lab.read(self.run / "arms.json"),
                {"B0": {"qwen35_trial": False}, "B1": {"qwen35_trial": True}},
            )
            self.assertEqual(lab.read(self.run / "result.json")["verdict"], "no_signal")
