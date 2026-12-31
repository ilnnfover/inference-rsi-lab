"""Frozen C8 reports stay intact when the service diagnosis changes."""

import copy
import unittest

from tools.probes.service_review import review


class ServiceReviewTest(unittest.TestCase):
    def setUp(self):
        self.plan = {
            "order": ["R0", "A1", "R1"],
            "noise": 0.01,
            "guard": ["q", "ttft", "tpot"],
            "primary": "4096-formal mean TPOT",
            "holdout": "16384-formal",
            "c8": {
                "concurrency": 8,
                "warmup_seconds": 60,
                "formal_arrival_seconds": 300,
                "drain_all": True,
                "max_output_tokens": 256,
            },
        }
        self.windows = {}
        for key in ("4096-formal", "16384-formal"):
            arms = {a: {"q": 100, "ttft": 100, "tpot": 100} for a in self.plan["order"]}
            arms["A1"]["tpot"] = 95
            self.windows[key] = {"arms": arms, "signal": "retest"}
        self.report = {"windows": self.windows, "acceptance_passed": None}



    def test_limits_and_no_rewrite(self):
        window = self.windows["16384-formal"]
        for ttft, label in [(101, "clear"), (101.1, "review"), (103, "review"), (103.01, "stop")]:
            window["arms"]["A1"]["ttft"] = ttft
            before = copy.deepcopy(self.report)
            output = review(self.plan, self.report)
            self.assertEqual(output["diagnosis"], label)
            self.assertIsNone(output["acceptance_passed"])
            self.assertEqual(self.report, before)

    def test_drift_does_not_hide_candidate_loss_against_second_reference(self):
        arms = self.windows["4096-formal"]["arms"]
        arms["R1"]["q"] = 102
        arms["A1"]["q"] = 99
        result = review(self.plan, self.report)["windows"]["4096-formal"]
        self.assertEqual(result["reference"], "review")
        self.assertEqual(result["candidate"], "review")
        self.assertAlmostEqual(result["metrics"]["q"]["gain_R1"], 99 / 102 - 1)
        arms["R1"]["q"] = 104
        self.assertEqual(review(self.plan, self.report)["diagnosis"], "stop")

    def test_primary_must_beat_both_and_holdout_does_not_need_a_gain(self):
        self.windows["16384-formal"]["arms"]["A1"]["tpot"] = 100
        self.assertEqual(review(self.plan, self.report)["diagnosis"], "clear")
        self.windows["4096-formal"]["arms"]["A1"]["tpot"] = 99
        self.assertEqual(review(self.plan, self.report)["diagnosis"], "inconclusive")

    def test_mismatched_candidate_and_tampered_frozen_gains_rejected(self):
        self.plan["order"][1] = "A3"
        with self.assertRaises(ValueError):
            review(self.plan, self.report)
        self.plan["order"][1] = "A1"
        self.windows["16384-formal"]["gain_vs_R0_R1"] = [
            {"q": 0, "ttft": -0.04, "tpot": 0.05},
            {"q": 0, "ttft": 0, "tpot": 0.05},
        ]
        with self.assertRaises(ValueError):
            review(self.plan, self.report)

    def test_missing_or_invalid_measurements_never_clear(self):
        a = self.windows["16384-formal"]["arms"]
        for v in [None, False, 0, -1, float("inf"), float("nan")]:
            a["A1"]["ttft"] = v
            with self.assertRaises(ValueError):
                review(self.plan, self.report)
        del a["R1"]
        with self.assertRaises(ValueError):
            review(self.plan, self.report)
