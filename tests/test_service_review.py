"""Frozen C8 reports stay intact when the service diagnosis changes."""

import copy
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import lab
from rsi_lab.lab.workspace import _service_physical_pair, _single_reuse, _trial_service
from tools.matrix.service_review import review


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

    def test_trial_requires_bound_plan_and_complete_short_checks(self):
        root = Path(self.enterContext(TemporaryDirectory()))
        run = root / "verify"
        run.mkdir()
        runtime = {"pin": {"development": "base"}, "extensions": {"op": "v1"}}
        node = {"hardware_tag": "910B2"}
        lab.save(run / "plan.json", dict(verification_of="one", protocol="switch", node=node,
                                        environment={"runtime": runtime}))
        lab.save(run / "arms.json", {"B0": {"flag": 0}, "B1": {"flag": 1}})
        self.plan.update(verify_id=run.name, formal_plan_sha256=lab.digest(run / "plan.json"),
                         arms={"R0": {"flag": 0}, "A1": {"flag": 1}, "R1": {"flag": 0}},
                         parent=runtime["pin"], extensions=runtime["extensions"], identity=node,
                         devices={"0": "2", "1": "5"}, device_map_checked=True)
        lab.save(root / "plan.json", self.plan)
        lab.save(root / "report.json", self.report)
        for i, name in enumerate(self.plan["order"]):
            arm = root / name
            arm.mkdir()
            lab.save(arm / "greedy-match.json", dict(n=16, all_equal=True, mismatches=[]))
            lab.save(arm / "status.json", dict(drained=True, session_gone=True))
            if i:
                for task in ("mmlu", "text-gate", "image-gate"):
                    lab.save(arm / f"{task}-delta.json", dict(changed_lanes=dict.fromkeys(self.plan["order"][:i], [])))
        self.assertEqual(_trial_service(lab, run, root)["physical"], ["2", "5"])
        for path, field, bad in (
            ("plan.json", "formal_plan_sha256", "other"),
            ("R1/status.json", "drained", False),
            ("A1/image-gate-delta.json", "changed_lanes", {"R0": [1]}),
            ("A1/greedy-match.json", "n", 15),
        ):
            file = root / path
            original = file.read_bytes()
            data = lab.read(file)
            file.unlink()
            lab.save(file, dict(data, **{field: bad}))
            with self.subTest(path=path), self.assertRaises(ValueError):
                lab.advance_baseline(run, "trial", [], confirm=True, trial_service=root)
            file.write_bytes(original)

    def test_trial_bound_does_not_clear_the_original_diagnosis(self):
        arms = self.windows["16384-formal"]["arms"]
        arms["A1"]["ttft"] = 101.84
        result = review(self.plan, self.report)
        self.assertEqual(result["diagnosis"], "review")
        self.assertTrue(result["trial_performance"])
        self.assertIsNone(result["acceptance_passed"])
        arms["A1"]["ttft"] = 102.1
        self.assertFalse(review(self.plan, self.report)["trial_performance"])
        arms["A1"]["ttft"] = 100
        arms["A1"]["q"] = 99.5
        self.assertFalse(review(self.plan, self.report)["trial_performance"])
        arms["A1"]["q"] = 100
        self.windows["4096-formal"]["arms"]["A1"]["tpot"] = 98.5
        self.assertFalse(review(self.plan, self.report)["trial_performance"])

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

    def test_service_physical_pair_validates_shape_and_honors_device_order(self):
        self.assertEqual(_service_physical_pair({"devices": {"0": "2", "1": "5"}}), ["2", "5"])
        self.assertEqual(
            _service_physical_pair({"devices": {"0": "2", "2": "5"}, "device_order": "2,0"}),
            ["5", "2"],
        )
        for bad in (
            {},
            {"devices": ["2", "5"]},
            {"devices": {"0": "2", "1": "2"}},
            {"devices": {"0": "2", "1": "bad"}},
            {"devices": {"0": "2", "1": "5"}, "device_order": "0,9"},
        ):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                _service_physical_pair(bad)

    def test_single_reuse_falls_back_to_older_matching_verification(self):
        root = Path(self.enterContext(TemporaryDirectory()))
        for name in ("v-old", "v-new"):
            (root / name).mkdir()
            (root / name / "attribution.json").write_text("{}")
        wl = {"phase": "decode", "batch": 8, "input_len": 4096, "output_len": 256, "decode_steps": 64,
              "primary": "tpot_s", "blocks": 2, "rounds": 4, "noise_floor": 0.01}
        wl_sha = lab.hub.workload_sha256(wl)
        verifications = [
            {"independent": True, "verify_id": "v-old", "run_id": "v-old", "workload_sha256": wl_sha, "manifest_sha256": "m1"},
            {"independent": True, "verify_id": "v-new", "run_id": "v-new", "workload_sha256": wl_sha, "manifest_sha256": "m2"},
        ]

        def fake_inputs(_lab, run, *_args, **_kwargs):
            if run.name == "v-new":
                raise ValueError("复验环境、设备或模型已变化")
            return ([], {}, {})

        with (
            patch.object(lab, "RUNS", root),
            patch.object(lab.catalog, "promotions", return_value={"sub1": {"verifications": ["v-old", "v-new"]}}),
            patch.object(lab.hub, "list_verifications", return_value=verifications),
            patch("rsi_lab.lab.workspace._baseline_inputs", side_effect=fake_inputs),
        ):
            reused = _single_reuse(lab, {"id": "sub1"}, wl, "0,1", root)
            self.assertEqual(reused["reuse_run"], "v-old")
            self.assertEqual(reused["manifest_sha256"], "m1")
