"""Exercise the optional paired probe without a device, model or candidate import."""

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import lab
from tools.baseline_probe import collect


class PairedProbe(unittest.TestCase):
    def setUp(self):
        self.home = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.enterContext(patch.object(lab, "RUNS", self.home))
        self.enterContext(
            patch.dict(
                lab.NODE_CFG,
                {
                    "locks_dir": str(self.home / "locks"),
                    "workspaces_dir": str(self.home / "workspaces"),
                },
            )
        )
        self.engine = self.home / "workspaces" / "case" / "engine"
        self.engine.mkdir(parents=True)
        self.args = collect.arguments(
            [
                "trial",
                "--workspace",
                "case",
                "--graph-source",
                str(self.home),
                "--devices",
                "0,1",
                "--variant",
                "both",
                "--max-card-minutes",
                "40",
            ]
        )
        self.mapping = {"0": "0", "1": "5"}
        self.enterContext(patch.object(lab, "device_map", return_value=self.mapping))
        self.plan = dict(environment=dict(runtime=dict(logical_to_physical=self.mapping)))
        self.prepare = self.enterContext(patch.object(collect, "prepare", return_value=self.plan))
        self.arm = self.enterContext(patch.object(collect, "measure"))
        self.compare = self.enterContext(
            patch.object(collect, "compare", return_value={"scope": "diagnostic"})
        )

    def test_mandatory_budget_and_fresh_names_before_any_work(self):
        self.args.max_card_minutes = 0
        self.assertRaises(ValueError, collect.run_pair, self.args)
        self.args.max_card_minutes = 40
        (self.home / "trial-both").mkdir()
        self.assertRaises(FileExistsError, collect.run_pair, self.args)
        self.prepare.assert_not_called()
        self.arm.assert_not_called()

    def test_same_deadline_and_separate_arms(self):
        self.assertEqual(collect.run_pair(self.args), {"scope": "diagnostic"})
        self.assertEqual(self.arm.call_count, 2)
        a, b = [c.args for c in self.arm.call_args_list]
        self.assertEqual(a[-1], b[-1])
        self.assertEqual([a[0].name, b[0].name], ["trial-off", "trial-both"])
        for path in [a[0], b[0]]:
            self.assertEqual(lab.read(path / "reservation.json")["status"], "complete")
        self.compare.assert_called_once_with(lab, "trial-off", "trial-both")

    def test_failure_accounts_and_stops_before_second_arm(self):
        self.arm.side_effect = TimeoutError
        self.assertRaises(TimeoutError, collect.run_pair, self.args)
        self.assertEqual(self.arm.call_count, 1)
        failed = lab.read(self.home / "trial-off" / "reservation.json")
        self.assertEqual(failed["status"], "failed")
        self.assertGreaterEqual(failed["seconds"], 0)
        self.assertFalse((self.home / "trial-both").exists())
        self.compare.assert_not_called()

    def test_drifted_mapping_never_launches(self):
        with patch.object(lab, "device_map", return_value={"0": "0", "1": "3"}):
            self.assertRaises(ValueError, collect.run_pair, self.args)
        self.arm.assert_not_called()

    def test_sweep_contains_every_valid_row_through_first_fallback(self):
        cases = collect.diagnostics()
        self.assertEqual(len({key for key, *_ in cases}), 153)
        self.assertEqual(
            [len(ins) for key, ins, outs, _ in cases if key.startswith("n")], list(range(1, 130))
        )
        for _, ins, outs, repeat in cases:
            self.assertEqual(repeat, 1)
            self.assertTrue(
                all(0 < i and 0 < o and i + o <= 8192 for i, o in zip(ins, outs, strict=True))
            )

    def test_busy_device_and_expired_deadline_do_not_reach_engine(self):
        plan = dict(self.plan, devices=self.args.devices)
        status = "No running processes found in NPU 0 "
        with patch.object(collect.subprocess, "check_output", return_value=status):
            with self.assertRaisesRegex(ValueError, "空闲"):
                collect._idle(self.home, plan, collect.time.monotonic() + 60)
        with patch.object(collect.subprocess, "check_output", return_value=status) as query:
            with self.assertRaises(TimeoutError):
                collect._idle(self.home, plan, collect.time.monotonic() - 1)
            query.assert_not_called()

    def test_graph_source_must_match_before_loading(self):
        (self.home / "step_worker.py").write_text("raise RuntimeError()")
        self.assertRaisesRegex(ValueError, "#152", collect._code, self.home)

    def test_last_arm_remains_ineligible_after_postflight_drift(self):
        self.prepare.side_effect = [self.plan, dict(self.plan, unexpected=True)]
        self.assertRaises(ValueError, collect.run_pair, self.args)
        last = lab.read(self.home / "trial-both" / "reservation.json")
        self.assertEqual(last["status"], "failed")
        self.compare.assert_not_called()
