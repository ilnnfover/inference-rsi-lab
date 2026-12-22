"""CPU integration tests for bounded GDN probes via the public Operator Lab CLI."""

import io
import json
import subprocess
import sys
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest.mock import patch

from tests.test_operator_lab_s2 import _FAKE_WORKER_SRC, _make_profile
from tools.operator_lab import artifacts, runner, service
from tools.operator_lab.__main__ import main


class ProbeTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.folder = Path(tmp.name)
        self.root = self.folder / "exp"
        self.worker = self.folder / "worker.py"
        self.outcomes({4: 24, 8: 12})

    def outcomes(self, times):
        self.worker.write_text(
            _FAKE_WORKER_SRC.replace(
                '("candidate", 12.0)', f'("candidate", {times!r}[wl["op_rows"]])'
            )
        )

    def cpu_batch(self, root, **options):
        return runner.run_batch(
            root,
            worker_override=self.worker,
            env_override={},
            acquire_lock=False,
            use_env_wrapper=False,
            **options,
        )

    def build(self, rows=(4, 8), *, derive=True):
        profiles = [_make_profile(self.folder, f"p{n}", batch=n, op_rows=n) for n in rows]
        service.build_experiment(
            op="gdn_decode_preprocess",
            profiles=[*profiles, profiles[0]],
            out_root=self.root,
            allow_derived_layout=derive,
        )
        self.cpu_batch(self.root, execute=True, devices="0,1")

    def snapshot(self):
        return {
            p.relative_to(self.root): p.read_bytes() for p in self.root.rglob("*") if p.is_file()
        }

    def cli(self, *args, expected=0):
        out, err = io.StringIO(), io.StringIO()
        with (
            patch.object(service, "run_batch", side_effect=self.cpu_batch),
            redirect_stdout(out),
            redirect_stderr(err),
        ):
            code = main(["probe", str(self.root), *args])
        self.assertEqual(code, expected, err.getvalue())
        return json.loads((err if code else out).getvalue())

    def test_discovery_only_cli_midpoint_deterministic_without_writes(self):
        self.build()
        frozen = self.snapshot()
        cmd = [sys.executable, "-m", "tools.operator_lab", "probe", str(self.root)]
        preview = subprocess.run(cmd, text=True, capture_output=True, timeout=15)
        self.assertEqual(preview.returncode, 0, preview.stderr)
        result = json.loads(preview.stdout)
        self.assertEqual(result, self.cli())
        self.assertEqual(result["status"], "preview")
        self.assertEqual(result["next_cases"][0]["op_rows"], 6)
        self.assertEqual(result["next_cases"][0]["reason"], "reversal")
        self.assertEqual(result["next_cases"][0]["value_score"], 40)
        self.assertTrue(any("graph_key" in x["missing_fields"] for x in result["recapture"]))
        self.assertEqual(result["estimated_rank_starts"], 2)
        self.assertEqual(result["model_starts"], 0)
        self.assertGreater(result["estimated_card_minutes"], 0)
        self.assertFalse(result["export_allowed"])
        self.assertEqual(self.snapshot(), frozen)

    def test_updating_boundary_and_resuming_never_rewrites_or_recharges(self):
        self.build()
        service.fit_experiment(self.root)
        self.cpu_batch(self.root, devices="0,1", stage="heldout", execute=True)
        service.fit_experiment(self.root)
        parent = self.snapshot()
        self.outcomes({6: 12, 5: 24})
        args = ("--execute", "--max-rounds", "2", "--max-points", "2")
        result = self.cli(*args)
        self.assertEqual(result["stop_reason"], "max_rounds")
        self.assertEqual([r["results"][0]["op_rows"] for r in result["rounds"]], [6, 5])
        self.assertEqual(result["card_minutes"], sum(r["card_minutes"] for r in result["rounds"]))
        child = self.root / "probes" / "round-0001"
        case = artifacts.load_jsonl(child / "workloads.jsonl")[0]
        self.assertEqual(case["weight"], 0)
        self.assertFalse(case["required_for_dispatch"])
        self.assertIsNone(case["route_key"]["graph_key"])
        self.assertFalse(case["observed_logical_tokens"])
        selection = artifacts.load_json(child / "selection.json")
        self.assertEqual(selection["decisions"][case["route_key_id"]]["frozen_winner"], "baseline")
        self.assertNotEqual(selection, artifacts.load_json(self.root / "selection.json"))
        self.assertFalse((child / "policy.json").exists())
        before = self.snapshot()
        self.assertTrue(parent.items() <= before.items())
        with patch.object(runner, "launch_dual_rank") as launch:
            self.assertEqual(self.cli(*args), result)
            self.assertIn("预算", self.cli("--execute", expected=1)["error"])
            launch.assert_not_called()
        self.assertEqual(self.snapshot(), before)

    def test_slow_midpoint_drives_second_probe_to_seven_then_stops_at_point_budget(self):
        self.build()
        self.outcomes({6: 24, 7: 12})
        result = self.cli("--execute", "--max-rounds", "4", "--max-points", "2")
        self.assertEqual(result["stop_reason"], "max_points")
        self.assertEqual([r["results"][0]["op_rows"] for r in result["rounds"]], [6, 7])

    def test_nonmonotonic_two_reversals_one_batch(self):
        self.outcomes({4: 24, 8: 12, 12: 24, 6: 19, 10: 19})
        self.build((4, 8, 12))
        preview = self.cli("--max-points", "4")
        self.assertEqual([c["op_rows"] for c in preview["next_cases"]], [6, 10])
        self.assertEqual(preview["estimated_rank_starts"], 2)
        result = self.cli("--max-points", "4", "--execute")
        self.assertEqual(result["measured_points"], 2)
        self.assertEqual(len(result["rounds"]), 1)

    def test_unknown_stride_needs_capture_no_worker(self):
        self.build(derive=False)
        before = self.snapshot()
        with patch.object(runner, "launch_dual_rank") as launch:
            result = self.cli("--execute")
            launch.assert_not_called()
        self.assertEqual(self.snapshot(), before)
        self.assertEqual(result["stop_reason"], "no_new_points")
        self.assertTrue(any("a_stride" in job["missing_fields"] for job in result["recapture"]))

    def test_budget_before_launch_including_invalid_limits(self):
        self.build()
        before = self.snapshot()
        with patch.object(runner, "launch_dual_rank") as launch:
            result = self.cli("--execute", "--max-card-minutes", "0.0001")
            self.assertEqual(result["stop_reason"], "max_card_minutes")
            for limit, value in (
                ("--max-rounds", "0"),
                ("--max-points", "-1"),
                ("--max-card-minutes", "nan"),
                ("--max-card-minutes", "inf"),
            ):
                with self.subTest(limit=limit, value=value):
                    self.cli("--execute", limit, value, expected=1)
            launch.assert_not_called()
        self.assertEqual(self.snapshot(), before)

    def test_no_gaps_never_walks_outside_stable_region(self):
        self.outcomes({4: 12, 5: 12})
        self.build((4, 5))
        self.assertEqual(self.cli()["stop_reason"], "no_new_points")

    def test_single_observation_proposes_only_in_guard_neighbor(self):
        self.outcomes({128: 24})
        self.build((128,))
        result = self.cli("--max-points", "10")
        self.assertEqual([p["op_rows"] for p in result["next_cases"]], [127])
        self.assertEqual(result["next_cases"][0]["reason"], "boundary_neighbor")

    def test_interrupt_between_publication_and_fit_recovers_without_rank_launch(self):
        self.build()
        self.outcomes({6: 24})
        with patch.object(service, "fit_experiment", side_effect=RuntimeError("interrupt")):
            self.assertIn("interrupt", self.cli("--execute", expected=1)["error"])
        child = self.root / "probes" / "round-0001"
        self.assertFalse((child / "selection.json").exists())
        with patch.object(runner, "launch_dual_rank") as launch:
            preview = self.cli()
            self.assertFalse((child / "selection.json").exists())
            result = self.cli("--execute")
            launch.assert_not_called()
        self.assertEqual(preview["card_minutes"], result["card_minutes"])
        self.assertTrue((child / "selection.json").exists())

    def test_charge_failed_attempt_once_require_explicit_retry(self):
        self.build()
        self.worker.write_text("raise SystemExit(1)")
        self.assertIn("rank", self.cli("--execute", expected=1)["error"])
        result = self.cli("--execute")
        self.assertEqual(result["stop_reason"], "failed_attempt")
        self.assertGreater(result["card_minutes"], 0)
        self.assertEqual(len(result["failed_attempts"]), 1)
        self.outcomes({6: 24})
        recovered = self.cli("--retry-failed", "--execute")
        self.assertEqual(recovered["measured_points"], 1)
        self.assertEqual(recovered["failed_attempts"], result["failed_attempts"])
        self.assertEqual(
            recovered["card_minutes"],
            result["card_minutes"] + recovered["rounds"][0]["card_minutes"],
        )
        self.assertEqual(self.cli("--execute"), recovered)

    def test_missing_cost_never_retries(self):
        self.build()
        self.worker.write_text("raise SystemExit(1)")
        self.cli("--execute", expected=1)
        child = self.root / "probes" / "round-0001"
        next(child.glob("attempts/*/cost.json")).unlink()
        with patch.object(runner, "launch_dual_rank") as launch:
            error = self.cli("--execute", "--retry-failed", expected=1)
            self.assertIn("成本未知", error["error"])
            launch.assert_not_called()

    def test_numerical_diagnostic_never_retried(self):
        self.build()
        self.worker.write_text(
            "from pathlib import Path\nimport sys\n"
            "(Path(sys.argv[1]) / ('rank-' + sys.argv[2] + '.numerical')).write_text('recurrent')\n"
            "raise SystemExit(1)"
        )
        self.cli("--execute", expected=1)
        with patch.object(runner, "launch_dual_rank") as launch:
            error = self.cli("--execute", "--retry-failed")
            self.assertEqual(error["stop_reason"], "manual_review")
            launch.assert_not_called()

    def test_raw_numerical_counterexample_blocks_later_rounds(self):
        self.build()
        self.worker.write_text(
            _FAKE_WORKER_SRC.replace('"numerical_status": "ok"', '"numerical_status": "failed"')
        )
        result = self.cli("--execute", "--max-points", "3", "--max-rounds", "3")
        self.assertEqual(result["stop_reason"], "manual_review")
        self.assertEqual(result["measured_points"], 1)
        self.assertEqual(result["manual_review"][0]["reason"], "numerical_or_state_failure")
        self.assertFalse(result["export_allowed"])

    def test_child_tamper_rejected_before_launch(self):
        self.build()
        self.outcomes({6: 12})
        self.cli("--execute")
        path = self.root / "probes" / "round-0001" / "plan.json"
        changed = artifacts.load_json(path)
        changed["probe"]["parent_sha256"] = "other"
        artifacts.save_json(path, changed)
        with patch.object(runner, "launch_dual_rank") as launch:
            self.assertIn("父摘要", self.cli("--execute", expected=1)["error"])
            launch.assert_not_called()

    def test_real_parent_export_denied_after_bad_boundary_without_overwriting_policy(self):
        self.observed_parent()
        self.assertEqual(
            service.audit_experiment(self.root, require_experiment_eligible=True)["status"], "ok"
        )
        before = (self.root / "policy.json").read_bytes()
        self.worker.write_text(
            _FAKE_WORKER_SRC.replace('"numerical_status": "ok"', '"numerical_status": "failed"')
        )
        self.assertEqual(self.cli("--execute")["stop_reason"], "manual_review")
        with self.assertRaisesRegex(ValueError, "补测"):
            service.render_policy(self.root, mode="experiment")
        self.assertEqual((self.root / "policy.json").read_bytes(), before)
        self.assertFalse((self.root / "exports").exists())

    def test_near_noise_precedes_a_stable_coverage_gap(self):
        self.outcomes({4: 20, 8: 24, 12: 24})
        self.build((4, 8, 12))
        result = self.cli("--max-points", "3")
        self.assertEqual(
            [(c["op_rows"], c["reason"]) for c in result["next_cases"]],
            [(6, "near_noise"), (10, "coverage_hole")],
        )

    def test_no_cross_layout_interpolation(self):
        from tools.operator_lab.probe_planner import Point, next_cases

        self.build()
        cases = sorted(
            artifacts.load_jsonl(self.root / "workloads.jsonl"), key=lambda c: c["op_rows"]
        )
        first = Point(cases[0], {"status": "regression", "metrics": {"median_gain": -0.1}}, 20)
        for change in (
            {"a_stride": [32, 1]},
            {"configured_graph_mode": "NONE"},
            {"padding_class": "padded"},
        ):
            second = Point(
                dict(cases[1], **change), {"status": "win", "metrics": {"median_gain": 0.1}}, 20
            )
            self.assertNotIn(6, [c["op_rows"] for c in next_cases([first, second])])

    def observed_parent(self, valid=(3, 4), *, fit=True):
        from tests.test_operator_lab_gdn_graph import _graph_profile

        profiles = [_graph_profile(self.folder, f"p{n}", n, rows=2 if n == 2 else 4) for n in valid]
        service.build_experiment(op="gdn_decode_preprocess", profiles=profiles, out_root=self.root)
        self.worker.write_text(_FAKE_WORKER_SRC)
        for stage in ("discovery", "heldout") if fit else ("discovery",):
            self.cpu_batch(self.root, devices="0,1", stage=stage, execute=True)
            if fit:
                service.fit_experiment(self.root)

    def test_graph_padding_and_full_rows_share_probe_cost_and_keep_origins(self):
        self.observed_parent()
        preview = self.cli("--max-points", "2")
        self.assertEqual([p["op_rows"] for p in preview["next_cases"]], [3, 5])
        for case in preview["next_cases"]:
            self.assertEqual(len(case["endpoints"]), 2)
            self.assertEqual(case["value_score"], 40)
        result = self.cli("--execute", "--max-points", "2")
        self.assertEqual(result["measured_points"], 2)
        self.assertEqual([r["op_rows"] for r in result["rounds"][0]["results"]], [3, 5])
        self.assertEqual(service.render_policy(self.root, mode="experiment")["status"], "rendered")

    def test_parent_marker_blocks_export_and_scheduling(self):
        self.observed_parent()
        folder = self.root / "attempts" / "failed"
        folder.mkdir()
        (folder / "rank-1.numerical").touch()
        self.assertEqual(self.cli()["stop_reason"], "manual_review")
        with self.assertRaisesRegex(ValueError, "数值"):
            service.render_policy(self.root, mode="experiment")

    def test_gdn_open_key_blocks_mixed_experiment_export(self):
        self.observed_parent((2, 3))
        self.assertTrue(self.cli()["recapture"])
        with self.assertRaises(ValueError):
            service.render_policy(self.root, mode="experiment")

    def test_skipped_rank_invalidates_probe_and_parent_export(self):
        self.observed_parent()
        self.worker.write_text(
            _FAKE_WORKER_SRC.replace(
                '"numerical_status": "ok"', '"numerical_status": "skipped" if rank else "ok"'
            )
        )
        self.assertEqual(self.cli("--execute")["stop_reason"], "manual_review")
        with self.assertRaisesRegex(ValueError, "补测"):
            service.render_policy(self.root, mode="experiment")

    def test_renamed_or_removed_bad_child_never_reprobes_or_exports(self):
        self.observed_parent()
        self.worker.write_text(
            _FAKE_WORKER_SRC.replace('"numerical_status": "ok"', '"numerical_status": "failed"')
        )
        self.cli("--execute")
        child = self.root / "probes" / "round-0001"
        for dest in (child.parent / "round1", self.folder / "elsewhere"):
            child.rename(dest)
            with patch.object(runner, "launch_dual_rank") as launch:
                self.cli("--execute", expected=1)
                launch.assert_not_called()
            with self.assertRaisesRegex(ValueError, "补测"):
                service.render_policy(self.root, mode="experiment")
            child = dest

    def test_tampered_failed_cost_denies_retry(self):
        self.build()
        self.worker.write_text(_FAKE_WORKER_SRC.replace('"repeats": 1', '"repeats": 2'))
        self.cli("--execute", expected=1)
        path = next(self.root.glob("probes/*/attempts/*/cost.json"))
        artifacts.save_json(path, dict(artifacts.load_json(path), locked_s=0, card_minutes=0))
        with patch.object(runner, "launch_dual_rank") as launch:
            self.cli("--retry-failed", "--execute", expected=1)
            launch.assert_not_called()

    def test_child_regular_run_rejected_before_either_stage(self):
        self.build()
        self.worker.write_text("raise SystemExit(1)")
        self.cli("--execute", expected=1)
        child = self.root / "probes" / "round-0001"
        before = self.snapshot()
        with patch.object(runner, "launch_dual_rank") as launch:
            for stage in ("discovery", "heldout"):
                with self.assertRaisesRegex(ValueError, "probe"):
                    self.cpu_batch(child, devices="0,1", stage=stage, execute=True)
            launch.assert_not_called()
        self.assertEqual(before, self.snapshot())

    def test_slow_startup_consumes_deadline_no_second_rank(self):
        import time

        self.build()
        self.outcomes({6: 12})
        popen = subprocess.Popen

        def delayed(*args, **kwargs):
            time.sleep(0.57)
            return popen(*args, **kwargs)

        with patch.object(runner.subprocess, "Popen", side_effect=delayed) as startups:
            self.cli("--execute", "--max-card-minutes", "0.035", expected=1)
            self.assertEqual(startups.call_count, 1)
        result = self.cli("--max-card-minutes", "0.035")
        self.assertEqual(result["measured_points"], 0)
        self.assertGreater(result["card_minutes"], 0.56 / 30)
        self.assertEqual(result["stop_reason"], "max_card_minutes")

    def test_environment_drift_before_both_real_worker_modes(self):
        from tests.test_operator_lab_gdn import GdnTrial

        fixture = GdnTrial()
        self.addCleanup(fixture.doCleanups)
        fixture.setUp()
        regular = fixture.root / "regular"
        service.build_experiment(
            op="gdn_decode_preprocess",
            profiles=[fixture.prof],
            out_root=regular,
            allow_derived_layout=True,
            use_graph=False,
        )
        for root in (fixture.build("cpu", derive=True), regular):
            fixture.runtime["versions"] = {"torch": "cpu"}
            fixture.run_stage(root)
            fixture.runtime["versions"] = {"torch": "drift"}
            with patch.object(runner, "launch_dual_rank") as launch:
                result = fixture.cli("probe", root, "--execute", expected=1)
                self.assertIn("环境", result["error"])
                launch.assert_not_called()
            self.assertFalse(list(root.glob("probes/*/batches/*")))

    def test_late_cleanup_recorded_as_overrun_not_a_win(self):
        import time

        self.build()

        def delayed_cleanup(*args, **kwargs):
            time.sleep(1.08)
            return {"0": 0, "1": 0}

        with patch.object(runner, "launch_dual_rank", side_effect=delayed_cleanup) as launch:
            args = ("--max-card-minutes", "0.035", "--execute")
            self.assertIn("超出预算", self.cli(*args, expected=1)["error"])
            stopped = self.cli(*args, "--retry-failed")
            self.assertEqual(launch.call_count, 1)
        self.assertEqual(stopped["stop_reason"], "budget_overrun")
        self.assertGreater(stopped["budget_overrun_s"], 0)
        self.assertGreater(stopped["card_minutes"], 0.035)
        self.assertEqual(stopped["measured_points"], 0)
        self.assertFalse(list(self.root.glob("probes/*/batches/*")))

    def test_parent_marker_after_publication_does_not_erase_spent_cost(self):
        self.observed_parent()
        report = self.cli("--execute")
        marker = self.root / "attempts" / "failed"
        marker.mkdir()
        (marker / "rank-1.numerical").touch()
        held = self.cli("--execute")
        self.assertEqual(held["stop_reason"], "manual_review")
        self.assertEqual(held["card_minutes"], report["card_minutes"])
        self.assertEqual(held["rounds"], report["rounds"])

    def assert_probe_rejected_without_writes(self):
        before = self.snapshot()
        with patch.object(runner, "launch_dual_rank") as launch:
            for args in ((), ("--execute",), ("--execute", "--retry-failed")):
                self.cli(*args, expected=1)
            launch.assert_not_called()
        self.assertEqual(self.snapshot(), before)

    def test_discovery_parent_sources_and_receipt_checked_on_every_resume(self):
        self.observed_parent(fit=False)
        self.assertFalse((self.root / "selection.json").exists())
        metadata = self.folder / "p3" / "raw" / "gdn-meta-1.json"
        receipt = self.root / "build_report.json"
        self.assertEqual(self.cli()["status"], "preview")
        for resumed in (False, True):
            if resumed:
                self.assertEqual(self.cli("--execute")["measured_points"], 1)
            for path in (metadata, receipt):
                data = path.read_bytes()
                with self.subTest(resumed=resumed, missing=path.name):
                    path.unlink()
                    self.assert_probe_rejected_without_writes()
                path.write_bytes(data)
            original = receipt.read_bytes()
            with self.subTest(resumed=resumed, corrupt=receipt.name):
                artifacts.save_json(
                    receipt, dict(artifacts.load_json(receipt), gdn_inputs_sha256="a" * 64)
                )
                self.assert_probe_rejected_without_writes()
            receipt.write_bytes(original)
        self.assertEqual(self.cli("--execute")["measured_points"], 1)

    def test_rebound_discovery_batch_cannot_replace_gdn_build_receipt(self):
        from evidence import digest

        self.observed_parent(fit=False)
        workloads = self.root / "workloads.jsonl"
        cases = artifacts.load_jsonl(workloads)
        cases[0]["weight"] = 10000
        artifacts.save_jsonl(workloads, cases)
        batch = next(self.root.glob("batches/*/batch_plan.json"))
        artifacts.save_json(batch, dict(artifacts.load_json(batch), workloads=cases))
        manifest = batch.parent / "manifest.json"
        record = artifacts.load_json(manifest)
        record["files"][batch.name] = digest(batch)
        artifacts.save_json(manifest, record)
        self.assert_probe_rejected_without_writes()
