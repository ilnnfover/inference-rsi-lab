import json
import shutil
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import lab
from tools.quick import quick_value as value


GRAPH = dict(cudagraph_mode="FULL_AND_PIECEWISE", cudagraph_capture_sizes=[1, 2, 16],
             max_cudagraph_capture_size=16)


def write(path, data):
    path.write_text(json.dumps(data))


def arm(path, seconds, token=1):
    requests = [{"tokens": [token], "ttft_s": seconds}]
    path.write_text("\n".join(json.dumps({"batch": 1, "round": i, "requests": requests,
                                         "prompt_sha256": str(i), "output_tokens_per_s": 1 / seconds})
                              for i in range(3)))


class RegistryTests(unittest.TestCase):
    def test_offline_registry_does_not_replace_live_switches(self):
        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        files = lab.catalog.registry_snapshot()
        enabled = lab.catalog.switches("VLLM_HUST_REPLAY_TEST", True)
        base = lab.catalog.switches()
        write(root / "arms.json", dict(reference=base, B1=enabled))
        write(root / "00-0-B1.settings.json", enabled)
        live = root / "registry"
        shutil.copytree(lab.catalog.REGISTRY, live)
        write(live / "local.json", [dict(id="new", flags=["VLLM_HUST_NEW_SWITCH"])])
        env = dict(registry_files=files, registry=lab.catalog.fingerprint(files))
        with patch.object(lab.catalog, "REGISTRY", live):
            value.check_switches(root, "VLLM_HUST_REPLAY_TEST", base, offline_env=env)
            with self.assertRaises(ValueError):
                value.check_switches(root, "VLLM_HUST_REPLAY_TEST", base)
            with patch.object(lab.catalog, "_historical_registry", return_value=files) as lookup:
                value.check_switches(root, "VLLM_HUST_REPLAY_TEST", base, offline_env=dict(registry=env["registry"]))
                lookup.assert_called_once_with(env["registry"])
            files["baseline.json"] += " "
            with self.assertRaisesRegex(ValueError, "摘要"):
                value.check_switches(root, "VLLM_HUST_REPLAY_TEST", base, offline_env=env)


class BatchTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name) / "trial"
        self.root.mkdir()
        self.wl = {"phase": "prefill", "rounds": 3, "blocks": 2, "batch": 1, "input_len": 4, "output_len": 1,
                   "primary": "ttft_s", "noise_floor": 0.01}
        self.sub = {"schema_version": 3, "base_commit": "dev", "host_commit": "host", "flag": "test",
                    "patch_sha256": lab.hub.canonical_sha256("patch"), "submission_id": "s",
                    "workload_sha256": lab.hub.workload_sha256(self.wl), "workload": self.wl}
        self.plan = {"devices": "0,1", "quick": True, "mode": "live", "engine": {}, "baseline": {},
                     "environment": {"commit": "dev", "host_commit": "host", "source": "/engine"}}
        self.summary = {"scope": "quick_screen", "acceptance_passed": None, "pair_card_minutes": 4,
                        "pair_wall_s": 120, "order": ["R0", "00-0-B1"]}
        for mocker in (patch.object(lab.hub, "load_submission", return_value=(self.sub, None)),
                       patch.object(lab.catalog, "switches", return_value={"on": True}),
                       patch.object(value, "outcome", return_value="no_formal")):
            mocker.start()
            self.addCleanup(mocker.stop)

    def launch(self, name, order, **extra):
        folder = self.root / name
        folder.mkdir(exist_ok=True)
        write(folder / "plan.json", dict(self.plan, order=order, **extra))
        for label in order:
            write(folder / f"{label}.command.json", {"exit_code": 0, "devices": "0,1", "process_s": 20, "arm": label})
            write(folder / f"{label}.timing.json", {"engine_init_s": 10, "warmup_s": 1, "measurement_s": 5})
            write(folder / f"{label}.settings.json", {"on": True} if label.endswith("B1") else {})
        if "00-0-B1" in order:
            write(folder / "arms.json", {"reference": {}, "B1": {"on": True}})
            (folder / "candidate.patch").write_bytes(lab.hub.canonical_bytes("patch"))
        return folder

    def shared(self):
        baseline = self.launch("baseline", ["R0", "R1"], screen_workloads=[self.wl], shared_reference=True)
        self.launch("default", ["R0"])
        candidate = self.launch("candidate-00", ["00-0-B1"], screen_workloads=[dict(self.wl, submission_id="s")],
                                patch_sha256=self.sub["patch_sha256"], flag="test")
        for path in (baseline, candidate):
            (path / "0").mkdir()
            arm(path / "0/R0.jsonl", 1)
        arm(baseline / "0/R1.jsonl", 1)
        arm(candidate / "0/00-0-B1.jsonl", 1.05)
        write(baseline / "R0.graph.json", GRAPH)
        write(baseline / "R1.graph.json", GRAPH)
        write(candidate / "00-0-B1.graph.json", GRAPH)
        write(self.root / "batch.json", {"reference": "baseline", "text_check": True, "groups": ["candidate-00"],
                                       "order": ["R0", "candidate-00", "R1"]})
        # The old summary claims a speedup. Only the raw arm files are authoritative.
        write(self.root / "quick.json", dict(self.summary, engine_starts=4, shared_baseline=True,
              total_card_minutes=6, total_wall_s=180, workloads=[{"submission_id": "s", "gain_vs_R0": .5}]))
        return baseline, candidate

    def test_shared_graph_mismatch_never_earns_gain_or_deferral(self):
        baseline, candidate = self.shared()
        arm(candidate / "0/00-0-B1.jsonl", .95)
        self.assertAlmostEqual(value.load_batch(self.root)["rows"][0]["gain"], .05)
        graph = candidate / "00-0-B1.graph.json"
        for change in (dict(cudagraph_mode="NONE"), dict(cudagraph_capture_sizes=[1, 2, 8, 16]),
                       dict(max_cudagraph_capture_size=32)):
            write(graph, dict(GRAPH, **change))
            row = value.load_batch(self.root)["rows"][0]
            self.assertEqual(row["next"], "incomparable_graph")
            self.assertIsNone(row["gain"])
        write(graph, GRAPH)
        arm(candidate / "0/00-0-B1.jsonl", 1.05)
        (baseline / "R1.graph.json").unlink()
        report = value.analyze([self.root])
        self.assertIsNone(report["batches"][0]["rows"][0]["gain"])
        for policy in report["scenarios"].values():
            self.assertEqual(policy["potentially_avoided"], 0)

    def test_shared_graph_digests_are_checked_before_replay(self):
        _, candidate = self.shared()
        summary = lab.read(self.root / "quick.json")
        hashes = {p.relative_to(self.root).as_posix(): lab.digest(p) for p in self.root.glob("*/*.graph.json")}
        write(self.root / "quick.json", dict(summary, graph_sha256=hashes))
        self.assertIsNotNone(value.load_batch(self.root)["rows"][0]["gain"])
        write(candidate / "00-0-B1.graph.json", dict(GRAPH, cudagraph_mode="NONE"))
        with self.assertRaisesRegex(ValueError, "证据已变化"):
            value.load_batch(self.root)
        hashes.pop("candidate-00/00-0-B1.graph.json")
        write(self.root / "quick.json", dict(summary, graph_sha256=hashes))
        with self.assertRaisesRegex(ValueError, "图配置摘要不完整"):
            value.load_batch(self.root)

    def test_compare_finished_iterations_and_reject_changed_inputs(self):
        self.launch(".", ["R0", "00-0-B1"], screen_workloads=[dict(self.wl, submission_id="s")],
                    patch_sha256=self.sub["patch_sha256"], flag="test")
        (self.root / "0").mkdir()
        for name in ("R0", "00-0-B1"):
            arm(self.root / f"0/{name}.jsonl", 1)
        summary = dict(self.summary, engine_starts=2, workloads=[{"submission_id": "s"}],
                       time_to_result_s=140, total_wall_s=120, total_card_minutes=4)
        write(self.root / "quick.json", summary)
        fast = self.root.parent / "fast"
        shutil.copytree(self.root, fast)
        with self.assertRaisesRegex(ValueError, "独立执行"):
            value.compare_iterations(self.root, fast)
        write(fast / "quick.json", dict(summary, time_to_result_s=130))
        cmd = fast / "R0.command.json"
        write(cmd, dict(lab.read(cmd), process_s=19))
        plan = dict(lab.read(fast / "plan.json"), engine={"language_model_only": True}, quick_compile_cache=False)
        write(fast / "plan.json", plan)
        result = value.compare_iterations(self.root, fast)
        self.assertEqual(result["observed_saved_s"], 10)
        self.assertEqual(sum(r["requests"] for r in result["pairs"]), 6)
        self.assertIsNone(result["acceptance_passed"])
        write(fast / "plan.json", dict(plan, engine={"enforce_eager": True}))
        with self.assertRaisesRegex(ValueError, "同环境"):
            value.compare_iterations(self.root, fast)
        write(fast / "plan.json", plan)
        for name in ("R0", "00-0-B1"):
            arm(fast / f"0/{name}.jsonl", 1, token=7)
        with self.assertRaisesRegex(ValueError, "token"):
            value.compare_iterations(self.root, fast)

    def test_shared_recomputes_gain_and_charges_all_controls(self):
        baseline, candidate = self.shared()
        report = value.analyze([self.root], verify_minutes=10)
        self.assertIsNone(report["measured_net_card_minutes_saved"])
        self.assertEqual(report["screen_card_minutes"], 6)
        self.assertEqual(report["starts"], 4)
        self.assertEqual(report["timings"], {"engine_init_s": 40, "warmup_s": 4, "measurement_s": 20, "process_s": 80})
        policy = report["scenarios"]["at_or_below_negative_noise_floor"]
        self.assertEqual(policy["estimated_net_card_minutes_saved"], 4)
        self.assertEqual(policy["deferred_without_formal"], ["s"])
        self.assertIsNone(policy["miss_rate_before_audit"])
        arm(baseline / "0/R1.jsonl", 1.05)
        self.assertEqual(value.load_batch(self.root)["rows"][0]["next"], "unstable_reference")
        arm(candidate / "0/R0.jsonl", 2)
        with self.assertRaisesRegex(ValueError, "已变化"):
            value.load_batch(self.root)

    def test_reject_tampered_cost_patch_and_duplicate_batch(self):
        _, candidate = self.shared()
        copied = self.root.parent / "copy"
        shutil.copytree(self.root, copied)
        with self.assertRaisesRegex(ValueError, "重复计费"):
            value.analyze([self.root, copied])
        (candidate / "candidate.patch").write_text("stale")
        with self.assertRaisesRegex(ValueError, "已变化"):
            value.load_batch(self.root)
        summary = lab.read(copied / "quick.json")
        write(copied / "quick.json", dict(summary, total_card_minutes=4))
        with self.assertRaisesRegex(ValueError, "卡分钟"):
            value.load_batch(copied)
        (copied / "default/R0.command.json").unlink()
        with self.assertRaisesRegex(ValueError, "不完整"):
            value.load_batch(copied)

    def test_single_pair_token_error_never_deferred(self):
        self.launch(".", self.summary["order"], **self.wl)
        write(self.root / "quick.json", self.summary)
        arm(self.root / "R0.jsonl", 1)
        arm(self.root / "00-0-B1.jsonl", 1.2, token=2)
        report = value.analyze([], pairs=[(self.root, "s")])
        self.assertEqual(report["screen_card_minutes"], 4)
        self.assertEqual(report["batches"][0]["rows"][0]["next"], "inspect_tokens")
        for policy in report["scenarios"].values():
            self.assertEqual(policy["potentially_avoided"], 0)
        self.sub["workload_sha256"] = "different"
        with self.assertRaisesRegex(ValueError, "负载不匹配"):
            value.load_pair(self.root, "s")


class AccountingTests(unittest.TestCase):
    def test_repeated_observations_charge_each_trial_but_defer_once(self):
        def batch(path):
            row = {"submission_id": "s", "next": "needs_full_verify", "gain": -.03, "noise_floor": .01}
            other = dict(row, submission_id="other", gain=.02 if path.name == "second" else -.02)
            return {"batch_id": path.name, "card_minutes": 5, "starts": 3, "timings": {}, "rows": [row, other]}

        with (
            patch.object(value, "load_batch", side_effect=batch),
            patch.object(value, "outcome", side_effect=lambda sid: "verified_faster" if sid == "s" else "no_formal"),
        ):
            result = value.analyze([Path("first"), Path("second")], audit_count=1, verify_minutes=20)
        self.assertEqual(result["observations"], 4)
        self.assertEqual(result["unique_submissions"], 2)
        self.assertEqual(result["screen_card_minutes"], 10)
        for policy in result["scenarios"].values():
            self.assertEqual(policy["confirmed_at_risk_before_audit"], ["s"])
            self.assertEqual(policy["miss_rate_before_audit"], 1)
            self.assertEqual(policy["potentially_avoided"], 0)
            self.assertIsNone(policy["break_even_card_minutes_per_avoided"])
            self.assertEqual(policy["estimated_net_card_minutes_saved"], -10)

    def test_vetoed_results_are_neither_hits_nor_savings(self):
        rows = [{"submission_id": s, "next": "needs_full_verify", "gain": -.03, "noise_floor": .01}
                for s in ("old", "tie", "new")]
        batch = {"batch_id": "one", "card_minutes": 5, "starts": 5, "timings": {}, "rows": rows}
        with (patch.object(value, "load_batch", return_value=batch),
              patch.object(value, "outcome", side_effect=["invalidated", "disputed", "no_formal"])):
            result = value.analyze([Path("one")])
        self.assertEqual(result["excluded_from_savings"], ["old", "tie"])
        self.assertEqual((result["confirmed_count"], result["without_formal_count"]), (0, 1))
        for policy in result["scenarios"].values():
            self.assertIsNone(policy["miss_rate_before_audit"])
            self.assertEqual(policy["deferred_before_audit"], ["new"])
            self.assertEqual(policy["break_even_card_minutes_per_avoided"], 5)

    def test_independent_matching_formal_only(self):
        sub = {"workload": {}, "task_id": "task"}
        record = {"schema_version": 3, "independent": True, "verdict": "review_signal", "workload_sha256": "exact"}
        with (
            patch.object(lab.hub, "load_submission", return_value=(sub, None)),
            patch.object(lab.hub, "get_task", return_value={}),
            patch.object(lab.hub, "confirmation", return_value={}),
            patch.object(lab.hub, "workload_sha256", return_value="exact"),
            patch.object(lab.hub, "list_verifications", return_value=[record]),
            patch.object(lab.hub, "evaluate_submission", return_value={"confirmed": [record]}) as gate,
        ):
            self.assertEqual(value.outcome("s"), "verified_faster")
            gate.return_value.update(failures=["counterexample:tokens"], stage="revise")
            self.assertEqual(value.outcome("s"), "invalidated")
            gate.return_value.update(failures=[], stage="inspect")
            self.assertEqual(value.outcome("s"), "disputed")
            gate.return_value.update(stage="promote")
            record["independent"] = False
            self.assertEqual(value.outcome("s"), "no_formal")
            record.update(independent=True, workload_sha256="two-block")
            self.assertEqual(value.outcome("s"), "no_formal")
            record["workload_sha256"] = "exact"
            gate.return_value = {"confirmed": []}
            self.assertEqual(value.outcome("s"), "review_signal")
            record["verdict"] = "within_noise"
            self.assertEqual(value.outcome("s"), "within_noise")
