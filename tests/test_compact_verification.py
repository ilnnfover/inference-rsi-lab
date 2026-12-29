"""Exercise the actual submit/plan/verify/attest/baseline chain with CPU timing fixtures."""

from unittest.mock import patch

import lab
from rsi_lab import hub
from rsi_lab.core import catalog, node
from rsi_lab.core.evidence import candidate, positive_archive_metrics, save
from tests.hub_fixture import write_arm
from tests.multiagent_fixture import GRAPH, MultiAgentFixture
from tools import pipeline


class CompactVerification(MultiAgentFixture):
    def setUp(self):
        super().setUp()
        self._use_local_lab()
        runtime = dict(node=node.identity(self.node_cfg), extensions={}, versions={},
                       logical_to_physical={"0": "0", "1": "1"})
        # upstream() may advance the fixture after setUp, just as doctor reads the current pin.
        self.enterContext(patch.object(lab, "doctor", side_effect=lambda **_: dict(
            runtime, pin=catalog.read("baseline"))))
        self.launch = self.enterContext(patch.object(lab, "execute", side_effect=self.measure))
        self.factor = {}
        self.run_dir = self.runs / "formal"

    def measure(self, run, arm, plan, *, source=None, engine=None):
        save(run / f"{arm}.graph.json", GRAPH)
        arms = lab.read(run / "arms.json")
        key = "reference" if source else "B1" if candidate(arm) else "B0"
        save(run / f"{arm}.settings.json", arms[key])
        save(run / f"{arm}.command.json", {
            "source_kind": "clean" if source else "candidate", "devices": plan["devices"],
            "commit": self.base_commit, "exit_code": 0, "source": str(source or engine),
            "cmd": ["bash", str(lab.ROOT / "launch.sh"), str(run), arm],
        })
        write_arm(run / f"{arm}.jsonl", tpot=self.factor.get(arm, .9 if candidate(arm) else 1.))

    def upstream(self, name="existing"):
        flag = "VLLM_HUST_EXISTING"
        row = dict(id="existing", flags=[flag], method="existing", target="ops/gdn.py", phase="decode")
        hub._write_atomic(self.registry / "upstream.json", [row])
        target = self.seed_engine / "vllm_ascend/ops/gdn.py"
        if flag not in target.read_text():
            target.write_text(f"# {flag}\n")
            lab.git(self.seed_engine, "commit", "-qam", "existing switch")
            self.base_commit = lab.git(self.seed_engine, "rev-parse", "HEAD").decode().strip()
            pin = dict(catalog.read("baseline"), development=self.base_commit)
            hub._write_atomic(self.registry / "baseline.json", pin)
        hub.create_task(name, title=name, phase="decode", target=row["target"])
        hub.claim_task(name, author=node.identity(self.node_cfg))
        run = self.runs / name
        run.mkdir(parents=True)
        save(run / "plan.json", dict(
            phase="decode", batch=1, input_len=32, output_len=2, decode_steps=1, rounds=3,
            primary="tpot_s", blocks=1, noise_floor=.01, mode="live",
            environment=dict(commit=self.base_commit, host_commit=self.host_commit),
        ))
        diag = dict(author="msAgent/Profiler", observation="slow", hypothesis="fuse", falsifier="noise",
                    target="vllm_ascend/ops/gdn.py", method="existing")
        change = dict(action="reuse", flag=flag, review="same code", change="switch", test="ok", numerical_passed=True)
        save(run / "diagnosis.json", diag)
        save(run / "change.json", change)
        save(run / "review.json", catalog.review(self.seed_engine, diag, change, "decode"))
        return lab.submit_run(name, task_id=name, submission_id=name, pre_verify=True)

    def verify(self, sub):
        return lab.verify_submission(sub["submission_id"], run_name="formal", agent="reviewer")

    def test_patch_ten_starts_and_full_pairs(self):
        sub = self._candidate("gdn", workload={"blocks": 1})
        self.assertEqual(pipeline.confirmation_plan("gdn", None, "0,1")["planned_starts"], 10)
        self.verify(sub)
        order = [call.args[1] for call in self.launch.call_args_list]
        self.assertEqual(order, ["R0", *lab.schedule(2)[4:], "R1"])
        result = lab.validate_result(self.run_dir)
        self.assertEqual((result["requests"], len(result["pairs"]), result["sign_test_p"]), (12, 4, .25))

    def test_existing_eight_starts_and_full_pairs(self):
        sub = self.upstream()
        self.assertEqual(pipeline.confirmation_plan("existing", None, "0,1")["planned_starts"], 8)
        self.verify(sub)
        self.assertEqual([c.args[1] for c in self.launch.call_args_list], ["R0", *lab.schedule(2)[5:]])
        result = lab.validate_result(self.run_dir)
        self.assertEqual(result["pairs"][0]["baseline"], "R0")
        self.assertEqual((result["verdict"], len(result["pairs"])), ("review_signal", 4))

    def test_promoted_independent_run_builds_baseline_without_restarting(self):
        sub = self._candidate("gdn", workload={"blocks": 1})
        self.verify(sub)
        proof, = self._proofs(self.run_dir, [sub["flag"]])
        lab.attest(self.run_dir, proof)
        hub.promote_submission("gdn")
        self.launch.reset_mock()
        before = lab.evidence_files(self.run_dir)
        result = lab.advance_baseline(self.run_dir, "next", [proof], confirm=True)
        self.assertEqual(result["enabled"], ["gdn"])
        shared = lab.advance_baseline(self.run_dir, "v1", [], confirm=True, share="v1")
        self.assertEqual(lab.checkout_baseline("v1", "rebuilt")["development"], shared["development"])
        self.assertEqual(before, lab.evidence_files(self.run_dir))
        self.launch.assert_not_called()

    def test_single_combine_returns_existing_run_without_launch(self):
        sub = self._candidate("gdn", workload={"blocks": 1})
        self.verify(sub)
        proof, = self._proofs(self.run_dir, [sub["flag"]])
        lab.attest(self.run_dir, proof)
        hub.promote_submission("gdn")
        self.launch.reset_mock()
        result = lab.combine(["gdn"], "redundant")
        self.launch.assert_not_called()
        self.assertEqual(result["reuse_run"], "formal")
        self.assertFalse((self.runs / "redundant").exists())

    def test_explicit_remeasurement_uses_only_its_own_l4(self):
        from tools.matrix import l4_capture

        sub = self._candidate("gdn", workload={"blocks": 1})
        self.verify(sub)
        proof, = self._proofs(self.run_dir, [sub["flag"]])
        lab.attest(self.run_dir, proof)
        hub.promote_submission("gdn")
        self.launch.reset_mock()
        lab.combine(["gdn"], "repeat", remeasure=True)
        run = self.runs / "repeat"
        self.assertEqual([call.args[1] for call in self.launch.call_args_list], lab.schedule(2))
        plan, binding, _ = l4_capture.bound_measurement(run)
        self.assertEqual(binding["scope"], "combination")
        self.assertEqual(binding["manifest_sha256"], lab.digest(run / "manifest.json"))
        self.assertNotIn("verification_of", plan)
        with self.assertRaises(ValueError):
            lab.advance_baseline(run, "wrong", [proof], confirm=True)
        own = self._proofs(run, [sub["flag"]])
        self.assertEqual(lab.advance_baseline(run, "next", own, confirm=True)["enabled"], ["gdn"])
        self.assertEqual(len(hub.list_verifications("gdn")), 1)

    def archive(self):
        sb = lab.split_batch
        sub = self.upstream()
        self.verify(sub)
        lab.attest(self.run_dir, self._proofs(self.run_dir, [sub["flag"]])[0])
        self.enterContext(patch.object(sb, "UPSTREAM", catalog.read("upstream")))
        self.enterContext(patch.dict(sb.CONFIG, operator_mapping={"existing": "existing"}))
        row = sb.research_record(self.run_dir, lab.validate_result)
        repo = self.root / "split"
        repo.mkdir()
        sb.git(repo, "init", "-q", "-b", "main")
        sb.git(repo, "remote", "add", "origin", sb.URL)
        path = "ops/existing/evidence.json"
        save(repo / "DELIVERY_INDEX.json", dict(operators=[
            dict(id="existing", gate_env=sub["flag"] + "=1", evidence=path, serving_status="pending_outer_loop")
        ]))
        (repo / path).parent.mkdir(parents=True)
        save(repo / path, dict(operator_name="existing", l3_numerical_guard={"passed": True},
                               l4_attribution={"passed": True}))
        (repo / sb.HISTORY).mkdir(parents=True)
        save(repo / sb.HISTORY / "source.json", row)
        self.publish(repo)
        self.upstream("repeat")
        self.node_cfg["evidence_dir"] = str(repo)
        self.launch.reset_mock()
        return repo, row

    @staticmethod
    def publish(repo):
        git = lab.split_batch.git
        git(repo, "add", ".")
        git(repo, "-c", "user.name=Test", "-c", "user.email=test@example.org", "commit", "-qm", "archive")
        git(repo, "update-ref", "refs/remotes/origin/main", "HEAD")

    def test_matching_archive_skips_lease_and_preserves_source(self):
        repo, row = self.archive()
        before = lab.evidence_files(self.hub_root)
        status = pipeline.confirmation_plan("repeat", None, "0,1")
        self.assertEqual((status["recommendation"], status["planned_starts"]), ("reuse", 0))
        self.assertEqual(status["history"]["manifest_sha256"], row["manifest_sha256"])
        self.assertEqual(status["history"]["commit"], lab.split_batch.git(repo, "rev-parse", "HEAD"))
        with patch.object(lab, "_print_json") as out:
            lab._main(["pipeline", "confirm", "repeat", "--execute"])
            self.assertEqual(out.call_args.args[0]["recommendation"], "reuse")
        self.assertEqual(before, lab.evidence_files(self.hub_root))
        self.assertFalse(hub.list_verifications("repeat"))
        self.launch.assert_not_called()
        self.assertEqual(pipeline.confirmation_plan("repeat", None, "0,1", audit=True)["planned_starts"], 8)

    def test_conflicting_missing_or_incompatible_archives_never_waive_confirmation(self):
        repo, row = self.archive()
        source = repo / lab.split_batch.HISTORY / "source.json"
        for delta in (
            {"workload": dict(row["workload"], batch=2)},
            {"host_commits": dict(row["host_commits"], vllm="b" * 40)},
            {"environment": dict(row["environment"], hardware="other")},
            {"provenance": dict(row["provenance"], verification="self")},
            {"provenance": dict(row["provenance"], arms_sha256="e" * 64)},
            {"attribution": dict(row["attribution"], ranks={"0": row["attribution"]["ranks"]["0"]})},
            {"measurement": dict(row["measurement"], token_mismatches=1)},
            {"measurement": dict(row["measurement"], metrics=[])},
            {"measurement": dict(row["measurement"], stopped_at="R0")},
            {"verdict": "within_noise"},
        ):
            with self.subTest(field=list(delta)):
                hub._write_atomic(source, dict(row, **delta))
                self.publish(repo)
                self.assertEqual(pipeline.confirmation_plan("repeat", None, "0,1")["planned_starts"], 8)
        save(source.with_name("positive.json"), row)
        self.publish(repo)
        self.assertEqual(pipeline.confirmation_plan("repeat", None, "0,1")["planned_starts"], 8)
        self.launch.assert_not_called()

    def test_inconsistent_archive_requires_a_real_confirmation(self):
        repo, row = self.archive()
        source = repo / lab.split_batch.HISTORY / "source.json"
        measurement = row["measurement"]
        metrics = {m["name"]: m for m in measurement["metrics"]}

        def altered(name, **changes):
            updated = dict(metrics)
            updated[name] = dict(metrics[name], **changes)
            return list(updated.values())

        for case, values in {
            "contradictory": altered("tpot_s", median_b1_over_b0=1.1),
            "latency": altered("ttft_s", median_b1_over_b0=1.25, gain=-0.25),
            "throughput": altered("output_tokens_per_s", median_b1_over_b0=0.8, gain=-0.2),
            "floor": altered("tpot_s", median_b1_over_b0=0.99, gain=1 - 0.99),
            "bool": altered("ttft_s", median_b1_over_b0=True),
            "missing": [metrics["tpot_s"]],
            "duplicate": [*metrics.values(), metrics["ttft_s"]],
        }.items():
            with self.subTest(case=case):
                hub._write_atomic(source, dict(row, measurement=dict(measurement, metrics=values)))
                self.publish(repo)
                self.assertEqual(pipeline.confirmation_plan("repeat", None, "0,1")["planned_starts"], 8)
        self.assertFalse(hub.list_verifications("repeat"))
        self.launch.assert_not_called()
        lab.verify_submission("repeat", run_name="rechecked", devices="0,1")
        self.assertEqual(self.launch.call_count, 8)

    def test_prefill_archive_needs_complete_finite_throughput_metrics(self):
        workload = {"primary": "input_tokens_per_s", "output_len": 1, "noise_floor": 0.01}
        timing = {"name": "ttft_s", "gain": 0.1, "median_b1_over_b0": 0.9, "noise": 0.01}
        rate = {"name": workload["primary"], "gain": 0.1, "median_b1_over_b0": 1.1, "noise": 0.01}
        output = dict(rate, name="output_tokens_per_s")
        self.assertTrue(positive_archive_metrics([timing, rate, output], workload))
        for change in (
            {"median_b1_over_b0": None}, {"median_b1_over_b0": float("inf")}, {"gain": float("nan")},
            {"noise": 0.001}, {"noise": True}, {"gain": -0.1, "median_b1_over_b0": 0.9},
        ):
            with self.subTest(change=change):
                rows = [timing, rate, dict(output, **change)]
                self.assertFalse(positive_archive_metrics(rows, workload))

    def test_incomplete_host_checks_do_not_waive_measurement(self):
        repo, _ = self.archive()
        host = repo / "ops/existing/evidence.json"
        evidence = lab.read(host)
        for key in ("l3_numerical_guard", "l4_attribution"):
            with self.subTest(key=key):
                hub._write_atomic(host, {k: v for k, v in evidence.items() if k != key})
                self.publish(repo)
                self.assertEqual(pipeline.confirmation_plan("repeat", None, "0,1")["planned_starts"], 8)
        self.launch.assert_not_called()

    def test_archive_requires_valid_per_rank_measurements_and_provenance(self):
        repo, row = self.archive()
        source = repo / lab.split_batch.HISTORY / "source.json"
        proof = row["attribution"]
        ranks = proof["ranks"]
        for field, value in (
            ("B1", True), ("B0", False), ("expected", 1.0), ("fallback", 0.0),
            ("duration_us", 0), ("shape", None), ("shape", [True]), ("shape", [2, 3]),
            ("sha256", ranks["0"]["sha256"]),
        ):
            with self.subTest(field=field, value=value):
                changed = dict(ranks["1"], **{field: value})
                new_proof = dict(proof, ranks={"0": ranks["0"], "1": changed})
                hub._write_atomic(source, dict(row, attribution=new_proof))
                self.publish(repo)
                self.assertEqual(pipeline.confirmation_plan("repeat", None, "0,1")["planned_starts"], 8)
        del row["provenance"]["environment_sha256"]
        hub._write_atomic(source, row)
        self.publish(repo)
        self.assertEqual(pipeline.confirmation_plan("repeat", None, "0,1")["planned_starts"], 8)
        self.launch.assert_not_called()

    def test_equal_noise_is_neither_a_gain_nor_a_regression(self):
        sub = self.upstream()
        self.factor.update({arm: 0.99 for arm in lab.schedule(2, "switch") if candidate(arm)})
        self.assertEqual(self.verify(sub)["verdict"], "within_noise")
        plan = lab.read(self.run_dir / "plan.json")
        for tpot, expected in ((1.01, "within_noise"), (1.0101, "regression"), (0.9899, "review_signal")):
            with self.subTest(tpot=tpot):
                for arm in self.factor:
                    write_arm(self.run_dir / f"{arm}.jsonl", tpot=tpot)
                self.assertEqual(lab.evaluate(self.run_dir, plan)["verdict"], expected)

    def test_failed_host_guard_blocks_reuse(self):
        repo, _ = self.archive()
        index = repo / "DELIVERY_INDEX.json"
        data = lab.read(index)
        data["operators"][0]["l3_numerical_guard"] = False
        hub._write_atomic(index, data)
        self.publish(repo)
        self.assertEqual(pipeline.confirmation_plan("repeat", None, "0,1")["planned_starts"], 8)
        with patch.object(lab, "_print_json") as output:
            lab._main(["evidence", "lookup", "existing", "--case", "D4"])
        self.assertEqual(output.call_args.args[0]["recommendation"], "inspect")

    def test_switch_noise_uses_both_blocks_and_can_be_promoted(self):
        sub = self.upstream()
        self.verify(sub)
        result = lab.validate_result(self.run_dir)
        self.assertEqual(len(result["calibration"]["tpot_s"]), 6)
        proof, = self._proofs(self.run_dir, [sub["flag"]])
        lab.attest(self.run_dir, proof)
        hub.promote_submission("existing")
        self.launch.reset_mock()
        with self.assertRaisesRegex(ValueError, "本机"):
            lab.advance_baseline(self.run_dir, "trial", [], confirm=True, trial_service=self.run_dir, share="v2")
        result = lab.advance_baseline(self.run_dir, "switch", [], confirm=True)
        self.assertEqual(result["enabled"], ["existing"])
        self.launch.assert_not_called()

    def test_patch_off_regression_veto(self):
        sub = self._candidate("gdn", workload={"blocks": 1})
        self.factor.update({"00-0-B0": 1.2, "01-1-B0": 1.2})
        self.assertEqual(self.verify(sub)["verdict"], "patch_regression")
        self.assertEqual(lab.validate_result(self.run_dir)["stopped_at"], "R1")

    def test_switch_token_mismatch_stops_at_first_on(self):
        sub = self.upstream()

        def diverge(run, arm, plan, **kwargs):
            self.measure(run, arm, plan, **kwargs)
            if candidate(arm):
                write_arm(run / f"{arm}.jsonl", tokens=(1, 3))

        self.launch.side_effect = diverge
        self.assertEqual(self.verify(sub)["verdict"], "reject_tokens")
        self.assertEqual(self.launch.call_count, 2)

    def test_switch_cannot_replace_patch_or_use_other_off_settings(self):
        sub = self.upstream()
        self.verify(sub)
        plan = lab.read(self.run_dir / "plan.json")
        with self.assertRaises(ValueError):
            lab.evaluate(self.run_dir, dict(plan, order=lab.schedule(2, "patch")))
        arms = self.run_dir / "arms.json"
        hub._write_atomic(arms, dict(lab.read(arms), B0={}))
        with self.assertRaisesRegex(ValueError, "关闭配置"):
            lab.evaluate(self.run_dir, plan)

    def test_single_reuse_rejects_drift_damaged_proof_and_late_failure(self):
        sub = self._candidate("gdn", workload={"blocks": 1})
        self.verify(sub)
        proof, = self._proofs(self.run_dir, [sub["flag"]])
        lab.attest(self.run_dir, proof)
        hub.promote_submission("gdn")
        self.launch.reset_mock()
        with patch.object(lab, "engine_config", return_value=dict(lab.engine_config(), seed=13)):
            with self.assertRaisesRegex(ValueError, "环境"):
                lab.advance_baseline(self.run_dir, "next", [], confirm=True)
        rank = self.run_dir / f"{sub['flag']}-0.csv"
        original = rank.read_bytes()
        rank.write_bytes(b"changed")
        with self.assertRaisesRegex(ValueError, "归因"):
            lab.combine(["gdn"], "repeat")
        rank.write_bytes(original)
        self._verification(sub, "late", hit="correctness_failed")
        with self.assertRaisesRegex(ValueError, "失败"):
            lab.advance_baseline(self.run_dir, "next", [], confirm=True)
        self.assertFalse((self.workspaces / "next").exists())
        self.launch.assert_not_called()

    def test_switch_off_noise_blocks_spurious_gain(self):
        sub = self.upstream()
        self.factor.update({"00-1-B0": 1.3})
        self.assertEqual(self.verify(sub)["verdict"], "within_noise")
        self.assertGreater(lab.validate_result(self.run_dir)["noise"]["tpot_s"], .2)

    def test_reversed_pair_rejected_even_with_positive_median(self):
        self.factor.update({"00-1-B1": 1.01})
        self.assertEqual(self.verify(self.upstream())["verdict"], "needs_retest")

    def test_lookup_before_submission_distinguishes_implementation_from_workload(self):
        self.archive()
        with patch.object(lab, "_print_json") as output:
            lab._main(["evidence", "lookup", "existing", "--case", "D4"])
        data = output.call_args.args[0]
        self.assertEqual(data["recommendation"], "reuse_implementation")
        self.assertIsNone(data["history_match"])
        self.assertEqual(data["workload"]["batch"], 32)
        self.launch.assert_not_called()
