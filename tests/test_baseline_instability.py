"""Verify baseline instability quarantine vs candidate hard failure across real Hub/Lab gates."""

from unittest.mock import patch

import lab
from rsi_lab import hub
from rsi_lab.core import catalog, node
from rsi_lab.core.evidence import candidate, save
from tests.hub_fixture import write_arm
from tests.multiagent_fixture import GRAPH, MultiAgentFixture
from tools import pipeline


class BaselineInstabilityClassification(MultiAgentFixture):
    def setUp(self):
        super().setUp()
        self._use_local_lab()
        runtime = dict(
            node=node.identity(self.node_cfg),
            extensions={},
            versions={},
            logical_to_physical={"0": "0", "1": "1"},
        )
        self.enterContext(
            patch.object(lab, "doctor", side_effect=lambda **_: dict(runtime, pin=catalog.read("baseline")))
        )
        self.enterContext(patch.object(lab, "execute", side_effect=self.measure))
        self.mismatch_arms = set()
        self.crash_arms = set()

    def measure(self, run, arm, plan, *, source=None, engine=None):
        if arm in self.crash_arms:
            raise RuntimeError(f"simulated crash on {arm}")
        save(run / f"{arm}.graph.json", GRAPH)
        arms = lab.read(run / "arms.json")
        key = "reference" if source else "B1" if candidate(arm) else "B0"
        save(run / f"{arm}.settings.json", arms[key])
        save(
            run / f"{arm}.command.json",
            {
                "source_kind": "clean" if source else "candidate",
                "devices": plan["devices"],
                "commit": self.base_commit,
                "exit_code": 0,
                "source": str(source or engine),
                "cmd": ["bash", str(lab.ROOT / "launch.sh"), str(run), arm],
            },
        )
        tokens = (1, 9) if arm in self.mismatch_arms else (1, 2)
        write_arm(run / f"{arm}.jsonl", tpot=0.9 if candidate(arm) else 1.0, tokens=tokens)

    def _patch_candidate(self, name, *, workload=None):
        target = "ops/gdn.py"
        hub.create_task(name, title=name, phase="decode", mode="solo", target=target)
        hub.claim_task(name, author=node.identity(self.node_cfg))
        ws = node.prepare_workspace(name, catalog.read("baseline"), cfg=self.node_cfg, seed_repo=self.seed_engine)
        flag = f"VLLM_HUST_{name.upper().replace('-', '_')}"
        self._make_dev_run(name, ws, flag, target, name, f"# {flag}\n", workload=workload)
        return lab.submit_run(name, task_id=name, submission_id=name, engine=ws, pre_verify=True)

    def _reuse_candidate(self, name="switch-cand"):
        flag = "VLLM_HUST_REUSE_CHECK"
        row = dict(id=name, flags=[flag], method="existing", target="ops/gdn.py", phase="decode")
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
        save(
            run / "plan.json",
            dict(
                phase="decode",
                batch=1,
                input_len=32,
                output_len=2,
                decode_steps=1,
                rounds=3,
                primary="tpot_s",
                blocks=1,
                noise_floor=0.01,
                mode="live",
                environment=dict(commit=self.base_commit, host_commit=self.host_commit),
            ),
        )
        diag = dict(
            author="msAgent/Profiler",
            observation="slow",
            hypothesis="fuse",
            falsifier="noise",
            target="vllm_ascend/ops/gdn.py",
            method="existing",
        )
        change = dict(action="reuse", flag=flag, review="same code", change="switch", test="ok", numerical_passed=True)
        save(run / "diagnosis.json", diag)
        save(run / "change.json", change)
        save(run / "review.json", catalog.review(self.seed_engine, diag, change, "decode"))
        return lab.submit_run(name, task_id=name, submission_id=name, pre_verify=True)

    def _verify(self, sid, run_name, *, agent="verifier"):
        return lab.verify_submission(sid, run_name=run_name, devices="0,1", agent=agent)

    def test_real_verify_submission_four_injection_scenarios_on_patch_and_switch(self):
        # 1. Interrupted launch produces invalid_experiment and 0 formal records.
        sub_crash = self._patch_candidate("crash", workload={"blocks": 1})
        self.crash_arms = {"00-0-B0"}
        with self.assertRaisesRegex(RuntimeError, "simulated crash"):
            self._verify("crash", "v-crash")
        self.crash_arms = set()
        self.assertEqual(hub.list_verifications("crash"), [])
        self.assertIn("invalid_experiment", (self.runs / "v-crash/failures.jsonl").read_text())

        # 2. Only R1 differs from R0 -> unstable_reference, quarantined in inspect (not revise).
        sub_r1 = self._patch_candidate("r1-drift", workload={"blocks": 1})
        self.mismatch_arms = {"R1"}
        rec_r1 = self._verify("r1-drift", "v-r1")
        self.assertEqual(rec_r1["verdict"], "unstable_reference")
        self.assertEqual(rec_r1["stopped_at"], "R1")
        self.assertEqual(rec_r1["protocol"], "patch")
        self.assertGreater(rec_r1["mismatches_count"], 0)
        row_r1 = hub.compare_task("r1-drift")["leaderboard"][0]
        self.assertEqual(row_r1["stage"], "inspect")
        self.assertEqual(row_r1["failures"], [])
        self.assertEqual(row_r1["instabilities"], ["v-r1:unstable_reference"])
        self.assertEqual(row_r1["independent_failures"], 0)
        self.assertEqual(row_r1["gain_samples"], 0)
        self.assertEqual(pipeline.confirmation_plan("r1-drift", None, "0,1")["planned_starts"], 0)
        self.assertEqual(pipeline.confirmation_plan("r1-drift", None, "0,1", audit=True)["planned_starts"], 0)

        # 3. Subsequent B0 differs from R0 (patch) -> unstable_baseline, quarantined in inspect.
        self._patch_candidate("b0-drift", workload={"blocks": 1})
        self.mismatch_arms = {"00-1-B0"}
        rec_b0 = self._verify("b0-drift", "v-b0")
        self.assertEqual(rec_b0["verdict"], "unstable_baseline")
        self.assertEqual(rec_b0["stopped_at"], "00-1-B0")
        self.assertEqual(rec_b0["protocol"], "patch")
        self.assertEqual(hub.compare_task("b0-drift")["leaderboard"][0]["stage"], "inspect")
        self.assertEqual(hub.compare_task("b0-drift")["leaderboard"][0]["failures"], [])
        self.assertEqual(hub.compare_task("b0-drift")["leaderboard"][0]["instabilities"], ["v-b0:unstable_baseline"])

        # 4. Candidate B1 mismatch or first patch OFF mismatch -> hard veto revise.
        for name, arm, expected_verdict in (
            ("cand-b1", "00-0-B1", "reject_tokens"),
            ("first-off", "00-0-B0", "patch_tokens"),
        ):
            with self.subTest(name=name):
                self._patch_candidate(name, workload={"blocks": 1})
                self.mismatch_arms = {arm}
                rec = self._verify(name, f"v-{name}")
                self.assertEqual(rec["verdict"], expected_verdict)
                self.assertEqual(rec["stopped_at"], arm)
                row = hub.compare_task(name)["leaderboard"][0]
                self.assertEqual(row["stage"], "revise")
                self.assertEqual(row["failures"], [f"v-{name}"])
                self.assertEqual(row["instabilities"], [])
                self.assertEqual(row["independent_failures"], 1)
                self.assertEqual(pipeline.confirmation_plan(name, None, "0,1")["planned_starts"], 0)

        # 5. Switch protocol subsequent B0 drift -> unstable_baseline, quarantined in inspect.
        self._reuse_candidate("sw-drift")
        self.mismatch_arms = {"00-1-B0"}
        rec_sw = self._verify("sw-drift", "v-sw")
        self.assertEqual(rec_sw["verdict"], "unstable_baseline")
        self.assertEqual(rec_sw["stopped_at"], "00-1-B0")
        self.assertEqual(rec_sw["protocol"], "switch")
        sw_row = hub.compare_task("sw-drift")["leaderboard"][0]
        self.assertEqual(sw_row["stage"], "inspect")
        self.assertEqual(sw_row["failures"], [])
        self.assertEqual(sw_row["instabilities"], ["v-sw:unstable_baseline"])
        self.assertEqual(pipeline.confirmation_plan("sw-drift", None, "0,1")["planned_starts"], 0)
        self.assertEqual(sub_crash["submission_id"], "crash")
        self.assertEqual(sub_r1["submission_id"], "r1-drift")

    def test_quarantine_blocks_all_gates_even_with_majority_verified_faster_votes(self):
        sub = self._patch_candidate("guarded", workload={"blocks": 1})
        self.mismatch_arms = {"R1"}
        self._verify("guarded", "v-r1", agent="verifier3")
        self._verification(sub, "ok1", "review_signal", hit="verified_faster", gain=0.1)
        self._verification(sub, "ok2", "review_signal", hit="verified_faster", gain=0.1)

        board = hub.board(runs_dir=self.runs)
        action = next(a for a in board["submission_actions"] if a["submission_id"] == "guarded")
        self.assertEqual(action["stage"], "inspect")
        self.assertEqual(action["planned_starts"], 0)
        self.assertEqual(action["recommendation"], "blocked")
        self.assertEqual(action["failures"], [])
        self.assertEqual(action["instabilities"], ["v-r1:unstable_reference"])
        self.assertFalse(any(q["submission_id"] == "guarded" for q in board["mode_c_verification_queue"]))

        row = hub.compare_task("guarded")["leaderboard"][0]
        self.assertEqual(row["stage"], "inspect")
        self.assertEqual(row["gain_samples"], 2)
        self.assertEqual(row["independent_failures"], 0)

        for audit in (False, True):
            plan = pipeline.confirmation_plan("guarded", None, "0,1", audit=audit)
            self.assertEqual((plan["stage"], plan["recommendation"], plan["planned_starts"]), ("inspect", "blocked", 0))

        with self.assertRaisesRegex(ValueError, "失稳隔离"):
            hub.promote_submission("guarded", runs_dir=self.runs)
        with self.assertRaisesRegex(ValueError, "失稳隔离"):
            hub.promotion_evidence("guarded", self.hub_root, runs_dir=self.runs)
        with self.assertRaisesRegex(ValueError, "当前复验阶段为 inspect"):
            lab._preflight_verification("guarded", run_name="manual-recheck", recheck_reason="retry")

    def test_hard_failures_always_override_instability_and_counterexample_stays_binding(self):
        sub = self._patch_candidate("priority", workload={"blocks": 1})
        self.mismatch_arms = {"R1"}
        self._verify("priority", "v-r1")
        self.assertEqual(hub.compare_task("priority")["leaderboard"][0]["stage"], "inspect")

        # Hard failure from another verification or attribution overrides instability -> revise.
        self._verification(sub, "hard-na", "review_signal", hit="not_activated", gain=0.1)
        row = hub.compare_task("priority")["leaderboard"][0]
        self.assertEqual(row["stage"], "revise")
        self.assertIn("hard-na", row["failures"])
        self.assertIn("v-r1:unstable_reference", row["instabilities"])

        # Cross-submission counterexample cannot be cleared by new run name, recheck_reason or audit.
        sub2 = self._patch_candidate("ce-cand", workload={"blocks": 1})
        self.mismatch_arms = {"R1"}
        self._verify("ce-cand", "v-ce-r1")
        hub.add_note(
            "ce-note",
            kind="dead_end",
            title="numeric mismatch",
            body="reproduced",
            phase="decode",
            task_id="ce-cand",
            run_id="ce-run",
            evidence_refs=[f"patch_sha256={sub2['patch_sha256']}", "ref=unit"],
        )
        hub.record_counterexample("ce-cand", "ce-note")
        row2 = hub.compare_task("ce-cand")["leaderboard"][0]
        self.assertEqual(row2["stage"], "revise")
        self.assertIn("counterexample:ce-note", row2["failures"])
        self.assertEqual(pipeline.confirmation_plan("ce-cand", None, "0,1", audit=True)["planned_starts"], 0)
        with self.assertRaisesRegex(ValueError, "revise"):
            lab._preflight_verification("ce-cand", run_name="brand-new", recheck_reason="override")

    def test_classifier_fail_closed_on_legacy_missing_or_contradictory_records(self):
        # Valid legacy protocol cases.
        self.assertEqual(
            hub.classify_result(
                {"verdict": "unstable_reference", "stopped_at": "R1", "protocol": "legacy", "mismatches_count": 1},
                blocks=1,
                action="new",
            ),
            "baseline_instability",
        )
        self.assertEqual(
            hub.classify_result(
                {"verdict": "unstable_baseline", "stopped_at": "AA1", "protocol": "legacy", "mismatches_count": 2},
                blocks=1,
                action="new",
            ),
            "baseline_instability",
        )
        self.assertEqual(
            hub.classify_result(
                {"verdict": "unstable_baseline", "stopped_at": "00-0-B0", "protocol": "legacy", "mismatches_count": 1},
                blocks=1,
                action="new",
            ),
            "baseline_instability",
        )

        # Legacy missing stopped_at/protocol, contradictory arm/protocol, zero mismatch, or hard veto -> candidate_failure.
        for bad in (
            {"verdict": "unstable_reference", "mismatches_count": 1},
            {"verdict": "unstable_baseline", "stopped_at": "00-1-B0", "mismatches_count": 1},
            {"verdict": "unstable_baseline", "stopped_at": "00-0-B0", "protocol": "patch", "mismatches_count": 1},
            {"verdict": "unstable_reference", "stopped_at": "R1", "protocol": "switch", "mismatches_count": 1},
            {"verdict": "unstable_reference", "stopped_at": "00-0-B1", "protocol": "patch", "mismatches_count": 1},
            {"verdict": "unstable_reference", "stopped_at": "R1", "protocol": "patch", "mismatches_count": 0},
            {"verdict": "within_noise", "mismatches_count": 1},
            {
                "verdict": "unstable_reference",
                "stopped_at": "R1",
                "protocol": "patch",
                "mismatches_count": 1,
                "serving_smoke": {"status": "fail"},
            },
        ):
            with self.subTest(bad=bad):
                action = "reuse" if bad.get("protocol") == "switch" else "new"
                self.assertEqual(hub.classify_result(bad, blocks=2, action=action), "candidate_failure")

        # Forged switch protocol on non-reuse patch submission fails closed.
        forged = {"verdict": "unstable_baseline", "stopped_at": "00-1-B0", "protocol": "switch", "mismatches_count": 1}
        self.assertEqual(hub.classify_result(forged, blocks=2, action="new"), "candidate_failure")

        # Normal independent verified_faster candidate still promotes cleanly.
        good = self._patch_candidate("good-cand", workload={"blocks": 1})
        self._verification(good, "v-good", "review_signal", hit="verified_faster", gain=0.1)
        promoted = hub.promote_submission("good-cand", runs_dir=self.runs)
        self.assertEqual(promoted["task"], "good-cand")
