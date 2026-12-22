import json
import os
import shutil
from pathlib import Path
from unittest.mock import patch

import catalog
import hub
import lab
import node
from evidence import save, schedule
from tests.multiagent_fixture import MultiAgentFixture
from tools import pipeline


class Confirmation(MultiAgentFixture):
    def _interrupted(self):
        self._confirmation_candidate()
        sub, _ = hub.load_submission("gdn")
        run = self.runs / "interrupted"
        run.mkdir()
        plan = dict(hub.confirmation(sub["workload"]), mode="live", devices="0,1", verification_of="gdn",
                    submission_patch_sha256=sub["patch_sha256"], node={"agent_id": "other"})
        save(run / "plan.json", plan)
        save(run / "arms.json", {})
        return sub

    def _next_retry(self):
        return lab.progress.next_runs(self.runs, "interrupted", self.locks, hub.list_verifications(),
                                      cfg=self.node_cfg)[0]

    def _assert_blocked_before_resources(self, stage):
        before = lab.evidence_files(self.hub_root)
        with (patch.object(hub, "verification_lease") as lease, patch.object(node, "temporary_workspace") as ws,
              patch.object(node, "acquire_devices") as devices, patch.object(lab, "execute") as launch):
            row = self._next_retry()
            self.assertEqual((row["stage"], row["command"], row["needs_npu"]), (stage, None, False))
            preview = pipeline.confirmation_plan("gdn", None, "0,1", run_name="should-not-run")
            self.assertEqual((preview["stage"], preview["planned_starts"]), (stage, 0))
            for mode in ("--claim", "--local-only", "--parallel"):
                with self.assertRaisesRegex(ValueError, stage):
                    lab._main(["verify-submission", "gdn", "--run", "should-not-run", "--agent", "other",
                               mode, "--recheck-reason", "cannot override a veto"])
            with self.assertRaisesRegex(ValueError, stage):
                lab.verify_submission("gdn", run_name="should-not-run")
            for mocked in (lease, ws, devices, launch):
                mocked.assert_not_called()
        self.assertFalse((self.runs / "should-not-run").exists())
        self.assertEqual(before, lab.evidence_files(self.hub_root))

    def test_interrupted_verification_consults_current_evidence(self):
        sub = self._interrupted()
        self.assertIn("verify-submission gdn --run interrupted-retry", self._next_retry()["command"])
        self._verification(sub, "finished")
        self._assert_blocked_before_resources("attest")
        hub.add_note("failure", kind="dead_end", title="state", body="wrong slot", task_id="gdn",
                     run_id="failure", evidence_refs=["snapshot", "patch_sha256=" + sub["patch_sha256"]])
        hub.record_counterexample("gdn", "failure")
        self._assert_blocked_before_resources("revise")
        self.assertEqual(self._next_retry()["failures"], ["counterexample:failure"])
        hub.claim_task("gdn", author=node.identity(self.node_cfg))
        lab.submit_run("gdn", task_id="gdn", submission_id="newer", engine=node.workspace_engine("gdn", self.node_cfg),
                       pre_verify=True)
        self._assert_blocked_before_resources("superseded")
        self.assertEqual(pipeline.confirmation_plan("newer", None, "0,1")["stage"], "revise")

    def test_region_alert_blocks_dispatch_without_changing_formal_verdict(self):
        sub = self._interrupted()
        alerts = {"gdn": [{"trial": "trial-a", "cases": [{"case": "P1", "token_offset": 3}]}]}
        with patch.object(hub, "_region_alerts", return_value=alerts):
            self._assert_blocked_before_resources("inspect_tokens")
            self.assertEqual(hub.board()["mode_c_verification_queue"], [])
            self.assertEqual(self._next_retry()["token_alerts"], alerts["gdn"])
            self.assertEqual(hub.explore()["suggested_next_actions"][0]["stage"], "inspect_tokens")
            self.assertEqual(hub.evaluate_submission(sub, [], hub.get_task("gdn"))["stage"], "verify")
        self.assertTrue(self._next_retry()["needs_npu"])
        self._verification(sub, "finished", hit="verified_faster")
        with patch.object(hub, "_region_alerts", return_value=alerts), self.assertRaisesRegex(ValueError, "inspect_tokens"):
            hub.promote_submission("gdn")
        self.assertEqual(catalog.read("local"), [])

    def test_post_lease_rechecks_decision_and_lease_identity(self):
        sub = self._interrupted()
        claim = self.hub_root / "verification_claims/gdn__a.json"
        owner = node.identity(self.node_cfg)
        hub._write_atomic(claim, {"submission_id": "gdn", "expires_at": "2099-01-01T00:00:00+00:00",
                                  "owner": owner, "lease_id": "gdn__a"})
        with self.assertRaisesRegex(ValueError, "verifying"):
            lab._preflight_verification("gdn")
        self.assertEqual(self._next_retry()["stage"], "verifying")
        with self.assertRaisesRegex(ValueError, "租约"):
            lab._preflight_verification("gdn", lease_id="old")
        self.assertTrue(lab._preflight_verification("gdn", lease_id="gdn__a"))
        self._verification(sub, "late", hit="verified_faster")
        with self.assertRaisesRegex(ValueError, "promote"):
            lab.verify_submission("gdn", lease_id="gdn__a", run_name="cancelled")
        self.assertFalse((self.runs / "cancelled").exists())

    def test_quick_invalidated_during_claim_stops_before_workspace(self):
        self._confirmation_candidate()
        batch = self._confirmation_screen(tpot=.96)
        claim = self.hub_root / "verification_claims/gdn__a.json"

        def acquire(sid, owner, **kwargs):
            hub._write_atomic(claim, {"submission_id": sid, "expires_at": "2099-01-01T00:00:00+00:00",
                                      "owner": owner, "lease_id": "gdn__a"})
            Path(self.node_cfg["runtime_env"]).write_text("changed during claim")
            return lab.nullcontext({"lease_id": "gdn__a"})

        with (patch.object(hub, "verification_lease", side_effect=acquire) as lease,
              patch.object(node, "temporary_workspace") as ws, patch.object(node, "acquire_devices") as devices,
              self.assertRaisesRegex(ValueError, "脚本")):
            lab._main(["pipeline", "confirm", "gdn", "--run", "cancelled", "--devices", "0,1", "--claim",
                       "--quick-batch", str(batch), "--audit"])
        lease.assert_called_once()
        ws.assert_not_called()
        devices.assert_not_called()
        self.assertFalse((self.runs / "cancelled").exists())

    def test_confirmation_keeps_latest_independent_per_protocol(self):
        sub = self._interrupted()
        self._verification(sub, "two", "within_noise", gain=.001)
        self.assertEqual(lab._verification_plan("gdn", blocks=4)[1]["planned_starts"], 18)
        self._verification(sub, "four", "within_noise", gain=.002, blocks=4)
        for blocks, expected in ((2, "two"), (4, "four")):
            status = lab._verification_plan("gdn", blocks=blocks)[1]
            self.assertEqual(status["latest_independent"]["verify_id"], expected)
            self.assertEqual((status["stage"], status["planned_starts"]), ("retest", 0))
        self.assertEqual(hub.board()["summary"]["retest_planned_starts"], 0)
        self.assertEqual(self._next_retry()["stage"], "defer")
        self.assertEqual(lab._verification_plan("gdn", rounds=7)[1]["planned_starts"], 10)
        # A real failure remains a veto even when the run used another protocol.
        self._verification(sub, "failure", "regression", gain=-.1, blocks=4)
        self.assertEqual(lab._verification_plan("gdn", audit=True)[1]["recommendation"], "blocked")

    def test_preview_rejects_wrong_quick_script_without_changing_the_original(self):
        self._confirmation_candidate()
        original = self._confirmation_screen(tpot=0.96)
        before = lab.evidence_files(original)
        damaged = shutil.copytree(original, self.root / "damaged")
        plan = damaged / "plan.json"
        plan.write_text(json.dumps(dict(lab.read(plan), screen_script_sha256="0" * 64)))
        args = ["pipeline", "confirm", "gdn", "--preview", "--devices", "0,1", "--quick-batch"]
        with (
            patch.object(hub, "verification_lease") as lease,
            patch.object(node, "acquire_devices") as devices,
            patch.object(lab, "_print_json") as output,
        ):
            with self.assertRaisesRegex(ValueError, "脚本"):
                lab._main([*args, str(damaged)])
            output.assert_not_called()
            lab._main([*args, str(original)])
            self.assertEqual(output.call_args.args[0]["planned_starts"], 10)
            lease.assert_not_called()
            devices.assert_not_called()
        self.assertEqual(lab.evidence_files(original), before)

    def test_confirmation_requires_matching_quick_runtime(self):
        from tools import quick_value

        sub = self._interrupted()
        self._verification(sub, "neutral", "within_noise", gain=.001)
        with patch.dict(os.environ, HCCL_OP_EXPANSION_MODE="AIV"):
            root = self._confirmation_screen(tpot=.96)
            self.assertEqual(pipeline.confirmation_plan("gdn", [root], "0,1")["planned_starts"], 10)
            for change in (patch.dict(lab.NODE_CFG, vllm_plugins="other"),
                           patch.dict(os.environ, HCCL_OP_EXPANSION_MODE="CCU_SCHED")):
                with change, self.assertRaisesRegex(ValueError, "运行环境"):
                    lab._preflight_verification("gdn", batches=[root], audit=True)
            # Older batches can still be replayed for cost accounting only.
            plan = lab.read(root / "plan.json")
            plan.pop("profile_runtime")
            hub._write_atomic(root / "plan.json", plan)
            self.assertEqual(quick_value.load_batch(root)["starts"], 2)
            with self.assertRaisesRegex(ValueError, "运行环境"):
                pipeline.confirmation_plan("gdn", [root], "0,1")

    def test_confirmation_uses_requested_hub_for_quick_patch_check(self):
        sub = self._interrupted()
        root = self._confirmation_screen(tpot=.96)
        other = self.root / "other-hub"
        with patch.object(hub, "HUB", other):
            hub.create_task("gdn", title="other", phase="decode", mode="solo", target="ops/gdn.py")
            hub.claim_task("gdn", author=node.identity(self.node_cfg))
            engine = node.prepare_workspace("other", catalog.read("baseline"), cfg=self.node_cfg,
                                            seed_repo=self.seed_engine)
            self._make_dev_run("other", engine, "qwen35_gdn", "ops/gdn.py", "gdn", "# other patch\n",
                               workload={"blocks": 1, "input_len": 1024})
            lab.submit_run("other", task_id="gdn", submission_id="gdn", engine=engine, pre_verify=True)
            alt, _ = hub.load_submission("gdn")
            self.assertNotEqual(sub["patch_sha256"], alt["patch_sha256"])
            self._verification(alt, "neutral", "within_noise", gain=.001)
            self.assertEqual(lab._preflight_verification("gdn", batches=[root],
                                                         hub_root=self.hub_root)[-1]["planned_starts"], 10)
        self.assertEqual(lab._verification_plan("gdn", hub_root=other)[1]["planned_starts"], 0)
        with self.assertRaisesRegex(ValueError, "补丁或负载不匹配"):
            lab._preflight_verification("gdn", hub_root=other, batches=[root])

    def test_noisy_retest_requires_audit_or_comparable_quick_and_preserves_formal_protocol(self):
        sub = self._interrupted()
        self._verification(sub, "neutral", "within_noise", gain=.001)
        plan = pipeline.confirmation_plan("gdn", None, "0,1")
        self.assertEqual((plan["stage"], plan["defer_reason"], plan["planned_starts"]),
                         ("retest", "independent_within_noise", 0))
        self.assertEqual(plan["latest_independent"]["verify_id"], "neutral")
        summary = hub.board()["summary"]
        self.assertEqual((summary["retest_planned_starts"], summary["retest_deferred_starts"]), (0, 10))
        retry = self._next_retry()
        self.assertEqual((retry["stage"], retry["needs_npu"]), ("defer", False))
        with self.assertRaisesRegex(ValueError, "暂缓"):
            lab.verify_submission("gdn", run_name="skip", recheck_reason="not an audit")
        self.assertFalse((self.runs / "skip").exists())
        # An unlocked, different protocol must not inherit a noise decision.
        self.assertEqual(lab._verification_plan("gdn", blocks=4)[1]["planned_starts"], 18)
        self.assertEqual(pipeline.confirmation_plan("gdn", None, "0,1", audit=True)["planned_starts"], 10)
        strong = self._confirmation_screen(tpot=.96)
        with patch.object(lab, "execute", side_effect=self._simulate) as launch, patch.object(lab, "_print_json"):
            lab._main(["pipeline", "confirm", "gdn", "--local-only", "--devices", "0,1",
                       "--run", "strong", "--quick-batch", str(strong)])
        self.assertEqual([call.args[1] for call in launch.call_args_list], schedule(2, "patch"))
        decision = lab.read(self.runs / "strong/plan.json")["confirmation_decision"]
        self.assertEqual((decision["recommendation"], decision["audit"]), ("confirm", False))
        self.assertTrue(decision["observations"][0]["batch_id"])

    def test_confirmation_preview_and_defer_before_lease_then_audit_in_full(self):
        self._confirmation_candidate()
        root = self._confirmation_screen(tpot=.99)
        args = ["pipeline", "confirm", "gdn", "--quick-batch", str(root), "--devices", "0,1", "--run", "audit"]
        before = lab.evidence_files(self.hub_root)
        with (
            patch.object(hub, "verification_lease") as lease,
            patch.object(node, "prepare_workspace") as prepare,
            patch.object(node, "acquire_devices") as devices,
            patch.object(lab, "_print_json") as output,
        ):
            lab._main([*args, "--preview"])
            plan, = output.call_args.args
            self.assertEqual((plan["recommendation"], plan["planned_starts"], plan["formal_starts"]), ("defer", 0, 10))
            self.assertIsNone(plan["acceptance_passed"])
            with self.assertRaisesRegex(ValueError, "暂缓"):
                lab._main([*args, "--claim"])
            lease.assert_not_called()
            prepare.assert_not_called()
            devices.assert_not_called()
        self.assertFalse((self.runs / "audit").exists())
        self.assertEqual(before, lab.evidence_files(self.hub_root))
        with (patch.object(lab, "execute", side_effect=self._simulate) as launch, patch.object(lab, "_print_json"),
              patch.object(pipeline, "confirmation_rows", wraps=pipeline.confirmation_rows) as replay):
            lab._main([*args, "--audit", "--local-only", "--keep-workspace"])
        replay.assert_called_once()
        self.assertEqual([call.args[1] for call in launch.call_args_list], schedule(2, "patch"))
        formal = lab.read(self.runs / "audit/plan.json")
        self.assertEqual(formal["engine"], lab.engine_config())
        self.assertNotIn("quick", formal)
        decision = formal["confirmation_decision"]
        self.assertEqual((decision["defer_reason"], decision["audit"]), ("quick_within_floor", True))
        self.assertTrue(node.workspace_engine(formal["workspace"], self.node_cfg).exists())

    def test_confirmation_preview_checks_lease_again_before_allocation_even_on_audit(self):
        self._confirmation_candidate()
        root = self._confirmation_screen(tpot=.96)
        args = ["pipeline", "confirm", "gdn", "--devices", "0,1", "--run", "v1"]
        with patch.object(lab, "_print_json") as output:
            lab._main([*args, "--preview"])
        plan, = output.call_args.args
        self.assertEqual((plan["stage"], plan["planned_starts"], plan["observations"]), ("verify", 10, []))
        lease = self.hub_root / "verification_claims/gdn__remote.json"
        hub._write_atomic(lease, {"submission_id": "gdn", "expires_at": "2099-01-01T00:00:00+00:00"})
        before = lab.evidence_files(self.hub_root)
        with patch.object(hub, "verification_lease") as lease_call, patch.object(node, "temporary_workspace") as ws:
            for extra in ([], ["--quick-batch", str(root), "--audit"]):
                for mode in ("--claim", "--local-only"):
                    with self.assertRaisesRegex(ValueError, "verifying"):
                        lab._main([*args, mode, *extra])
            lease_call.assert_not_called()
            ws.assert_not_called()
        self.assertFalse((self.runs / "v1").exists())
        self.assertEqual(lab.evidence_files(self.hub_root), before)
        hub._write_atomic(lease, dict(lab.read(lease), expires_at="2000-01-01T00:00:00+00:00"))
        self.assertEqual(pipeline.confirmation_plan("gdn", [root], "0,1")["planned_starts"], 10)

    def test_confirmation_routes_positive_measurement_to_attribution_and_promotion(self):
        self._confirmation_candidate()
        root = self._confirmation_screen(tpot=.96)
        sub, _ = hub.load_submission("gdn")
        self._verification(sub, "measured")
        for stage in ("attest", "promote"):
            plan = pipeline.confirmation_plan("gdn", [root], "0,1", audit=True)
            self.assertEqual(plan["blocked_by"], [stage])
            self.assertEqual((plan["recommendation"], plan["planned_starts"]), ("blocked", 0))
            if stage == "attest":
                self._verification(sub, "with-proof", hit="verified_faster")
        hub.promote_submission("gdn")
        self.assertEqual(pipeline.confirmation_plan("gdn", None, "0,1")["blocked_by"], ["promoted"])

    def test_confirmation_follows_board_for_replaced_closed_and_competing_submissions(self):
        self._confirmation_candidate()
        hub.claim_task("gdn", author=node.identity(self.node_cfg))
        ws = node.workspace_engine("gdn", self.node_cfg)
        lab.submit_run("gdn", task_id="gdn", submission_id="newer", engine=ws, pre_verify=True)
        task = hub.get_task("gdn")
        path = self.hub_root / "tasks/gdn.json"
        self.assertEqual([s["submission_id"] for s in hub.board()["submission_actions"]], ["newer"])
        self.assertEqual(pipeline.confirmation_plan("gdn", None, "0,1")["blocked_by"], ["superseded"])
        self.assertEqual(pipeline.confirmation_plan("newer", None, "0,1")["planned_starts"], 10)
        hub._write_atomic(path, dict(task, mode="competitive"))
        self.assertEqual(len(hub.board()["submission_actions"]), 2)
        self.assertEqual(pipeline.confirmation_plan("gdn", None, "0,1")["planned_starts"], 10)
        hub._write_atomic(path, dict(task, status="closed"))
        self.assertEqual(pipeline.confirmation_plan("newer", None, "0,1")["blocked_by"], ["closed"])

    def test_confirmation_preview_does_not_refresh_saved_workspace_or_write_hub(self):
        self._confirmation_candidate()
        overlay = node.workspace_engine("gdn", self.node_cfg) / ".git/registry"
        shutil.copytree(self.registry, overlay, dirs_exist_ok=True)
        hub._write_atomic(overlay / "baseline.json", dict(catalog.read("baseline"), version="v1"))
        recipe = {"version": "v1", "development": self.base_commit, "switches_sha256": hub.canonical_sha256(catalog.switches())}
        hub._write_atomic(self.hub_root / "baselines/v1.json", dict(recipe, sha256=hub.canonical_sha256(recipe)))
        hub._write_atomic(self.registry / "local.json", [
            {"id": "new", "base_commit": self.base_commit, "patch_only": True, "flags": ["qwen35_new"]}])
        before = lab.evidence_files(overlay), lab.evidence_files(self.hub_root)
        with patch.object(lab, "_print_json") as output:
            lab._main(["pipeline", "confirm", "gdn", "--workspace", "gdn", "--devices", "0,1", "--preview"])
        self.assertEqual(output.call_args.args[0]["planned_starts"], 10)
        self.assertEqual(before, (lab.evidence_files(overlay), lab.evidence_files(self.hub_root)))
        self.assertEqual(catalog.REGISTRY, self.registry)
        with pipeline.workspace("gdn"):
            self.assertEqual(catalog.read("local")[0]["id"], "new")

    def test_confirmation_mixed_observations_keep_positive_and_reject_duplicate(self):
        self._confirmation_candidate()
        weak = self._confirmation_screen(tpot=1.2)
        strong = self._confirmation_screen(tpot=.98, shared=True)
        plan = pipeline.confirmation_plan("gdn", [weak, strong], "0,1")
        self.assertEqual((plan["recommendation"], plan["planned_starts"]), ("confirm", 10))
        self.assertEqual(plan["observed_batch_starts"], 5)
        self.assertEqual(plan["observed_batch_card_minutes"], sum(r["batch_card_minutes"] for r in plan["observations"]))
        with patch.object(lab, "_dispatch_hub") as dispatch:
            lab._main(["pipeline", "confirm", "gdn", "--quick-batch", str(weak), "--claim",
                       "--quick-batch", str(strong), "--run", "actual", "--devices", "0,1"])
            dispatch.assert_called_once_with(["verify-submission", "gdn", "--quick-batch", str(weak), "--claim",
                                              "--quick-batch", str(strong), "--run", "actual", "--devices", "0,1"])
        copy = self.root / "copy"
        shutil.copytree(weak, copy)
        with self.assertRaisesRegex(ValueError, "不重复"):
            pipeline.confirmation_plan("gdn", [weak, copy], "0,1")

    def test_confirmation_same_patch_selects_only_the_requested_workload(self):
        self._confirmation_candidate()
        hub.create_task("prefill", title="prefill", phase="prefill")
        hub.claim_task("prefill", author=node.identity(self.node_cfg))
        self._make_dev_run("prefill", self.seed_engine, "qwen35_gdn", "ops/gdn.py", "prefill", "# qwen35_gdn\n",
                           workload={"phase": "prefill", "primary": "ttft_s", "output_len": 1, "decode_steps": None})
        lab.submit_run("prefill", task_id="prefill", submission_id="prefill", pre_verify=True)
        root = self._confirmation_screen(ids=("prefill", "gdn"), compact=False)
        prefill = pipeline.confirmation_plan("prefill", [root], "0,1")
        decode = pipeline.confirmation_plan("gdn", [root], "0,1")
        self.assertEqual(prefill["observations"][0]["batch_id"], decode["observations"][0]["batch_id"])
        self.assertEqual(prefill["patch_sha256"], decode["patch_sha256"])
        self.assertEqual((prefill["recommendation"], prefill["planned_starts"]), ("confirm", 22))
        self.assertEqual((decode["recommendation"], decode["planned_starts"]), ("defer", 0))
        (root / "R0.graph.json").unlink()
        blocked = pipeline.confirmation_plan("prefill", [root], "0,1", audit=True)
        self.assertEqual(blocked["observations"][0]["next"], "incomparable_graph")
        self.assertEqual(blocked["planned_starts"], 0)

    def test_confirmation_audit_cannot_override_mismatch_or_drift(self):
        self._confirmation_candidate()
        for options, reason in (({"mismatch": True}, "inspect_tokens"),
                                ({"drift": True, "shared": True}, "unstable_reference")):
            root = self._confirmation_screen(**options)
            plan = pipeline.confirmation_plan("gdn", [root], "0,1", audit=True)
            self.assertEqual((plan["recommendation"], plan["planned_starts"]), ("blocked", 0))
            self.assertEqual(plan["observations"][0]["next"], reason)
            with patch.object(hub, "verification_lease") as lease, self.assertRaisesRegex(ValueError, "不可比"):
                lab._main(["pipeline", "confirm", "gdn", "--quick-batch", str(root), "--claim",
                           "--devices", "0,1", "--audit"])
            lease.assert_not_called()

    def test_confirmation_rejects_wrong_submission_environment_and_edited_summary(self):
        self._confirmation_candidate()
        self._candidate("moe")
        root = self._confirmation_screen()
        with self.assertRaisesRegex(ValueError, "未包含提交"):
            pipeline.confirmation_plan("moe", [root], "0,1")
        with self.assertRaisesRegex(ValueError, "设备"):
            pipeline.confirmation_plan("gdn", [root], "1,0")
        runtime = Path(self.node_cfg["runtime_env"])
        runtime.write_text("changed")
        with self.assertRaisesRegex(ValueError, "脚本"):
            pipeline.confirmation_plan("gdn", [root], "0,1")
        runtime.write_text("")
        model = self.model_dir / "tokenizer.json"
        model.write_text("changed")
        with self.assertRaisesRegex(ValueError, "环境已变化"):
            pipeline.confirmation_plan("gdn", [root], "0,1")
        model.write_text("{}")
        summary = lab.read(root / "quick.json")
        summary["workloads"][0]["gain_vs_R0"] = .4
        (root / "quick.json").write_text(json.dumps(summary))
        with self.assertRaisesRegex(ValueError, "逐请求复算"):
            pipeline.confirmation_plan("gdn", [root], "0,1", audit=True)

    def test_confirmation_blocks_known_failure_and_wrong_source(self):
        self._confirmation_candidate()
        root = self._confirmation_screen(tpot=.95)
        sub, _ = hub.load_submission("gdn")
        hub.add_note("failure", kind="dead_end", title="state", body="wrong slot",
                     task_id="gdn", run_id="regression", evidence_refs=["snapshot", "patch_sha256=" + sub["patch_sha256"]])
        hub.record_counterexample("gdn", "failure")
        plan = pipeline.confirmation_plan("gdn", [root], "0,1", audit=True)
        self.assertEqual(plan["failures"], ["counterexample:failure"])
        self.assertEqual((plan["recommendation"], plan["planned_starts"]), ("blocked", 0))
        command = root / "R0.command.json"
        command.write_text(json.dumps(dict(lab.read(command), source_kind="candidate")))
        with self.assertRaisesRegex(ValueError, "源码"):
            pipeline.confirmation_plan("gdn", [root], "0,1")
