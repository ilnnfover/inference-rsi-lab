import shutil
from unittest.mock import patch

from rsi_lab.core import catalog
from rsi_lab import hub
import lab
from rsi_lab.core import node
from rsi_lab.delivery import split_batch
from rsi_lab.core.evidence import candidate
from tests.hub_fixture import write_arm
from tests.multiagent_fixture import MultiAgentFixture
from tools import pipeline


class PromotionRollback(MultiAgentFixture):
    def setUp(self):
        super().setUp()
        self._use_local_lab()
        opp = hub.create_opportunity(
            "gdn", title="GDN", phase="decode", target="ops/gdn.py", observation="slow",
            hypothesis="fuse", falsifier="no gain", recommended_mode="competitive",
        )
        owner = node.identity(self.node_cfg)
        for name in ("other", "winner"):
            hub.claim_opportunity("gdn", task_id="race", approach=name, author=owner)
            ws = node.prepare_workspace(name, catalog.read("baseline"), cfg=self.node_cfg,
                                        seed_repo=self.seed_engine)
            flag = f"qwen35_{name}"
            self._make_dev_run(name, ws, flag, "ops/gdn.py", name, f"# {flag}",
                               workload=opp["workload"])
            sub = lab.submit_run(name, task_id="race", submission_id=name, approach=name,
                                 engine=ws, pre_verify=True)
            if name == "winner":
                self._verification(sub, "confirmed", hit="verified_faster")
        self.local = self.registry / "local.json"
        self.task = self.hub_root / "tasks/race.json"
        self.opp = self.hub_root / "opportunities/gdn.json"
        self.rejected = self.registry / "rejected.json"

    def test_invalid_opportunity_prevents_all_writes(self):
        opp = hub.get_opportunity("gdn")
        paths = self.local, self.task, self.opp, self.rejected

        def snapshot():
            return [p.read_bytes() if p.exists() else None for p in paths]

        for case, record in (
            ("missing", None),
            ("empty", {}),
            ("wrong task", dict(opp, linked_task_id="another")),
            ("other winner", dict(opp, completed_submission="other")),
        ):
            with self.subTest(case=case):
                if record is None:
                    self.opp.unlink()
                else:
                    hub._write_atomic(self.opp, record)
                before = snapshot()
                with patch.object(hub, "_write_atomic", wraps=hub._write_atomic) as write:
                    with self.assertRaisesRegex(ValueError, "机会"):
                        hub.promote_submission("winner", reject_others=True)
                write.assert_not_called()
                self.assertEqual(snapshot(), before)

    def _fail_at(self, target):
        write = hub._write_atomic

        def fail(path, payload):
            if path == target:
                raise OSError("injected write failure")
            write(path, payload)

        with patch.object(hub, "_write_atomic", fail), self.assertRaisesRegex(OSError, "injected"):
            hub.promote_submission("winner", reject_others=True)

    def test_task_failure_restores_missing_and_existing_local(self):
        self.local.unlink()
        self._fail_at(self.task)
        self.assertFalse(self.local.exists())
        original = b'[ { "id": "prior", "flags": ["qwen35_prior"] } ]\n'
        self.local.write_bytes(original)
        self._fail_at(self.task)
        self.assertEqual(self.local.read_bytes(), original)

    def test_opportunity_failure_restores_local_and_task(self):
        before = self.local.read_bytes(), self.task.read_bytes()
        self._fail_at(self.opp)
        self.assertEqual((self.local.read_bytes(), self.task.read_bytes()), before)

    def test_rejected_failure_restores_all_files(self):
        paths = self.local, self.task, self.opp, self.rejected
        before = [p.read_bytes() for p in paths]
        self._fail_at(self.rejected)
        self.assertEqual([p.read_bytes() for p in paths], before)

    def test_retry_after_rollback_is_idempotent(self):
        self._fail_at(self.rejected)
        self.assertEqual(catalog.read("local"), [])
        result = hub.promote_submission("winner", reject_others=True)
        self.assertEqual(result["rejected_others"], ["other"])
        self.assertEqual(catalog.read("local"), [result["promoted"]])
        paths = self.local, self.task, self.opp, self.rejected
        promoted = [p.read_bytes() for p in paths]
        retry = hub.promote_submission("winner", reject_others=True)
        self.assertEqual(retry["rejected_others"], [])
        self.assertEqual([p.read_bytes() for p in paths], promoted)


class Promotion(MultiAgentFixture):
    def test_one_block_screen_confirms_with_two(self):
        self._use_local_lab()
        workload = {"batch": 1, "input_len": 32, "output_len": 2, "decode_steps": 1, "rounds": 3, "blocks": 1}
        hub.create_opportunity("a", title="a", phase="decode", observation="slow", target="ops/gdn.py",
                               hypothesis="fuse", falsifier="no improvement", workload=workload,
                               recommended_mode="competitive")
        task = hub.claim_opportunity("a", approach="fuse", author=node.identity(self.node_cfg))["task"]
        self._make_dev_run("screen", self.seed_engine, "qwen35_test", "ops/gdn.py", "fuse", "# qwen35_test",
                           workload=workload)
        sub = lab.submit_run("screen", task_id=task["task_id"], submission_id="candidate",
                             approach="fuse", engine=self.seed_engine, pre_verify=True)
        with patch.object(lab, "doctor", return_value={"extensions": {}}), patch.object(lab, "execute", self._simulate):
            verification = lab.verify_submission("candidate", agent="other", run_name="confirm")
        self.assertEqual(task["confirmation"]["blocks"], 2)
        self.assertEqual(verification["sign_test_p"], 0.25)
        self.assertEqual(len(verification["block_gains"]), 2)
        self.assertEqual(len(lab.read(self.runs / "confirm/plan.json")["order"]), 10)
        self.assertIsNone(verification["acceptance_passed"])
        self.assertNotEqual(sub["workload_sha256"], verification["workload_sha256"])
        self.assertEqual(hub.scenario(sub["workload"]), hub.scenario(verification["workload"]))
        self.assertEqual(hub.compare_task(task["task_id"])["leaderboard"][0]["stage"], "attest")
        with self.assertRaisesRegex(ValueError, "晋升门槛"):
            hub.promote_submission("candidate")
        run = self.runs / "confirm"
        lab.attest(run, self._proofs(run, [sub["flag"]])[0])
        self.assertEqual(hub.compare_task(task["task_id"])["leaderboard"][0]["stage"], "promote")
        hub.promote_submission("candidate")
        self.assertTrue(catalog.read("local")[0]["performance_verified"])

    def test_old_screen_does_not_override_locked_confirmation(self):
        self._use_local_lab()
        sub = self._candidate("gdn", workload={"blocks": 2})
        self._verification(sub, "old-screen", hit="verified_faster")
        task = dict(hub.get_task("gdn"), workload_locked=True, workload=sub["workload"],
                    workload_sha256=sub["workload_sha256"], confirmation={"blocks": 5})
        records = hub.list_verifications(submission_id="gdn")
        result = hub.evaluate_submission(sub, records, task)
        self.assertEqual(result["stage"], "retest")
        self.assertFalse(result["confirmed"])
        self._verification(sub, "failed", verdict="regression")
        records = hub.list_verifications(submission_id="gdn")
        self.assertEqual(hub.evaluate_submission(sub, records, task)["stage"], "revise")

    def test_attest_requires_exact_verification_and_retries_safely(self):
        self._use_local_lab()
        sub = self._candidate("gdn")
        with patch.object(lab, "doctor", return_value={"extensions": {}}), patch.object(lab, "execute", self._simulate):
            v = lab.verify_submission("gdn", run_name="own")
        run = self.runs / "own"
        proof = self._proofs(run, [sub["flag"]])[0]
        path = self.hub_root / "verifications/gdn__own.json"
        path.unlink()
        with self.assertRaisesRegex(ValueError, "唯一"):
            lab.attest(run, proof)
        for key in ("verifier", "manifest_sha256", "result_sha256", "patch_sha256"):
            bad = dict(v)
            if key == "verifier":
                bad.update(verifier=dict(v["verifier"], agent_id="other"), independent=True)
            else:
                bad[key] = "c" * 64
            bad["binding_sha256"] = hub.verification_binding_sha256(bad)
            hub._write_atomic(path, bad)
            with self.assertRaises(ValueError):
                lab.attest(run, proof)
            self.assertIsNone(lab.read(path)["attribution_verdict"])
        hub._write_atomic(path, v)
        duplicate = path.with_name("duplicate.json")
        shutil.copyfile(path, duplicate)
        with self.assertRaisesRegex(ValueError, "唯一"):
            lab.attest(run, proof)
        duplicate.unlink()
        lab.attest(run, proof)
        signed = path.read_bytes()
        lab.attest(run, proof)
        self.assertEqual(path.read_bytes(), signed)
        self.assertEqual(hub.board()["tasks"][0]["stage"], "promote_self")
        with self.assertRaisesRegex(ValueError, "拒绝覆盖"):
            hub.attach_attribution("gdn", "own", "not_activated", "e" * 64, expected=v)

    def test_confirmation_is_frozen_separately_from_screen(self):
        self._use_local_lab()
        lab._dispatch_hub(["task", "create", "protocol", "--mode", "competitive", "--phase", "decode",
                           "--title", "test", "--blocks", "2", "--confirm-blocks", "6",
                           "--confirm-rounds", "9", "--confirm-noise-floor", "0.02"])
        task = hub.get_task("protocol")
        screen = task["workload"]
        formal = hub.confirmation(screen, task["confirmation"])
        self.assertEqual((screen["blocks"], formal["blocks"], formal["rounds"], formal["noise_floor"]),
                         (2, 6, 9, 0.02))
        hub.assert_workload_matches(task, formal, formal=True)
        for key, val in (("blocks", 5), ("rounds", 8), ("noise_floor", 0.01), ("input_len", 128)):
            with self.assertRaisesRegex(ValueError, key):
                hub.assert_workload_matches(task, dict(formal, **{key: val}), formal=True)

    def test_other_phase_promotion_does_not_block_same_patch_verification(self):
        self._use_local_lab()
        decode = self._candidate("gdn")
        hub.create_task("prefill", title="prefill", phase="prefill")
        hub.claim_task("prefill", author=node.identity(self.node_cfg))
        flag = decode["flag"]
        self._make_dev_run("prefill", self.seed_engine, flag, "ops/gdn.py", "prefill-fuse", f"# {flag}\n",
                           workload={"phase": "prefill", "primary": "ttft_s", "decode_steps": None})
        prefill = lab.submit_run("prefill", task_id="prefill", submission_id="prefill", pre_verify=True)
        self.assertEqual(prefill["patch_sha256"], decode["patch_sha256"])

        def measure(run, arm, plan, **kwargs):
            write_arm(run / f"{arm}.jsonl", ttft=0.9 if candidate(arm) else 1.0, n=plan["rounds"])

        with patch.object(lab, "doctor", return_value={"extensions": {}}), patch.object(lab, "execute", measure):
            lab.verify_submission("prefill", agent="other", run_name="p")
            trial = self.runs / "p"
            lab.attest(trial, self._proofs(trial, [flag])[0])
            hub.promote_submission("prefill")
            with self.assertRaisesRegex(ValueError, "不适用于本轮"):
                catalog.review(self.seed_engine, decode["diagnosis"], decode["change"], "decode")
            with self.assertRaisesRegex(ValueError, "不适用于本轮"):
                catalog.review(self.seed_engine, decode["diagnosis"], decode["change"], "decode",
                               verification_patch_sha256="0" * 64)
            result = lab.verify_submission("gdn", agent="other", run_name="d")
            self.assertEqual(result["primary"], "tpot_s")
            self.assertEqual(result["verdict"], "within_noise")
            self.assertIsNone(result["attribution_verdict"])
            self.assertEqual(catalog.read("local")[0]["submission_id"], "prefill")

        # One neutral and one positive require inspection before recording Decode.
        with patch.object(lab, "doctor", return_value={"extensions": {}}), patch.object(lab, "execute", self._simulate):
            for name in ("d2", "d3"):
                reason = "resolve conflicting votes" if name == "d3" else None
                lab.verify_submission("gdn", agent="other", run_name=name, recheck_reason=reason, audit=name == "d2")
                trial = self.runs / name
                lab.attest(trial, self._proofs(trial, [flag])[0])
                if name == "d2":
                    self.assertEqual(hub.compare_task("gdn")["leaderboard"][0]["stage"], "inspect")
            hub.promote_submission("gdn")
            hub.promote_submission("prefill")
            item, = catalog.read("local")
            self.assertEqual(item["phase"], "both")
            self.assertEqual(item["by_phase"]["prefill"]["verifications"], ["p"])
            self.assertEqual(item["by_phase"]["decode"]["verifications"], ["d2", "d3"])
            for sid in ("prefill", "gdn"):
                parts, _, wl = lab._combination([sid], self.hub_root)
                self.assertEqual(parts[0]["owner"], item["id"])
                self.assertEqual(wl["phase"], catalog.promotions()[sid]["phase"])
            lab.combine(["gdn"], "dual", remeasure=True)
            run = self.runs / "dual"
            new = lab.advance_baseline(run, "dual-stage", self._proofs(run, [flag]), confirm=True)
            self.assertEqual(new["enabled"], ["prefill"])
            item["patch_sha256"] = "a" * 64
            hub._write_atomic(self.registry / "local.json", [item])
            with self.assertRaisesRegex(ValueError, "已存在开关"):
                hub.promote_submission("gdn")

    def test_versioned_baseline_catalog_isolation(self):
        self._use_local_lab()
        other_entry = {
            "id": "sub-on-v2",
            "base_commit": "f" * 40,
            "phase": "decode",
            "target": "ops/gdn.py",
            "method": "v2-only-method",
            "flags": ["qwen35_v2_only"],
            "patch_only": True,
            "runtime_verified": True,
            "performance_verified": True,
        }
        hub._write_atomic(self.registry / "local.json", [other_entry])
        rows = catalog.audit(self.seed_engine, self.host_repo)
        v2_row = next(r for r in rows if r["id"] == "sub-on-v2")
        self.assertEqual(v2_row["implemented"], "other_baseline")
        self.assertFalse(v2_row["baseline_matches"])

        # Same (target, method) with a fresh flag is allowed on the original baseline.
        diag = {
            "author": "msagent",
            "observation": "obs",
            "hypothesis": "hyp",
            "falsifier": "fal",
            "target": "vllm_ascend/ops/gdn.py",
            "method": "v2-only-method",
        }
        decision = catalog.review(
            self.seed_engine, diag, {"flag": "qwen35_v1_fresh", "action": "new", "review": ""}, "decode"
        )
        self.assertEqual(decision["matches"], [])
        # Reusing the exact same qwen35_* flag across baselines is still blocked to keep registry flags unique.
        with self.assertRaisesRegex(ValueError, "已有相同候选 sub-on-v2"):
            catalog.review(
                self.seed_engine, diag, {"flag": "qwen35_v2_only", "action": "new", "review": "dup"}, "decode"
            )

    def test_rank_uses_all_valid_measurements_and_failure_veto(self):
        self._use_local_lab()
        sub = self._candidate("gdn")
        for i, gain in enumerate([0.9, 0.04, 0.05]):
            self._verification(sub, f"v{i}", hit="verified_faster", gain=gain)
        self._verification(sub, "screen", gain=0.99)
        row, = hub.compare_task("gdn")["leaderboard"]
        self.assertAlmostEqual(row["median_independent_gain"], 0.475)
        self.assertEqual(row["gain_samples"], 4)
        self.assertEqual(row["independent_verified_faster"], 3)
        self._verification(sub, "contradiction", hit="correctness_failed")
        row, = hub.compare_task("gdn")["leaderboard"]
        self.assertEqual((row["stage"], row["independent_failures"], row["gain_samples"]), ("revise", 1, 4))
        with self.assertRaisesRegex(ValueError, "失败"):
            hub.promote_submission("gdn")

    def test_noise_streak_pauses_but_manual_recheck_is_possible(self):
        self._use_local_lab()
        sub = self._candidate("gdn", workload={"blocks": 1})
        for i in range(4):
            self._verification(sub, f"n{i}", "within_noise", gain=-0.006)
            plan = pipeline.confirmation_plan("gdn", None, "0,1")
            self.assertEqual(plan["stage"], "retest" if i == 0 else "paused")
            self.assertEqual(plan["planned_starts"], 0)
            self.assertEqual(plan["recommendation"], "defer" if i == 0 else "blocked")
            self.assertEqual(pipeline.confirmation_plan("gdn", None, "0,1", audit=True)["planned_starts"],
                             10 if i == 0 else 0)
        self.assertEqual(hub.board()["tasks"][0]["stage"], "paused")
        self.assertFalse(hub.board()["mode_c_verification_queue"])
        action, = hub.explore()["suggested_next_actions"]
        self.assertEqual(action["action"], "inspect")
        records = hub.list_verifications("gdn")
        other = dict(records[-1], devices="2,3")
        self.assertFalse(hub._repeated_noise([records[-2], other]))
        with self.assertRaisesRegex(ValueError, "paused"):
            lab._preflight_verification("gdn", run_name="automatic")
        manual = lab._preflight_verification("gdn", run_name="explicit", recheck_reason="new device pair")
        self.assertEqual(manual[4]["blocks"], 2)
        self._verification(sub, "outlier", hit="verified_faster", gain=0.035)
        row, = hub.compare_task("gdn")["leaderboard"]
        self.assertEqual((row["stage"], row["gain_samples"], row["median_independent_gain"]),
                         ("inspect", 5, -0.006))
        self.assertEqual(row["independent_verified_faster"], 1)
        for allow_self in (True, False):
            with self.assertRaisesRegex(ValueError, "复核"):
                hub.promote_submission("gdn", allow_self=allow_self)
        self.assertEqual(catalog.read("local"), [])

    def test_queue_ranks_screen_signal_before_unmeasured_and_noise(self):
        self._use_local_lab()
        self._candidate("moe")
        for name, tpot in (("a", 0.995), ("z", 0.94)):
            hub.create_task(name, title=name, phase="decode", target="ops/gdn.py")
            hub.claim_task(name, author=node.identity(self.node_cfg))
            ws = node.prepare_workspace(name, catalog.read("baseline"), cfg=self.node_cfg, seed_repo=self.seed_engine)
            self._make_dev_run(name, ws, f"qwen35_{name}", "ops/gdn.py", "fuse", f"# {name}",
                               with_verified_result=True, tpot_b1=tpot)
            lab.submit_run(name, task_id=name, submission_id=name, engine=ws)
        rows = hub.board()["mode_c_verification_queue"]
        self.assertEqual([r["priority"] for r in rows], ["high", "medium"])
        self.assertEqual([r["quick_suggested"] for r in rows], [False, True])
        confirm, defer = hub.explore()["suggested_next_actions"]
        self.assertEqual(confirm["items"], ["z", "moe"])
        self.assertEqual((defer["stage"], defer["items"]), ("defer", ["a"]))

    def test_one_block_with_valid_l4_is_still_a_screen(self):
        self._use_local_lab()
        task = hub.create_task("test", title="test", phase="decode")
        self.assertEqual(task["workload"]["blocks"], 1)
        run = self._make_dev_run("dev", self.seed_engine, "qwen35_test", "ops/gdn.py", "fuse",
                                 "# qwen35_test", workload={"blocks": 1}, with_verified_result=True)
        self.assertEqual(lab.validate_result(run)["verdict"], "review_signal")
        lab.attest(run, self._proofs(run, ["qwen35_test"])[0])
        self.assertEqual(lab.read(run / "attribution.json")["verdict"], "needs_retest")

    def test_unlocked_confirmation_rejects_invalid_overrides_before_allocating(self):
        self._use_local_lab()
        self._candidate("gdn")
        with patch.object(hub, "verification_lease") as lease, patch.object(node, "prepare_workspace") as prepare:
            for option, value in (("--blocks", "1"), ("--rounds", "1"), ("--devices", "0,0")):
                with self.assertRaises(ValueError):
                    lab._dispatch_hub(["verify-submission", "gdn", "--run", "bad", option, value])
            lease.assert_not_called()
            prepare.assert_not_called()
            self.assertFalse((self.runs / "bad").exists())
        self.assertEqual(lab._preflight_verification("gdn", blocks=2)[4]["blocks"], 2)
        wl = lab._preflight_verification("gdn", blocks=6, rounds=9)[4]
        self.assertEqual((wl["blocks"], wl["rounds"]), (6, 9))

    def test_noisy_screen_is_visible_without_claiming_a_gain(self):
        self._use_local_lab()
        hub.create_task("noise", title="noise", phase="decode", target="ops/gdn.py")
        hub.claim_task("noise", author=node.identity(self.node_cfg))
        self._make_dev_run("noise", lab.ENGINE, "qwen35_noise", "ops/gdn.py", "fuse", "# noise",
                           with_verified_result=True, tpot_b1=0.995)
        lab.submit_run("noise", task_id="noise", submission_id="nz")
        board = hub.board()
        self.assertFalse(board["mode_c_verification_queue"])
        self.assertEqual((board["summary"]["pending_formal_starts"], board["summary"]["deferred_formal_starts"]),
                         (0, 22))
        row, = board["submission_actions"]
        self.assertEqual((row["stage"], row["defer_reason"], row["planned_starts"]),
                         ("verify", "development_within_noise", 0))
        screen = row["screening"]
        self.assertEqual(screen["verdict"], "within_noise")
        self.assertLess(screen["gain"], screen["noise"])
        self.assertIn("噪声", screen["advice"])
        action, = hub.explore()["suggested_next_actions"]
        self.assertEqual(action["screening"]["nz"], screen)
        self.assertEqual(action["stage"], "defer")
        with (patch.object(hub, "verification_lease") as lease, patch.object(node, "temporary_workspace") as ws,
              patch.object(node, "acquire_devices") as devices, patch.object(lab, "_print_json") as output):
            for mode in ("--claim", "--local-only", "--parallel"):
                with self.assertRaisesRegex(ValueError, "暂缓"):
                    lab._main(["verify-submission", "nz", "--run", "skip", mode])
            for extra, starts in (([], 0), (["--audit"], 22)):
                lab._main(["pipeline", "confirm", "nz", "--preview", *extra])
                self.assertEqual(output.call_args.args[0]["planned_starts"], starts)
            for mocked in (lease, ws, devices):
                mocked.assert_not_called()
        self.assertFalse((self.runs / "skip").exists())

    def test_combination_rejects_mismatched_workload(self):
        self._use_local_lab()
        for name, batch in (("moe", 1), ("gdn", 2)):
            sub = self._candidate(name, workload={"batch": batch})
            self._verification(sub, name, hit="verified_faster")
            hub.promote_submission(name)
        with self.assertRaisesRegex(ValueError, "Workload"):
            lab.combine(["moe", "gdn"], "mismatch")
        self.assertFalse((self.runs / "mismatch").exists())

    def test_next_actions_and_direction_counts(self):
        self._use_local_lab()
        sub = self._candidate("gdn")

        def check(stage, effective=0, evaluated=0):
            self.assertEqual(hub.board()["tasks"][0]["stage"], stage)
            actions = hub.explore()["suggested_next_actions"]
            self.assertEqual([a["stage"] for a in actions], ["defer" if stage == "retest" else stage])
            for filters in ({"phase": "prefill"}, {"target": "moe"}, {"query": "unrelated"}):
                self.assertFalse(hub.explore(**filters)["suggested_next_actions"])
            row, = hub.agent_capability_profiles(agent=self.node_cfg["agent_id"])["profiles"]
            counts = row["code_implementation"]["by_direction"]["gdn"]
            self.assertEqual(counts, {"effective": effective, "evaluated": evaluated})

        check("verify")
        self._verification(sub, "noise", "within_noise")
        check("retest")
        self._verification(sub, "signal")
        check("attest")
        for name in ("faster", "again"):
            self._verification(sub, name, hit="verified_faster")
            check("promote", 1, 1)
        self._verification(sub, "failure", "patch_tokens")
        check("revise", 0, 1)

    def test_single_self_promotion_upgrade_and_late_failure(self):
        self._use_local_lab()
        sub = self._candidate("gdn", workload={"blocks": 1})
        with (
            patch.object(lab, "doctor", return_value={"extensions": {}}),
            patch.object(lab, "execute", self._simulate),
        ):
            own = lab.verify_submission("gdn", run_name="own")
            self.assertEqual(hub.board()["tasks"][0]["stage"], "attest_self")
            plan = pipeline.confirmation_plan("gdn", None, "0,1")
            self.assertEqual((plan["independent"], plan["planned_starts"]), (False, 0))
            with patch.dict(self.node_cfg, agent_id="independent"):
                plan = pipeline.confirmation_plan("gdn", None, "0,1")
                self.assertEqual((plan["independent"], plan["planned_starts"]), (True, 10))
            self.assertEqual(hub.compare_task("gdn")["leaderboard"][0]["stage"], "attest_self")
            self.assertFalse(own["independent"])
            public = split_batch.research_record(self.runs / "own", lab.validate_result)
            self.assertEqual(public["provenance"]["verification"], "self")
            lab.attest(self.runs / "own", self._proofs(self.runs / "own", [sub["flag"]])[0])
            with self.assertRaisesRegex(ValueError, "独立"):
                hub.promote_submission("gdn")
            action, = hub.explore()["suggested_next_actions"]
            self.assertEqual(action["stage"], "promote_self")
            self.assertEqual(hub.compare_task("gdn")["leaderboard"][0]["stage"], "promote_self")
            self.assertIn("--allow-self", action["action"])
            self.assertEqual(len(hub.board()["mode_c_verification_queue"]), 1)
            registered = hub.promote_submission("gdn", allow_self=True)["promoted"]
            self.assertEqual(registered["verification_level"], "self")
            self.assertEqual(hub.board()["mode_c_verification_queue"][0]["stage"], "self_verified")
            with patch.dict(self.node_cfg, agent_id="independent"):
                upgrade = pipeline.confirmation_plan("gdn", None, "0,1")
                self.assertEqual((upgrade["stage"], upgrade["planned_starts"]), ("self_verified", 10))
            self.assertIsNone(registered["performance_verified"])
            row, = hub.compare_task("gdn")["leaderboard"]
            self.assertEqual((row["stage"], row["gain_samples"]), ("self_verified", 0))
            profile, = hub.agent_capability_profiles(agent=self.node_cfg["agent_id"])["profiles"]
            self.assertEqual(profile["solution_design"]["verified_faster"], 0)
            lab.combine(["gdn"], "single")
            single = self.runs / "single"
            proofs = self._proofs(single, [sub["flag"]])
            with self.assertRaisesRegex(ValueError, "独立"):
                lab.advance_baseline(single, "shared", proofs, confirm=True, share="v1")
            with self.assertRaisesRegex(ValueError, "归因"):
                lab.advance_baseline(single, "missing", [], confirm=True)
            local = lab.advance_baseline(single, "solo-baseline", proofs, confirm=True)
            self.assertEqual(local["enabled"], ["gdn"])
            with self.assertRaises(FileExistsError):
                lab.advance_baseline(single, "solo-baseline", proofs, confirm=True)
            with patch.object(lab, "ENGINE"), patch.object(catalog, "REGISTRY", self.registry):
                lab._select_workspace("solo-baseline")
                self.assertEqual(catalog.switches(), lab.read(single / "arms.json")["B1"])
            other = lab.verify_submission("gdn", agent="other", run_name="indep")
            self.assertTrue(other["independent"])
            public = split_batch.research_record(self.runs / "indep", lab.validate_result)
            self.assertEqual(public["provenance"]["verification"], "independent")
            lab.attest(self.runs / "indep", self._proofs(self.runs / "indep", [sub["flag"]])[0])
            promoted = hub.promote_submission("gdn")["promoted"]
            self.assertEqual(promoted["verification_level"], "independent")
            self.assertEqual(promoted["verifications"], ["own", "indep"])
            self.assertTrue(promoted["performance_verified"])
            hub.promote_submission("gdn")
            self.assertEqual(catalog.read("local"), [promoted])
            lab._combination(["gdn"], self.hub_root)
            lab.combine(["gdn"], "confirmed", remeasure=True)
            run = self.runs / "confirmed"
            proof = self._proofs(run, [sub["flag"]])
            shared = lab.advance_baseline(run, "shared", proof, confirm=True, share="v1")
            self.assertEqual(lab.checkout_baseline("v1", "rebuilt")["development"], shared["development"])
            self._verification(sub, "later", hit="correctness_failed")
            with self.assertRaisesRegex(ValueError, "失败"):
                hub.promote_submission("gdn", allow_self=True)
            with self.assertRaisesRegex(ValueError, "失败"):
                lab._combination(["gdn"], self.hub_root)
            self.assertEqual(catalog.read("local"), [promoted])
