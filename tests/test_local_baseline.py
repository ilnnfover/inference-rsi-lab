"""Local-only approval through lab.main using isolated Git trees, TP2 receipts and capture."""

import fcntl
import hashlib
import io
import json
import os
import runpy
import subprocess
import sys
import time
from contextlib import redirect_stdout
from unittest.mock import patch

import catalog
import hub
import lab
import node
from evidence import digest, save
from rsi_lab.lab import execution
from tests import test_compact_verification, test_profile_reuse
from tests.multiagent_fixture import MultiAgentFixture


class LocalBaseline(MultiAgentFixture):
    def setUp(self):
        super().setUp()
        self._use_local_lab()
        self.enterContext(redirect_stdout(io.StringIO()))
        self.enterContext(patch.object(lab, "doctor", side_effect=self.doctor))
        self.launch = self.enterContext(patch.object(lab, "execute", side_effect=self.measure))
        self.enterContext(patch.object(hub, "verification_lease", side_effect=AssertionError))
        self.enterContext(patch.object(hub, "atomic_claim_git", side_effect=AssertionError))
        self.explicit_combine = lab.combine
        self.enterContext(patch.object(lab, "combine", side_effect=AssertionError))
        self.factor = {}
        self.targets = {}
        self.args = ["plan", "gdn", "--workspace", "v1"]
        self.run = self.runs / "formal"

    def doctor(self, **kwargs):
        return dict(
            node=node.identity(lab.NODE_CFG),
            extensions={},
            versions={},
            pin=catalog.read("baseline"),
            logical_to_physical={"0": "0", "1": "1"},
        )

    def measure(self, run, arm, plan, **kwargs):
        test_compact_verification.CompactVerification.measure(self, run, arm, plan, **kwargs)
        hub._write_atomic(run / f"{arm}.graph.json", test_profile_reuse.graph())

    def cli(self, *args):
        with patch.object(sys, "argv", ["lab.py", *args]), redirect_stdout(io.StringIO()) as out:
            lab.main()
        return json.loads(out.getvalue())

    def baseline(self, *args):
        return self.cli("baseline", *args)

    def _submit(self, name):
        target = self.targets.get(name, f"ops/{name}.py")
        flag = f"qwen35_{name}"
        hub.create_task(name, title=name, phase="decode", target=target)
        hub.claim_task(name, author=node.identity(self.node_cfg))
        engine = lab.ENGINE
        source = f"def dispatch({flag}, rows):\n    return 'new' if {flag} and rows == 1 else 'original'\n"
        run = self._make_dev_run(name, engine, flag, target, name, source, workload={"blocks": 1})
        plan = lab.read(run / "plan.json")
        config = engine / "vllm_ascend/ascend_config.py"
        if name == "gdn" and "# insert" in config.read_text():
            lines = config.read_text().splitlines()
            config.write_text("\n".join(lines[:-1]).replace("    # insert", lines[-1]) + "\n")
        if parent := lab.NODE_CFG.get("local_parent"):
            plan["environment"]["local_parent"] = parent
            plan["baseline"] = catalog.switches()
            hub._write_atomic(run / "plan.json", plan)
        sub = lab.submit_run(name, task_id=name, submission_id=name, pre_verify=True)
        lab.git(engine, "restore", "vllm_ascend")
        return sub

    def candidate(self, name="gdn", run="formal", *, promote=True, **options):
        sub = self._submit(name)
        lab.verify_submission(name, run_name=run, agent="verifier")
        folder = self.runs / run
        path = self.receipt(folder, sub, **options)
        lab.attest(folder, path)
        hub.add_review(
            name,
            review_id="boundary",
            verdict="approve",
            summary="fixed row guard",
            findings=["guard_sha256=" + digest(folder / "attribution.json")],
            reviewer=node.identity(self.node_cfg, agent="reviewer"),
        )
        if promote:
            hub.promote_submission(name)
        self.launch.reset_mock()

    @staticmethod
    def _observed_step():
        return dict(
            expected_layers=1,
            hits=1,
            fallback=0,
            op_rows=1,
            tokens=1,
            graph_key="decode-singleton",
            runtime_mode="FULL",
            unknown=0,
            layout={"dtype": "bfloat16", "shape": [1], "stride": [1]},
        )

    def receipt(self, run, sub, *, fallback_hits=0):
        flag = sub["flag"]
        (file,) = self._proofs(run, [flag])
        payload = lab.read(file)
        plan = lab.read(run / "plan.json")
        ref = json.loads((run / "R0.jsonl").read_text().splitlines()[0])
        tokens = [row["tokens"] for row in ref["requests"]]
        for rank, row in payload["ranks"].items():
            path = run / f"{flag}-original-{rank}.json"
            step = self._observed_step()
            doc = dict(
                rank=int(rank),
                physical_device=rank,
                run_id=run.name,
                submission_id=sub["submission_id"],
                manifest_sha256=payload["manifest_sha256"],
                flag=flag,
                result_sha256=digest(run / "result.json"),
                workload_sha256=hub.workload_sha256(plan),
                patch_sha256=digest(run / "candidate.patch"),
                model_config_sha256=plan["environment"]["model_files"]["config.json"],
                summary={k: v for k, v in row.items() if k not in ("file", "sha256")},
                B0=dict(totals=dict(expected=1, hits=0), steps=[dict(step, hits=0)]),
                B1=dict(totals=dict(expected=1, hits=1, fallback=0), steps=[step]),
                boundaries=[
                    dict(
                        step,
                        hits=fallback_hits,
                        fallback=1,
                        op_rows=2,
                        tokens=2,
                        graph_key="decode-next",
                        B1_vs_B0=0,
                        layout={"dtype": "bfloat16", "shape": [2], "stride": [1]},
                    )
                ],
                numerical=dict(
                    prompt_sha256=ref["prompt_sha256"],
                    l4_round=0,
                    requests_per_arm=1,
                    ordered_token_lists_sha256=hashlib.sha256(
                        json.dumps(tokens).encode()
                    ).hexdigest(),
                    change_numerical_passed=True,
                    formal_mismatches=0,
                    B0_vs_R0=0,
                    B1_vs_B0=0,
                    B1_vs_R0=0,
                ),
            )
            save(path, doc)
            row.update(file=path.name, sha256=digest(path))
        out = run / f"verified-{flag}.json"
        save(out, payload)
        return out

    def test_baseline_import_does_not_load_cli_hub_or_workspace(self):
        probe = """
import sys
import rsi_lab.lab.baseline
for module in ("lab", "hub", "rsi_lab.lab.workspace"):
    if module in sys.modules:
        print(module)
"""
        loaded = subprocess.check_output([sys.executable, "-B", "-c", probe], cwd=lab.ROOT)
        self.assertEqual(loaded, b"")

    def test_preview_reuses_single_proof_without_writes_locks_or_launch(self):
        self.candidate()
        before = lab.evidence_files(self.root)
        with patch.object(node, "acquire_devices", side_effect=AssertionError):
            report = self.baseline(*self.args)
        self.assertEqual(report["blockers"], [])
        self.assertEqual(report["reuse_run"], "formal")
        self.assertEqual(report["cost"]["engine_starts"], 0)
        self.assertTrue(report["approval_sha256"])
        self.assertEqual(before, lab.evidence_files(self.root))
        self.launch.assert_not_called()

    def test_explicit_manual_advance_preserves_existing_cli(self):
        self.candidate()
        result = self.cli("advance-baseline", "formal", "--workspace", "manual", "--confirm")
        self.assertEqual(result["enabled"], ["gdn"])
        self.launch.assert_not_called()

    def approve(self, args):
        report = self.baseline(*args)
        self.assertEqual(report["blockers"], [])
        return [*args, "--approve", report["approval_sha256"]]

    def test_two_versions_rollback_and_repeated_approval(self):
        self.candidate(promote=False)
        original = {p: lab.evidence_files(p) for p in (self.hub_root, self.registry)}
        apply = self.approve(self.args)
        with patch.object(hub, "promote_submission", wraps=hub.promote_submission) as promote:
            first = self.baseline(*apply)["current"]
            self.assertEqual(first, self.baseline(*apply)["current"])
            self.assertEqual(promote.call_count, 1)
        self.assertEqual(first["enabled"], ["gdn"])
        self.assertEqual(original, {p: lab.evidence_files(p) for p in original})
        self.base_commit = first["development"]
        with lab.local_parent("v1"):
            self.seed_engine = lab.ENGINE
            self.candidate(name="moe", run="second")
        self.assertTrue(
            lab.read(self.runs / "second/arms.json")["reference"]["additional_config"]["qwen35_gdn"]
        )
        second = self.baseline(*self.approve(["plan", "moe", "--workspace", "v2"]))["current"]
        self.assertEqual(second["enabled"], ["gdn", "moe"])
        self.assertEqual(self.baseline("status")["current"], second)
        with lab.local_parent("v2"):
            dispatch = runpy.run_path(str(lab.ENGINE / "vllm_ascend/ops/gdn.py"))["dispatch"]
            active = catalog.switches()["additional_config"]["qwen35_gdn"]
            self.assertEqual(
                [dispatch(active, rows) for rows in (1, 2, 8)], ["new", "original", "original"]
            )
        self.assertEqual(
            [r["id"] for r in self.cli("current", "inventory") if r["enabled"]], ["gdn", "moe"]
        )
        self.assertEqual(
            [r["id"] for r in self.cli("local", "v1", "inventory") if r["enabled"]], ["gdn"]
        )
        self.assertEqual(self.baseline(*self.approve(["rollback"]))["current"], first)
        self.assertEqual(self.baseline(*self.approve(["rollback"]))["current"]["workspace"], None)
        with self.assertRaisesRegex(ValueError, "审批"):
            self.baseline(*apply)
        self.assertEqual(original, {p: lab.evidence_files(p) for p in original})
        self.launch.assert_not_called()

    def test_new_flag_cannot_replace_an_enabled_selector_even_if_its_name_is_a_prefix(self):
        self.candidate()
        first = self.baseline(*self.approve(self.args))["current"]
        self.base_commit = first["development"]
        self.targets["gdn_v2"] = "ops/gdn.py"
        review = catalog.review

        def declare_overlap(engine, diagnosis, change, phase, **kwargs):
            change["review"] = "Same module, alternate path for row 1"
            return review(engine, diagnosis, change, phase, **kwargs)

        with lab.local_parent("v1"):
            self.seed_engine = lab.ENGINE
            with patch.object(catalog, "review", side_effect=declare_overlap):
                self.candidate("gdn_v2", "second")
        args = ["plan", "gdn_v2", "--workspace", "v2"]
        with patch.object(node, "acquire_devices", side_effect=AssertionError):
            report = self.baseline(*args)
            self.assertIsNone(report["approval_sha256"])
            self.assertIn("ops/gdn.py", str(report["blockers"]))
            self.assertFalse(report["candidates"][0]["reusable"])
            with self.assertRaisesRegex(ValueError, "审批"):
                self.baseline(*args, "--approve", "a" * 64)
            self.assertFalse((self.workspaces / "v2").exists())
            self.assertEqual(self.baseline("status")["current"], first)
        self.launch.assert_not_called()

    def test_inherited_selector_bytes_are_checked_in_the_new_tree_before_switch_and_use(self):
        self.candidate()
        first = self.baseline(*self.approve(self.args))["current"]
        self.base_commit = first["development"]
        with lab.local_parent("v1"):
            self.seed_engine = lab.ENGINE
            self.candidate("moe", "second")
        args = ["plan", "moe", "--workspace", "v2"]
        approved = self.approve(args)
        original = lab.advance_baseline
        engine = self.workspaces / "v2/engine"
        target = engine / "vllm_ascend/ops/gdn.py"
        source = (self.seed_engine / "vllm_ascend/ops/gdn.py").read_text()

        def replace_selector(*args, **kwargs):
            original(*args, **kwargs)
            lab.git(engine, "update-index", "--assume-unchanged", "vllm_ascend/ops/gdn.py")
            target.write_text(source.replace("qwen35_gdn", "qwen35_gdn_v2"))
            self.assertFalse(lab.git(engine, "status", "--porcelain").strip())

        with patch.object(lab, "advance_baseline", side_effect=replace_selector):
            with self.assertRaisesRegex(ValueError, "守卫.*ops/gdn.py"):
                self.baseline(*approved)
        self.assertEqual(self.baseline("status")["current"], first)
        target.write_text(source)
        self.assertEqual(self.baseline(*approved)["current"]["enabled"], ["gdn", "moe"])
        target.write_text(source.replace("rows == 1", "rows in (1, 8)"))
        with self.assertRaisesRegex(ValueError, "守卫.*ops/gdn.py"):
            self.cli("current", "inventory")
        self.assertEqual(self.baseline(*self.approve(["rollback"]))["current"], first)
        self.launch.assert_not_called()

    def test_invalid_scope_and_missing_combo_never_remeasure(self):
        self.candidate(fallback_hits=1)
        self.assertIn("回退", str(self.baseline(*self.args)["blockers"]))
        self.candidate(name="moe", run="second")
        self.assertIn(
            "组合", str(self.baseline("plan", "gdn", "moe", "--workspace", "both")["blockers"])
        )
        self.assertIsNone(self.baseline("status")["current"]["workspace"])
        self.launch.assert_not_called()

    def test_drift_missing_arm_and_stale_approval_preserve_original(self):
        self.candidate()
        approved = self.approve(self.args)
        source = lab.read(self.run / "plan.json")
        for mutate, expected in (
            (lambda p: p.pop("profile_runtime"), "profile_runtime"),
            (
                lambda p: p["environment"]["code"].update({"step_worker.py": "a" * 64}),
                "step_worker.py",
            ),
        ):
            plan = json.loads(json.dumps(source))
            mutate(plan)
            hub._write_atomic(self.run / "plan.json", plan)
            before = lab.evidence_files(self.root)
            self.assertIn(expected, str(self.baseline(*self.args)["candidates"][0]["differences"]))
            self.assertIsNone(self.baseline(*self.args)["approval_sha256"])
            with self.assertRaisesRegex(ValueError, "审批"):
                self.baseline(*approved)
            self.assertEqual(before, lab.evidence_files(self.root))
        hub._write_atomic(self.run / "plan.json", source)
        (self.run / "R0.graph.json").unlink()
        self.assertIn("R0.graph.json", str(self.baseline(*self.args)["blockers"]))
        self.launch.assert_not_called()

    def test_budget_wrong_parent_and_missing_rank_fail_closed(self):
        self.candidate()
        self.assertIn("预算", str(self.baseline(*self.args, "--profile", "pilot")["blockers"]))
        with self.assertRaisesRegex(ValueError, "审批"):
            self.baseline(
                *self.approve(self.args),
                "--profile",
                "pilot",
                "--max-starts",
                "1",
                "--max-card-minutes",
                "2",
            )
        latest = self.approve(self.args)
        (self.run / "qwen35_gdn-original-0.json").unlink()
        self.assertIsNone(self.baseline(*self.args)["approval_sha256"])
        with self.assertRaisesRegex(ValueError, "审批"):
            self.baseline(*latest)
        self.assertIsNone(self.baseline("status")["current"]["workspace"])
        self.launch.assert_not_called()

    def test_resume_diagnosis_keeps_private_hub_and_one_capture(self):
        self.node_cfg["locks_dir"] = str(self.root / ".locks")
        self.candidate()
        self.enterContext(patch.object(lab.analyst, "binary", return_value="fixture"))
        args = [*self.args, "--profile", "pilot", "--max-starts", "1", "--max-card-minutes", "2"]
        approved = self.approve(args)

        def capture(run, arm, plan):
            self.assertEqual(plan["environment"]["local_parent"], "v1")
            self.assertTrue(plan["baseline"]["additional_config"]["qwen35_gdn"])
            self.env = plan["environment"]
            test_profile_reuse.Reuse.execute(self, run, arm, plan)

        def diagnose(run, engine):
            self.assertEqual(hub.HUB, self.runs / ".local-hubs/v1" / self.env["commit"])
            hub._write_atomic(run / "diagnosis.json", {"target": "vllm_ascend/ops/gdn.py"})

        def discover(run, engine):
            self.assertEqual(hub.HUB, self.runs / ".local-hubs/v1" / self.env["commit"])
            save(run / "opportunities.json", {"run_id": run.name, "published": []})

        self.launch.side_effect = capture
        with patch.object(lab.analyst, "diagnose", side_effect=RuntimeError("interrupted")):
            with self.assertRaisesRegex(RuntimeError, "interrupted"):
                self.baseline(*approved)
        self.assertTrue((self.runs / "pilot/failures.jsonl").exists())
        self.assertFalse(node.inspect_locks(self.node_cfg["locks_dir"]))
        with (
            patch.object(lab.analyst, "diagnose", side_effect=diagnose) as d,
            patch.object(lab.analyst, "discover", side_effect=discover) as o,
        ):
            report = self.baseline(*approved)
            self.assertEqual(report["current"]["development"], self.env["commit"])
            self.assertEqual(report["profile"]["starts"], 0)
            self.baseline(*approved)
            self.assertEqual((self.launch.call_count, d.call_count, o.call_count), (1, 1, 1))
            (self.runs / "pilot/raw/anchors-1.json").write_text("{}")
            with self.assertRaises(ValueError):
                self.baseline(*approved)
        self.assertEqual(self.launch.call_count, 1)
        self.assertEqual(hub.HUB, self.hub_root)

    def test_new_counterexample_invalidates_independent_promotion(self):
        self.candidate()
        approved = self.approve(self.args)
        sub, _ = hub.load_submission("gdn")
        hub.add_note(
            "bad",
            kind="dead_end",
            title="wrong slot",
            body="state mismatch",
            task_id="gdn",
            run_id="edge",
            evidence_refs=["rank0", "patch_sha256=" + sub["patch_sha256"]],
        )
        hub.record_counterexample("gdn", "bad")
        self.assertIn("counterexample:bad", str(self.baseline(*self.args)["blockers"]))
        with self.assertRaisesRegex(ValueError, "审批"):
            self.baseline(*approved)
        self.assertIsNone(self.baseline("status")["current"]["workspace"])
        self.launch.assert_not_called()

    def test_interrupted_publication_reuses_version_and_registration(self):
        self.candidate(promote=False)
        approved = self.approve(self.args)
        original = hub._write_atomic

        def fail(path, payload):
            if path.name == ".current.json":
                raise OSError("interrupted")
            return original(path, payload)

        with patch.object(hub, "_write_atomic", side_effect=fail):
            with self.assertRaisesRegex(OSError, "interrupted"):
                self.baseline(*approved)
        self.assertIsNone(self.baseline("status")["current"]["workspace"])
        with (
            patch.object(hub, "promote_submission", side_effect=AssertionError),
            patch.object(lab, "advance_baseline", side_effect=AssertionError),
        ):
            self.assertEqual(self.baseline(*approved)["current"]["workspace"], "v1")
        self.launch.assert_not_called()

    def test_parent_mismatch_review_and_manual_rank_block_automatic_only(self):
        self._submit("gdn")
        lab.verify_submission("gdn", run_name="formal", agent="verifier")
        (proof,) = self._proofs(self.run, ["qwen35_gdn"])
        lab.attest(self.run, proof)
        hub.promote_submission("gdn")
        self.launch.reset_mock()
        report = self.baseline(*self.args)
        self.assertIn("JSON", str(report["blockers"]))
        self.assertIsNone(report["approval_sha256"])
        self.assertTrue(lab.advance_baseline(self.run, "manual", [], confirm=True))
        with lab.local_parent("manual"):
            self.assertFalse(hub.list_submissions())
        other = dict(catalog.read("baseline"), development="a" * 40)
        hub._write_atomic(catalog.REGISTRY / "baseline.json", other)
        with self.assertRaisesRegex(ValueError, "未匹配"):
            self.baseline(*self.args)
        self.launch.assert_not_called()

    def test_self_and_unreviewed_proofs_cannot_switch(self):
        self._submit("gdn")
        lab.verify_submission("gdn", run_name="own")
        sub, _ = hub.load_submission("gdn")
        lab.attest(self.runs / "own", self.receipt(self.runs / "own", sub))
        hub.promote_submission("gdn", allow_self=True)
        self.assertIn("独立", str(self.baseline(*self.args)["blockers"]))
        lab.verify_submission("gdn", run_name="formal", agent="verifier")
        lab.attest(self.run, self.receipt(self.run, sub))
        hub.promote_submission("gdn")
        self.launch.reset_mock()
        self.assertIn("独立审核", str(self.baseline(*self.args)["blockers"]))
        self.launch.assert_not_called()

    def test_complete_combination_requires_both_new_l4_proofs(self):
        config = self.seed_engine / "vllm_ascend/ascend_config.py"
        config.write_text(config.read_text() + "    # insert\n" + "    # padding\n" * 10)
        lab.git(self.seed_engine, "commit", "-qam", "separate edits")
        self.base_commit = lab.git(self.seed_engine, "rev-parse", "HEAD").decode().strip()
        pin = dict(catalog.read("baseline"), development=self.base_commit)
        hub._write_atomic(self.registry / "baseline.json", pin)
        self.candidate()
        self.candidate("moe", "second")
        ids = ["gdn", "moe"]
        self.explicit_combine(ids, "paired")
        self.launch.reset_mock()
        files = []
        for sid in ids:
            sub, _ = hub.load_submission(sid)
            file = self.receipt(self.runs / "paired", sub)
            hub.add_review(
                sid,
                review_id="together",
                verdict="approve",
                summary="both",
                findings=["guard_sha256=" + digest(file)],
                reviewer=node.identity(self.node_cfg, agent="reviewer"),
            )
            files.append(file.name)
        args = ["plan", *ids, "--workspace", "joined", "--run", "paired", "--evidence", *files]
        self.assertIsNone(self.baseline(*args[:-1])["approval_sha256"])
        result = self.baseline(*self.approve(args))
        self.assertEqual(result["current"]["enabled"], ids)
        self.launch.assert_not_called()

    def test_historical_runtime_absent_with_intact_manifest(self):
        def old_save(path, row):
            if path == self.run / "plan.json":
                row = {k: v for k, v in row.items() if k != "profile_runtime"}
            save(path, row)

        with patch.object(lab, "save", side_effect=old_save):
            self.candidate()
        lab.validate_result(self.run)
        report = self.baseline(*self.args)
        self.assertIsNone(report["approval_sha256"])
        self.assertEqual(list(report["candidates"][0]["differences"]), ["profile_runtime"])

    def test_historical_runner_drift_without_editing_the_measurement(self):
        original = lab.snapshot

        def old_snapshot(*args, **kwargs):
            env = original(*args, **kwargs)
            env["runner"] = env["code"]["worker.py"] = "a" * 64
            env["code"]["step_worker.py"] = "b" * 64
            return env

        with patch.object(lab, "snapshot", side_effect=old_snapshot):
            self.candidate()
        lab.validate_result(self.run)
        report = self.baseline(*self.args)
        self.assertIsNone(report["approval_sha256"])
        self.assertEqual(set(report["candidates"][0]["differences"]), {"runner", "capture_code"})

    def test_missing_historical_arm_with_valid_manifest_blocks(self):
        def old_measure(run, arm, plan, **kwargs):
            self.measure(run, arm, plan, **kwargs)
            if arm == "R1":
                (run / "R1.graph.json").unlink()

        self.launch.side_effect = old_measure
        self.candidate()
        lab.validate_result(self.run)
        report = self.baseline(*self.args)
        self.assertIsNone(report["approval_sha256"])
        self.assertIn("R1.graph.json", str(report["blockers"]))
        self.launch.assert_not_called()

    def test_inherited_veto_stops_use_and_leaves_rollback_available(self):
        self.candidate()
        current = self.baseline(*self.approve(self.args))["current"]
        source = self.workspaces / current["workspace"] / "baseline-source.json"
        original = lab.read(source)
        hub._write_atomic(source, dict(original, evidence={}))
        with self.assertRaisesRegex(ValueError, "来源"):
            self.cli("current", "inventory")
        hub._write_atomic(source, original)
        sub, _ = hub.load_submission("gdn")
        hub.add_note(
            "bad",
            kind="dead_end",
            title="wrong slot",
            body="state mismatch",
            task_id="gdn",
            run_id="edge",
            evidence_refs=["rank0", "patch_sha256=" + sub["patch_sha256"]],
        )
        hub.record_counterexample("gdn", "bad")
        with self.assertRaisesRegex(ValueError, "counterexample:bad"):
            self.cli("current", "inventory")
        self.assertIsNone(self.baseline(*self.approve(["rollback"]))["current"]["workspace"])
        self.launch.assert_not_called()

    def test_writer_conflict_and_failed_verification_leave_original_selected(self):
        self.candidate()
        approved = self.approve(self.args)
        fd = os.open(self.workspaces, os.O_RDONLY | os.O_DIRECTORY)
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            self.assertFalse(self.baseline(*self.args)["blockers"])
            with self.assertRaises(BlockingIOError):
                self.baseline(*approved)
        finally:
            os.close(fd)
        original = lab.advance_baseline

        def corrupt(*args, **kwargs):
            original(*args, **kwargs)
            (self.workspaces / "v1/engine/vllm_ascend/ops/gdn.py").write_text("broken")

        with patch.object(lab, "advance_baseline", side_effect=corrupt):
            with self.assertRaises(ValueError):
                self.baseline(*approved)
        self.assertIsNone(self.baseline("status")["current"]["workspace"])
        self.launch.assert_not_called()

    def test_expired_capture_budget_does_not_start_and_timeout_reaps_group(self):
        with (self.root / "log").open("w") as log:
            with self.assertRaises(TimeoutError):
                execution._launch(["no-such-program"], {}, log, time.monotonic() - 1)
            cmd = [sys.executable, "-c", "import time; time.sleep(30)"]
            with self.assertRaises(subprocess.TimeoutExpired):
                execution._launch(cmd, {}, log, time.monotonic() + 0.2)

    def _veto(self, *, comment=False):
        hub.add_review(
            "gdn",
            review_id="later",
            verdict="comment" if comment else "request_changes",
            correctness_risk="high",
            guard_check="pass" if comment else "fail",
            summary="unexpected branch",
            reviewer=node.identity(self.node_cfg, agent="other"),
        )

    def _profile(self):
        self.node_cfg["locks_dir"] = str(self.root / ".locks")
        self.enterContext(patch.object(lab.analyst, "binary", return_value="fixture"))
        self.candidate()
        return [*self.args, "--profile", "pilot", "--max-starts", "1", "--max-card-minutes", "1"]

    def _capture(self, run, arm, plan):
        self.env = plan["environment"]
        test_profile_reuse.Reuse.execute(self, run, arm, plan)

    def test_reject_unproven_guard_despite_valid_adjacent_boundary_and_review(self):
        make_run = self._make_dev_run

        def extra(*args, **kwargs):
            data = list(args)
            data[5] = data[5].replace("rows == 1", "rows in (1, 8)")
            return make_run(*data, **kwargs)

        with patch.object(self, "_make_dev_run", side_effect=extra):
            self.candidate()
        report = self.baseline(*self.args)
        self.assertIsNone(report["approval_sha256"])
        self.assertIn("守卫", str(report["blockers"]))
        self.launch.assert_not_called()

    def test_individually_consistent_ranks_require_equal_step_denominators(self):
        receipt = self.receipt

        def mismatch(run, sub):
            file = receipt(run, sub)
            result = lab.read(file)
            rank = result["ranks"]["1"]
            path = run / rank["file"]
            doc = lab.read(path)
            for arm in ["B0", "B1"]:
                doc[arm]["steps"][0]["expected_layers"] = doc[arm]["totals"]["expected"] = 2
            doc["B1"]["steps"][0]["hits"] = doc["B1"]["totals"]["hits"] = 2
            doc["boundaries"][0].update(expected_layers=2, fallback=2)
            doc["summary"].update(B1=2, expected=2)
            hub._write_atomic(path, doc)
            rank.update(B1=2, expected=2, sha256=digest(path))
            hub._write_atomic(file, result)
            return file

        with patch.object(self, "receipt", side_effect=mismatch):
            self.candidate()
        self.assertIn("两卡", str(self.baseline(*self.args)["blockers"]))
        self.launch.assert_not_called()

    def test_high_risk_comment_vetoes_guard(self):
        self.candidate()
        self._veto(comment=True)
        self.assertIn("守卫", str(self.baseline(*self.args)["blockers"]))

    def test_vetoed_ancestor_blocks_current_and_next_and_rollback_skips_it(self):
        self.candidate()
        first = self.baseline(*self.approve(self.args))["current"]
        self.base_commit = first["development"]
        with lab.local_parent("v1"):
            self.seed_engine = lab.ENGINE
            self.candidate("moe", "second")
        self.baseline(*self.approve(["plan", "moe", "--workspace", "v2"]))
        self._veto()
        with self.assertRaisesRegex(ValueError, "守卫"):
            self.cli("current", "inventory")
        report = self.baseline("plan", "other", "--workspace", "v3")
        self.assertIsNone(report["approval_sha256"])
        self.assertIn("守卫", str(report["blockers"]))
        rollback = self.baseline("rollback")
        self.assertIsNone(rollback["rollback"]["workspace"])
        restored = self.baseline("rollback", "--approve", rollback["approval_sha256"])
        self.assertIsNone(restored["current"]["workspace"])
        self.launch.assert_not_called()

    def test_approval_binds_workspace_and_lock_roots(self):
        approved = self.approve(self._profile())
        for name in ["workspaces_dir", "locks_dir"]:
            replacement = self.root / name
            with patch.dict(self.node_cfg, {name: str(replacement)}):
                with self.assertRaisesRegex(ValueError, "审批"):
                    self.baseline(*approved)
                self.assertFalse(replacement.exists())
        self.launch.assert_not_called()

    def test_incomplete_capture_preserves_previous_pointer_and_consumes_attempt(self):
        approved = self.approve(self._profile())
        self.launch.side_effect = RuntimeError("profile failed")
        with self.assertRaisesRegex(RuntimeError, "profile failed"):
            self.baseline(*approved)
        self.assertIsNone(self.baseline("status")["current"]["workspace"])
        with self.assertRaises(ValueError):
            self.baseline(*approved)
        self.assertEqual(self.launch.call_count, 1)

    def test_recover_raw_but_never_relaunch_on_resume_or_follow_shared_hub_links(self):
        approved = self.approve(self._profile())
        self.launch.side_effect = self._capture
        with patch.object(lab, "complete_profile", side_effect=RuntimeError("stop before align")):
            with self.assertRaisesRegex(RuntimeError, "stop before align"):
                self.baseline(*approved)
        self.assertIsNone(self.baseline("status")["current"]["workspace"])
        with patch.object(lab.analyst, "diagnose", side_effect=RuntimeError("stop diagnosis")):
            with self.assertRaisesRegex(RuntimeError, "stop diagnosis"):
                self.baseline(*approved)
        current = self.baseline("status")["current"]
        self.assertEqual(current["workspace"], "v1")
        private = self.runs / ".local-hubs" / "v1" / current["development"]
        private.parent.mkdir(parents=True, exist_ok=True)
        previous = private.with_name("saved-private")
        if private.exists():
            private.rename(previous)
        private.symlink_to(self.hub_root, target_is_directory=True)
        with patch.object(lab.analyst, "diagnose", side_effect=AssertionError):
            with self.assertRaisesRegex(ValueError, "链接"):
                self.baseline(*approved)
            private.unlink()
            private.mkdir()
            (private / "opportunities").symlink_to(self.hub_root, target_is_directory=True)
            with self.assertRaisesRegex(ValueError, "链接"):
                self.baseline(*approved)
            (private / "opportunities").unlink()
            private.rmdir()
            if previous.exists():
                previous.rename(private)
            (self.run / "qwen35_gdn-original-0.json").unlink()
            with self.assertRaises(ValueError):
                self.baseline(*approved)
        self.assertEqual(self.launch.call_count, 1)

    def test_profile_id_and_preparation_checked_before_locking(self):
        args = self._profile()
        with self.assertRaises(ValueError):
            self.baseline(*["A" * 65 if x == "pilot" else x for x in args])
        approved = self.approve(args)

        def delay(*args, **kwargs):
            self.assertFalse(node.inspect_locks(self.node_cfg["locks_dir"]))
            raise TimeoutError("slow preparation")

        with patch.object(lab, "start", side_effect=delay):
            with self.assertRaisesRegex(TimeoutError, "slow preparation"):
                self.baseline(*approved)
        self.assertEqual(lab.read(self.runs / "pilot/capture-cost.json")["card_minutes_upper"], 0)
        self.assertIsNone(self.baseline("status")["current"]["workspace"])
        self.launch.assert_not_called()

    def test_capture_resume_rechecks_late_veto_without_taking_devices(self):
        from rsi_lab.lab import baseline_capture

        approved = self.approve(self._profile())
        with patch.object(baseline_capture, "capture", side_effect=RuntimeError("stop")):
            with self.assertRaisesRegex(RuntimeError, "stop"):
                self.baseline(*approved)
        self._veto()
        with patch.object(node, "acquire_devices", side_effect=AssertionError):
            with self.assertRaisesRegex(ValueError, "审批"):
                self.baseline(*approved)
        self.assertIsNone(self.baseline("status")["current"]["workspace"])
        self.launch.assert_not_called()

    def test_recovery_rejects_changed_raw_before_alignment(self):
        approved = self.approve(self._profile())
        self.launch.side_effect = self._capture
        with patch.object(lab, "complete_profile", side_effect=RuntimeError("stop")):
            with self.assertRaisesRegex(RuntimeError, "stop"):
                self.baseline(*approved)
        (self.runs / "pilot/raw/anchors-1.json").write_text("{}")
        with patch.object(lab, "complete_profile", side_effect=AssertionError):
            with self.assertRaisesRegex(ValueError, "变化"):
                self.baseline(*approved)
        self.assertEqual(self.launch.call_count, 1)
        self.assertIsNone(self.baseline("status")["current"]["workspace"])
