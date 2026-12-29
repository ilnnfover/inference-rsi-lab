import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import lab
from rsi_lab import hub
from rsi_lab.agent import analyst, progress
from rsi_lab.core import node
from rsi_lab.core.evidence import digest, evidence_files, save, schedule
from tests.hub_fixture import private_profile_parent
from tests.scope_fixture import plan_for


class ReviewTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.runs = self.root / "runs"
        self.enterContext(patch.object(lab, "RUNS", self.runs))
        self.enterContext(patch.object(hub, "HUB", self.root / "hub"))
        self.enterContext(patch.object(analyst, "ROOT", self.root))
        self.enterContext(patch.dict(lab.NODE_CFG, node_id="dev", agent_id="one", hardware_tag="910B2"))
        self.run = self.campaign("first")
        self.model = self.enterContext(patch.object(analyst, "_invoke_msagent"))
        self.devices = self.enterContext(patch.object(node, "acquire_devices"))

    def tearDown(self):
        self.model.assert_not_called()
        self.devices.assert_not_called()

    def campaign(self, name, *, day=1, batch=1, history=False, plan=None):
        path = self.runs / name
        path.mkdir(parents=True)
        plan = plan or plan_for()
        plan.update(phase="prefill", batch=batch, input_len=32, output_len=1, decode_steps=None, primary="ttft_s")
        save(path / "plan.json", plan)
        save(path / "profile.command.json", {"start": f"2026-01-{day:02d}T00:00:00+00:00"})
        if history:
            save(path / "profile.json", {"raw": "raw"})
            analyst.prepare(path, self.root)
            analyst.prepare_discovery(path, self.root)
        save(path / "result.json", {"mode": "live", "verdict": "within_noise", "mismatches": []})
        save(path / "manifest.json", evidence_files(path))
        return path

    def cli(self, *args):
        with patch("sys.stdout", new_callable=io.StringIO) as out:
            lab._main(["learn", self.run.name, *args])
        return Path(out.getvalue().strip())

    def improvement(self):
        path = self.cli("--draft")
        draft = lab.read(path)
        draft["improvement"].update(type="tool", problem="阶段错配", condition="跨阶段发布",
                                    proposal="校验工作负载", validation="测试拒绝错配", stage="tested",
                                    change_ref="2bb9b25", test="test_workload_phase_checked_before_claim 通过")
        hub._write_atomic(path, draft)
        return path, draft

    def test_history_is_exact_and_does_not_filter_or_change_evidence(self):
        for i in range(3):
            hub.add_note(f"n{i}", title="old", kind="dead_end", phase="prefill", body="retry")
        self.run = self.campaign("history", history=True)
        before = evidence_files(self.run)
        hub.add_note("new", title="new", kind="dead_end", phase="prefill", body="later")
        dest = self.cli("--draft")
        draft = lab.read(dest)
        refs = draft["history_refs"]
        self.assertEqual({r["source"] for r in refs}, {"notes/n0", "notes/n1", "notes/n2"})
        self.assertTrue(all(len(r["prompts"]) == 2 for r in refs))
        refs[0].update(action="adopted", reason="same setup", outcome="supported")
        refs[1].update(action="modified", reason="only MoE", outcome="neutral")
        refs[2].update(action="retried", reason="new shape", outcome="misleading")
        hub._write_atomic(dest, draft)
        with self.assertRaisesRegex(ValueError, "条件变化"):
            self.cli("--save-review")
        refs[2]["changed"] = "M=32"
        hub._write_atomic(dest, draft)
        record = lab.read(self.cli("--save-review"))
        self.assertEqual(record["rsi"]["history_refs"], refs)
        self.assertNotIn("evidence_dir", json.dumps(record))
        self.assertEqual(before, evidence_files(self.run))
        self.assertFalse(hub.list_opportunities())
        refs[1]["source"] = "notes/new"
        hub._write_atomic(dest, draft)
        with self.assertRaisesRegex(ValueError, "来源"):
            self.cli("--save-review")

    def test_no_history_and_legacy(self):
        path = self.cli("--draft")
        self.assertEqual(lab.read(path)["history_refs"], [])
        with self.assertRaisesRegex(ValueError, "没有需要保存"):
            self.cli("--save-review")
        old = {"run": "first", "observations": [], "retry_when": "keep"}
        hub._write_atomic(path, old)
        self.assertEqual(lab.read(self.cli("--draft")), old)
        self.assertFalse(hub.HUB.exists())

    def test_failure_before_plan_stays_in_original_hub(self):
        self.run = self.runs / "early"
        engine = private_profile_parent(self)
        commit = lab.read(engine.parent / "baseline-source.json")["source"]["development"]
        private = self.runs / ".local-hubs" / "v1" / commit
        with lab.local_parent("v1"):
            with patch("sys.stdout", new_callable=io.StringIO), self.assertRaisesRegex(ValueError, "batch"):
                lab._main(["profile", "early", "--batch", "0"])
            self.assertFalse((self.run / "plan.json").exists())
            self.improvement()
            self.assertTrue(self.cli("--save-review").is_relative_to(private))
            status, = progress.next_runs(self.runs, "early", self.root / "locks", [])
            self.assertIn("local v1 learn early", status["command"])
        with self.assertRaisesRegex(ValueError, "父工作区"):
            self.cli("--save-review")
        (self.run / "scope.json").unlink()
        with self.assertRaisesRegex(ValueError, "无法确认"):
            self.cli("--save-review")
        self.assertFalse(hub.HUB.exists())

    def test_scope_checked_for_original_and_followup(self):
        other = self.runs / "private"
        with patch.dict(lab.NODE_CFG, local_parent="v1"):
            lab._create_run(other)
        path, draft = self.improvement()
        draft["improvement"]["followups"] = [{"run": "private", "outcome": "inconclusive"}]
        hub._write_atomic(path, draft)
        with self.assertRaisesRegex(ValueError, "复查必须"):
            self.cli("--save-review")
        save(self.run / "scope.json", {"local_parent": "v2"})
        with self.assertRaisesRegex(ValueError, "不一致"):
            self.cli("--save-review")
        self.assertFalse(hub.HUB.exists())

    def test_discovery_retry_keeps_draft_snapshot_even_when_source_disappears(self):
        hub.add_note("n", title="old", kind="dead_end", phase="prefill", body="original")
        (self.run / "manifest.json").unlink()
        (self.run / "result.json").unlink()
        save(self.run / "profile.json", {"raw": "raw"})
        analyst.prepare_discovery(self.run, self.root)
        path = self.cli("--draft")
        draft = lab.read(path)
        row, = draft["history_refs"]
        row.update(action="adopted", reason="original advice")
        hub._write_atomic(path, draft)
        snapshot, = row["prompts"]
        original = self.run / snapshot
        note = hub.HUB / "notes/n.json"
        hub._write_atomic(note, dict(lab.read(note), body="new advice"))
        analyst.prepare_discovery(self.run, self.root)
        self.assertNotEqual(progress.history_refs(self.run)["notes/n"], row["prompts"])
        saved = self.cli("--save-review")
        before = lab.read(saved)
        self.assertEqual(before["rsi"]["history_refs"][0]["prompts"], [snapshot])
        note.unlink()
        analyst.prepare_discovery(self.run, self.root)
        self.assertFalse(progress.history_refs(self.run))
        self.assertEqual(lab.read(self.cli("--save-review"))["evidence_refs"], before["evidence_refs"])
        with original.open("a") as out:
            out.write(" ")
        with self.assertRaisesRegex(ValueError, "已变化"):
            self.cli("--save-review")
        original.unlink()
        with self.assertRaisesRegex(ValueError, "缺失"):
            self.cli("--save-review")
        self.assertEqual(lab.read(saved)["rsi"], before["rsi"])

    def test_decision_without_result(self):
        hub.add_note("n", title="old", kind="dead_end", phase="prefill", body="retry")
        save(self.run / "profile.json", {"raw": "raw"})
        analyst.prepare(self.run, self.root)
        (self.run / "manifest.json").unlink()
        path = self.cli("--draft")
        draft = lab.read(path)
        draft["history_refs"][0].update(action="ignored", reason="different hardware", outcome="supported")
        hub._write_atomic(path, draft)
        saved = lab.read(self.cli("--save-review"))
        self.assertEqual(saved["rsi"]["history_refs"][0]["outcome"], "inconclusive")

    def test_pending_and_failure_evidence_from_draft_to_capabilities(self):
        hub.add_note("n", title="old", kind="dead_end", phase="prefill", body="retry")
        (self.run / "manifest.json").unlink()
        (self.run / "result.json").unlink()
        save(self.run / "profile.json", {"raw": "raw"})
        analyst.prepare(self.run, self.root)
        self.campaign("later", day=2)
        path, draft = self.improvement()
        draft["history_refs"][0].update(action="adopted", reason="matched")
        draft["improvement"]["followups"] = [
            {"run": "later", "condition": "跨阶段发布", "outcome": "effective", "observation": "已拦截"}
        ]
        draft["failure_evidence"] = "untrusted"
        hub._write_atomic(path, draft)
        change = self.run / "change.json"
        log = self.run / "failures.jsonl"
        hub._write_atomic(change, {"flag": "", "change": "", "test": "", "numerical_passed": None})
        log.write_text('{}\n')

        def check(evidence=None):
            saved = lab.read(self.cli("--save-review"))
            self.assertNotIn("private", json.dumps(saved))
            self.assertFalse(saved["rsi"]["improvement"]["followups"][0]["comparable"])
            if evidence:
                ref = saved["rsi"]["failure_evidence"]
                self.assertTrue(ref.startswith(f"runs/first/{evidence}#"))
                self.assertIn(ref, saved["evidence_refs"])
            else:
                self.assertNotIn("failure_evidence", saved["rsi"])

        check()
        hub._write_atomic(change, {"numerical_passed": False, "test": "  "})
        check()
        hub._write_atomic(change, {"numerical_passed": False, "test": "private mismatch"})
        check("change.json")
        change.unlink()
        with self.assertRaises(RuntimeError), lab.record_failure(self.run, "check"):
            raise RuntimeError("private failure")
        check("failures.jsonl")

    def test_review_rejects_change_that_differs_from_manifest(self):
        (self.run / "manifest.json").unlink()
        save(self.run / "change.json", {"numerical_passed": True, "test": "ok"})
        save(self.run / "manifest.json", evidence_files(self.run))
        self.improvement()
        hub._write_atomic(self.run / "change.json", {"numerical_passed": False, "test": "changed"})
        with self.assertRaisesRegex(ValueError, "已变化 change.json"):
            self.cli("--save-review")
        self.assertFalse(hub.HUB.exists())

    def test_review_does_not_modify_experiment_or_private_boundary(self):
        self.campaign("later", day=2)
        self.campaign("different", day=2, batch=2)
        before = evidence_files(self.run)
        path, draft = self.improvement()
        item = draft["improvement"]
        item["followups"] = [{"run": name, "condition": "跨阶段发布", "observation": "拦截阶段错配",
                              "outcome": "effective"} for name in ("later", "different", "missing")]
        hub._write_atomic(path, draft)
        note_path = self.cli("--save-review")
        rows = lab.read(note_path)["rsi"]["improvement"]["followups"]
        self.assertEqual([r["comparable"] for r in rows], [True, False, False])
        self.assertIsNone(rows[2]["evidence"])
        self.assertEqual(self.cli("--save-review"), note_path)
        self.assertEqual(len(hub.list_notes()), 1)
        self.assertEqual(before, evidence_files(self.run))
        self.assertEqual(len(schedule(2)), 12)
        self.assertEqual(len(schedule(5)), 24)
        with self.assertRaisesRegex(ValueError, "父工作区"):
            progress.save_review(self.run, node.identity(lab.NODE_CFG), "wrong")
        item["followups"][0]["run"] = "first"
        hub._write_atomic(path, draft)
        with self.assertRaisesRegex(ValueError, "不同"):
            self.cli("--save-review")

    def followups(self, *names):
        path, draft = self.improvement()
        item = draft["improvement"]
        item["followups"] = [dict(run=name, condition=item["condition"], outcome="effective",
                                  observation="已复查") for name in names]
        hub._write_atomic(path, draft)
        return lab.read(self.cli("--save-review"))["rsi"]["improvement"]["followups"]

    def test_followups_compare_full_measured_conditions(self):
        same = plan_for(agent="different")
        same["environment"]["source"] = "/new/workspace"
        same["engine"]["model"] = "/new/mount"
        same["submission_patch_sha256"] = "b" * 64
        parent = plan_for()
        parent["environment"]["runtime"]["pin"] = {"version": "v2"}
        legacy = plan_for()
        legacy["environment"]["runtime"].pop("logical_to_physical")
        cases = dict(same=same, swapped=plan_for(("0", "5")), reversed=plan_for(("4", "3")),
                     node=plan_for(node="node-b"), parent=parent, legacy=legacy,
                     config=dict(plan_for(), baseline=dict(env={}, additional_config={})),
                     rounds=dict(plan_for(), rounds=5), blocks=dict(plan_for(), blocks=3),
                     noise=dict(plan_for(), noise_floor=0.02), protocol=dict(plan_for(), protocol="switch"))
        for name, plan in cases.items():
            self.campaign(name, day=2, plan=plan)
        self.campaign("early")
        pending = self.campaign("pending", day=2)
        (pending / "manifest.json").unlink()
        rows = self.followups(*cases, "early", "pending")
        self.assertEqual([row["run"] for row in rows if row["comparable"]], ["same"])
        self.assertEqual(len(rows), len(cases) + 2)
        self.assertNotIn("/new/", json.dumps(rows))
        self.run = self.campaign("old", plan=legacy)
        rows = self.followups("same", "legacy")
        self.assertTrue(all(not row["comparable"] and row["evidence"] for row in rows))

    def test_development_without_protocol_still_compares_measurement_settings(self):
        plan = plan_for()
        plan.pop("protocol")
        self.run = self.campaign("dev", plan=plan)
        self.campaign("same", day=2, plan=plan)
        self.campaign("more", day=2, plan=dict(plan, rounds=5))
        rows = self.followups("same", "more")
        self.assertEqual([row["comparable"] for row in rows], [True, False])

    def test_conflicting_and_tampered_followups_do_not_overwrite_review(self):
        self.campaign("valid", day=2)
        self.followups("valid")
        note = self.cli("--save-review")
        before = note.read_bytes()
        conflict = plan_for()
        conflict["node"]["node_id"] = "other"
        self.campaign("conflict", day=2, plan=conflict)
        with self.assertRaisesRegex(ValueError, "冲突"):
            self.followups("valid", "conflict")
        damaged = self.campaign("damaged", day=2)
        (damaged / "plan.json").write_text((self.run / "plan.json").read_text() + " ")
        with self.assertRaisesRegex(ValueError, "已变化"):
            self.followups("valid", "damaged")
        self.assertEqual(note.read_bytes(), before)

    def test_untrusted_fields_and_tampered_results(self):
        path, draft = self.improvement()
        draft["improvement"]["stage"] = "effective"
        hub._write_atomic(path, draft)
        with self.assertRaisesRegex(ValueError, "阶段"):
            self.cli("--save-review")
        draft["improvement"]["stage"] = "tested"
        draft["improvement"]["followups"] = [{"run": "../escape", "outcome": "effective"}]
        hub._write_atomic(path, draft)
        with self.assertRaisesRegex(ValueError, "编号"):
            self.cli("--save-review")
        draft["improvement"]["followups"] = []
        draft["improvement"]["acceptance_passed"] = True
        draft["improvement"]["numerical_passed"] = True
        hub._write_atomic(path, draft)
        saved = lab.read(self.cli("--save-review"))
        self.assertNotIn("acceptance_passed", json.dumps(saved))
        self.assertNotIn("numerical_passed", json.dumps(saved))
        hub._write_atomic(self.run / "result.json", {"verdict": "verified_faster"})
        with self.assertRaisesRegex(ValueError, "已变化"):
            self.cli("--save-review")

    def failed_attempt(self, name, *, task=None, candidate=None, action="ignored", batch=1,
                       parent=None, policy="a", source="notes/warning", plan=None):
        run = self.campaign(name, batch=batch, plan=plan)
        plan = lab.read(run / "plan.json")
        plan["task_id"] = task or name
        if parent:
            plan["environment"]["local_parent"] = parent
        hub._write_atomic(run / "plan.json", plan)
        stage = self.runs / ".coding" / name / "code"
        stage.mkdir(parents=True)
        refs = [dict(source=source, excerpt="check")]
        (stage / "prompt.md").write_text(json.dumps(refs))
        (stage / "answer.txt").write_text("result")
        save(stage / "history_refs.json", refs)
        decision = dict(source=source, action=action, reason="shape", changed="batch" if action == "retried" else "")
        save(stage / "reply.json", dict(answer="result", decisions=[decision]))
        item = dict(schema_version=1, run=name, stage="code", identity=node.identity(lab.NODE_CFG),
                    completed_at="2026-01-01T01:00:00+00:00", plan_sha256=digest(run / "plan.json"),
                    policy_sha256=policy * 64, candidate_sources=[source], files=evidence_files(stage))
        save(stage / "record.json", dict(item, binding_sha256=hub.canonical_sha256(item)))
        save(run / "change.json", dict(agent_record_sha256=digest(stage / "record.json")))
        (run / "candidate.patch").write_text(candidate or name)
        hub._write_atomic(run / "result.json", dict(mode="live", verdict="reject_tokens", mismatches=["x"]))
        (run / "manifest.json").unlink()
        save(run / "manifest.json", evidence_files(run))
        return run

    def test_single_proposal_review_and_followup_keep_manual_edits(self):
        other = self.failed_attempt("other")
        self.assertFalse(lab.read(progress.draft_lesson(other))["improvement"]["stage"])
        self.run = self.failed_attempt("next")
        before = evidence_files(self.run)
        path = self.cli("--draft")
        draft = lab.read(path)
        item = draft["improvement"]
        self.assertEqual(item["stage"], "proposed")
        self.assertIn("prefill，batch=1，主指标 ttft_s", item["condition"])
        self.assertIn("notes/warning", json.dumps(item))
        self.assertIn("a" * 64, json.dumps(item))
        self.assertFalse(hub.HUB.exists())
        self.campaign("later", day=2)
        item.update(stage="tested", change_ref="v2", test="replayed", proposal="edited")
        item["followups"].append(dict(run="later", condition=item["condition"], outcome="effective"))
        hub._write_atomic(path, draft)
        self.assertEqual(lab.read(self.cli("--draft")), draft)
        review = lab.read(self.cli("--save-review"))["rsi"]["improvement"]
        self.assertTrue(review["followups"][0]["comparable"])
        self.assertEqual(review["proposal"], "edited")
        self.assertEqual(before, evidence_files(self.run))
        for stage in ("failed", "withdrawn"):
            item["stage"] = stage
            hub._write_atomic(path, draft)
            self.assertFalse(lab.read(progress.draft_lesson(self.failed_attempt(stage)))["improvement"]["stage"])

    def test_proposals_and_previous_keys_are_isolated_by_physical_group(self):
        self.run = self.failed_attempt("first-a")
        legacy = plan_for()
        legacy["environment"]["runtime"].pop("logical_to_physical")
        self.failed_attempt("old", plan=legacy)
        self.failed_attempt("other-node", plan=plan_for(node="node-b"))
        self.failed_attempt("other-order", plan=plan_for(("4", "3")))
        self.failed_attempt("first-b", plan=plan_for(("0", "5")))
        self.assertFalse(lab.read(self.cli("--draft"))["improvement"]["stage"])
        self.run = self.failed_attempt("second-old", plan=legacy)
        self.assertFalse(lab.read(self.cli("--draft"))["improvement"]["stage"])
        keys = set()
        for group, cards in (("a", ("3", "4")), ("b", ("0", "5"))):
            self.run = self.failed_attempt(f"second-{group}", plan=plan_for(cards, agent="new"))
            draft = lab.read(self.cli("--draft"))
            self.assertEqual({row["run"] for row in draft["proposal_evidence"]},
                             {f"first-{group}", f"second-{group}"})
            keys.add(draft["proposal_key"])
            self.run = self.failed_attempt(f"third-{group}", plan=plan_for(cards))
            self.assertFalse(lab.read(self.cli("--draft"))["improvement"]["stage"])
        self.assertEqual(len(keys), 2)

    def test_pre_scope_withdrawal_remains_local_to_its_measured_group(self):
        self.failed_attempt("prior")
        self.run = self.failed_attempt("original")
        path = self.cli("--draft")
        draft = lab.read(path)
        # Frozen key from 56ea45d for these two failed attempts.
        draft["proposal_key"] = "bb76247569a0805f4bfd849bc90ee5e89c6e501dd1c77ffb862d3c29923c6577"
        draft["improvement"].update(stage="withdrawn", proposal="manual")
        hub._write_atomic(path, draft)
        self.run = self.failed_attempt("later")
        self.assertFalse(lab.read(self.cli("--draft"))["improvement"]["stage"])
        self.failed_attempt("first-b", plan=plan_for(("0", "5")))
        self.run = self.failed_attempt("second-b", plan=plan_for(("0", "5")))
        self.assertEqual(lab.read(self.cli("--draft"))["improvement"]["stage"], "proposed")
        self.assertEqual(lab.read(path), draft)

    def test_malformed_proposal_key_does_not_supply_a_second_failure(self):
        self.run = self.failed_attempt("current")
        path = self.cli("--draft")
        self.failed_attempt("broken")
        for key in (["invalid"], {}, "bad-digest"):
            hub._write_atomic(path.parent / "broken.json", {"proposal_key": key})
            self.assertFalse(lab.read(self.cli("--draft"))["improvement"]["stage"])
        self.failed_attempt("valid")
        self.assertEqual(lab.read(self.cli("--draft"))["improvement"]["stage"], "proposed")

    def test_proposal_requires_independent_comparable_attempts(self):
        self.run = self.failed_attempt("current")
        for case, fields in [
            ("copy", {"task": "current"}), ("repeat", {"candidate": "current"}),
            ("retry", {"action": "retried"}), ("batch", {"batch": 2}), ("private", {"parent": "v2"}),
            ("version", {"policy": "b"}), ("different", {"source": "notes/other"}),
        ]:
            self.failed_attempt(case, **fields)
        damaged = self.failed_attempt("damaged")
        (damaged / "change.json").write_text("{}")
        path = self.cli("--draft")
        self.assertFalse(lab.read(path)["improvement"]["stage"])
        self.failed_attempt("valid")
        self.assertEqual(lab.read(self.cli("--draft"))["improvement"]["stage"], "proposed")

    def test_failure_draft_isolated_and_interrupted_write_preserves_edits(self):
        self.run = self.failed_attempt("original")
        path = self.cli("--draft")
        self.failed_attempt("private", parent="other")
        self.failed_attempt("broken")
        (path.parent / "broken.json").write_text("{")
        private = path.parent / "private.json"
        private.write_text("{}")
        with self.assertRaisesRegex(ValueError, "父工作区"):
            progress.draft_lesson(self.runs / "private")
        self.failed_attempt("independent")
        edited = dict(lab.read(path), cause="manual")
        hub._write_atomic(path, edited)
        with patch.object(Path, "replace", side_effect=OSError("interrupted")), self.assertRaises(OSError):
            self.cli("--draft")
        self.assertEqual(lab.read(path), edited)
        with patch.object(progress, "_read", wraps=progress._read) as reader:
            result = lab.read(self.cli("--draft"))
            self.assertNotIn(private, [call.args[0] for call in reader.call_args_list])
        self.assertEqual(result["cause"], "manual")
        self.assertEqual(result["improvement"]["stage"], "proposed")
