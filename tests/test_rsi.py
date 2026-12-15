import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import analyst
import hub
import lab
import node
import progress
from evidence import evidence_files, save, schedule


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

    def campaign(self, name, *, day=1, batch=1, history=False):
        path = self.runs / name
        path.mkdir(parents=True)
        save(path / "plan.json", {
            "mode": "live", "node": node.identity(lab.NODE_CFG), "phase": "prefill",
            "batch": batch, "input_len": 32, "output_len": 1, "rounds": 3, "blocks": 2,
            "noise_floor": 0.01, "primary": "ttft_s", "engine": {"tensor_parallel_size": 2},
            "environment": {"commit": "engine", "host_commit": "host", "model_files": {"config": "sha"},
                            "runtime": {"versions": {"torch": "v1"}}},
        })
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
        private = self.runs / ".local-hubs" / "v1" / "commit"
        with patch.dict(lab.NODE_CFG, local_parent="v1"), patch.object(hub, "HUB", private):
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
            profile, = hub.agent_capability_profiles(agent="one")["profiles"]
            stats = profile["self_improvement"]
            self.assertEqual(stats["history_by_source"]["notes/n"]["outcomes"], {"pending": 1})
            self.assertEqual(stats["improvements_effective"], int(bool(evidence)))
            self.assertEqual(stats["pending_validation"], int(not evidence))
            self.assertNotIn("private", json.dumps(saved))
            if evidence:
                ref = saved["rsi"]["failure_evidence"]
                self.assertTrue(ref.startswith(f"runs/first/{evidence}#"))
                self.assertIn(ref, saved["evidence_refs"])
            else:
                self.assertNotIn("failure_evidence", saved["rsi"])
                self.assertEqual(stats["followup_counts"], {"unknown": 1})

        check()
        hub._write_atomic(change, {"numerical_passed": False, "test": "  "})
        check()
        hub._write_atomic(change, {"numerical_passed": False, "test": "private mismatch"})
        check("change.json")
        change.unlink()
        with self.assertRaises(RuntimeError), lab.record_failure(self.run, "check"):
            raise RuntimeError("private failure")
        check("failures.jsonl")

    def test_review_owner_survives_optional_metadata_change(self):
        self.improvement()
        first = self.cli("--save-review")
        before = lab.read(first)["author"]
        with patch.dict(lab.NODE_CFG, reasoning_effort="max"):
            self.assertEqual(self.cli("--save-review"), first)
            self.assertEqual(lab.read(first)["author"], before)
        with patch.dict(lab.NODE_CFG, agent_id="someone-else"), self.assertRaises(ValueError):
            self.cli("--save-review")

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
