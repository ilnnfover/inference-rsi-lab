"""Exercise local learning against synthetic #142 and D8 snapshots, with no model or cards."""

import io
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import lab
from rsi_lab import hub
from rsi_lab.agent import experience, history
from rsi_lab.core import experiment_scope
from rsi_lab.core.evidence import digest, evidence_files, save
from tests.scope_fixture import plan_for

FLAG = "VLLM_HUST_GDN_DECODE_PREPROCESS"


class LessonScope(unittest.TestCase):
    def setUp(self):
        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.run = root / "runs/d4"
        self.run.mkdir(parents=True)
        self.base = root / "hub"
        self.enterContext(patch.object(lab, "RUNS", self.run.parent))
        self.enterContext(patch.object(hub, "HUB", self.base))
        self.plan = dict(plan_for(), batch=32, input_len=1024, output_len=128)
        save(self.run / "plan.json", self.plan)
        save(self.run / "diagnosis.json", dict(hypothesis="减少预处理访存", target="/private/gdn.py"))
        self.result = dict(mode="live", verdict="within_noise", mismatches=[],
                           noise={"tpot_s": .04}, gains={"tpot_s": .02})

    def measure(self, receipt=None):
        save(self.run / "review.json", dict(flag=FLAG, method="GDN", target="ops/gdn.py"))
        save(self.run / "change.json", dict(flag=FLAG, numerical_passed=True, agent_record_sha256=receipt))
        save(self.run / "arms.json", dict(B1=dict(env={FLAG: "1"}, additional_config={})))
        save(self.run / "profile.json", dict(raw="/private/trace", ranks={"0": {"top": [{"op_type": "GDN"}]}}))
        (self.run / "candidate.patch").write_text("synthetic")
        save(self.run / "result.json", self.result)
        save(self.run / "manifest.json", evidence_files(self.run))

    def draft(self):
        with patch("sys.stdout", new_callable=io.StringIO) as out:
            lab._main(["learn", self.run.name, "--draft"])
        return Path(out.getvalue().strip())

    def test_facts_are_scoped_to_this_measurement_and_do_not_claim_hits(self):
        self.measure()
        before = evidence_files(self.run)
        experience.remember(self.run, result=self.result)
        (_, row), = experience.observations(self.base, "decode")
        path = self.draft()
        draft = lab.read(path)
        self.assertEqual(before, evidence_files(self.run))
        for data in (row, draft):
            facts = data["fact_vs_hypothesis"]
            self.assertEqual(facts["measurement"], "within_noise")
            self.assertTrue(facts["numerical_passed"])
            self.assertIs(facts["enabled"], True)
            self.assertIsNone(facts["hit"])
            self.assertIn("另采", facts["profile"])
            self.assertEqual(facts["hypothesis"], "减少预处理访存")
            self.assertIn("命中", str(data["invalidated_when"]))
            self.assertIn("噪声", str(data["invalidated_when"]))
            self.assertIn(digest(self.run / "manifest.json"), str(data))
            self.assertNotIn("/private", str(data))
            self.assertNotIn(str(self.run), str(data))
            for field, changes in [
                ("workload", dict(batch=8, input_len=4115, output_len=64)),
                ("physical", dict(environment=plan_for(("0", "5"))["environment"])),
                ("baseline", dict(baseline=dict(env={}, additional_config={"fusion": True}))),
            ]:
                now = experiment_scope.scope(dict(self.plan, **changes))
                diff = experiment_scope.compare(now, data["applies_when"])
                self.assertEqual(diff["differences"], [field])
        draft["invalidated_when"] = ["人工补充"]
        hub._write_atomic(path, draft)
        self.assertEqual(lab.read(self.draft()), draft)
        self.assertFalse(self.base.exists())
        record, = (self.run.parent / ".experience").glob("*.json")
        hub._write_atomic(record, dict(lab.read(record), applies_when={}))
        self.assertFalse(list(experience.observations(self.base, "decode")))

    def test_only_bound_selection_and_both_ranks_can_support_more_detail(self):
        folder = self.run.parent / ".coding" / self.run.name / "code"
        folder.mkdir(parents=True)
        (folder / "prompt.md").write_text("[]")
        (folder / "answer.txt").write_text("ok")
        save(folder / "history_refs.json", [])
        save(folder / "reply.json", dict(answer="ok", decisions=[]))
        receipt = dict(schema_version=1, run=self.run.name, stage="code", files=evidence_files(folder),
                       completed_at="2026-01-01T01:00:00+00:00", plan_sha256=digest(self.run / "plan.json"),
                       selection=dict(flag=FLAG, bottleneck="启动开销", retry_when="检查并行布局"))
        save(folder / "record.json", dict(receipt, binding_sha256=hub.canonical_sha256(receipt)))
        record_sha = digest(folder / "record.json")
        self.measure(record_sha)
        ranks = {k: dict(shape=[32], expected=8, B0=0, B1=8, fallback=0, duration_us=1,
                         file=f"{k}.csv", sha256="a" * 64) for k in ("0", "1")}
        l4 = dict(manifest_sha256=digest(self.run / "manifest.json"),
                  numerical_passed=True, flag=FLAG, ranks=ranks)
        save(self.run / "attribution.json", dict(verdict="within_noise", evidence=l4))
        draft = lab.read(self.draft())
        self.assertIs(draft["fact_vs_hypothesis"]["hit"], True)
        self.assertEqual(draft["fact_vs_hypothesis"]["hypothesis"], "启动开销")
        self.assertIn("检查并行布局", str(draft["invalidated_when"]))
        self.assertIn(record_sha, draft["source_sha256"].values())
        self.assertIn(digest(self.run / "attribution.json"), draft["source_sha256"].values())
        ranks["1"]["B1"] = 0
        hub._write_atomic(self.run / "attribution.json", dict(verdict="within_noise", evidence=l4))
        with self.assertRaisesRegex(ValueError, "归因"):
            self.draft()

    def test_symlinked_diagnosis_cannot_cross_parent_boundary(self):
        source = self.run.parent / "private.json"
        (self.run / "diagnosis.json").rename(source)
        (self.run / "diagnosis.json").symlink_to(source)
        with self.assertRaisesRegex(ValueError, "符号链接"):
            self.draft()

    def test_recalled_lesson_distinguishes_old_gain_from_current_conditions(self):
        self.measure()
        experience.remember(self.run, result=self.result)
        now = dict(plan_for(("0", "5")), batch=8, input_len=4115, output_len=64,
                   flag=FLAG, baseline=dict(env={}, additional_config={"fusion": True}))
        ref, = history.references(now, {}, self.base, self.base / "rules")
        self.assertTrue(ref["source"].startswith("experience/"))
        self.assertLessEqual(len(ref["excerpt"]), history.LIMIT)
        for part in ("异工况", "3/4", "physical", "workload", "baseline", "batch=32", "within_noise"):
            self.assertIn(part, ref["excerpt"])
        self.assertNotIn("/private", ref["excerpt"])
        self.assertNotIn("增量", ref["excerpt"])

    def test_only_hypothesis_has_no_performance_or_hit_and_no_raw_trace(self):
        hub._write_atomic(self.run / "diagnosis.json", {"hypothesis": "trace /private/log tokens=[12345]"})
        path = self.draft()
        facts = lab.read(path)["fact_vs_hypothesis"]
        self.assertIsNone(facts["hit"])
        self.assertIsNone(facts["measurement"])
        self.assertNotIn("12345", path.read_text())
        self.assertIn(digest(self.run / "diagnosis.json"), path.read_text())

    def test_private_parent_without_coding_and_tampered_original(self):
        private = dict(self.plan, environment=dict(self.plan["environment"], local_parent="p1"))
        hub._write_atomic(self.run / "plan.json", private)
        self.measure()
        with self.assertRaisesRegex(ValueError, "父工作区"):
            self.draft()
        with patch.dict(lab.NODE_CFG, local_parent="p1"):
            path = self.draft()
            original = path.read_bytes()
            hub._write_atomic(self.run / "result.json", dict(self.result, verdict="review_signal"))
            with self.assertRaises(ValueError):
                self.draft()
            self.assertEqual(path.read_bytes(), original)

    def test_quick_and_pipeline_cases_use_actual_scopes(self):
        trial = self.run.parent / "trial"
        trial.mkdir()
        case = dict(requests=2, planned=2, mismatches=[], gain_vs_R0=.1)
        actual = dict(self.plan, batch=8)
        save(trial / "plan.json", actual)
        save(trial / "quick.json", case)
        (trial / "candidate.patch").write_text("trial")
        experience.remember(self.run, quick=(trial, case))
        candidate = dict(cases=[case, case], patch_sha256="b"*64, recommendation="defer")
        report = dict(workloads=[dict(self.plan, batch=b) for b in (4, 16)], candidates=[candidate])
        (trial / "candidate-0").mkdir()
        compact = dict(actual, engine=dict(actual["engine"], enforce_eager=True))
        save(trial / "candidate-0" / "plan.json", compact)
        save(trial / "manifest.json", evidence_files(trial))
        experience.remember(self.run, pipeline=(trial, report, candidate))
        rows = [row for _, row in experience.observations(self.base, "decode")]
        self.assertCountEqual([row["workload"]["batch"] for row in rows], [4, 8, 16])
        for row in rows:
            self.assertEqual(row["applies_when"]["workload"], hub.canonical_sha256(row["workload"]))
            expected = actual if row["workload"]["batch"] == 8 else compact
            self.assertEqual(row["applies_when"]["graph"], experiment_scope.scope(expected)["graph"])
            self.assertIsNone(row["fact_vs_hypothesis"]["measurement"])
            self.assertIsNone(row["fact_vs_hypothesis"]["hit"])

    def test_pipeline_private_candidate_cannot_be_recorded_as_shared(self):
        trial = self.run.parent / "trial"
        (trial / "candidate-0").mkdir(parents=True)
        private = dict(self.plan, environment=dict(self.plan["environment"], local_parent="private"))
        save(trial / "candidate-0" / "plan.json", private)
        save(trial / "manifest.json", evidence_files(trial))
        case = dict(requests=2, planned=2, mismatches=[], gain_vs_R0=.1)
        candidate = dict(cases=[case], patch_sha256="b"*64, recommendation="defer")
        report = dict(workloads=[self.plan], candidates=[candidate])
        experience.remember(self.run, pipeline=(trial, report, candidate))
        self.assertFalse(list(experience.observations(self.base, "decode")))
