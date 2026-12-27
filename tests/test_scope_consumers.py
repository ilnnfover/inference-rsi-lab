"""Offline Hub writer, history and budget previews on the same synthetic records."""

import json
import shutil
from unittest.mock import patch

import lab
from rsi_lab import hub
from rsi_lab.agent import experience, history
from rsi_lab.core.evidence import digest, save
from tests.multiagent_fixture import MultiAgentFixture
from tests.scope_fixture import plan_for
from tools import pipeline


class VerificationScope(MultiAgentFixture):
    def setUp(self):
        super().setUp()
        self._use_local_lab()
        self.sub = self._candidate("gdn", workload={"blocks": 1})
        self.first = self.noise("independent")

    def noise(self, name, *, own=False, cards=("3", "4"), changed=False):
        sub = self.sub
        plan = plan_for(cards, node=sub["author"]["node_id"],
                        agent=sub["author"]["agent_id"] if own else "peer")
        plan.update(hub.confirmation(sub["workload"]), verification_of="gdn",
                    task_id="gdn", submission_patch_sha256=sub["patch_sha256"])
        plan["environment"].update(commit=sub["base_commit"], host_commit=sub["host_commit"])
        if changed:
            plan["baseline"]["env"]["VLLM_HUST_SWITCH"] = "0"
        run = self.runs / name
        run.mkdir()
        result = dict(verdict="within_noise", mismatches=[], gains={"tpot_s": .001},
                      block_gains=[.001, .001], baseline_check={"verdict": "within_noise"})
        save(run / "plan.json", plan)
        save(run / "result.json", result)
        save(run / "review.json", dict(flag=sub["flag"], target=sub["target"]))
        shutil.copyfile(self.hub_root / "submissions/gdn/candidate.patch", run / "candidate.patch")
        files = lab.evidence_files(run)
        save(run / "manifest.json", files)
        files["manifest.json"] = digest(run / "manifest.json")
        experience.remember(run, result=result)
        return hub.record_verification(
            sub, verify_id=name, run_id=name, verifier=plan["node"], plan=plan, result=result,
            manifest_sha256=files["manifest.json"], result_sha256=files["result.json"],
            evidence_digests=dict(files=files, arm_jsonl={"R0.jsonl": "a" * 64}))

    def budget(self, expected):
        plan = pipeline.confirmation_plan("gdn", None, "0,1")
        self.assertEqual((plan["stage"], plan["planned_starts"]), (expected, 0))
        actions = hub.board()["submission_actions"]
        self.assertEqual((actions[0]["stage"], actions[0]["planned_starts"]), (expected, 0))
        row, = hub.compare_task("gdn")["leaderboard"]
        self.assertEqual((row["stage"], row["gain_samples"]), (expected, 1))

    def both_groups(self):
        for name, cards, other in (("independent", "3/4", "0/5"), ("self", "0/5", "3/4")):
            plan = lab.read(self.runs / name / "plan.json")
            refs = history.references(plan, {}, self.hub_root, self.root / "rules", limit=100)
            self.assertEqual(len(refs), 2)
            first, second = refs
            self.assertIn("独立正式复验", first["excerpt"])
            self.assertIn("自验", second["excerpt"])
            by_run = {r["source"].split("__")[-1]: r["excerpt"] for r in refs}
            self.assertIn(f"同工况 {cards}", by_run[name])
            different = by_run["self" if name == "independent" else "independent"]
            self.assertIn(f"异工况 {other}", different)
            self.assertIn("physical", different)
            short = history.references(plan, {}, self.hub_root, self.root / "rules", limit=1)
            self.assertEqual(short, [first])
            self.assertTrue(all(len(r["excerpt"]) <= history.LIMIT for r in refs))

    def test_cross_group_keeps_both_observations_and_defers(self):
        self.noise("self", own=True, cards=("0", "5"))
        self.budget("retest")
        self.both_groups()

    def test_local_copy_before_a_remote_verification_does_not_duplicate_it(self):
        self.noise("self", own=True, cards=("0", "5"))
        earlier = self.root / "early" / "hub"
        shutil.copytree(self.runs / ".experience", earlier.parent / "runs/.experience")
        with patch.object(experience, "sources", return_value=[earlier, self.hub_root]):
            self.both_groups()

    def test_repeated_noise_requires_same_execution(self):
        self.noise("self", own=True)
        self.budget("paused")

    def test_changed_baseline_does_not_pause(self):
        self.noise("self", own=True, changed=True)
        self.budget("retest")

    def test_legacy_scope_requires_matching_evidence(self):
        self.noise("self", own=True, cards=("0", "5"))
        snapshots = {}
        for path in (self.hub_root / "verifications").glob("*.json"):
            record = lab.read(path)
            record["schema_version"] = 4
            record.pop("execution", None)
            record.pop("execution_sha256", None)
            hub._write_atomic(path, record)
            snapshots[path] = digest(path)
        self.both_groups()
        self.budget("retest")
        self.assertEqual({p: digest(p) for p in snapshots}, snapshots)
        broken = self.runs / "self/plan.json"
        broken.write_text("{}")
        with self.assertRaisesRegex(ValueError, "计划摘要"):
            pipeline.confirmation_plan("gdn", None, "0,1")
        broken.unlink()
        current = lab.read(self.runs / "independent/plan.json")
        (self.runs / "independent/plan.json").unlink()
        refs = history.references(current, {}, self.hub_root, self.root / "rules", limit=100)
        self.assertEqual(len(refs), 2)
        self.assertTrue(all("工况未知" in r["excerpt"] for r in refs))
        self.budget("inspect")
        self.assertEqual(pipeline.confirmation_plan("gdn", None, "0,1", audit=True)["planned_starts"], 0)

    def test_legacy_history_honors_configured_local_runs(self):
        self.noise("self", own=True, cards=("0", "5"))
        for path in (self.hub_root / "verifications").glob("*.json"):
            record = lab.read(path)
            record["schema_version"] = 4
            record.pop("execution")
            record.pop("execution_sha256")
            hub._write_atomic(path, record)
        self.runs = self.runs.rename(self.root / "elsewhere")
        with patch.object(hub, "ROOT", self.hub_root.parent), patch.object(
            experience.node, "load_config", return_value={"runs_dir": str(self.runs)}
        ):
            self.both_groups()
            self.assertEqual(hub.compare_task("gdn")["leaderboard"][0]["stage"], "retest")
            self.assertEqual(hub.board()["submission_actions"][0]["stage"], "retest")

    def test_bad_execution_aborts_before_publishing(self):
        files = self.first["evidence_digests"]["files"]
        plan = lab.read(self.runs / "independent/plan.json")
        plan["engine"]["dtype"] = "/private/path"
        before = lab.evidence_files(self.hub_root)
        with self.assertRaisesRegex(ValueError, "dtype"):
            hub.record_verification(
                self.sub, verify_id="bad", run_id="bad", verifier=plan["node"], plan=plan,
                result=lab.read(self.runs / "independent/result.json"),
                manifest_sha256=files["manifest.json"], result_sha256=files["result.json"],
                evidence_digests=self.first["evidence_digests"])
        self.assertEqual(lab.evidence_files(self.hub_root), before)

    def test_fresh_execution_cannot_change_a_sealed_mapping(self):
        files = self.first["evidence_digests"]["files"]
        plan = lab.read(self.runs / "independent/plan.json")
        plan["environment"]["runtime"]["logical_to_physical"] = {"0": "6", "1": "7"}
        before = lab.evidence_files(self.hub_root)
        with self.assertRaisesRegex(ValueError, "计划摘要"):
            hub.record_verification(
                self.sub, verify_id="moved", run_id="moved", verifier=plan["node"], plan=plan,
                result=lab.read(self.runs / "independent/result.json"),
                manifest_sha256=files["manifest.json"], result_sha256=files["result.json"],
                evidence_digests=self.first["evidence_digests"])
        self.assertEqual(lab.evidence_files(self.hub_root), before)

    def test_shared_execution_is_bound_and_sanitized(self):
        self.assertNotIn("private", json.dumps(self.first))
        self.assertNotIn("secret", json.dumps(self.first))
        self.assertIn("execution", self.first)
        self.assertEqual(self.first["execution"]["physical"], ["3", "4"])
        for edit in (dict(physical=["0", "5"]), dict(physical=["3", "3"]), dict(token="secret")):
            with self.subTest(edit=edit), self.assertRaises(ValueError):
                hub.validate_verification_record(dict(self.first, execution=dict(self.first["execution"], **edit)),
                                                 self.sub)
