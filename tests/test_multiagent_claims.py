from unittest.mock import patch

import lab
from rsi_lab import hub
from rsi_lab.core import node
from rsi_lab.core.evidence import save
from tests.hub_fixture import write_arm
from tests.multiagent_fixture import GRAPH, MultiAgentFixture


class ClaimsAndLeases(MultiAgentFixture):
    def test_solo_conflict_after_sync_blocks_both_owners(self):
        self._use_local_lab()
        task = hub.create_task("solo", title="test", phase="decode")
        first = hub.claim_task("solo", claim_id="a")
        second = dict(first, claim_id="b", owner=dict(first["owner"], node_id="other"))
        hub._write_atomic(self.hub_root / "claims/solo__b.json", second)
        for claim in (first, second):
            for cid in (None, claim["claim_id"]):
                with self.assertRaisesRegex(ValueError, "冲突"):
                    hub.check_task_owner(task, claim["owner"], claim_id=cid)
        hub.update_claim("solo", "b", status="released", author=second["owner"])
        hub.check_task_owner(task, first["owner"])

    def test_stale_unversioned_task_rejected_before_claim(self):
        self._use_local_lab()
        task = hub.create_task("old", title="test", phase="decode")
        hub._write_atomic(self.hub_root / "tasks/old.json", dict(task, baseline_commit="0" * 40))
        with self.assertRaisesRegex(ValueError, "基线"):
            hub.claim_task("old")
        self.assertFalse(hub.list_claims("old"))

    def test_neutral_verification_workspace_cleanup_and_override(self):
        self._use_local_lab()
        self._candidate("gdn", workload={"blocks": 2})

        def neutral(run, arm, plan, **kwargs):
            # Includes clean R0/R1 and every later candidate arm, even with execute stubbed.
            with self.assertRaises(node.WorkspaceBusy):
                node.remove_workspace(plan["workspace"], self.node_cfg, force=True)
            save(run / f"{arm}.graph.json", GRAPH)
            write_arm(run / f"{arm}.jsonl", n=plan["rounds"])

        with patch.object(lab, "doctor", return_value={"extensions": {}}), patch.object(lab, "execute", neutral):
            for name, keep in (("default", False), ("debug", True)):
                record = lab.verify_submission("gdn", agent="other", run_name=name, keep_workspace=keep,
                                               audit=name == "debug")
                self.assertEqual(record["verdict"], "within_noise")
                plan = lab.read(self.runs / name / "plan.json")
                self.assertEqual(plan["confirmation_decision"]["audit"], name == "debug")
                workspace = plan["workspace"]
                self.assertEqual((self.workspaces / workspace).exists(), keep)

    def test_verification_workspace_collision_cleanup_and_keep(self):
        self._use_local_lab()
        self._candidate("gdn")
        prefix = "x" * 57
        old = self.workspaces / ("verify-" + prefix) / "engine"
        old.mkdir(parents=True)
        (old / "important").write_text("preserve")
        with patch.object(lab, "doctor", side_effect=ValueError("stop before measurement")):
            for suffix in ("a", "b"):
                with self.assertRaisesRegex(ValueError, "stop before measurement"):
                    lab.verify_submission("gdn", run_name=prefix + suffix, keep_workspace=True)
            before = set(self.workspaces.glob("verify-*"))
            self.assertEqual(len(before), 3)
            with self.assertRaises(ValueError):
                lab.verify_submission("gdn", run_name=prefix + "c")
            self.assertEqual(before, set(self.workspaces.glob("verify-*")))
        self.assertEqual((old / "important").read_text(), "preserve")

    def test_remote_verification_id_rejected_before_workspace_and_devices(self):
        self._use_local_lab()
        sub = self._candidate("gdn")
        self._candidate("moe")
        self._verification(sub, "from-other-node")
        self.assertFalse((self.runs / "from-other-node").exists())
        before = lab.evidence_files(self.hub_root)
        with (patch.object(node, "temporary_workspace") as ws,
              patch.object(node, "acquire_devices") as devices, patch.object(lab, "execute") as launch):
            for extra in ([], ["--parallel"]):
                with self.assertRaisesRegex(ValueError, "验证记录已存在"):
                    lab._main(["verify-submission", "gdn", "--run", "from-other-node", *extra])
            with self.assertRaisesRegex(ValueError, "验证记录已存在"):
                lab.verify_submission("gdn", run_name="from-other-node", hub_root=self.hub_root)
            with self.assertRaisesRegex(ValueError, "验证记录已存在"):
                lab._main(["pipeline", "confirm", "gdn", "--run", "from-other-node", "--preview"])
            for mocked in (ws, devices, launch):
                mocked.assert_not_called()
        self.assertEqual(before, lab.evidence_files(self.hub_root))
        self.assertFalse((self.runs / "from-other-node").exists())
        self.assertEqual(lab._preflight_verification("moe", run_name="from-other-node")[6], "from-other-node")
        with self.assertRaisesRegex(ValueError, "attest"):
            lab._preflight_verification("gdn", run_name="fresh")

    def test_imported_run_id_is_reserved_for_unambiguous_attribution(self):
        self._use_local_lab()
        sub = self._candidate("gdn")
        self._verification(sub, "imported")
        record = self.hub_root / "verifications/gdn__imported.json"
        imported = dict(lab.read(record), run_id="elsewhere")
        hub._write_atomic(record, imported)
        hub.validate_verification_record(imported, sub)
        with self.assertRaisesRegex(ValueError, "验证记录已存在"):
            lab._preflight_verification("gdn", run_name="elsewhere")
        with self.assertRaisesRegex(ValueError, "验证记录已存在"):
            self._verification(sub, "elsewhere")
        self.assertEqual(len(hub.list_verifications("gdn")), 1)

    def test_expired_claim_and_closed_task(self):
        self._use_local_lab()
        task = hub.create_task("solo", title="test", mode="solo", phase="decode", target="ops/gdn.py")
        claim = hub.claim_task("solo", claim_id="a")
        self.assertEqual(hub.board()["tasks"][0]["stage"], "develop")
        hub._write_atomic(self.hub_root / "claims/solo__a.json", dict(claim, expires_at="2000-01-01T00:00:00+00:00"))
        self.assertEqual(hub.board()["tasks"][0]["stage"], "takeover")
        self.assertEqual(hub.explore()["suggested_next_actions"][0]["items"], ["solo"])
        hub._write_atomic(self.hub_root / "tasks/solo.json", dict(task, status="closed"))
        self.assertFalse(hub.explore()["suggested_next_actions"])

    def test_reclaim_preserves_release_context_and_lock(self):
        self._use_local_lab()
        hub.create_task("solo", title="gdn", phase="decode")
        first = hub.claim_task("solo")
        cid = first["claim_id"]
        hub.update_claim("solo", cid, status="released", note="prior result within noise")
        row, = hub.board()["tasks"]
        self.assertEqual(row["last_release"]["claim_id"], cid)
        action, = hub.explore()["suggested_next_actions"]
        self.assertEqual(action["last_releases"]["solo"]["note"], "prior result within noise")
        self.assertFalse(hub.explore(phase="prefill")["suggested_next_actions"])
        with self.assertRaisesRegex(ValueError, "历史"):
            hub.claim_task("solo", claim_id=cid)
        second = hub.claim_task("solo")
        self.assertNotEqual(second["claim_id"], cid)
        self.assertFalse(hub.explore()["suggested_next_actions"])
        with self.assertRaisesRegex(ValueError, "活跃"):
            hub.claim_task("solo")
        with self.assertRaisesRegex(ValueError, "已结束"):
            hub.update_claim("solo", cid, status="abandoned")
        self.assertEqual(len(hub.list_claims("solo")), 2)
        hub.update_claim("solo", second["claim_id"], status="abandoned", note="new reason")
        self.assertEqual(hub.board()["tasks"][0]["last_release"]["note"], "new reason")
