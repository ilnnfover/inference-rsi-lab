import datetime as dt
import json
import shutil
import subprocess
from unittest.mock import patch

from rsi_lab.core import catalog
from rsi_lab import hub
import lab
from rsi_lab.core import node
from rsi_lab.core.evidence import save
from tests.hub_fixture import init_git_repo, write_arm
from tests.multiagent_fixture import GRAPH, MultiAgentFixture


class ClaimsAndLeases(MultiAgentFixture):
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

    def test_verification_lease_across_clones(self):
        self._use_local_lab()
        self._candidate("gdn")
        remote, a, b = (self.root / name for name in ("lease.git", "server-a", "server-b"))
        subprocess.run(["git", "init", "-q", "--bare", "-b", "main", remote], check=True)
        init_git_repo(a, {"README": "test"})
        shutil.copytree(self.hub_root, a / "hub")
        lab.git(a, "config", "user.name", "test")
        lab.git(a, "config", "user.email", "test@local")
        lab.git(a, "add", "hub")
        lab.git(a, "commit", "-qm", "candidate")
        lab.git(a, "remote", "add", "origin", remote)
        lab.git(a, "push", "-q", "-u", "origin", "main")
        subprocess.run(["git", "clone", "-q", remote, b], check=True)
        lab.git(b, "config", "user.name", "test")
        lab.git(b, "config", "user.email", "test@local")
        owner = node.identity(self.node_cfg)
        with self.assertRaisesRegex(RuntimeError, "interrupted"), hub.verification_lease("gdn", owner, hub_root=a / "hub"):
            lab.git(b, "pull", "-q", "--ff-only")
            self.assertEqual(hub.board(b / "hub")["tasks"][0]["stage"], "verifying")
            self.assertFalse(hub.explore(b / "hub")["suggested_next_actions"])
            with self.assertRaisesRegex(ValueError, "正在复验"), hub.verification_lease("gdn", owner, hub_root=b / "hub"):
                self.fail("duplicate verifier")
            # Simulate an unrelated push while the first node is still measuring.
            lab.git(b, "commit", "--allow-empty", "-qm", "other work")
            lab.git(b, "push", "-q")
            raise RuntimeError("interrupted")
        lab.git(b, "pull", "-q", "--ff-only")
        self.assertFalse(hub.active_verifications(b / "hub"))
        stale = b / "hub/verification_claims/old.json"
        hub._write_atomic(stale, {"submission_id": "gdn", "owner": owner, "expires_at": "2000-01-01T00:00:00Z"})
        lab.git(b, "add", str(stale))
        lab.git(b, "commit", "-qm", "stale lease")
        lab.git(b, "push", "-q")
        with patch.object(hub, "HUB", b / "hub"), patch.object(lab, "doctor", return_value={"extensions": {}}), \
                patch.object(lab, "execute", self._simulate):
            lab._dispatch_hub(["verify-submission", "gdn", "--run", "remote-verify", "--agent", "other"])
        lab.git(a, "pull", "-q", "--ff-only")
        self.assertEqual(hub.board(a / "hub")["tasks"][0]["stage"], "attest")
        self.assertFalse(hub.active_verifications(a / "hub"))
        self.assertFalse(lab.git(b, "status", "--porcelain"))

        # 1. Local preflight errors (e.g. existing run dir) must fail BEFORE pushing any Git lease commit.
        head_before = lab.git(b, "rev-parse", "HEAD").decode().strip()
        with patch.object(hub, "HUB", b / "hub"), self.assertRaisesRegex(ValueError, "本地实验目录已存在"):
            lab._dispatch_hub(["verify-submission", "gdn", "--run", "remote-verify", "--agent", "other"])
        self.assertEqual(lab.git(b, "rev-parse", "HEAD").decode().strip(), head_before)

        # 2. Rebase conflict on release must abort rebase, keep local measured commit, and raise clear error.
        lab.git(a, "pull", "-q", "--ff-only")
        with self.assertRaisesRegex(RuntimeError, "变基失败"), hub.verification_lease(
            "gdn", owner, hub_root=a / "hub"
        ) as lease_res:
            lab.git(b, "pull", "-q", "--ff-only")
            # Server B edits REPORT.md concurrently while A is measuring.
            (b / "hub/submissions/gdn/REPORT.md").write_text("concurrent-review-from-b\n")
            lab.git(b, "add", "hub/submissions/gdn/REPORT.md")
            lab.git(b, "commit", "-qm", "concurrent review")
            lab.git(b, "push", "-q")
            # Server A produces a verification result and conflicting REPORT.md update.
            (a / "hub/verifications/gdn__vconflict.json").write_text('{"verify_id": "vconflict"}\n')
            (a / "hub/submissions/gdn/REPORT.md").write_text("measured-report-from-a\n")
            lease_res["verify_id"] = "vconflict"
        self.assertFalse((a / ".git/rebase-merge").exists())
        self.assertFalse((a / ".git/rebase-apply").exists())
        self.assertTrue((a / "hub/verifications/gdn__vconflict.json").is_file())

        # 3. Body exception must NOT be masked even when release push fails (e.g. remote unreachable).
        for f in (b / "hub/verification_claims").glob("*.json"):
            f.unlink()
        lab.git(b, "add", "-A", "hub/verification_claims")
        lab.git(b, "commit", "-qm", "clear conflict lease")
        lab.git(b, "push", "-q")
        lab.git(a, "fetch", "origin", "main")
        lab.git(a, "reset", "--hard", "origin/main")
        with self.assertRaisesRegex(RuntimeError, "original-npu-crash"), hub.verification_lease(
            "gdn", owner, hub_root=a / "hub"
        ):
            lab.git(a, "remote", "set-url", "origin", str(self.root / "missing-remote.git"))
            raise RuntimeError("original-npu-crash")

    def test_remote_verification_id_rejected_before_lease_workspace_and_devices(self):
        self._use_local_lab()
        sub = self._candidate("gdn")
        self._candidate("moe")
        self._verification(sub, "from-other-node")
        self.assertFalse((self.runs / "from-other-node").exists())
        before = lab.evidence_files(self.hub_root)
        with (patch.object(hub, "verification_lease") as lease, patch.object(node, "temporary_workspace") as ws,
              patch.object(node, "acquire_devices") as devices, patch.object(lab, "execute") as launch):
            for mode in ("--claim", "--parallel", "--local-only"):
                with self.assertRaisesRegex(ValueError, "验证记录已存在"):
                    lab._main(["verify-submission", "gdn", "--run", "from-other-node", mode])
            with self.assertRaisesRegex(ValueError, "验证记录已存在"):
                lab.verify_submission("gdn", run_name="from-other-node", hub_root=self.hub_root)
            with self.assertRaisesRegex(ValueError, "验证记录已存在"):
                lab._main(["pipeline", "confirm", "gdn", "--run", "from-other-node", "--preview"])
            for mocked in (lease, ws, devices, launch):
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
        imported["binding_sha256"] = hub.verification_binding_sha256(imported)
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
        self.assertEqual(hub.get_task_lock("solo")["claim_id"], second["claim_id"])
        self.assertFalse(hub.explore()["suggested_next_actions"])
        with self.assertRaisesRegex(ValueError, "活跃"):
            hub.claim_task("solo")
        with self.assertRaisesRegex(ValueError, "已结束"):
            hub.update_claim("solo", cid, status="abandoned")
        self.assertEqual(len(hub.list_claims("solo")), 2)
        hub.update_claim("solo", second["claim_id"], status="abandoned", note="new reason")
        self.assertEqual(hub.board()["tasks"][0]["last_release"]["note"], "new reason")

    def test_cross_server_atomic_claim_race_and_conflict_detection(self):
        # Create bare remote + two server clones to test real Git push CAS race
        remote = self.root / "remote.git"
        subprocess.run(["git", "init", "-q", "--bare", "-b", "main", str(remote)], check=True)
        srv_a = self.root / "clone-a"
        srv_b = self.root / "clone-b"
        init_git_repo(srv_a, {"README.md": "init\n"})
        with patch.object(catalog, "REGISTRY", self.registry):
            hub.create_task(
                "task-race",
                title="Race target",
                mode="solo",
                phase="decode",
                target="ops/gdn.py",
                hub_root=srv_a / "hub",
            )
        subprocess.run(["git", "-C", srv_a, "add", "."], check=True)
        subprocess.run(
            ["git", "-C", srv_a, "-c", "user.name=A", "-c", "user.email=a@x", "commit", "-qm", "add task"],
            check=True,
        )
        subprocess.run(["git", "-C", srv_a, "remote", "add", "origin", str(remote)], check=True)
        subprocess.run(["git", "-C", srv_a, "push", "-q", "-u", "origin", "main"], check=True)
        subprocess.run(["git", "clone", "-q", str(remote), str(srv_b)], check=True)
        for repo, name in ((srv_a, "SrvA"), (srv_b, "SrvB")):
            subprocess.run(["git", "-C", repo, "config", "user.name", name], check=True)
            subprocess.run(["git", "-C", repo, "config", "user.email", f"{name}@x"], check=True)

        # Server A wins atomic claim and pushes hub/locks/task-race.json
        res_a = hub.atomic_claim_git(
            srv_a,
            "task-race",
            author={"node_id": "srv-a", "agent_id": "a1"},
            hub_root=srv_a / "hub",
        )
        self.assertTrue(res_a["atomic_pushed"])
        self.assertTrue((srv_a / "hub/locks/task-race.json").is_file())

        # Server B tries atomic claim before pulling -> rejected because behind origin/main
        with self.assertRaisesRegex(RuntimeError, "本地分支落后"):
            hub.atomic_claim_git(
                srv_b,
                "task-race",
                author={"node_id": "srv-b", "agent_id": "b1"},
                hub_root=srv_b / "hub",
            )

        # Simulate true TOCTOU push race: B's remote tracking ref was still equal to HEAD when it fetched,
        # then A's commit landed on remote right before B's push -> push fails and auto-rolls back cleanly!
        orig_head_b = subprocess.check_output(["git", "-C", srv_b, "rev-parse", "HEAD"], text=True).strip()
        subprocess.run(["git", "-C", srv_b, "update-ref", "refs/remotes/origin/main", orig_head_b], check=True)
        real_run = subprocess.run

        def race_run(cmd, *args, **kwargs):
            # Make fetch a no-op so B doesn't see A's push until git push fails!
            if cmd[:3] == ["git", "-C", srv_b] and len(cmd) > 3 and cmd[3] == "fetch":
                return subprocess.CompletedProcess(cmd, 0)
            return real_run(cmd, *args, **kwargs)

        with (
            patch("rsi_lab.hub.subprocess.run", side_effect=race_run),
            self.assertRaisesRegex(RuntimeError, "跨服务器原子推送竞争失败.*已自动回滚"),
        ):
            hub.atomic_claim_git(
                srv_b,
                "task-race",
                author={"node_id": "srv-b", "agent_id": "b1"},
                hub_root=srv_b / "hub",
            )
        # Verify Server B was cleanly rolled back with zero stray lock/claim files
        self.assertEqual(
            subprocess.check_output(["git", "-C", srv_b, "rev-parse", "HEAD"], text=True).strip(),
            orig_head_b,
        )
        self.assertEqual(
            subprocess.check_output(["git", "-C", srv_b, "status", "--porcelain"], text=True).strip(),
            "",
        )

        # Post-merge dual active claims detection & deterministic loser blocking
        with patch.object(catalog, "REGISTRY", self.registry):
            hub.create_task("task-merge", title="Dual merge", mode="solo", phase="decode", hub_root=self.hub_root)
            c1 = hub.claim_task(
                "task-merge",
                claim_id="c-early",
                author={"node_id": "srv-a", "agent_id": "a1"},
                hub_root=self.hub_root,
            )
            # Simulate offline merge adding a second active claim file
            c2 = dict(
                c1,
                claim_id="c-late",
                owner={"node_id": "srv-b", "agent_id": "b1"},
                claimed_at=(dt.datetime.now(dt.timezone.utc) + dt.timedelta(seconds=5)).isoformat(),
            )
            save(self.hub_root / "claims/task-merge__c-late.json", c2)
            conflicts = hub.detect_claim_conflicts(self.hub_root)
            self.assertEqual(len(conflicts), 1)
            self.assertEqual(conflicts[0]["winner"], "c-early")
            self.assertEqual(conflicts[0]["losers"], ["c-late"])
            # Winner may proceed, loser is blocked!
            hub.ensure_no_claim_conflict("task-merge", {"node_id": "srv-a", "agent_id": "a1"}, self.hub_root)
            with self.assertRaisesRegex(ValueError, "跨服务器认领冲突"):
                hub.ensure_no_claim_conflict("task-merge", {"node_id": "srv-b", "agent_id": "b1"}, self.hub_root)
            # Lease renewal works for active non-expired claim
            renewed = hub.renew_claim("task-merge", "c-early", lease_hours=48, hub_root=self.hub_root)
            self.assertEqual(hub.get_task_lock("task-merge", self.hub_root)["expires_at"], renewed["expires_at"])

            # Expired claim MUST NOT be renewable!
            claim_path = self.hub_root / "claims/task-merge__c-early.json"
            expired_ts = (dt.datetime.now(dt.timezone.utc) - dt.timedelta(hours=1)).isoformat()
            c_exp = json.loads(claim_path.read_text())
            c_exp["expires_at"] = expired_ts
            claim_path.write_text(json.dumps(c_exp))
            with self.assertRaisesRegex(ValueError, "过期，禁止续期"):
                hub.renew_claim("task-merge", "c-early", lease_hours=24, hub_root=self.hub_root)

            # Default CLI `task claim` is atomic (calls atomic_claim_git); `--local-only` uses local claim_task
            with (
                patch.object(hub, "atomic_claim_git", return_value={"ok": "atomic"}) as mock_atomic,
                patch.object(hub, "claim_task", return_value={"ok": "local"}) as mock_local,
            ):
                lab._dispatch_hub(["task", "claim", "task-merge"])
                mock_atomic.assert_called_once()
                mock_local.assert_not_called()
                lab._dispatch_hub(["task", "claim", "task-merge", "--local-only"])
                mock_local.assert_called_once()

    def test_claim_transfer_preserves_agent_identity_and_atomic_push(self):
        remote = self.root / "remote-transfer.git"
        subprocess.run(["git", "init", "-q", "--bare", "-b", "main", str(remote)], check=True)
        srv_a = self.root / "tr-a"
        init_git_repo(srv_a, {"README.md": "init\n"})
        with patch.object(catalog, "REGISTRY", self.registry):
            hub.create_task("task-tr", title="Transfer test", mode="solo", phase="decode", hub_root=srv_a / "hub")
        subprocess.run(["git", "-C", srv_a, "add", "."], check=True)
        subprocess.run(
            ["git", "-C", srv_a, "-c", "user.name=A", "-c", "user.email=a@x", "commit", "-qm", "init task"],
            check=True,
        )
        subprocess.run(["git", "-C", srv_a, "remote", "add", "origin", str(remote)], check=True)
        subprocess.run(["git", "-C", srv_a, "push", "-q", "-u", "origin", "main"], check=True)
        subprocess.run(["git", "-C", srv_a, "config", "user.name", "SrvA"], check=True)
        subprocess.run(["git", "-C", srv_a, "config", "user.email", "a@x"], check=True)

        c1 = hub.atomic_claim_git(
            srv_a,
            "task-tr",
            author={"node_id": "srv-a", "agent_id": "coder-1", "hardware_tag": "Ascend910B2"},
            approach="gdn-pack",
            hub_root=srv_a / "hub",
        )
        # Transfer coder-1 -> coder-2 atomically
        c2 = hub.atomic_transfer_git(
            srv_a,
            "task-tr",
            from_claim_id=c1["claim_id"],
            to_owner={"node_id": "srv-b", "agent_id": "coder-2", "hardware_tag": "Ascend910B2"},
            note="profiled kv=1024, handing off implementation",
            hub_root=srv_a / "hub",
        )
        self.assertTrue(c2["atomic_pushed"])
        self.assertEqual(c2["owner"]["agent_id"], "coder-2")
        self.assertEqual(c2["approach"], "gdn-pack")
        self.assertEqual(c2["transferred_from"]["owner"]["agent_id"], "coder-1")
        # Original claim preserved with original owner identity and status=transferred
        old_c1 = json.loads((srv_a / f"hub/claims/task-tr__{c1['claim_id']}.json").read_text())
        self.assertEqual(old_c1["status"], "transferred")
        self.assertEqual(old_c1["owner"]["agent_id"], "coder-1")
        self.assertEqual(old_c1["transferred_to"]["claim_id"], c2["claim_id"])
        # Lock moved seamlessly to coder-2 with previous_owner recorded
        lock = hub.get_task_lock("task-tr", srv_a / "hub")
        self.assertEqual(lock["claim_id"], c2["claim_id"])
        self.assertEqual(lock["previous_owner"]["agent_id"], "coder-1")

        # Second hop: coder-2 -> coder-3 preserves full 2-hop handoff_history
        c3 = hub.transfer_claim(
            "task-tr",
            from_claim_id=c2["claim_id"],
            to_owner={"node_id": "srv-b", "agent_id": "coder-3"},
            note="passing to verifier-coder",
            hub_root=srv_a / "hub",
        )
        self.assertEqual(len(c3["handoff_history"]), 2)
        self.assertEqual(
            [h["from_owner"]["agent_id"] for h in c3["handoff_history"]],
            ["coder-1", "coder-2"],
        )
        # Cannot transfer to identical owner or transfer an expired claim
        with self.assertRaisesRegex(ValueError, "身份相同"):
            hub.transfer_claim(
                "task-tr",
                from_claim_id=c3["claim_id"],
                to_owner={"node_id": "srv-b", "agent_id": "coder-3"},
                hub_root=srv_a / "hub",
            )
        c3_path = srv_a / f"hub/claims/task-tr__{c3['claim_id']}.json"
        c3_data = json.loads(c3_path.read_text())
        c3_data["expires_at"] = (dt.datetime.now(dt.timezone.utc) - dt.timedelta(minutes=5)).isoformat()
        c3_path.write_text(json.dumps(c3_data))
        with self.assertRaisesRegex(ValueError, "过期，禁止转交"):
            hub.transfer_claim(
                "task-tr",
                from_claim_id=c3["claim_id"],
                to_owner={"node_id": "srv-c", "agent_id": "coder-4"},
                hub_root=srv_a / "hub",
            )
