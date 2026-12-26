"""Tests for standalone Git state repository, per-entity dynamic registry, and safe CAS sync."""

import io
import json
import os
import subprocess
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

import lab
from rsi_lab import hub
from rsi_lab.core import catalog
from rsi_lab.hub import sync as hub_sync
from tests.hub_fixture import init_git_repo


def _clone_state(remote: Path, dest: Path) -> Path:
    subprocess.run(["git", "clone", "-q", "-b", "main", str(remote), str(dest)], check=True)
    subprocess.run(["git", "-C", str(dest), "config", "user.name", "Test"], check=True)
    subprocess.run(["git", "-C", str(dest), "config", "user.email", "test@example.com"], check=True)
    return dest


class StandaloneStateRepoTests(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.code_repo = self.tmp / "code"
        init_git_repo(self.code_repo, {"README.md": "code\n"})

        self.state_remote = self.tmp / "state-remote.git"
        subprocess.run(["git", "init", "--bare", "-b", "main", "-q", str(self.state_remote)], check=True)
        self.state_repo = self.code_repo / "hub"
        init_git_repo(self.state_repo, {"README.md": "state\n"})
        hub.ensure_layout(self.state_repo)
        lab.git(self.state_repo, "remote", "add", "origin", str(self.state_remote))
        lab.git(self.state_repo, "push", "-qu", "origin", "main")

    def _seed_verified_submission(self, state_repo: Path, *, task_id: str, sub_id: str, flag: str):
        pin = catalog.read("baseline")
        author = {
            "node_id": "srv-a",
            "agent_id": "dev-1",
            "hardware_tag": "Ascend910B2",
            "model_provider": "openai",
            "model_name": "gpt-5.4",
            "agent_harness": "codex",
        }
        verifier = {
            "node_id": "srv-b",
            "agent_id": "ver-1",
            "hardware_tag": "Ascend910B2",
            "model_provider": "openai",
            "model_name": "gpt-5.4",
            "agent_harness": "codex",
        }
        hub.create_task(
            task_id,
            title=f"Task {task_id}",
            mode="solo",
            phase="decode",
            target="ops/foo.py",
            method="fuse",
            hypothesis="speedup",
            workload={"phase": "decode", "batch": 16, "input_len": 1024, "output_len": 64, "decode_steps": 32},
            author=author,
            hub_root=state_repo,
        )
        claim = hub.claim_task(task_id, author=author, hub_root=state_repo)

        run_dir = self.tmp / "runs" / f"dev-{sub_id}"
        run_dir.mkdir(parents=True)
        plan = {
            "mode": "live",
            "task_id": task_id,
            "phase": "decode",
            "batch": 16,
            "input_len": 1024,
            "output_len": 64,
            "decode_steps": 32,
            "primary": "tpot_s",
            "rounds": 7,
            "blocks": 1,
            "noise_floor": 0.01,
            "environment": {"commit": pin["development"], "host_commit": pin["host"], "runtime": {"versions": {}}},
        }
        lab.save(run_dir / "plan.json", plan)
        lab.save(run_dir / "diagnosis.json", {"observation": "obs", "hypothesis": "hyp", "falsifier": "fal"})
        lab.save(
            run_dir / "change.json",
            {"action": "new", "flag": flag, "change": "opt", "test": "pytest ok", "numerical_passed": True},
        )
        lab.save(run_dir / "review.json", {"target": "ops/foo.py", "method": "fuse", "flag": flag})
        patch_bytes = f"diff --git a/a.py b/a.py\n--- a/a.py\n+++ b/a.py\n@@ -1 +1 @@\n-x = 1\n+x = '{sub_id}'\n".encode()
        sub = hub.publish_submission(
            run_dir,
            submission_id=sub_id,
            task_id=task_id,
            patch_bytes=patch_bytes,
            claim_id=claim["claim_id"],
            author=author,
            pre_verify=True,
            hub_root=state_repo,
        )
        ev_digests = {
            "files": {
                "candidate.patch": sub["patch_sha256"],
                "result.json": "a" * 64,
                "manifest.json": "b" * 64,
            },
            "arm_jsonl": {"00-0-B0.jsonl": "c" * 64},
        }
        hub.record_verification(
            sub,
            verify_id=f"ver-{sub_id}",
            run_id=f"run-ver-{sub_id}",
            verifier=verifier,
            plan=dict(plan, blocks=2, devices="0,1"),
            result={
                "verdict": "review_signal",
                "primary": "tpot_s",
                "gains": {"tpot_s": 0.05},
                "median": {"tpot_s": {"B0": 0.02, "B1": 0.019}},
                "noise": {"tpot_s": 0.005},
                "block_gains": [0.05, 0.05],
                "baseline_check": {"verdict": "within_noise"},
                "sign_test_p": 0.015625,
                "mismatches": [],
                "requests": 16,
            },
            manifest_sha256="b" * 64,
            result_sha256="a" * 64,
            evidence_digests=ev_digests,
            attribution_verdict="verified_faster",
            attribution_sha256="d" * 64,
            hub_root=state_repo,
        )
        return sub

    def test_git_root_detects_standalone_state_repo_vs_monorepo(self):
        self.assertEqual(hub.git_root(self.state_repo), self.state_repo)
        self.assertTrue(hub.is_standalone_state_repo(self.state_repo))
        monorepo_hub = self.tmp / "mono" / "hub"
        monorepo_hub.mkdir(parents=True)
        self.assertEqual(hub.git_root(monorepo_hub), self.tmp / "mono")
        self.assertFalse(hub.is_standalone_state_repo(monorepo_hub))

    def test_resolve_hub_root_respects_env_and_node_config(self):
        custom = self.tmp / "custom-state"
        with patch.dict(os.environ, {"RSI_HUB_DIR": str(custom)}):
            self.assertEqual(hub.resolve_hub_root(), custom.resolve())
        with patch.dict(os.environ, {"RSI_HUB_DIR": ""}):
            self.assertEqual(hub.resolve_hub_root({"hub_dir": str(custom)}), custom.resolve())
            self.assertEqual(hub.resolve_hub_root({"hub_dir": ""}), hub.ROOT / "hub")

    def test_is_non_fast_forward_ignores_permission_or_hook_rejections(self):
        self.assertTrue(hub_sync._is_non_fast_forward("error: failed to push some refs (non-fast-forward)"))
        self.assertTrue(hub_sync._is_non_fast_forward("! [rejected] main -> main (fetch first)"))
        self.assertFalse(hub_sync._is_non_fast_forward("! [remote rejected] main -> main (pre-receive hook declined)"))
        self.assertFalse(hub_sync._is_non_fast_forward("remote: Permission denied (publickey). rejected"))

    def test_claim_and_sync_operate_on_state_repo_even_when_code_repo_is_dirty(self):
        (self.code_repo / "README.md").write_text("uncommitted code edit\n")
        author = {"node_id": "srv-a", "agent_id": "agent-1", "hardware_tag": "Ascend910B2"}
        hub.create_task(
            "t-state-1",
            title="Test standalone state claim",
            mode="solo",
            phase="decode",
            author=author,
            hub_root=self.state_repo,
        )
        claimed = hub.claim_task("t-state-1", hub_root=self.state_repo, author=author, approach="standalone")
        self.assertEqual(claimed["status"], "active")
        lab.git(self.state_repo, "add", "tasks/t-state-1.json", f"claims/t-state-1__{claimed['claim_id']}.json")
        lab.git(self.state_repo, "commit", "-qm", "claim task")
        lab.git(self.state_repo, "push", "-q", "origin", "main")
        code_log = lab.git(self.code_repo, "log", "--format=%s").decode().splitlines()
        self.assertEqual(code_log, ["init"])

        buf = io.StringIO()
        with (
            patch.object(lab, "ROOT", self.code_repo),
            patch.object(lab, "RUNS", self.tmp / "runs"),
            patch.object(hub, "HUB", self.state_repo),
            redirect_stdout(buf),
        ):
            lab._dispatch_hub(["sync", "--pull"])
        out = json.loads(buf.getvalue())
        self.assertEqual(Path(out["hub_repo"]), self.state_repo)
        self.assertIn("hub_git_status", out)
        self.assertEqual(out["board"]["tasks"], 1)

    def test_sync_push_refuses_non_standalone_repo(self):
        mono_hub = self.tmp / "mono" / "hub"
        mono_hub.mkdir(parents=True)
        with self.assertRaisesRegex(ValueError, "--push 仅支持独立状态仓"):
            hub.sync_state(mono_hub, push=True)

    def test_dirty_state_worktree_blocks_write_push_without_deleting_unrelated_files(self):
        author = {"node_id": "srv-a", "agent_id": "agent-a", "hardware_tag": "Ascend910B2"}
        hub.create_task("t-dirty", title="Dirty guard", mode="solo", phase="decode", author=author, hub_root=self.state_repo)
        hub.sync_state(self.state_repo, push=True, message="seed task")

        unrelated = self.state_repo / "notes" / "draft-unsaved.json"
        unrelated.write_text('{"note": "precious"}\n')
        cfg = dict(lab.NODE_CFG, node_id="srv-a", agent_id="agent-a", hardware_tag="Ascend910B2")
        with (
            patch.object(lab, "NODE_CFG", cfg),
            patch.object(hub, "HUB", self.state_repo),
        ):
            with self.assertRaisesRegex(ValueError, "未提交改动"):
                lab._dispatch_hub(["task", "claim", "t-dirty", "--push"])

        # Pre-existing unrelated file must be untouched and NO claim file created.
        self.assertTrue(unrelated.is_file())
        self.assertEqual(hub.list_claims("t-dirty", self.state_repo, active_only=True), [])

    def test_create_push_then_claim_and_reject_dirty_or_conflicting_create(self):
        peer = _clone_state(self.state_remote, self.tmp / "peer")
        create = ["task", "create", "fresh", "--title", "Demo", "--phase", "decode", "--push"]
        with patch.object(hub, "HUB", self.state_repo), redirect_stdout(io.StringIO()):
            lab._dispatch_hub(create)
            self.assertEqual(lab.git(self.state_repo, "status", "--porcelain"), b"")
            lab._dispatch_hub(["task", "claim", "fresh", "--push"])
        with patch.object(hub, "HUB", peer):
            draft = peer / "draft.md"
            draft.write_text("keep")
            with self.assertRaisesRegex(ValueError, "未提交改动"):
                lab._dispatch_hub(create)
            self.assertFalse(hub.list_tasks())
            self.assertEqual(draft.read_text(), "keep")
            draft.unlink()
            with self.assertRaisesRegex(ValueError, "并发写入冲突"):
                lab._dispatch_hub(create)
            self.assertEqual(lab.git(peer, "status", "--porcelain"), b"")
            self.assertEqual(hub.get_task("fresh")["status"], "active")
            self.assertEqual(len(hub.list_claims("fresh", active_only=True)), 1)

    def test_opportunity_show_uses_live_claims_after_competing_release(self):
        with patch.object(hub, "HUB", self.state_repo):
            hub.create_opportunity(
                "race", title="demo", phase="decode", target="ops/gdn.py", observation="obs",
                hypothesis="hyp", falsifier="no gain", recommended_mode="competitive",
            )
            hub.sync_state(push=True)
            for name in ("one", "two"):
                with redirect_stdout(io.StringIO()):
                    lab._dispatch_hub(["opp", "claim", "race", "--agent", name, "--approach", name,
                                       "--claim-id", name, "--push"])
            self.assertEqual(lab.git(self.state_repo, "diff", "--name-only", "HEAD~", "HEAD").splitlines(),
                             [b"claims/task-race__two.json"])
            with redirect_stdout(io.StringIO()):
                lab._dispatch_hub(["task", "release", "task-race", "--agent", "two",
                                   "--claim-id", "two", "--push"])
        peer = _clone_state(self.state_remote, self.tmp / "show")
        with patch.object(hub, "HUB", peer), redirect_stdout(io.StringIO()) as buf:
            lab._dispatch_hub(["opp", "show", "race"])
        detail = json.loads(buf.getvalue())
        self.assertEqual([c["claim_id"] for c in detail["active_claims"]], ["one"])
        self.assertNotIn("claimed_by", detail["opportunity"])

    def test_rebased_opportunity_claim_rechecks_remote_opportunity_and_task(self):
        with patch.object(hub, "HUB", self.state_repo):
            hub.create_opportunity(
                "race", title="test", phase="decode", target="gdn", observation="obs",
                hypothesis="hyp", falsifier="fail", recommended_mode="competitive",
            )
            hub.claim_opportunity("race", approach="one", claim_id="first")
            hub.sync_state(push=True)
            peers = [_clone_state(self.state_remote, self.tmp / name) for name in ("opp", "task")]
            hub.dismiss_opportunity("race", reason="obsolete")
            hub.sync_state(push=True)
        with patch.object(hub, "HUB", peers[0]):
            with self.assertRaisesRegex(ValueError, "机会"):
                lab._dispatch_hub(["opp", "claim", "race", "--approach", "two", "--agent", "b", "--push"])
        task = hub.get_task("task-race", self.state_repo)
        hub._write_atomic(self.state_repo / "tasks/task-race.json", dict(task, status="closed"))
        hub.sync_state(self.state_repo, push=True)
        with patch.object(hub, "HUB", peers[1]):
            with self.assertRaisesRegex(ValueError, "已结束"):
                lab._dispatch_hub(["task", "claim", "task-race", "--approach", "two", "--agent", "b", "--push"])
        for peer in peers:
            self.assertEqual([c["claim_id"] for c in hub.list_claims(hub_root=peer)], ["first"])
            self.assertEqual(lab.git(peer, "status", "--porcelain"), b"")

    def test_cas_claim_push_auto_rebases_for_disjoint_tasks(self):
        author_a = {"node_id": "srv-a", "agent_id": "agent-a", "hardware_tag": "Ascend910B2"}
        for tid in ("t-disjoint-a", "t-disjoint-b"):
            hub.create_task(tid, title=tid, mode="solo", phase="decode", author=author_a, hub_root=self.state_repo)
        hub.sync_state(self.state_repo, push=True, message="seed tasks")

        clone_a = _clone_state(self.state_remote, self.tmp / "clone-a")
        clone_b = _clone_state(self.state_remote, self.tmp / "clone-b")
        cfg_a = dict(lab.NODE_CFG, node_id="srv-a", agent_id="agent-a", hardware_tag="Ascend910B2")
        cfg_b = dict(lab.NODE_CFG, node_id="srv-b", agent_id="agent-b", hardware_tag="Ascend910B2")

        with patch.object(lab, "NODE_CFG", cfg_a), patch.object(hub, "HUB", clone_a), redirect_stdout(io.StringIO()):
            lab._dispatch_hub(["task", "claim", "t-disjoint-a", "--push"])
        with patch.object(lab, "NODE_CFG", cfg_b), patch.object(hub, "HUB", clone_b), redirect_stdout(io.StringIO()):
            lab._dispatch_hub(["task", "claim", "t-disjoint-b", "--push"])

        verify_clone = _clone_state(self.state_remote, self.tmp / "verify-disjoint")
        self.assertEqual(len(hub.list_claims("t-disjoint-a", verify_clone, active_only=True)), 1)
        self.assertEqual(len(hub.list_claims("t-disjoint-b", verify_clone, active_only=True)), 1)

    def test_cas_claim_push_blocks_solo_race_and_preserves_prior_unpushed_commit(self):
        author_a = {"node_id": "srv-a", "agent_id": "agent-a", "hardware_tag": "Ascend910B2"}
        hub.create_task("t-solo-race", title="Solo race", mode="solo", phase="decode", author=author_a, hub_root=self.state_repo)
        hub.sync_state(self.state_repo, push=True, message="seed solo task")

        clone_a = _clone_state(self.state_remote, self.tmp / "race-a")
        clone_b = _clone_state(self.state_remote, self.tmp / "race-b")
        cfg_a = dict(lab.NODE_CFG, node_id="srv-a", agent_id="agent-a", hardware_tag="Ascend910B2")
        cfg_b = dict(lab.NODE_CFG, node_id="srv-b", agent_id="agent-b", hardware_tag="Ascend910B2")

        # Node B has a legitimate prior unpushed commit (e.g. a local note) before attempting claim --push!
        hub.add_note(
            "n-local-keep",
            kind="insight",
            title="Keep me",
            body="Do not destroy on claim rollback",
            author={"node_id": "srv-b", "agent_id": "agent-b"},
            hub_root=clone_b,
        )
        lab.git(clone_b, "add", "notes/n-local-keep.json")
        lab.git(clone_b, "commit", "-qm", "local unpushed note")
        prior_sha = lab.git(clone_b, "rev-parse", "HEAD").decode().strip()

        # Node A wins the solo claim on remote.
        with patch.object(lab, "NODE_CFG", cfg_a), patch.object(hub, "HUB", clone_a), redirect_stdout(io.StringIO()):
            lab._dispatch_hub(["task", "claim", "t-solo-race", "--push"])

        # Node B attempts to claim the same solo task -> must fail AND preserve prior unpushed commit!
        with patch.object(lab, "NODE_CFG", cfg_b), patch.object(hub, "HUB", clone_b):
            with self.assertRaisesRegex(ValueError, "独占认领冲突|并发写入冲突"):
                lab._dispatch_hub(["task", "claim", "t-solo-race", "--push"])

        self.assertEqual(lab.git(clone_b, "rev-parse", "HEAD").decode().strip(), prior_sha)
        self.assertTrue((clone_b / "notes" / "n-local-keep.json").is_file())
        self.assertEqual(lab.git(clone_b, "status", "--porcelain").decode().strip(), "")
        self.assertEqual(hub.list_claims("t-solo-race", clone_b, active_only=True), [])

    def test_cas_claim_push_blocks_competitive_duplicate_approach_and_rolls_back(self):
        author_a = {"node_id": "srv-a", "agent_id": "agent-a", "hardware_tag": "Ascend910B2"}
        hub.create_task(
            "t-comp-race",
            title="Competitive race",
            mode="competitive",
            phase="decode",
            author=author_a,
            hub_root=self.state_repo,
        )
        hub.sync_state(self.state_repo, push=True, message="seed comp task")

        clone_a = _clone_state(self.state_remote, self.tmp / "comp-a")
        clone_b = _clone_state(self.state_remote, self.tmp / "comp-b")
        cfg_a = dict(lab.NODE_CFG, node_id="srv-a", agent_id="agent-a", hardware_tag="Ascend910B2")
        cfg_b = dict(lab.NODE_CFG, node_id="srv-b", agent_id="agent-b", hardware_tag="Ascend910B2")

        with patch.object(lab, "NODE_CFG", cfg_a), patch.object(hub, "HUB", clone_a), redirect_stdout(io.StringIO()):
            lab._dispatch_hub(["task", "claim", "t-comp-race", "--approach", "triton-fuse", "--push"])

        # Node B claims the SAME approach without having pulled Node A's claim -> must fail & roll back cleanly.
        with patch.object(lab, "NODE_CFG", cfg_b), patch.object(hub, "HUB", clone_b):
            with self.assertRaisesRegex(ValueError, "相同思路|并发写入冲突"):
                lab._dispatch_hub(["task", "claim", "t-comp-race", "--approach", "Triton-Fuse", "--push"])

        self.assertEqual(lab.git(clone_b, "status", "--porcelain").decode().strip(), "")
        claims_b = hub.list_claims("t-comp-race", clone_b, active_only=True)
        self.assertEqual(len(claims_b), 1)
        self.assertEqual(claims_b[0]["owner"]["node_id"], "srv-a")

    def test_concurrent_promote_push_for_different_tasks_succeeds_without_conflict(self):
        self._seed_verified_submission(
            self.state_repo, task_id="t-promo-a", sub_id="sub-promo-a", flag="VLLM_HUST_PROMO_A"
        )
        self._seed_verified_submission(
            self.state_repo, task_id="t-promo-b", sub_id="sub-promo-b", flag="VLLM_HUST_PROMO_B"
        )
        hub.sync_state(self.state_repo, push=True, message="seed two verified submissions")

        clone_a = _clone_state(self.state_remote, self.tmp / "promo-a")
        clone_b = _clone_state(self.state_remote, self.tmp / "promo-b")
        code_local_before = (catalog.ROOT / "registry" / "local.json").read_bytes()

        buf_a = io.StringIO()
        with patch.object(lab, "RUNS", self.tmp / "runs"), patch.object(hub, "HUB", clone_a), redirect_stdout(buf_a):
            lab._dispatch_hub(["task", "promote", "sub-promo-a", "--push"])
        out_a = json.loads(buf_a.getvalue())
        self.assertTrue(out_a["sync"]["pushed"])
        self.assertTrue((clone_a / "registry" / "local" / "sub-promo-a.json").is_file())

        # Node B is stale relative to origin/main and promotes a different task -> per-entity file avoids rebase conflict!
        buf_b = io.StringIO()
        with patch.object(lab, "RUNS", self.tmp / "runs"), patch.object(hub, "HUB", clone_b), redirect_stdout(buf_b):
            lab._dispatch_hub(["task", "promote", "sub-promo-b", "--push"])
            local_items = catalog.read("local")
            snap = catalog.registry_snapshot()
        out_b = json.loads(buf_b.getvalue())
        self.assertTrue(out_b["sync"]["pushed"])
        self.assertEqual({item["id"] for item in local_items}, {"sub-promo-a", "sub-promo-b"})
        self.assertIn("sub-promo-a", snap["local.json"])
        self.assertIn("sub-promo-b", snap["local.json"])
        self.assertEqual((catalog.ROOT / "registry" / "local.json").read_bytes(), code_local_before)

        verify_clone = _clone_state(self.state_remote, self.tmp / "verify-promos")
        self.assertTrue((verify_clone / "registry" / "local" / "sub-promo-a.json").is_file())
        self.assertTrue((verify_clone / "registry" / "local" / "sub-promo-b.json").is_file())

    def test_note_add_and_task_release_support_push(self):
        cfg = dict(lab.NODE_CFG, node_id="srv-a", agent_id="agent-a", hardware_tag="Ascend910B2")
        hub.create_task("t-rel", title="Release push", mode="solo", phase="decode", author={"node_id": "srv-a", "agent_id": "agent-a"}, hub_root=self.state_repo)
        hub.sync_state(self.state_repo, push=True, message="seed t-rel")

        clone = _clone_state(self.state_remote, self.tmp / "rel-clone")
        with patch.object(lab, "NODE_CFG", cfg), patch.object(hub, "HUB", clone):
            buf_c = io.StringIO()
            with redirect_stdout(buf_c):
                lab._dispatch_hub(["task", "claim", "t-rel", "--push"])
            cid = json.loads(buf_c.getvalue())["claim_id"]

            buf_r = io.StringIO()
            with redirect_stdout(buf_r):
                lab._dispatch_hub(["task", "release", "t-rel", "--claim-id", cid, "--note", "done", "--push"])
            self.assertTrue(json.loads(buf_r.getvalue())["sync"]["pushed"])

            buf_n = io.StringIO()
            with redirect_stdout(buf_n):
                lab._dispatch_hub([
                    "note", "add", "n-push-1", "--kind", "insight", "--title", "T", "--body", "B", "--push"
                ])
            self.assertTrue(json.loads(buf_n.getvalue())["sync"]["pushed"])

        verify_clone = _clone_state(self.state_remote, self.tmp / "verify-rel")
        self.assertEqual(hub.list_claims("t-rel", verify_clone, active_only=True), [])
        self.assertEqual(len(hub.list_notes(verify_clone)), 1)

    def test_submit_push_stages_submission_and_updated_claim_atomically(self):
        pin = catalog.read("baseline")
        author = {"node_id": "srv-a", "agent_id": "agent-a", "hardware_tag": "Ascend910B2"}
        cfg = dict(lab.NODE_CFG, node_id="srv-a", agent_id="agent-a", hardware_tag="Ascend910B2")
        hub.create_task(
            "t-sub-push",
            title="Submit push",
            mode="solo",
            phase="decode",
            target="ops/foo.py",
            method="fuse",
            hypothesis="speedup",
            workload={"phase": "decode", "batch": 16, "input_len": 1024, "output_len": 64, "decode_steps": 32},
            author=author,
            hub_root=self.state_repo,
        )
        hub.sync_state(self.state_repo, push=True, message="seed submit task")

        clone = _clone_state(self.state_remote, self.tmp / "sub-clone")
        engine_dir = self.tmp / "fake-engine"
        init_git_repo(
            engine_dir,
            {
                "vllm_ascend/ops/foo.py": "x = 1\n",
                "vllm_ascend/envs.py": 'import os\nenv_variables = {}\n',
            },
        )
        (engine_dir / "vllm_ascend/ops/foo.py").write_text("x = 2\n")
        (engine_dir / "vllm_ascend/envs.py").write_text(
            'import os\nenv_variables = {"VLLM_HUST_SUB_PUSH": lambda: os.getenv("VLLM_HUST_SUB_PUSH", "0") == "1"}\n'
        )

        run_dir = self.tmp / "runs" / "r-sub-push"
        run_dir.mkdir(parents=True)
        lab.save(
            run_dir / "plan.json",
            {
                "mode": "live",
                "task_id": "t-sub-push",
                "phase": "decode",
                "batch": 16,
                "input_len": 1024,
                "output_len": 64,
                "decode_steps": 32,
                "primary": "tpot_s",
                "rounds": 7,
                "blocks": 1,
                "noise_floor": 0.01,
                "environment": {"commit": pin["development"], "host_commit": pin["host"], "runtime": {"versions": {}}},
            },
        )
        lab.save(run_dir / "diagnosis.json", {"observation": "obs", "hypothesis": "hyp", "falsifier": "fal"})
        lab.save(
            run_dir / "change.json",
            {"action": "new", "flag": "VLLM_HUST_SUB_PUSH", "change": "opt", "test": "pytest ok", "numerical_passed": True},
        )
        lab.save(run_dir / "review.json", {"target": "ops/foo.py", "method": "fuse", "flag": "VLLM_HUST_SUB_PUSH"})

        with (
            patch.object(lab, "NODE_CFG", cfg),
            patch.object(lab, "RUNS", self.tmp / "runs"),
            patch.object(lab, "ENGINE", engine_dir),
            patch.object(hub, "HUB", clone),
        ):
            with redirect_stdout(io.StringIO()):
                lab._dispatch_hub(["task", "claim", "t-sub-push", "--push"])
            buf = io.StringIO()
            with redirect_stdout(buf):
                lab._dispatch_hub([
                    "submit", "r-sub-push", "--task", "t-sub-push", "--id", "sub-push-1", "--pre-verify", "--push"
                ])
            out = json.loads(buf.getvalue())
            self.assertTrue(out["sync"]["pushed"])

        self.assertEqual(lab.git(clone, "status", "--porcelain").decode().strip(), "")
        verify_clone = _clone_state(self.state_remote, self.tmp / "verify-sub-push")
        sub, _ = hub.load_submission("sub-push-1", verify_clone)
        self.assertEqual(sub["submission_id"], "sub-push-1")
        claims = hub.list_claims("t-sub-push", verify_clone)
        self.assertEqual(len(claims), 1)
        self.assertEqual(claims[0]["status"], "submitted")
        self.assertEqual(claims[0]["note"], "submission=sub-push-1")

    def test_validate_promote_after_rebase_supports_by_phase(self):
        from rsi_lab.lab.commands import _validate_promote_after_rebase

        author = {"node_id": "srv-a", "agent_id": "dev-1"}
        hub.create_task("t-bp", title="By phase", mode="solo", phase="decode", author=author, hub_root=self.state_repo)
        task_path = self.state_repo / "tasks" / "t-bp.json"
        task = hub._read_json(task_path)
        task.update(status="promoted", promoted_submission="sub-dec")
        hub._write_atomic(task_path, task)

        owner = {
            "id": "sub-pre",
            "phase": "both",
            "flags": ["VLLM_HUST_DUAL_PHASE"],
            "patch_sha256": "1" * 64,
            "by_phase": {
                "prefill": {"submission_id": "sub-pre", "patch_sha256": "1" * 64},
                "decode": {"submission_id": "sub-dec", "patch_sha256": "2" * 64},
            },
        }
        hub._write_atomic(self.state_repo / "registry" / "local" / "sub-pre.json", owner)

        with patch.object(hub, "HUB", self.state_repo):
            _validate_promote_after_rebase("sub-dec", "t-bp", "VLLM_HUST_DUAL_PHASE", "2" * 64, "decode")
            with self.assertRaisesRegex(ValueError, "补丁摘要"):
                _validate_promote_after_rebase("sub-dec", "t-bp", "VLLM_HUST_DUAL_PHASE", "3" * 64, "decode")
            owner["by_phase"]["decode"]["submission_id"] = "sub-other"
            hub._write_atomic(self.state_repo / "registry" / "local" / "sub-pre.json", owner)
            with self.assertRaisesRegex(ValueError, "已由其他提交占领"):
                _validate_promote_after_rebase("sub-dec", "t-bp", "VLLM_HUST_DUAL_PHASE", "2" * 64, "decode")
