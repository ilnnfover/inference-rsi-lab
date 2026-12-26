"""Tests for standalone Git state repository support, single-repo promotion, and CAS sync."""

import io
import json
import os
import subprocess
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

from rsi_lab import hub
from rsi_lab.core import catalog
import lab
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

    def test_claim_and_sync_operate_on_state_repo_even_when_code_repo_is_dirty(self):
        # Dirty the code repo to verify state operations remain completely decoupled.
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
        claimed = hub.claim_task(
            "t-state-1",
            hub_root=self.state_repo,
            author=author,
            approach="standalone",
        )
        self.assertEqual(claimed["status"], "active")
        lab.git(self.state_repo, "add", "tasks/t-state-1.json", f"claims/t-state-1__{claimed['claim_id']}.json")
        lab.git(self.state_repo, "commit", "-qm", "claim task")
        lab.git(self.state_repo, "push", "-q", "origin", "main")
        # Code repo HEAD must NOT gain any claim commit.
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

    def test_cas_claim_push_auto_rebases_for_disjoint_tasks(self):
        author_a = {"node_id": "srv-a", "agent_id": "agent-a", "hardware_tag": "Ascend910B2"}
        author_b = {"node_id": "srv-b", "agent_id": "agent-b", "hardware_tag": "Ascend910B2"}
        for tid in ("t-disjoint-a", "t-disjoint-b"):
            hub.create_task(tid, title=tid, mode="solo", phase="decode", author=author_a, hub_root=self.state_repo)
        hub.sync_state(self.state_repo, push=True, message="seed tasks")

        clone_a = _clone_state(self.state_remote, self.tmp / "clone-a")
        clone_b = _clone_state(self.state_remote, self.tmp / "clone-b")

        cfg_a = dict(lab.NODE_CFG, node_id="srv-a", agent_id="agent-a", hardware_tag="Ascend910B2")
        cfg_b = dict(lab.NODE_CFG, node_id="srv-b", agent_id="agent-b", hardware_tag="Ascend910B2")

        buf_a = io.StringIO()
        with (
            patch.object(lab, "NODE_CFG", cfg_a),
            patch.object(hub, "HUB", clone_a),
            redirect_stdout(buf_a),
        ):
            lab._dispatch_hub(["task", "claim", "t-disjoint-a", "--push"])
        out_a = json.loads(buf_a.getvalue())
        self.assertTrue(out_a["sync"]["pushed"])

        # Node B is stale relative to origin/main, but claims a different task -> rebase + push succeeds.
        buf_b = io.StringIO()
        with (
            patch.object(lab, "NODE_CFG", cfg_b),
            patch.object(hub, "HUB", clone_b),
            redirect_stdout(buf_b),
        ):
            lab._dispatch_hub(["task", "claim", "t-disjoint-b", "--push"])
        out_b = json.loads(buf_b.getvalue())
        self.assertTrue(out_b["sync"]["pushed"])

        verify_clone = _clone_state(self.state_remote, self.tmp / "verify-disjoint")
        self.assertEqual(len(hub.list_claims("t-disjoint-a", verify_clone, active_only=True)), 1)
        self.assertEqual(len(hub.list_claims("t-disjoint-b", verify_clone, active_only=True)), 1)

    def test_cas_claim_push_blocks_concurrent_solo_race_and_rolls_back(self):
        author_a = {"node_id": "srv-a", "agent_id": "agent-a", "hardware_tag": "Ascend910B2"}
        hub.create_task("t-solo-race", title="Solo race", mode="solo", phase="decode", author=author_a, hub_root=self.state_repo)
        hub.sync_state(self.state_repo, push=True, message="seed solo task")

        clone_a = _clone_state(self.state_remote, self.tmp / "race-a")
        clone_b = _clone_state(self.state_remote, self.tmp / "race-b")

        cfg_a = dict(lab.NODE_CFG, node_id="srv-a", agent_id="agent-a", hardware_tag="Ascend910B2")
        cfg_b = dict(lab.NODE_CFG, node_id="srv-b", agent_id="agent-b", hardware_tag="Ascend910B2")

        with (
            patch.object(lab, "NODE_CFG", cfg_a),
            patch.object(hub, "HUB", clone_a),
            redirect_stdout(io.StringIO()),
        ):
            lab._dispatch_hub(["task", "claim", "t-solo-race", "--push"])

        # Node B has NOT pulled Node A's claim yet and attempts to claim the same solo task with --push.
        with (
            patch.object(lab, "NODE_CFG", cfg_b),
            patch.object(hub, "HUB", clone_b),
        ):
            with self.assertRaisesRegex(ValueError, "独占认领冲突|并发写入冲突"):
                lab._dispatch_hub(["task", "claim", "t-solo-race", "--push"])

        # Node B's local state repo must be rolled back cleanly to origin/main with ONLY Node A's claim.
        status_b = lab.git(clone_b, "status", "--porcelain").decode().strip()
        self.assertEqual(status_b, "")
        claims_b = hub.list_claims("t-solo-race", clone_b, active_only=True)
        self.assertEqual(len(claims_b), 1)
        self.assertEqual(claims_b[0]["owner"]["node_id"], "srv-a")

    def test_promote_writes_dynamic_registry_inside_standalone_state_repo_atomically(self):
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
            "t-state-promo",
            title="Atomic single-repo promote",
            mode="solo",
            phase="decode",
            target="ops/foo.py",
            method="fuse",
            hypothesis="speedup",
            workload={"phase": "decode", "batch": 16, "input_len": 1024, "output_len": 64, "decode_steps": 32},
            author=author,
            hub_root=self.state_repo,
        )
        claim = hub.claim_task("t-state-promo", author=author, hub_root=self.state_repo)

        run_dir = self.tmp / "runs" / "dev-run"
        run_dir.mkdir(parents=True)
        plan = {
            "mode": "live",
            "task_id": "t-state-promo",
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
            {
                "action": "new",
                "flag": "VLLM_HUST_STATE_PROMO",
                "change": "opt",
                "test": "pytest ok",
                "numerical_passed": True,
            },
        )
        lab.save(run_dir / "review.json", {"target": "ops/foo.py", "method": "fuse", "flag": "VLLM_HUST_STATE_PROMO"})
        patch_bytes = b"diff --git a/a.py b/a.py\n--- a/a.py\n+++ b/a.py\n@@ -1 +1 @@\n-x = 1\n+x = 2\n"
        sub = hub.publish_submission(
            run_dir,
            submission_id="sub-state-promo",
            task_id="t-state-promo",
            patch_bytes=patch_bytes,
            claim_id=claim["claim_id"],
            author=author,
            pre_verify=True,
            hub_root=self.state_repo,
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
            verify_id="ver-1",
            run_id="run-ver-1",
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
            hub_root=self.state_repo,
        )

        code_local_before = (catalog.ROOT / "registry" / "local.json").read_bytes()
        buf = io.StringIO()
        with (
            patch.object(lab, "RUNS", self.tmp / "runs"),
            patch.object(hub, "HUB", self.state_repo),
            redirect_stdout(buf),
        ):
            lab._dispatch_hub(["task", "promote", "sub-state-promo", "--push"])
            # catalog.read("local") and registry_snapshot() must immediately reflect state-repo local.json.
            local_items = catalog.read("local")
            snap = catalog.registry_snapshot()
        out = json.loads(buf.getvalue())
        self.assertTrue(out["sync"]["pushed"])
        self.assertEqual(Path(out["registry_dir"]), self.state_repo / "registry")
        self.assertTrue((self.state_repo / "registry" / "local.json").is_file())
        self.assertTrue(any(item["id"] == "sub-state-promo" for item in local_items))
        self.assertIn("sub-state-promo", snap["local.json"])
        # Code repo registry/local.json must NOT be modified at all!
        self.assertEqual((catalog.ROOT / "registry" / "local.json").read_bytes(), code_local_before)

        # Remote state repo has BOTH task promotion AND registry/local.json in the same push.
        verify_clone = _clone_state(self.state_remote, self.tmp / "verify-promo")
        self.assertEqual(hub.get_task("t-state-promo", verify_clone)["status"], "promoted")
        self.assertTrue((verify_clone / "registry" / "local.json").is_file())
