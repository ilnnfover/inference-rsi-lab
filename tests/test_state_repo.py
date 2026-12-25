"""Tests for standalone Git state repository support (hub/.git decoupled from code repo)."""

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
import lab
from tests.hub_fixture import init_git_repo


class StandaloneStateRepoTests(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.code_repo = init_git_repo(self.tmp / "code")
        (self.code_repo / "README.md").write_text("code\n")
        lab.git(self.code_repo, "add", "README.md")
        lab.git(self.code_repo, "commit", "-qm", "init code")

        self.state_remote = self.tmp / "state-remote.git"
        subprocess.run(["git", "init", "--bare", "-q", str(self.state_remote)], check=True)
        self.state_repo = self.code_repo / "hub"
        init_git_repo(self.state_repo)
        hub.ensure_layout(self.state_repo)
        (self.state_repo / "README.md").write_text("state\n")
        lab.git(self.state_repo, "add", "README.md")
        lab.git(self.state_repo, "commit", "-qm", "init state")
        lab.git(self.state_repo, "remote", "add", "origin", str(self.state_remote))
        lab.git(self.state_repo, "push", "-qu", "origin", "main")

    def test_git_root_detects_standalone_state_repo_vs_monorepo(self):
        self.assertEqual(hub.git_root(self.state_repo), self.state_repo)
        monorepo_hub = self.tmp / "mono" / "hub"
        monorepo_hub.mkdir(parents=True)
        self.assertEqual(hub.git_root(monorepo_hub), self.tmp / "mono")

    def test_resolve_hub_root_respects_env_and_node_config(self):
        custom = self.tmp / "custom-state"
        with patch.dict(os.environ, {"RSI_HUB_DIR": str(custom)}):
            self.assertEqual(hub.resolve_hub_root(), custom.resolve())
        with patch.dict(os.environ, {"RSI_HUB_DIR": ""}):
            self.assertEqual(hub.resolve_hub_root({"hub_dir": str(custom)}), custom.resolve())
            self.assertEqual(hub.resolve_hub_root({"hub_dir": ""}), hub.ROOT / "hub")

    def test_atomic_claim_and_sync_operate_on_state_repo_even_when_code_repo_is_dirty(self):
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
        lab.git(self.state_repo, "add", "tasks/t-state-1.json")
        lab.git(self.state_repo, "commit", "-qm", "add task")
        lab.git(self.state_repo, "push", "-q", "origin", "main")

        claimed = hub.atomic_claim_git(
            self.code_repo,
            "t-state-1",
            hub_root=self.state_repo,
            author=author,
            approach="standalone",
        )
        self.assertTrue(claimed["atomic_pushed"])
        # Code repo HEAD must NOT gain any claim commit.
        code_log = lab.git(self.code_repo, "log", "--format=%s").decode().splitlines()
        self.assertEqual(code_log, ["init code"])
        # State repo HEAD must record the claim commit.
        state_log = lab.git(self.state_repo, "log", "-1", "--format=%s").decode().strip()
        self.assertIn("Claim task t-state-1", state_log)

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
