import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import lab
from rsi_lab import hub
from tests.multiagent_fixture import MultiAgentFixture
from tools.quick import quick_submissions


class HubViews(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.enterContext(patch.object(hub, "HUB", self.root / "shared"))

    def test_private_queries_do_not_leak_into_default_hub(self):
        private = self.root / "private"
        for name, root in [("shared", hub.HUB), ("private", private)]:
            owner = {"agent_id": name, "node_id": "server"}
            hub.create_task(name, title=name, phase="decode", author=owner, hub_root=root)
            hub.add_note(name, kind="dead_end", title=name, body="observed", author=owner, hub_root=root)

        for name, root in [("private", private), ("shared", None)]:
            with self.subTest(name=name):
                task, = hub.board(root)["tasks"]
                self.assertEqual(task["task_id"], name)
                overview = hub.explore(root, phase="decode")
                self.assertEqual(overview["suggested_next_actions"][0]["items"], [name])


class ColdStartAlerts(MultiAgentFixture):
    def _cli(self, *args, error=None):
        # Load the fixture registry without pre-importing test modules or Quick tools.
        script = (
            "import sys, lab\nfrom pathlib import Path\n"
            "lab.catalog.REGISTRY = Path(sys.argv.pop(1))\n"
            "lab.main()"
        )
        proc = subprocess.run(
            [sys.executable, "-c", script, str(self.registry), *args],
            cwd=lab.ROOT, capture_output=True, text=True, timeout=20,
            env={"RSI_NODE_CONFIG": str(self.root / "node.local.json"), "RSI_HUB_DIR": str(self.hub_root)},
        )
        if error:
            self.assertNotEqual(proc.returncode, 0)
            self.assertIn(error, proc.stderr)
            return
        self.assertEqual(proc.returncode, 0, proc.stderr)
        return json.loads(proc.stdout)

    def test_corrupt_region_blocks_explore_confirmation_and_promotion(self):
        self._use_local_lab()
        sub = self._candidate("gdn", workload={"blocks": 1})
        preview = ("pipeline", "confirm", "gdn", "--preview")
        self.assertEqual(self._cli(*preview)["planned_starts"], 10)
        trial = self.runs / ".regions/trial-1"
        (trial / "baseline").mkdir(parents=True)
        lab.save(trial / "baseline/plan.json", {"environment": {
            "commit": sub["base_commit"], "host_commit": sub["host_commit"],
        }})
        lab.save(trial / "batch.json", {"candidates": [
            {"patch_sha256": sub["patch_sha256"], "flag": sub["flag"]},
        ]})
        lab.save(trial / "manifest.json", {})
        alternate = self.root / "external" / "hub"
        alternate.parent.mkdir()
        alternate.symlink_to(self.hub_root, target_is_directory=True)
        with patch.object(hub, "HUB", alternate):
            self.assertEqual(quick_submissions.pending_groups(), [])
        with patch.object(hub, "_REGION_ALERTS_PROVIDER", None), self.assertRaisesRegex(ValueError, "区域预筛"):
            hub.board(runs_dir=self.runs)
        self.assertEqual(self._cli("explore")["suggested_next_actions"][0]["stage"], "inspect")
        self.assertEqual(self._cli("board")["submission_actions"][0]["stage"], "inspect")
        plan = self._cli(*preview)
        self.assertEqual((plan["stage"], plan["recommendation"], plan["planned_starts"]),
                         ("inspect", "blocked", 0))
        self.assertIn("integrity_error", plan["token_alerts"][0])
        self._verification(sub, "finished", hit="verified_faster")
        before = lab.evidence_files(self.hub_root)
        self._cli("task", "promote", "gdn", error="inspect")
        self.assertEqual(lab.evidence_files(self.hub_root), before)
        self.assertEqual(lab.catalog.read("local"), [])
