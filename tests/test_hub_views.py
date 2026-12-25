import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from rsi_lab import hub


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
                profile, = hub.agent_capability_profiles(root)["profiles"]
                self.assertEqual(profile["observed_agents"], [name])
                overview = hub.explore(root, phase="decode")
                self.assertEqual(overview["suggested_next_actions"][0]["items"], [name])

    def test_verification_totals_use_one_read_per_report_and_refresh_next_time(self):
        record = {"submission_id": "s", "independent": True, "verdict": "review_signal",
                  "verifier": {"agent_id": "reviewer", "node_id": "b"}}
        with patch.object(hub, "list_verifications", side_effect=[[record], [record, dict(record, verdict="reject_tokens")]]):
            first, = hub.agent_capability_profiles()["profiles"]
            second, = hub.agent_capability_profiles()["profiles"]
        counts = "code_review_and_verification"
        self.assertEqual(first[counts]["independent_verifications_run"], 1)
        self.assertEqual(first[counts]["bugs_or_regressions_caught"], 0)
        self.assertEqual(second[counts]["independent_verifications_run"], 2)
        self.assertEqual(second[counts]["bugs_or_regressions_caught"], 1)
