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
                overview = hub.explore(root, phase="decode")
                self.assertEqual(overview["suggested_next_actions"][0]["items"], [name])
