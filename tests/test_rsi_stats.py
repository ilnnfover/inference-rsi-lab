import json
import tempfile
import unittest
from pathlib import Path

from rsi_lab import hub
from rsi_lab.core import node


def proof(run):
    return f"runs/{run}/manifest.json#" + "a" * 64


class ImprovementStats(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.owner = node.identity({"node_id": "dev", "agent_id": "solo", "model_name": "test-model"})

    def stats(self, **filters):
        data = hub.agent_capability_profiles(self.root, **filters)
        json.dumps(data, allow_nan=False)
        profile, = data["profiles"]
        return profile["self_improvement"]

    def note(self, name, stage="tested", *, outcomes=(), history=(), change="commit", test="ok", owner=None):
        checks = []
        refs = [proof(name)]
        for i, outcome in enumerate(outcomes):
            run = f"{name}-{i}"
            row = {"run": run, "observation": "checked next task", "context": "same", "comparable": True,
                   "condition": "plan mismatch", "outcome": outcome, "evidence": proof(run)}
            if isinstance(outcome, dict):
                row.update(outcome)
            checks.append(row)
            refs.append(proof(run))
        record = hub.add_note(name, kind="decision", title="case", body="issue", author=owner or self.owner,
                              run_id=name, evidence_refs=refs, hub_root=self.root)
        item = {"type": "workflow", "condition": "plan mismatch", "stage": stage,
                "change_ref": change, "test": test, "followups": checks}
        record["rsi"] = {"context": "same", "history_refs": list(history), "improvement": item if stage else None}
        hub._write_atomic(self.root / "notes" / f"{name}.json", record)

    def test_legacy_and_no_samples(self):
        for kind in ("dead_end", "decision"):
            hub.add_note(kind, kind=kind, title="old", body="old", author=self.owner, hub_root=self.root)
        before = hub.agent_capability_profiles(self.root)["profiles"][0]
        empty = before.pop("self_improvement")
        self.assertEqual(empty["improvements_proposed"], 0)
        self.assertEqual(empty["history_by_source"], {})
        self.assertNotIn("score", empty)
        self.note("unit")
        after = hub.agent_capability_profiles(self.root)["profiles"][0]
        stats = after.pop("self_improvement")
        self.assertEqual(before, after)
        self.assertEqual(stats["pending_validation"], 1)
        self.assertEqual(stats["improvements_effective"], 0)

    def test_stages_and_conflicting_followups(self):
        self.note("idea", "proposed", change="", test="")
        self.note("built", "implemented", test="")
        self.note("waiting", "pending_validation")
        self.note("good", outcomes=["effective", "effective"])
        self.note("bad", outcomes=["regressed"])
        self.note("same", outcomes=["neutral"])
        self.note("varied", outcomes=["effective", "regressed"])
        self.note("removed", "withdrawn", outcomes=["effective"])
        self.note("broken", "failed")
        stats = self.stats(agent="solo")
        self.assertEqual(stats["improvements_proposed"], 9)
        self.assertEqual(stats["improvements_implemented"], 8)
        self.assertEqual(stats["improvements_tested"], 5)
        for field in ("effective", "regressed", "neutral", "mixed", "withdrawn", "failed"):
            self.assertEqual(stats["improvements_" + field], 1)
        self.assertEqual(stats["pending_validation"], 1)
        self.assertEqual(stats["followup_counts"]["effective"], 3)
        good = next(i for i in stats["improvements"] if i["run_id"] == "good")
        self.assertIn(proof("good-1"), good["evidence_refs"])

    def test_unknown_incomparable_and_missing_change(self):
        self.note("unknown", outcomes=[
            {"outcome": "effective", "evidence": None},
            {"outcome": "effective", "observation": ""},
            {"outcome": "effective", "context": "another build"},
            {"outcome": "regressed", "condition": "new shape"},
            {"outcome": "regressed", "comparable": False},
            "inconclusive",
        ])
        self.note("unbound", change="", outcomes=["effective"])
        stats = self.stats()
        self.assertEqual(stats["followup_counts"], {"incomparable": 3, "unknown": 4})
        self.assertEqual(stats["improvements_effective"], 0)
        self.assertEqual(stats["improvements_regressed"], 0)
        self.assertEqual(stats["pending_validation"], 1)

    def test_decision_source_and_agent_filter(self):
        row = {"source": "notes/n", "action": "retried", "reason": "new shape",
               "changed": "batch", "outcome": "misleading"}
        self.note("r1", None, history=[row])
        self.note("r2", None, history=[dict(row, action="adopted", outcome="supported")])
        self.note("r3", None, history=[dict(row, outcome="")], owner=dict(self.owner, agent_id="peer"))
        stats = self.stats(agent="solo")
        source = stats["history_by_source"]["notes/n"]
        self.assertEqual(stats["history_decisions"], 2)
        self.assertEqual(source["actions"], {"retried": 1, "adopted": 1})
        self.assertEqual(source["outcomes"], {"misleading": 1, "supported": 1})
        self.assertEqual(source["records"][0]["evidence_refs"], [proof("r1")])
        self.assertEqual(self.stats(model="test-model")["history_decisions"], 3)
        self.assertEqual(self.stats(agent="peer")["history_by_source"]["notes/n"]["outcomes"], {"pending": 1})

    def test_unverified_legacy_references_and_pending_decisions(self):
        row = {"source": "notes/n", "action": "adopted", "reason": "matched"}
        self.note("old", outcomes=["effective"], history=[
            dict(row, outcome=""), dict(row, outcome="supported"), dict(row, outcome="inconclusive")
        ])
        path = self.root / "notes/old.json"
        record = json.loads(path.read_text())
        record["evidence_refs"] = [proof("old-0")] + [
            f"runs/old/{name}#" + "a" * 64 for name in ("change.json", "failures.jsonl", "attribution.json")
        ]
        for failure in (None, "runs/old/change.json#" + "b" * 64, record["evidence_refs"][-1]):
            with self.subTest(failure=failure):
                record["rsi"]["failure_evidence"] = failure
                hub._write_atomic(path, record)
                stats = self.stats()
                self.assertEqual(stats["history_by_source"]["notes/n"]["outcomes"],
                                 {"pending": 1, "inconclusive": 2})
                self.assertEqual(stats["improvements_effective"], 0)
                self.assertEqual(stats["pending_validation"], 1)
                self.assertEqual(stats["followup_counts"], {"unknown": 1})
