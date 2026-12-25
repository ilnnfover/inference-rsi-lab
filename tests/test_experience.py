"""Offline regressions for cross-checkout experience, no agent or accelerator."""

import io
import json
import os
import shutil
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from rsi_lab.agent import analyst
from rsi_lab.agent import experience
from rsi_lab.agent import history
from rsi_lab import hub
import lab
from rsi_lab.core import node
from rsi_lab.agent import progress
from rsi_lab.core.evidence import digest, evidence_files, save

DATA = Path(__file__).resolve().parent / "fixtures" / "hub"
SID = "gdn-prefill-v2-srv-a"


class Experience(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.dev = self.root / "dev"
        self.base = hub.ensure_layout(self.dev / "hub")
        self.peer = hub.ensure_layout(self.root / "peer/hub")
        self.run = self.peer.parent / "runs/old"
        self.run.mkdir(parents=True)
        self.next = self.dev / "runs/new"
        self.next.mkdir(parents=True)
        self.rules = self.dev / "rules"
        self.enterContext(patch.multiple(hub, ROOT=self.dev, HUB=self.base))
        self.enterContext(patch.object(lab, "RUNS", self.next.parent))
        self.enterContext(patch.object(analyst, "ROOT", self.dev))
        self.enterContext(
            patch.dict(
                os.environ,
                RSI_RUNS_DIR=str(self.next.parent),
                RSI_NODE_CONFIG=str(self.dev / "node.local.json"),
                RSI_HISTORY_HUBS=str(self.peer),
            )
        )
        self.devices = self.enterContext(patch.object(node, "acquire_devices"))
        self.agent = self.enterContext(patch.object(analyst, "_invoke_msagent"))
        sub = json.loads((DATA / "submissions" / SID / "submission.json").read_text())
        self.plan = dict(
            sub["workload"],
            mode="live",
            node={"hardware_tag": "Ascend910B2"},
            environment={
                "commit": sub["base_commit"],
                "host_commit": sub["host_commit"],
                "model_files": {"config.json": "a" * 64},
            },
        )
        save(self.next / "plan.json", self.plan)
        save(self.next / "profile.json", {"raw": "raw"})
        save(self.run / "plan.json", self.plan)
        save(self.run / "review.json", {"flag": "qwen35_vector", "method": "vector", "target": "ops/linear.py"})
        self.sub = sub

    def tearDown(self):
        self.devices.assert_not_called()
        self.agent.assert_not_called()

    def refs(self, **kwargs):
        return history.references(dict(self.plan, **kwargs), {}, self.base, self.rules)

    def copy_submission(self, dest, *, verified):
        shutil.copytree(DATA / "submissions" / SID, dest / "submissions" / SID)
        shutil.copy(DATA / "tasks" / (self.sub["task_id"] + ".json"), dest / "tasks")
        if verified:
            shutil.copy(next((DATA / "verifications").glob(SID + "__*.json")), dest / "verifications")

    def test_no_task_recover_verification_once_across_replicas(self):
        self.copy_submission(self.base, verified=False)
        self.copy_submission(self.peer, verified=True)
        before = evidence_files(self.peer)
        self.assertNotIn("task_id", self.plan)
        (ref,) = self.refs()
        self.assertTrue(ref["source"].startswith("verifications/"))
        self.assertIn("L4=verified_faster", ref["excerpt"])
        self.assertIn("gain=3.46%", ref["excerpt"])
        analyst.prepare(self.next, self.dev)
        self.assertIn(ref["source"], progress.history_refs(self.next))
        with patch("sys.stdout", new_callable=io.StringIO) as out:
            lab._main(["history", "new", "--limit", "1"])
        self.assertEqual(json.loads(out.getvalue()), [ref])
        self.assertNotIn(str(self.root), out.getvalue())
        self.assertEqual(evidence_files(self.peer), before)
        self.assertEqual(lab.read(self.next / "plan.json"), self.plan)
        self.assertFalse(self.refs(batch=33))
        self.assertFalse(self.refs(node={"hardware_tag": "other"}))
        self.assertFalse(self.refs(environment=dict(self.plan["environment"], host_commit="other")))
        (path,) = (self.peer / "verifications").glob("*.json")
        hub._write_atomic(path, dict(lab.read(path), gains={"ttft_s": 0.55}))
        self.assertNotIn("L4=", str(self.refs()))

    def test_scenario_uses_verifier_hardware_for_each_measurement(self):
        self.copy_submission(self.peer, verified=True)
        path = next((self.peer / "verifications").glob("*.json"))
        v = lab.read(path)
        v["verifier"]["hardware_tag"] = v["hardware_tag"] = "Ascend910B3"
        v["binding_sha256"] = hub.verification_binding_sha256(v)
        hub._write_atomic(path, v)
        source = "verifications/" + path.stem
        self.assertNotIn(source, {r["source"] for r in self.refs()})
        (ref,) = self.refs(node={"hardware_tag": "Ascend910B3"})
        self.assertEqual(ref["source"], source)
        self.assertIn("Ascend910B3", ref["excerpt"])

    def test_l4_update_beats_unattested_copy_of_the_same_verification(self):
        self.copy_submission(self.base, verified=True)
        self.copy_submission(self.peer, verified=True)
        (path,) = (self.base / "verifications").glob("*.json")
        old = lab.read(path)
        old.update(attribution_verdict=None, attribution_sha256=None, attribution_binding_sha256=None)
        old["binding_sha256"] = hub.verification_binding_sha256(old)
        hub._write_atomic(path, old)
        with patch.dict(os.environ, RSI_HISTORY_HUBS=""):
            (local,) = self.refs()
            self.assertTrue(local["source"].startswith("verifications/"))
            self.assertNotIn("L4=", local["excerpt"])
        (merged,) = self.refs()
        self.assertIn("L4=verified_faster", merged["excerpt"])

    def test_cli_persists_and_clears_only_local_sources(self):
        del os.environ["RSI_HISTORY_HUBS"]
        self.copy_submission(self.peer, verified=True)
        self.assertFalse(self.refs())
        with patch("sys.stdout", new_callable=io.StringIO):
            lab._main(["node", "init", "--history-hub", str(self.peer)])
            self.assertEqual(len(self.refs()), 1)
            lab._main(["node", "init", "--clear-history-hubs"])
            self.assertFalse(self.refs())

    def test_private_parent_isolation_and_bad_sources(self):
        self.copy_submission(self.peer, verified=True)
        private = self.root / "runs/.local-hubs/secret/head"
        private.mkdir(parents=True)
        self.assertFalse(history.references(self.plan, {}, private, self.rules))
        self.assertFalse(self.refs(environment=dict(self.plan["environment"], local_parent="secret")))
        plan = dict(self.plan, environment=dict(self.plan["environment"], local_parent="secret"))
        hub._write_atomic(self.run / "plan.json", plan)
        with self.assertRaises(RuntimeError), lab.record_failure(self.run, "verify"):
            raise RuntimeError("oom")
        self.assertFalse((self.run.parent / ".experience").exists())
        os.environ["RSI_HISTORY_HUBS"] = os.pathsep.join([str(private), str(self.root / "missing")])
        self.assertFalse(self.refs())

    def test_failed_experiment_and_retry_do_not_leak_log_or_overwrite_evidence(self):
        with self.assertRaises(RuntimeError), lab.record_failure(self.run, "verify"):
            raise RuntimeError("out of memory /root/private.log token=sensitive")
        (ref,) = self.refs()
        self.assertIn("out_of_memory", ref["excerpt"])
        self.assertNotIn("gain", ref["excerpt"])
        (path,) = (self.run.parent / ".experience").glob("*.json")
        self.assertNotIn("sensitive", path.read_text())
        self.assertNotIn("/root", path.read_text())
        self.assertIsNone(lab.read(path)["acceptance_passed"])
        self.assertFalse(
            self.refs(environment=dict(self.plan["environment"], model_files={"config.json": "b" * 64}))
        )
        self.assertFalse(self.refs(phase="decode"))
        self.assertTrue(self.refs(flag="qwen35_vector", batch=2))
        self.assertTrue(self.refs(target="vllm_ascend/ops/linear.py", batch=2))
        self.assertTrue(self.refs(method="vector", batch=2))
        path.write_text("{")
        self.assertFalse(self.refs())
        with (
            patch.object(experience, "_write", side_effect=OSError("read only")),
            patch("sys.stderr", new_callable=io.StringIO),
            self.assertRaisesRegex(ValueError, "original"),
            lab.record_failure(self.run, "verify"),
        ):
            raise ValueError("original")

    def test_quick_is_diagnostic_and_invalid_comparisons_have_no_gain(self):
        case = {"requests": 32, "planned": 32, "next": "needs_full_verify", "mismatches": [], "gain_vs_R0": 0.002}
        candidate = {"cases": [case], "recommendation": "defer", "patch_sha256": "c" * 64}
        trial = self.root / "trial"
        trial.mkdir()
        save(trial / "manifest.json", {})
        args = (trial, {"workloads": [self.plan]}, candidate)
        experience.remember(self.run, pipeline=args)
        (ref,) = self.refs()
        self.assertIn("Quick", ref["excerpt"])
        self.assertIn("defer", ref["excerpt"])
        self.assertIn("+0.20%", ref["excerpt"])
        for bad in ({"mismatches": [1]}, {"next": "unstable_reference"}, {"requests": 31}):
            candidate["cases"] = [dict(case, **bad)]
            experience.remember(self.run, pipeline=args)
            (ref,) = self.refs()
            self.assertNotIn("gain", ref["excerpt"])
            self.assertNotIn("verified_faster", ref["excerpt"])

    def test_timing_l4_update_and_integrity(self):
        (self.run / "candidate.patch").write_bytes(b"candidate")
        result = {
            "verdict": "review_signal",
            "mismatches": [],
            "gains": {"ttft_s": 0.048},
            "noise": {"ttft_s": 0.01},
        }
        save(self.run / "result.json", result)
        save(self.run / "manifest.json", evidence_files(self.run))
        frozen = digest(self.run / "manifest.json")
        experience.remember(self.run, result=result)
        self.assertIn("gain=4.80%", self.refs()[0]["excerpt"])
        save(self.run / "attribution.json", {"verdict": "not_activated"})
        experience.remember(self.run, result=result, attribution="not_activated")
        (ref,) = self.refs()
        self.assertIn("L4=not_activated", ref["excerpt"])
        self.assertNotIn("gain=", ref["excerpt"])
        self.assertEqual(digest(self.run / "manifest.json"), frozen)
        (path,) = (self.run.parent / ".experience").glob("*.json")
        hub._write_atomic(path, dict(lab.read(path), gains={"ttft_s": 0.9}))
        self.assertFalse(self.refs())

    def test_reviewed_decision_in_scope_only(self):
        hub.add_note(
            "reviewed",
            kind="decision",
            phase="prefill",
            target="ops/linear.py",
            title="review",
            body="not a result",
            hub_root=self.peer,
            rsi={
                "history_refs": [
                    {
                        "action": "retried",
                        "reason": "new implementation",
                        "changed": "new grid",
                        "outcome": "inconclusive",
                    }
                ]
            },
        )
        (self.peer / "notes" / "corrupt.json").write_text("{")
        (ref,) = self.refs(target="ops/linear.py")
        self.assertIn("retried (inconclusive)", ref["excerpt"])
        self.assertIn("new grid", ref["excerpt"])
        self.assertFalse(self.refs(target="ops/unrelated.py"))
