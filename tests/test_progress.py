import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from rsi_lab import hub
import lab
from rsi_lab.core import node
from rsi_lab.core.evidence import digest, evidence_files, save


class LocalProgress(unittest.TestCase):
    def setUp(self):
        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.locks = root / "locks"
        self.runs = root / "runs"
        self.run = self.runs / "d1"
        self.run.mkdir(parents=True)
        self.enterContext(patch.object(lab, "RUNS", self.runs))
        self.enterContext(patch.object(hub, "HUB", root / "hub"))
        self.enterContext(patch.dict(lab.NODE_CFG, locks_dir=str(self.locks)))
        self.plan = {"mode": "live", "phase": "decode", "input_len": 32, "devices": "2,3", "workspace": "w1"}
        save(self.run / "plan.json", self.plan)
        save(self.run / "inputs.json", {})

    def cli(self, *args):
        with patch("sys.argv", ["lab.py", *args]), patch("sys.stdout", new_callable=io.StringIO) as out:
            lab.main()
        return out.getvalue().strip()

    def status(self):
        before = evidence_files(self.runs)
        with patch.object(node, "acquire_devices") as acquire, patch.object(lab.analyst, "diagnose") as model:
            row, = json.loads(self.cli("next", "d1"))
            acquire.assert_not_called()
            model.assert_not_called()
        self.assertEqual(before, evidence_files(self.runs))
        return row

    def test_local_parent_survives_resume(self):
        hub._write_atomic(self.run / "plan.json", dict(self.plan, environment={"local_parent": "w1"}))
        self.assertEqual(self.status()["command"], "python lab.py local w1 diagnose d1 --workspace w1")

    def test_environment_failure_and_measured_verdict_are_distinct(self):
        with self.assertRaises(RuntimeError), lab.record_failure(self.run, "verify"):
            raise RuntimeError("设备不可用")
        self.assertEqual(lab.read(self.run / "failures.jsonl")["category"], "environment")
        for verdict, category in (("patch_tokens", "numerical"), ("regression", "performance")):
            hub._write_atomic(self.run / "result.json", dict(verdict=verdict))
            hub._write_atomic(self.run / "manifest.json", {
                name: digest(self.run / name) for name in ("plan.json", "result.json")})
            self.assertEqual(self.status()["category"], category)
            self.assertEqual(self.status()["stage"], "done")

    def test_resume_and_interrupt(self):
        self.assertEqual(self.status()["stage"], "diagnose")
        self.assertFalse(self.locks.exists())
        save(self.run / "diagnosis.json", {"target": "ops/gdn.py"})
        self.assertEqual(self.status()["stage"], "check")
        save(self.run / "review.json", {})
        self.assertEqual(self.status()["stage"], "implement")
        save(self.run / "change.json", {"change": "patched", "test": "ok", "numerical_passed": True})
        with node.acquire_devices(["2", "3"], {"run": "busy"}, self.locks):
            self.assertEqual(self.status()["stage"], "waiting")
        ready = self.status()
        self.assertEqual(ready["stage"], "screen")
        self.assertTrue(ready["needs_npu"])
        self.assertEqual(ready["command"], "python lab.py pipeline screen d1")
        save(self.run / "arms.json", {})
        with node.acquire_devices(["2", "3"], {"run": "d1"}, self.locks):
            self.assertEqual(self.status()["stage"], "running")
        interrupted = self.status()
        self.assertEqual(interrupted["stage"], "interrupted")
        self.assertIn("profile d1-retry", interrupted["command"])
        self.assertIn("--input-len 32", interrupted["command"])

    def test_retry_preserves_devices_and_verification_protocol(self):
        save(self.run / "arms.json", {})
        plan = dict(self.plan, verification_of="sub", blocks=6, rounds=9, node={"agent_id": "v"})
        hub._write_atomic(self.run / "plan.json", plan)
        missing = self.status()
        self.assertEqual((missing["stage"], missing["command"], missing["needs_npu"]), ("inspect", None, False))
        status = {"eligible": True, "stage": "verify", "screening": None, "latest_independent": None}
        with patch.object(lab.progress, "_retry_status", return_value=status):
            self.assertEqual(self.status()["command"], "python lab.py verify-submission sub --run d1-retry "
                             "--devices 2,3 --blocks 6 --rounds 9 --agent v")
            # A one-off Quick audit must not silently become an unscreened, automatic retry.
            decision = {"recommendation": "defer", "audit": True, "defer_reason": "quick_within_floor"}
            hub._write_atomic(self.run / "plan.json", dict(plan, confirmation_decision=decision))
            retry = self.status()
            self.assertEqual((retry["stage"], retry["needs_npu"]), ("defer", False))
        (self.runs / "d1-retry").mkdir()
        hub._write_atomic(self.run / "plan.json", dict(self.plan, combination=[{"id": "a"}, {"id": "b"}]))
        self.assertEqual(self.status()["stage"], "inspect")
        self.assertEqual(lab.progress._retry_command(self.run, lab.read(self.run / "plan.json")),
                         ["combine", "a", "b", "--run", "d1-retry2", "--devices", "2,3"])

    def test_screen_does_not_request_premature_attribution(self):
        hub._write_atomic(self.run / "plan.json", dict(self.plan, blocks=1))
        result = {"verdict": "review_signal", "sign_test_p": 0.5, "block_gains": [0.04]}
        save(self.run / "result.json", result)
        save(self.run / "manifest.json", evidence_files(self.run))
        row = self.status()
        self.assertEqual(row["stage"], "retest")
        self.assertIsNone(row["command"])
        self.assertFalse(row["needs_npu"])

    def test_incomplete_two_block_result_needs_inspection(self):
        hub._write_atomic(self.run / "plan.json", dict(self.plan, blocks=2))
        save(self.run / "result.json", {"verdict": "review_signal", "block_gains": [0.04]})
        save(self.run / "manifest.json", evidence_files(self.run))
        self.assertEqual(self.status()["stage"], "inspect")

    def test_list_and_verification_record(self):
        other = self.runs / "d2"
        other.mkdir()
        save(other / "plan.json", self.plan)
        self.assertEqual([r["run"] for r in json.loads(self.cli("next"))], ["d1", "d2"])
        hub._write_atomic(self.run / "plan.json", dict(self.plan, verification_of="s1", blocks=2))
        save(self.run / "result.json", {"verdict": "review_signal", "sign_test_p": 0.25, "block_gains": [0.04, 0.05]})
        save(self.run / "manifest.json", evidence_files(self.run))
        self.assertEqual(self.status()["stage"], "attest")
        record = {"submission_id": "s1", "run_id": "d1", "manifest_sha256": digest(self.run / "manifest.json"),
                  "attribution_verdict": "verified_faster"}
        with patch.object(hub, "list_verifications", return_value=[record]):
            self.assertEqual(self.status()["stage"], "done")
        (self.run / "result.json").write_text("{}")
        self.assertEqual(self.status()["stage"], "inspect")

    def test_local_draft_preserves_review_and_evidence(self):
        save(self.run / "diagnosis.json", {"target": "ops/gdn.py"})
        save(self.run / "result.json", {"verdict": "reject_tokens", "mismatches": [[1, 0]]})
        before = evidence_files(self.run)
        path = Path(self.cli("learn", "d1", "--draft"))
        draft = lab.read(path)
        self.assertEqual(draft["observations"][0]["mismatches"], 1)
        self.assertEqual(draft["cause"], "")
        draft["retry_when"] = "new trace"
        hub._write_atomic(path, draft)
        self.assertEqual(self.cli("learn", "d1", "--draft"), str(path))
        self.assertEqual(lab.read(path), draft)
        self.assertEqual(before, evidence_files(self.run))
        self.assertFalse(hub.HUB.exists())

    def test_failure_drafts(self):
        for name, message, kind in [
            ("lock", "设备已被本机其他任务占用", "device_busy"),
            ("missing", "NPU 不可用", "device_unavailable"),
            ("runtime", "unexpected error", "execution_error"),
        ]:
            run = self.runs / name
            run.mkdir()
            (run / "failures.jsonl").write_text(json.dumps({"stage": "verify", "error": message + " private"}))
            path = Path(self.cli("learn", name, "--draft"))
            self.assertEqual(lab.read(path)["observations"][0]["kind"], kind)
            self.assertNotIn("private", path.read_text())
        save(self.run / "change.json", {"numerical_passed": False})
        save(self.run / "attribution.json", {"verdict": "not_activated", "evidence": {"ranks": {"1": {"fallback": 2}}}})
        facts = lab.read(Path(self.cli("learn", "d1", "--draft")))["observations"]
        self.assertEqual([f["kind"] for f in facts], ["correctness_failed", "not_activated", "fallback"])
