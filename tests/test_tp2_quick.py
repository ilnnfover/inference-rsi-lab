import json
import os
import tempfile
import threading
import unittest
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from tools.quick import quick_submissions, quick_value
from tools.tp2 import tp2_pack, tp2_pipeline, tp2_quick


class QuickShardsTest(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.enterContext(patch.dict(os.environ, {}, clear=True))
        self.released = threading.Event()
        self.pipeline = tp2_pipeline.Pipeline({}, [], workers=2)

    @contextmanager
    def prepared(self, *_):
        try:
            with tempfile.TemporaryDirectory(dir=self.root) as name:
                yield SimpleNamespace(root=Path(name), check=lambda: self.assertTrue(Path(name).exists())), {"bytes": 16}
        finally:
            self.assertFalse(Path(name).exists())
            self.released.set()

    def load(self, arm, *, native=False):
        status = Path(os.environ[tp2_pipeline.STATUS])
        root = tp2_pack.wait_for_shards(status, 2)
        if native:
            self.assertIsNone(root)
        else:
            self.assertTrue(root.is_dir())
        lines = [tp2_pipeline.MARKER + json.dumps({"rank": r, "ready": not native, "wait_s": 0.0}) for r in (0, 1)]
        if not native:
            lines.append("[sharded_state_loader.py:120] loaded")
        (self.root / f"{arm}.log").write_text("\n".join(lines))
        return status, root

    def first(self, *, native=False):
        with self.pipeline.arm(self.root, quick_arm="R0"):
            status, root = self.load("R0", native=native)
            self.assertFalse(status.with_name("release-on-load").exists())
        self.assertFalse(status.exists())
        return root

    def test_both_ranks_finish_before_release_during_final_launch(self):
        with self.pipeline, patch.object(tp2_pack, "prepared", self.prepared):
            original = self.first()
            self.assertTrue(original.exists())
            with self.pipeline.arm(self.root, quick_arm="00-0-B1"):
                status, root = self.load("00-0-B1")
                self.assertEqual(root, original)
                self.assertTrue(status.with_name("release-on-load").exists())
                status.with_name("loaded-1").touch()
                self.assertFalse(self.released.wait(0.15))
                self.assertTrue(original.exists())
                status.with_name("loaded-0").touch()
                self.assertTrue(self.released.wait(2))
                self.assertFalse(original.exists())
            self.assertIsNone(self.pipeline.held)
            self.assertNotIn(tp2_pipeline.STATUS, os.environ)
            data = self.pipeline.results["again"]
            self.assertEqual(data["release_tail_s"], 0)
            self.assertGreater(data["release_lead_s"], 0)

    def test_unconfirmed_final_load_fails_closed_and_reclaims_at_scope_exit(self):
        with (
            self.assertRaisesRegex(ValueError, "加载完成"),
            self.pipeline,
            patch.object(tp2_pack, "prepared", self.prepared),
        ):
            self.first()
            with self.pipeline.arm(self.root, quick_arm="00-0-B1"):
                status, _ = self.load("00-0-B1")
                status.with_name("loaded-0").touch()
        self.assertTrue(self.released.is_set())
        self.assertNotIn(tp2_pipeline.STATUS, os.environ)

    def test_interruption_preserves_error_without_waiting_for_dead_worker(self):
        with (
            self.assertRaises(KeyboardInterrupt),
            self.pipeline,
            patch.object(tp2_pack, "prepared", self.prepared),
        ):
            self.first()
            with self.pipeline.arm(self.root, quick_arm="00-0-B1"):
                raise KeyboardInterrupt
        self.assertTrue(self.released.is_set())
        self.assertNotIn(tp2_pipeline.STATUS, os.environ)

    def test_failed_preparation_reverts_both_processes(self):
        with self.pipeline, patch.object(tp2_pack, "prepared", side_effect=MemoryError):
            self.first(native=True)
            with self.pipeline.arm(self.root, quick_arm="00-0-B1"):
                status, _ = self.load("00-0-B1", native=True)
                self.assertFalse(status.with_name("release-on-load").exists())
            self.assertTrue(all(r.get("fallback") for r in self.pipeline.results.values()))
            self.assertIsNone(self.pipeline.held)

    def test_only_reviewed_patch_and_single_switch(self):
        flag, digest, base, host = next(iter(tp2_quick.REVIEWED))
        sub = {"flag": flag, "patch_sha256": digest, "base_commit": base, "host_commit": host}
        baseline = {"env": {}, "additional_config": {"old": False}}
        candidate = dict(baseline, additional_config={"old": False, flag: True})
        self.assertTrue(tp2_quick.compatible(sub, baseline, candidate))
        for field in sub:
            self.assertFalse(tp2_quick.compatible(dict(sub, **{field: "changed"}), baseline, candidate))
        self.assertFalse(tp2_quick.compatible(sub, baseline, dict(candidate, env={"other": "1"})))
        self.assertFalse(tp2_quick.compatible(sub, baseline, dict(candidate, additional_config={flag: True})))
        common = {"baseline": baseline, "engine": {}}
        sub["flag"] = "VLLM_HUST_BF16_WEIGHT_NZ"
        self.assertIsNone(tp2_quick.select(self.root, common, [sub]))
        self.assertNotIn("worker_cls", common["engine"])
        self.assertEqual(common["tp2_shards"]["fallback"], "unreviewed_patch_or_switch")

    def test_changed_reference_stops_before_launch(self):
        from rsi_lab.core.evidence import digest

        path = self.root / "reference"
        path.write_text("one")
        pair = tp2_quick.Pair({}, [], {"audit": (self.root, [path.name])}, {"audit": {path.name: digest(path)}}, {})
        trial = SimpleNamespace(engine=self.root, plan={"environment": {"source": str(self.root)}})
        pair.check(trial)
        path.write_text("two")
        with self.assertRaisesRegex(ValueError, "变化"), pair.launch(trial, "R0"):
            self.fail("unverified reference")

    def test_missing_calibration_selects_unmodified_engine_before_lock(self):
        flag, digest, base, host = next(iter(tp2_quick.REVIEWED))
        sub = {"flag": flag, "patch_sha256": digest, "base_commit": base, "host_commit": host, "workload": {}}
        engine = {"model": str(self.root), "dtype": "bfloat16", "tensor_parallel_size": 2}
        common = {"baseline": {"additional_config": {}}, "devices": "0,1", "engine": engine}
        with (
            patch.object(tp2_quick.lab.catalog, "switches", return_value={"additional_config": {flag: True}}),
            patch.object(tp2_quick.lab.hub, "canonical_workload", return_value={}),
            patch.object(tp2_quick.lab, "snapshot", return_value={}),
            patch.object(tp2_pipeline, "cpu_runtime") as initialize,
        ):
            self.assertIsNone(tp2_quick.select(self.root, common, [sub]))
        initialize.assert_not_called()
        self.assertIs(common["engine"], engine)
        self.assertNotIn("worker_cls", engine)
        self.assertEqual(common["tp2_shards"]["fallback"], "invalid_native_reference")

    def test_forbid_shared_and_non_fast_launches(self):
        for options in ({}, {"shared": True, "fast_start": True}):
            with self.assertRaisesRegex(ValueError, "单补丁"):
                quick_submissions.screen([], "0,1", tp2_reference=self.root, **options)

    def test_compare_refuses_fallback_or_missing_load_evidence(self):
        flag, digest, base, host = next(iter(tp2_quick.REVIEWED))
        config = {"digests": {"scripts": {"tp2_ready.py": "checksum"}}}
        plan = {
            "tp2_shards": config, "flag": flag, "patch_sha256": digest,
            "environment": {"commit": base, "host_commit": host}, "quick_compile_cache": False,
            "engine": {"worker_cls": "tools.tp2.tp2_ready.PreparedWorker", "language_model_only": True,
                       "safetensors_load_strategy": "lazy"},
            "baseline": {"additional_config": {}},
        }
        (self.root / "arms.json").write_text(json.dumps({"B1": {"additional_config": {flag: True}}}))
        checks = [{"checked": 1, "native": 1, "differences": []}] * 2
        stages = {"parallel": {"checks": checks}, "again": {"release_s": 3, "release_tail_s": 0, "release_lead_s": 5}}
        for arm, stage in (("R0", "parallel"), ("00-0-B1", "again")):
            stages[stage]["wait_s"] = {"0": 0, "1": 0}
            (self.root / f"{arm}.preparation.json").write_text(json.dumps(stages[stage]))
            lines = [tp2_pipeline.MARKER + json.dumps({"rank": r, "ready": True, "wait_s": 0}) for r in (0, 1)]
            (self.root / f"{arm}.log").write_text("\n".join([*lines, "[sharded_state_loader.py:42] loaded"]))
        run = dict(config, arms=stages, used=True)
        summary = {"tp2_shards": run, "fast_start": True}
        quick_value.check_tp2_pair(self.root, plan, summary)
        for bad in [dict(run, used=False), dict(run, digests={})]:
            with self.assertRaises(ValueError):
                quick_value.check_tp2_pair(self.root, plan, dict(summary, tp2_shards=bad))
        log = self.root / "00-0-B1.log"
        log.write_text("\n".join(lines))
        with self.assertRaisesRegex(ValueError, "加载证据"):
            quick_value.check_tp2_pair(self.root, plan, summary)
