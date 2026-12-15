import os
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import lab
from tools.cache_probe import probe


class CacheProbe(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.run = self.root / "original"
        self.run.mkdir()
        self.env = self.root / "env"
        self.env.write_text("python() { echo \"$VLLM_CACHE_ROOT\"; }\n")
        lab.save(self.run / "plan.json", dict(mode="live", devices="0,1", environment={}, blocks=1))
        lab.save(self.run / "arms.json", {})
        (self.run / "candidate.patch").write_bytes(b"patch")
        for arm in lab.schedule(1):
            (self.run / f"{arm}.jsonl").touch()

    def test_launcher(self):
        env = dict(os.environ, RSI_RUNTIME_ENV=str(self.env), VLLM_CACHE_ROOT=str(self.root))

        def launch(*args):
            cmd = ["bash", lab.ROOT / "launch.sh", self.run, *args]
            return Path(subprocess.check_output(cmd, env=env, text=True).splitlines()[-1])

        a, b = launch("00-0-B0"), launch("00-0-B0")
        self.assertNotEqual(a, b)
        self.assertFalse(a.exists() or b.exists())
        self.assertNotEqual(launch("profile", "--cache-probe", self.root), self.root)
        self.assertEqual(launch("00-0-B1", "--cache-probe", self.root), self.root)
        self.assertTrue(self.root.exists())

    def trial(self, calls, failure=None):
        def execute(folder, arm, plan, *, probe_cache):
            calls.append((arm, probe_cache))
            with lab.node.acquire_devices(["0", "1"], {"run": folder.name}, lab.NODE_CFG["locks_dir"]):
                if probe_cache is not None:
                    self.assertTrue(probe_cache.is_dir())
                lab.save(folder / f"{arm}.command.json", {"process_s": 90})
                log = folder / f"{arm}.log"
                log.write_text("compile cache hit" if arm.startswith("02") else "")
                if failure == "crash" and arm == "02-0-B0":
                    log.write_text("AssertionError: Kernel index 0 not found in id_to_kernel")
                    raise subprocess.CalledProcessError(1, "worker")

        def compare(a, b, plan):
            return {"mismatches": failure == "tokens" and b.name.startswith("02-0-B0")}

        with (
            patch.dict(lab.NODE_CFG, runtime_env=str(self.env), locks_dir=self.root / "locks"),
            patch.object(lab, "validate_result", return_value={"mismatches": []}),
            patch.object(lab, "git", return_value=b"patch"),
            patch.object(lab, "snapshot", return_value={}),
            patch.object(lab, "execute", execute),
            patch.object(lab, "compare", compare),
        ):
            return probe(self.run)

    def test_reuse_same_arm_only(self):
        calls = []
        output = self.trial(calls)
        caches = [x[1] for x in calls]
        self.assertEqual(caches[:2], [None, None])
        self.assertNotEqual(caches[2], caches[3])
        self.assertEqual(caches[2:4], caches[4:][::-1])
        self.assertFalse(caches[2].exists())
        self.assertTrue(lab.read(output / "cache.json")[-1]["cache_hit_log"])
        self.assertFalse((output / "manifest.json").exists())

    def test_fallback(self):
        for mode, error in (("crash", RuntimeError), ("tokens", ValueError)):
            calls = []
            with self.assertRaisesRegex(error, "kernel_idx|token"):
                self.trial(calls, mode)
            self.assertEqual(calls[-1], ("03-0-B0", None))
            self.assertFalse(calls[-2][1].exists())
        self.assertEqual(len(list(self.root.glob(".cache-probes/*/reuse_failure.json"))), 2)
