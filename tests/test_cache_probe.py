import json
import os
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import lab
from tools.probes import cache_audit
from tools.probes.cache_probe import cache_key, check_log, probe
from tools.replay import subgraphs


class CacheProbe(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.run = self.root / "original"
        self.run.mkdir()
        self.env = self.root / "env"
        self.env.write_text("python() { echo \"$VLLM_CACHE_ROOT\"; }\n")
        lab.save(self.run / "plan.json", {"mode": "live", "devices": "0,1", "environment": {}, "blocks": 1, "engine": {}})
        lab.save(self.run / "arms.json", {"B0": {"switch": False}, "B1": {"switch": True}})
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

    def trial(self, calls, failure=None, *, reverse=False, trace_arm=None):
        def execute(folder, arm, plan, *, probe_cache):
            calls.append((arm, probe_cache))
            with lab.node.acquire_devices(["0", "1"], {"run": folder.name}, lab.NODE_CFG["locks_dir"]):
                reuse = arm.startswith("02")
                lines = [f"torch.compile took {10 if reuse else 35} s in total"]
                if plan.get("subgraph_probe"):
                    self.assertNotIn("cache_probe", plan)
                    self.assertEqual(plan["engine"]["worker_cls"], "tools.replay.subgraph_worker.SubgraphWorker")
                    for rank in range(2):
                        event = {"rank": rank, "range": [1, 8192], "encoder": False, "index": 0, "count": 1,
                                 "outcome": "compiled", "key": None, "key_calls": 0, "backend_s": 5 + rank}
                        lines.append(f"(Worker_TP{rank} pid=123) " + subgraphs.MARKER + json.dumps(event))
                if probe_cache is not None:
                    self.assertTrue(probe_cache.is_dir())
                    lines.append(f"probe VLLM_CACHE_ROOT={probe_cache}")
                    model = probe_cache / "torch_compile_cache/torch_aot_compile/key/rank_0_0/model"
                    if not reuse:
                        model.parent.mkdir(parents=True)
                        if failure == "empty":
                            lines.append(f"unable to save AOT compiled function to {model}: failure")
                        else:
                            risky = failure == "triton" and arm.endswith("B0")
                            model.write_bytes(b"\x80triton_kernel_wrapper_functional" if risky else b"abc")
                            lines.append(f"saved AOT compiled function to {model}")
                        if failure == "drift" and arm.endswith("B0"):
                            old = probe_cache.parent / "B1" / model.relative_to(probe_cache)
                            old.write_bytes(b"changed")
                    else:
                        lines.append(f"Directly load AOT compilation from path {model}")
                lab.save(folder / f"{arm}.command.json", {"process_s": 68 if reuse else 90, "exit_code": 0})
                log = folder / f"{arm}.log"
                log.write_text("\n".join(lines))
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
            return probe(self.run, reverse=reverse, trace_arm=trace_arm)

    def test_trace_uses_one_isolated_arm(self):
        calls = []
        output = self.trial(calls, trace_arm="B1")
        self.assertEqual(calls, [("00-0-B1", None)])
        report = lab.read(output / "subgraphs.json")
        self.assertEqual([g["backend_s"] for g in report["groups"]], [5, 6])
        self.assertEqual(report["phases"]["compile_s"], 35)
        self.assertIsNone(report["phases"]["profile_s"])
        self.assertFalse((output / "summary.json").exists())
        self.assertNotIn("worker_cls", lab.read(self.run / "plan.json")["engine"])
        with self.assertRaisesRegex(ValueError, "隔离"):
            self.trial(calls, trace_arm="B0", reverse=True)

    def test_reuse_same_arm_only(self):
        calls = []
        output = self.trial(calls)
        caches = [x[1] for x in calls]
        self.assertEqual(caches[:2], [None, None])
        self.assertNotEqual(caches[2], caches[3])
        self.assertEqual(caches[2:4], caches[4:][::-1])
        self.assertFalse(caches[2].exists())
        self.assertTrue(lab.read(output / "cache.json")[-1]["cache_hit_log"])
        summary = lab.read(output / "summary.json")["B0"]
        self.assertTrue(summary["observed_fill_load"])
        self.assertEqual(summary["process_saved_s"], 22)
        self.assertEqual(summary["compile_saved_s"], 25)
        self.assertLessEqual(summary["estimated_two_start_net_s"], 22)
        self.assertFalse((output / "manifest.json").exists())

    def test_reverse(self):
        calls = []
        self.trial(calls, reverse=True)
        self.assertEqual([arm[-2:] for arm, _ in calls], ["B1", "B0", "B0", "B1", "B1", "B0"])
        self.assertEqual(calls[2][1], calls[5][1])

    def test_no_reusable_artifact(self):
        calls = []
        output = self.trial(calls, "empty")
        self.assertEqual(len(calls), 4)
        self.assertEqual(lab.read(output / "summary.json")["B0"], {"skipped": "no_compiled_artifact"})

    def test_preflight_rejects_before_loading(self):
        for mode, kind, error in (("triton", "B0", RuntimeError), ("drift", "B1", ValueError)):
            calls = []
            with self.assertRaisesRegex(error, "kernel_idx|缓存或配置"):
                self.trial(calls, mode)
            self.assertNotIn("02-0-" + kind, [arm for arm, _ in calls])
            self.assertEqual(calls[-1], ("03-0-" + kind, None))
            output = next(self.root.glob(f".cache-probes/*/03-0-{kind}.cache.json")).parent
            self.assertTrue((output / "reuse_failure.json").is_file())
            self.assertTrue((output / "01-0-B0.cache.json").is_file())
            self.assertFalse((output / "summary.json").exists())

    def test_key_invalidates(self):
        original = [{"shape": [1, 16]}, "B0", {"flag": 0}, b"patch", {"driver": "1"}]
        key = cache_key(*original)
        for i, replacement in enumerate(({"shape": [2, 16]}, "B1", {"flag": 1}, b"other", {"driver": "2"})):
            changed = original.copy()
            changed[i] = replacement
            self.assertNotEqual(key, cache_key(*changed))

    def test_miss_is_not_a_hit(self):
        log = self.root / "R0.log"
        log.write_text(
            "(Worker_TP0 pid=11) torch.compile took 41.0 s in total\n"
            "(Worker_TP1 pid=12) torch.compile took 57.2 s in total\n"
            "npugraph_ex cache miss for key foo (file absent or not saved), recompiling\n"
            "Directly load the compiled graph(s) for compile range (1, 8192) from the cache, took 41.0 s\n"
            "Failed loading graph from cache\n"
            "Compiling model again due to a load failure from /tmp/rank_1_0/model, reason: EOF\n"
            "unable to save AOT compiled function to /tmp/rank_0_0/model: save failure\n"
            "triton_kernel_wrapper_mutation(kernel_idx = 0)\n"
        )
        result = cache_audit.audit([log])
        self.assertEqual(set(result["logs_with_event"]),
                         {"backend_miss", "manager_load", "aot_load_failed", "aot_save_failed"})
        row = result["logs"][str(log)]
        self.assertIsNone(row["cache_hit_log"])
        self.assertEqual(row["compile_s"], 57.2)
        self.assertEqual(row["compile_by_rank_s"], {"0": 41.0, "1": 57.2})
        self.assertEqual(row["events"][-1]["rank"], 0)

    def test_wrong_cache_path(self):
        log = self.root / "R0.log"
        for wrong in (self.root.with_name(self.root.name + "-other"), self.root / "torch_compile_cache/../.."):
            log.write_text(f"probe VLLM_CACHE_ROOT={self.root}\nLoaded npugraph_ex compilation cache from {wrong}/x")
            with self.assertRaisesRegex(ValueError, "路径"):
                check_log(log, self.root)
        log.write_text("compile cache hit")
        with self.assertRaisesRegex(ValueError, "启动器"):
            check_log(log, self.root)

    def test_index_error_inside_load_warning(self):
        log = self.root / "R0.log"
        log.write_text(
            "Compiling model again due to a load failure from /tmp/rank_1_0/model, "
            "reason: Kernel index 0 not found in id_to_kernel\n"
        )
        with self.assertRaisesRegex(RuntimeError, "kernel_idx"):
            check_log(log)

    def test_inventory_distinguishes_graph_dump_from_artifact(self):
        folder = self.root / "torch_compile_cache/hash/rank_0_0/backbone"
        folder.mkdir(parents=True)
        (folder / "computation_graph.py").write_text("triton_kernel_wrapper_mutation(kernel_idx=0)")
        (folder / "vllm_compile_cache.py").write_text("raise RuntimeError('do not execute')")
        graph = folder / "artifact_compile_range_1_8192_subgraph_0"
        graph.write_bytes(b"data")
        result = cache_audit.audit([], self.root)["cache"]
        self.assertEqual(result["index_markers"], {"graph_dump": 1})
        self.assertFalse(result["blocked"])
        self.assertEqual(result["artifacts"], [graph.relative_to(self.root).as_posix()])
        graph.write_bytes(b"x" * (1024 * 1024 - 1) + b"kernel_idx")
        self.assertEqual(cache_audit.audit([], self.root)["cache"]["blocked"], result["artifacts"])
        (folder / "alias").symlink_to(graph)
        with self.assertRaisesRegex(ValueError, "链接"):
            cache_audit.inventory(self.root)

    def test_fallback(self):
        for mode, error in (("crash", RuntimeError), ("tokens", ValueError)):
            calls = []
            with self.assertRaisesRegex(error, "kernel_idx|token"):
                self.trial(calls, mode)
            self.assertEqual(calls[-1], ("03-0-B0", None))
            self.assertFalse(calls[-2][1].exists())
        self.assertEqual(len(list(self.root.glob(".cache-probes/*/reuse_failure.json"))), 2)
