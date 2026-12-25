import json
import os
import subprocess
import sys
import tempfile
import threading
import unittest
from pathlib import Path
from unittest.mock import patch

from tools.probes import exit_trace as trace
from tools.probes import startup_probe

SMI = "| 5 910B2 | OK |\n| 0 | addr | 0 0 / 0 3429 / 65536 |\n| 6 910B2 | OK |\n| 0 | addr | 0 0 / 0 3426 / 65536 |\n"


class ExitTrace(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)

    def test_parent_and_escalation_are_distinct(self):
        log = self.root / "R0.log"
        log.write_text("INFO 12-15 23:59:59 Process manager: send sigterm to process EngineCore\n"
                       "Parent process exited, terminating worker queues\n"
                       "01-01 00:00:04 Executor: workers still running after grace period; sending SIGTERM count=2\n")
        events = trace.inspect(log)["signals"]
        self.assertEqual(set(events), {"core_term", "worker_term", "death_pipe"})
        self.assertEqual(events["worker_term"][0]["count"], 2)
        self.assertEqual(trace.hbm(SMI), {"5": 3429, "6": 3426})

    def test_exception_keeps_resource_evidence_and_restores_env(self):
        with (
            patch.object(trace.subprocess, "run", side_effect=OSError("device down")),
            self.assertRaisesRegex(RuntimeError, "startup failed"),
            trace.watch(self.root),
        ):
            raise RuntimeError("startup failed")
        self.assertNotIn("RSI_EXIT_TRACE", os.environ)
        recovery = json.loads((self.root / "exit/recovery.json").read_text())
        self.assertIn("device down", recovery["sample_error"])

    @unittest.skipUnless(hasattr(os, "pidfd_open"), "requires Linux pidfd")
    def test_two_real_process_exits(self):
        (self.root / "R0.log").write_text(SMI)
        script = """
import os, sys, time
from pathlib import Path
from tools import exit_trace
root = Path(os.environ["RSI_EXIT_TRACE"])
rank = int(sys.argv[1])
exit_trace.timed(lambda: time.sleep(0.02), "worker", root, rank)()
time.sleep(0.45)
"""
        with (
            patch.object(trace.subprocess, "run", return_value=subprocess.CompletedProcess([], 0, SMI)),
            trace.watch(self.root),
            subprocess.Popen([sys.executable, "-c", script, "0"]) as one,
            subprocess.Popen([sys.executable, "-c", script, "1"]) as two,
        ):
            self.assertEqual(one.wait(timeout=10), 0)
            self.assertEqual(two.wait(timeout=10), 0)
        report = json.loads((self.root / "shutdown.json").read_text())
        self.assertEqual(set(report["ranks"]), {"0", "1"})
        for row in report["ranks"].values():
            self.assertGreater(row["exit_after_cleanup_s"], 0)
            self.assertFalse(row["unfinished"])

    def test_workloads_and_variants(self):
        from rsi_lab import hub
        ids = ["task-opp-prefill-comm-overlap", "task-decode-mm-allreduce-fused"]
        fixture_hub = Path(__file__).resolve().parent / "fixtures" / "hub"
        with patch.object(hub, "HUB", fixture_hub):
            self.assertEqual([w["phase"] for w in startup_probe.load_workloads(None, ids)], ["prefill", "decode"])
            with self.assertRaises(ValueError):
                startup_probe.load_workloads(None, ids[::-1])
            with self.assertRaises(ValueError):
                startup_probe.load_workloads(self.root, ids)
        variants = list(startup_probe.variants({}, 0, diagnostic="shutdown"))
        self.assertEqual([name for name, _, _ in variants], ["start", "end"])
        self.assertTrue(all(cfg["worker_cls"].endswith("ExitWorker") for _, _, cfg in variants))
        abba = list(startup_probe.variants({}, 0, diagnostic="shutdown-gc"))
        self.assertEqual([name for name, _, _ in abba], ["start", "freeze-1", "freeze-2", "end"])
        self.assertEqual(
            [cfg["worker_cls"].split(".")[-1] for _, _, cfg in abba],
            ["ExitWorker", "FreezeExitWorker", "FreezeExitWorker", "ExitWorker"],
        )
        self.assertTrue(all(mode == "aot" for _, mode, _ in abba))
        reference, traced = startup_probe.variants({}, 0, diagnostic="subgraphs")
        self.assertNotIn("worker_cls", reference[2])
        self.assertTrue(traced[2]["worker_cls"].endswith("SubgraphWorker"))
        with self.assertRaises(ValueError):
            list(startup_probe.variants({}, 2, diagnostic="shutdown"))

    def test_freeze_requires_successful_teardown_and_live_parent(self):
        notified = threading.Event()
        seen = []
        shutdown = trace.on_clean_exit(lambda: seen.append("clean"), notified, os.getppid(), self.root, 0)
        with patch.object(trace.gc, "freeze", side_effect=lambda: seen.append("freeze")):
            shutdown()
            notified.set()
            trace.on_clean_exit(lambda: None, notified, -1, self.root, 0)()
            try:
                raise KeyboardInterrupt
            except KeyboardInterrupt:
                shutdown()
            with self.assertRaises(ZeroDivisionError):
                trace.on_clean_exit(lambda: 1 / 0, notified, os.getppid(), self.root, 0)()
            shutdown()
        self.assertEqual(seen, ["clean", "clean", "clean", "freeze"])

    def test_runtime_worker_is_a_single_unmodified_gc_run(self):
        arm, = startup_probe.variants({}, 0, diagnostic="shutdown-runtime")
        self.assertEqual(arm[:2], ("runtime", "aot"))
        self.assertEqual(arm[2]["worker_cls"], "tools.probes.exit_worker.RuntimeExitWorker")

    def test_runtime_exit_requires_ordered_events_on_both_ranks(self):
        path = self.root / "rank-1.jsonl"
        cleanup = ("queue", "npu_worker", "model_parallel", "distributed", "worker")

        def measure(phases, exited=22):
            rows = [{"pid": 17, "phase": phase, "thread": "MainThread", "edge": edge, "time": 2 * i + dt}
                    for i, phase in enumerate(cleanup + phases) for dt, edge in enumerate(("begin", "end"))]
            path.write_text("".join(json.dumps(r) + "\n" for r in rows))
            return trace.timeline(path, exited)

        runtime = trace.RUNTIME_PHASES
        complete = measure(runtime)
        self.assertEqual(complete["exit_after_cleanup_s"], 13)
        self.assertEqual(complete["runtime_start_after_cleanup_s"], 1)
        self.assertEqual(complete["exit_after_npu_shutdown_s"], 7)
        report = {"shutdown_s": 25, "ranks": {"0": complete, "1": complete}, "signals": {}}
        trace.validate_exit(report, freeze=False, runtime=True)
        for bad in [measure(()), measure(runtime[1:]), measure(runtime[::-1]),
                    measure(runtime * 2, 25), measure(runtime, 14)]:
            report["ranks"]["1"] = bad
            with self.assertRaisesRegex(ValueError, "torch_npu"):
                trace.validate_exit(report, freeze=False, runtime=True)

    def test_exit_validation(self):
        stages = ["queue", "npu_worker", "model_parallel", "distributed", "worker"]
        row = {"unfinished": [], "exit_after_cleanup_s": 2,
               "spans": [{"phase": s, "edge": "end"} for s in stages]}
        report = {"shutdown_s": 7, "ranks": {"0": row, "1": row}, "signals": {}}
        trace.validate_exit(report, freeze=False)
        with self.assertRaisesRegex(ValueError, "GC"):
            trace.validate_exit(report, freeze=True)
        row["spans"].append({"phase": "freeze_gc", "edge": "end"})
        trace.validate_exit(report, freeze=True)
        row["spans"][1]["edge"] = "error"
        with self.assertRaisesRegex(ValueError, "不完整"):
            trace.validate_exit(report, freeze=True)
