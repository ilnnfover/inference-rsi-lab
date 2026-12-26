import json
import os
import unittest
from pathlib import Path
from unittest.mock import patch

import lab
from rsi_lab.core import node
from rsi_lab.core.evidence import save
from tests.hub_fixture import write_arm
from tests.multiagent_fixture import MultiAgentFixture
from tools.probes import startup_probe


class StartupProbes(MultiAgentFixture):
    def test_startup_probe_only_loads_workloads_and_checks_tokens(self):
        self._use_local_lab()
        Path(self.node_cfg["runtime_env"]).touch()
        workload = {"batch": 1, "input_len": 32, "output_len": 2, "phase": "decode", "primary": "tpot_s",
                    "rounds": 3, "noise_floor": 0.01, "blocks": 2, "decode_steps": 1}
        save(self.runs / "plan.json", {"quick": True, "screen_workloads": [workload], "engine": {"model": "foreign"}})
        calls = []

        def execute(run, arm, plan, *, source):
            self.assertEqual(arm, "R0")
            self.assertNotEqual(source, self.seed_engine)
            self.assertEqual(len(node._HELD_LOCKS), 2)
            self.assertEqual(plan["engine"]["model"], str(self.model_dir))
            calls.append(run.name)
            write_arm(run / "0/R0.jsonl", tokens=(1, 3) if mismatch and run.name == "lazy" else (1, 2))
            save(run / "R0.command.json", {"exit_code": 0, "process_s": 200})
            save(run / "R0.timing.json", {"rounds": 3, "measurement_s": 1, "warmup_s": 1, "engine_init_s": 180})
            compile_log = (
                "torch.compile took 50 s in total\nInitial profiling/warmup run took 1.5 s\n"
                if plan["startup_compiler"] == "aot" else
                "torch.compile and initial profiling/warmup run together took 47.3 s in total\n"
            )
            (run / "R0.log").write_text(
                "vLLM's torch.compile cache is disabled.\nGraph capturing finished in 16 secs\n"
                "Loading weights took 28 seconds\nModel runner load_model total time: 33 seconds\n" + compile_log
            )

        with patch.object(lab, "doctor", return_value={"extensions": {}}), patch.object(lab, "execute", execute):
            mismatch = False
            folder = startup_probe.probe(self.runs, "0,1")
            summary = lab.read(folder / "summary.json")
            self.assertEqual(calls, ["start", "lazy", "jit-lazy", "jit", "end"])
            self.assertEqual([r["compile_and_first_run_s"] for r in summary["arms"]], [51.5, 51.5, 47.3, 47.3, 51.5])
            self.assertIsNone(summary["acceptance_passed"])
            calls.clear()
            mismatch = True
            with self.assertRaisesRegex(ValueError, "分歧"):
                startup_probe.probe(self.runs, "0,1")
            self.assertEqual(calls, ["start", "lazy"])
        self.assertEqual(node.inspect_locks(self.locks), {})

    @unittest.skipUnless(hasattr(os, "memfd_create"), "requires Linux memfd")
    def test_tp2_probe_seals_shards_and_releases_them_on_error(self):
        from tools.tp2 import tp2_cache

        self._use_local_lab()
        Path(self.node_cfg["runtime_env"]).touch()
        workload = {"batch": 1, "input_len": 32, "output_len": 2, "phase": "decode", "primary": "tpot_s",
                    "rounds": 3, "noise_floor": 0.01, "blocks": 2, "decode_steps": 1}
        save(self.runs / "plan.json", {"quick": True, "screen_workloads": [workload]})
        calls = []
        roots = []

        def execute(run, arm, plan, *, source):
            self.assertEqual(arm, "R0")
            self.assertEqual(plan["startup_compiler"], "aot")
            self.assertIs(plan["quick_compile_cache"], False)
            config = plan["engine"]
            calls.append(run.name)
            if run.name == "fill":
                self.assertEqual(config["worker_cls"], "tools.tp2.tp2_export.ExportWorker")
                root = Path(os.environ["RSI_TP2_EXPORT_DIR"])
                roots.append(root)
                for rank in range(2):
                    with (root / tp2_cache.PART.format(rank=rank, part=0)).open("r+b") as out:
                        out.write(bytes([rank]))
            else:
                self.assertNotIn("RSI_TP2_EXPORT_DIR", os.environ)
                self.assertNotIn("worker_cls", config)
            if run.name.startswith("reuse-"):
                self.assertEqual(config["load_format"], "sharded_state")
                self.assertEqual(Path(config["model_weights"]), roots[-1])
                shards = sorted(roots[-1].iterdir())
                self.assertEqual([p.read_bytes() for p in shards], [b"\0", b"\1"])
                with self.assertRaises(PermissionError), shards[0].open("r+b", buffering=0) as out:
                    out.write(b"X")
                if tamper == "link":
                    shards[0].unlink()
                    shards[0].symlink_to(shards[1])
            else:
                self.assertEqual(config["safetensors_load_strategy"], "lazy")
                self.assertNotIn("model_weights", config)
            write_arm(run / "0/R0.jsonl", tokens=(1, 2))
            save(run / "R0.command.json", {"exit_code": 0, "process_s": 200})
            save(run / "R0.timing.json", {"rounds": 3, "measurement_s": 1, "warmup_s": 1, "engine_init_s": 180})
            evidence = ""
            if run.name == "fill":
                evidence = "TP2 export rank=0 parts=1 export_s=2.00\nTP2 export rank=1 parts=1 export_s=2.33\n"
            elif run.name.startswith("reuse-") and tamper != "loader":
                evidence = "[sharded_state_loader.py:157] Loading weights took 5 seconds\n"
            (run / "R0.log").write_text(
                "vLLM's torch.compile cache is disabled.\nGraph capturing finished in 16 secs\n"
                "Loading weights took 28 seconds\nModel runner load_model total time: 33 seconds\n"
                "torch.compile took 50 s in total\nInitial profiling/warmup run took 1.5 s\n" + evidence
            )

        with (
            patch.object(lab, "doctor", return_value={"extensions": {}}),
            patch.object(lab, "execute", execute),
            patch.object(tp2_cache, "memory_available", return_value=20 * tp2_cache.GIB),
        ):
            tamper = False
            folder = startup_probe.probe(self.runs, "0,1", tp2_shards=True)
            self.assertEqual(calls, ["start", "fill", "reuse-1", "reuse-2", "end"])
            self.assertFalse(roots[-1].exists())
            summary = lab.read(folder / "summary.json")
            self.assertEqual(summary["arms"][1]["shards"], {
                "parts": 2, "bytes": 2, "export_s": {"0": 2.0, "1": 2.33},
            })
            self.assertIsNone(summary["acceptance_passed"])
            for mode, reason in [("link", "TP2 分片发生变化"), ("loader", "缺少 sharded_state")]:
                tamper = mode
                calls.clear()
                with self.assertRaisesRegex(ValueError, reason):
                    startup_probe.probe(self.runs, "0,1", tp2_shards=True)
                self.assertEqual(calls, ["start", "fill", "reuse-1"])
                self.assertFalse(roots[-1].exists())
        self.assertEqual(node.inspect_locks(self.locks), {})

    @unittest.skipUnless(hasattr(os, "memfd_create"), "requires Linux memfd")
    def test_tp2_probe_requires_memory_and_both_ranks(self):
        from tools.tp2 import tp2_cache

        self._use_local_lab()
        engine = lab.engine_config()
        with self.assertRaisesRegex(ValueError, "BF16 TP2"), tp2_cache.temporary_shards(
            dict(engine, tensor_parallel_size=4)
        ):
            self.fail("unexpected TP4 export")
        with (
            patch.object(tp2_cache, "memory_available", return_value=0),
            self.assertRaisesRegex(ValueError, "内存不足"),
            tp2_cache.temporary_shards(engine),
        ):
            self.fail("allocated shards without memory")
        with (
            patch.object(tp2_cache, "memory_available", return_value=20 * tp2_cache.GIB),
            tp2_cache.temporary_shards(engine, parts=1) as shards,
        ):
            with self.assertRaisesRegex(ValueError, "不能同时启用"):
                list(startup_probe.variants(engine, 2, shards))
            with self.assertRaisesRegex(RuntimeError, "interrupted"), shards.exporting():
                raise RuntimeError("interrupted")
            self.assertNotIn("RSI_TP2_EXPORT_DIR", os.environ)
            with (shards.root / tp2_cache.PART.format(rank=0, part=0)).open("r+b") as out:
                out.write(b"rank 0")
            with self.assertRaisesRegex(ValueError, "缺少 TP2"):
                shards.seal(self.root / "R0.log")
        self.assertFalse(shards.root.exists())
        for fd in shards.files.values():
            with self.assertRaises(OSError):
                os.fstat(fd)

    @unittest.skipUnless(hasattr(os, "memfd_create"), "requires Linux memfd")
    def test_tp2_probe_requires_complete_rank_export_logs(self):
        from tools.tp2 import tp2_cache

        self._use_local_lab()
        log = self.root / "R0.log"
        for evidence, reason in [
            ("", "双卡导出计时"),
            ("TP2 export rank=1 parts=2 export_s=1.99", "导出分片数量"),
        ]:
            with (
                patch.object(tp2_cache, "memory_available", return_value=20 * tp2_cache.GIB),
                tp2_cache.temporary_shards(lab.engine_config(), parts=1) as shards,
            ):
                log.write_text("TP2 export rank=0 parts=1 export_s=1.24\n" + evidence)
                for path in shards.files:
                    with path.open("r+b") as out:
                        out.write(b"part")
                with self.assertRaisesRegex(ValueError, reason):
                    shards.seal(log)

    @unittest.skipUnless(hasattr(os, "memfd_create"), "requires Linux memfd")
    def test_tp2_writev_offsets_sizes_and_short_write(self):
        from tools.tp2.tp2_cache import write_safetensors

        fd = os.memfd_create("rsi-vector-test")
        self.addCleanup(os.close, fd)
        tensors = {
            "scale": ("F32", (), memoryview(b"1234")),
            "weight": ("BF16", (1, 3), memoryview(b"abcdef")),
            "empty": ("BF16", (0,), memoryview(b"")),
        }
        with patch.object(os, "sysconf", return_value=2):
            write_safetensors(fd, tensors)
        data = os.pread(fd, 4096, 0)
        size = int.from_bytes(data[:8], "little")
        self.assertEqual(size % 8, 0)
        self.assertEqual(json.loads(data[8:8 + size]), {
            "scale": {"dtype": "F32", "shape": [], "data_offsets": [0, 4]},
            "weight": {"dtype": "BF16", "shape": [1, 3], "data_offsets": [4, 10]},
            "empty": {"dtype": "BF16", "shape": [0], "data_offsets": [10, 10]},
        })
        self.assertEqual(data[8 + size:], b"1234abcdef")
        for dtype, shape in [("I64", (1,)), ("BF16", (3,))]:
            with self.assertRaisesRegex(ValueError, "类型或尺寸"):
                write_safetensors(fd, {"bad": (dtype, shape, memoryview(b"1234"))})
        with patch.object(os, "writev", return_value=1), self.assertRaisesRegex(OSError, "未完整写入"):
            write_safetensors(fd, tensors)
