import importlib.util
import json
import os
import sys
import tempfile
import unittest
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from tools.probes import startup_probe
from tools.tp2 import tp2_cost, tp2_pack
from tools.tp2 import tp2_pipeline as pipeline


class TP2PipelineTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.status = self.root / "status.json"
        self.enterContext(patch.dict(os.environ, {}, clear=True))

    def test_single_immutable_decision_for_both_workers(self):
        with self.assertRaises(TimeoutError):
            tp2_pack.wait_for_shards(self.status, timeout=0)
        pipeline.publish(self.status, None)
        for _ in range(2):
            self.assertIsNone(tp2_pack.wait_for_shards(self.status))
        with self.assertRaises(FileExistsError):
            pipeline.publish(self.status, self.root)
        self.assertIsNone(tp2_pack.wait_for_shards(self.status))

    def test_worker_reverts_config_and_never_retries_a_failed_load(self):
        calls = []
        config = SimpleNamespace(model_config=SimpleNamespace(model_weights=""),
                                 load_config=SimpleNamespace(load_format="auto"),
                                 parallel_config=SimpleNamespace(tensor_parallel_size=2))

        class Base:
            vllm_config = config
            rank = 0

            def load_model(self):
                calls.append((config.load_config.load_format, config.model_config.model_weights))
                if len(calls) == 2:
                    raise RuntimeError("load failed")

        source = Path(pipeline.__file__).with_name("tp2_ready.py")
        spec = importlib.util.spec_from_file_location("tp2_ready_test", source)
        mod = importlib.util.module_from_spec(spec)
        with patch.dict(sys.modules, {"vllm_ascend.worker.worker": SimpleNamespace(NPUWorker=Base)}):
            spec.loader.exec_module(mod)
        os.environ[pipeline.STATUS] = str(self.status)
        pipeline.publish(self.status, None)
        mod.PreparedWorker().load_model()
        self.status.unlink()
        pipeline.publish(self.status, self.root)
        (self.root / "release-on-load").touch()
        with self.assertRaisesRegex(RuntimeError, "load failed"):
            mod.PreparedWorker().load_model()
        self.assertEqual(calls, [("auto", ""), ("sharded_state", str(self.root))])
        self.assertEqual((config.load_config.load_format, config.model_config.model_weights), ("auto", ""))
        self.assertFalse((self.root / "loaded-0").exists())
        mod.PreparedWorker().load_model()
        self.assertTrue((self.root / "loaded-0").is_file())
        self.assertFalse((self.root / "loaded-1").exists())

    def test_native_aliases_required(self):
        name = "layer.mlp.experts._gate.weight"
        entry = {"sha256": "a" * 64, "shape": [1], "dtype": "torch.float32",
                 "aliases": [name, "layer.mlp.experts.gate.weight", "layer.mlp.gate.weight"],
                 "exact_aliases": True}
        ref = {"rank": 0, "complete": True, "tensors": {name: entry}}
        tp2_pack.verify_reference(ref, 0)
        with self.assertRaises(ValueError):
            tp2_pack.verify_reference(ref, 1)
        entry["aliases"].pop()
        with self.assertRaises(ValueError):
            tp2_pack.verify_reference(ref, 0)

    def test_only_prepared_arm_uses_barrier(self):
        arms = list(startup_probe.variants({}, 0, diagnostic="tp2-cpu"))
        self.assertEqual([a[0] for a in arms], ["start", "serial", "parallel", "again", "end"])
        self.assertEqual(arms[0][2], arms[-1][2])
        self.assertNotIn("worker_cls", arms[0][2])
        for _, compiler, config in arms[1:-1]:
            self.assertEqual(compiler, "aot")
            self.assertEqual(config["worker_cls"], "tools.tp2.tp2_ready.PreparedWorker")
            self.assertEqual(config["safetensors_load_strategy"], "lazy")

    def log(self, trial, ranks, ready=True):
        rows = [pipeline.MARKER + json.dumps({"rank": rank, "ready": ready, "wait_s": 0.0}) for rank in ranks]
        (trial / "R0.log").write_text("[sharded_state_loader.py:30] loaded\n" + "\n".join(rows))

    def test_serial_cleanup_and_single_parallel_reuse(self):
        created = []

        @contextmanager
        def prepared(*_):
            with tempfile.TemporaryDirectory(dir=self.root) as name:
                root = Path(name)
                created.append(root)
                yield SimpleNamespace(root=root, check=lambda: self.assertTrue(root.is_dir())), {"bytes": 16}

        with patch.object(tp2_pack, "prepared", prepared), pipeline.Pipeline({}, [], 2) as pipe:
            for variant in ("serial", "parallel", "again"):
                trial = self.root / variant
                trial.mkdir()
                with pipe.arm(trial):
                    status = Path(os.environ[pipeline.STATUS])
                    path = tp2_pack.wait_for_shards(status, 5)
                    self.assertEqual(path, created[-1])
                    self.assertTrue(path.is_dir())
                    self.log(trial, (1, 0))
                self.assertNotIn(pipeline.STATUS, os.environ)
                self.assertFalse(status.exists())
                self.assertEqual(path.exists(), variant == "parallel")
        self.assertEqual(len(created), 2)
        self.assertFalse(any(p.exists() for p in created))

    def test_low_memory_or_invalid_shard_is_never_counted(self):
        for name, exc in (("serial", MemoryError()), ("parallel", ValueError("digest"))):
            trial = self.root / name
            trial.mkdir()
            with patch.object(tp2_pack, "prepared", side_effect=exc), pipeline.Pipeline({}, [], 2) as pipe:
                with self.assertRaisesRegex(ValueError, "回退"), pipe.arm(trial):
                    self.assertIsNone(tp2_pack.wait_for_shards(Path(os.environ[pipeline.STATUS]), 5))
                    self.log(trial, (0, 1), ready=False)
                self.assertIsNone(pipe.held)
                self.assertNotIn(pipeline.STATUS, os.environ)

    def test_interruption_cleans_up_pending_job(self):
        closed = []

        @contextmanager
        def prepared(*_):
            try:
                yield SimpleNamespace(root=self.root, check=lambda: None), {}
            finally:
                closed.append(True)

        with (
            self.assertRaises(KeyboardInterrupt),
            patch.object(tp2_pack, "prepared", prepared),
            pipeline.Pipeline({}, [], 2) as pipe,
            pipe.arm(self.root / "parallel"),
        ):
            raise KeyboardInterrupt
        self.assertEqual(closed, [True])
        self.assertNotIn(pipeline.STATUS, os.environ)

    def test_reject_missing_and_duplicate_workers(self):
        for ranks in ((0,), (0, 0), (1, 1), (0, 1, 1)):
            self.log(self.root, ranks)
            with self.assertRaises(ValueError):
                pipeline.gates(self.root / "R0.log")

    def test_cpu_backend_environment_never_reaches_the_launcher(self):
        def threads():
            self.assertEqual(os.environ["TORCH_DEVICE_BACKEND_AUTOLOAD"], "0")
            self.assertEqual(os.environ["OPENBLAS_NUM_THREADS"], "1")
            return 192

        limits = []
        torch = SimpleNamespace(get_num_threads=threads, set_num_threads=limits.append, __version__="mock")
        os.environ["TORCH_DEVICE_BACKEND_AUTOLOAD"] = "1"
        with patch.dict(sys.modules, torch=torch):
            sys.modules.pop("torch_npu", None)
            self.assertEqual(pipeline.cpu_runtime()["threads"], 4)
            self.assertEqual(limits, [4])
            sys.modules["torch_npu"] = object()
            with self.assertRaisesRegex(ValueError, "torch_npu"):
                pipeline.cpu_runtime()
        self.assertEqual(dict(os.environ), {"TORCH_DEVICE_BACKEND_AUTOLOAD": "1"})

    def test_cost_gates_and_release_once(self):
        workloads = [{"phase": "prefill", "primary": "ttft_s", "noise_floor": 0.01}]
        arms = []
        for name, wall in (("start", 100), ("serial", 150), ("parallel", 80), ("again", 81), ("end", 102)):
            arms.append({
                "variant": name, "arm_wall_s": wall, "process_s": wall - 2, "status": "complete",
                "workloads": [{"phase": "prefill", "primary": "ttft_s", "ratio": 1.0}],
                "cpu_shards": {"wait_s": {"0": 1, "1": 2}, "release_s": 1,
                               "checks": [{"checked": 3, "native": 3, "differences": []}] * 2},
            })
        summary = {"arms": arms, "card_minutes": 20, "cpu_runtime": {"setup_s": 2}}
        cost = tp2_cost.report(summary, workloads)
        self.assertEqual(cost["1"]["saved_s"], 18)
        self.assertEqual(cost["2"]["saved_s"], 39)
        self.assertAlmostEqual(cost["1"]["saved_card_minutes"], 20 / 30)
        self.assertAlmostEqual(cost["2"]["saved_card_minutes"], 41 / 30)
        arms[3]["workloads"][0]["ratio"] = 1.02
        cost = tp2_cost.report(summary, workloads)
        self.assertEqual(cost["1"]["saved_s"], 18)
        self.assertIsNone(cost["2"]["saved_s"])
        arms[4]["workloads"][0]["ratio"] = 0.97
        self.assertIsNone(tp2_cost.report(summary, workloads)["1"]["saved_s"])
        arms[2]["cpu_shards"]["checks"][0]["differences"].append("wrong")
        with self.assertRaisesRegex(ValueError, "校验失败"):
            tp2_cost.report(summary, workloads)

    def test_memory_sampler_stops_on_exception(self):
        with self.assertRaises(RuntimeError), pipeline.memory_sample() as result:
            raise RuntimeError
        if result:
            self.assertGreaterEqual(result["peak_bytes"], result["start_bytes"])
