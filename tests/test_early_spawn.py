import io
import json
import multiprocessing as mp
import os
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from tools import early_spawn as early
from tools import spawn_entry as entry
from tools import spawn_probe as probe


def report_to_parent(conn, value):
    conn.send((os.getpid(), mp.parent_process().pid, value, os.environ.get("RSI_HANDOFF_TEST")))
    assert conn.recv() == "close"


def start_workers(queue, value):
    ctx = mp.get_context("spawn")
    children = []
    for index in range(2):
        reader, writer = ctx.Pipe()
        proc = ctx.Process(name=f"worker{index}", target=report_to_parent, args=(writer, value + index), daemon=True)
        proc.start()
        writer.close()
        children.append((reader, proc))
    for reader, proc in children:
        assert reader.poll(15)
        queue.put((proc.pid, reader.recv()))
        reader.send("close")
        reader.close()
        proc.join(15)
        assert proc.exitcode == 0


def spec(target, **kwargs):
    return {"module": target.__module__, "target": target.__qualname__, **kwargs}


@unittest.skipUnless(sys.platform == "linux", "Linux only")
class EarlySpawnTests(unittest.TestCase):
    def setUp(self):
        self.ctx = mp.get_context("spawn")
        base = Path(__file__).resolve().parent
        paths = os.pathsep.join((str(base.parent), str(base), os.environ.get("PYTHONPATH", "")))
        patcher = patch.dict(os.environ, {"PYTHONPATH": paths, "RSI_HANDOFF_TEST": "before"})
        patcher.start()
        self.addCleanup(patcher.stop)

    def test_two_level_handoff_with_real_queue_pipe_and_sentinels(self):
        children = {f"worker{i}": spec(report_to_parent) for i in range(2)}
        specs = {"core": spec(start_workers, children=children, env={"RSI_HANDOFF_TEST": "ready"})}
        queue = self.ctx.Queue()
        self.addCleanup(queue.close)
        original = mp.context.SpawnProcess._Popen
        capture = io.StringIO()
        with redirect_stdout(capture), early.prepared(specs):
            os.environ["RSI_HANDOFF_TEST"] = "ready"
            proc = self.ctx.Process(name="core", target=start_workers, args=(queue, 42))
            proc.start()
            proc.join(25)
            self.assertEqual(proc.exitcode, 0)
            for i in range(2):
                pid, result = queue.get(timeout=5)
                self.assertEqual(result, (pid, proc.pid, 42 + i, "ready"))
        self.assertIn("prepared core", capture.getvalue())
        self.assertIs(mp.context.SpawnProcess._Popen, original)

    def test_stale_environment_or_timeout_uses_normal_spawn(self):
        for timeout in (0.000001, 10):
            with self.subTest(timeout=timeout):
                capture = io.StringIO()
                reader, writer = self.ctx.Pipe()
                with redirect_stdout(capture), early.prepared({"test": spec(report_to_parent)}, timeout=timeout):
                    if timeout == 10:
                        os.environ["RSI_HANDOFF_TEST"] = "changed"
                    proc = self.ctx.Process(name="test", target=report_to_parent, args=(writer, "once"))
                    proc.start()
                    writer.close()
                    self.assertTrue(reader.poll(10))
                    self.assertEqual(reader.recv(), (proc.pid, os.getpid(), "once", os.environ["RSI_HANDOFF_TEST"]))
                    reader.send("close")
                    reader.close()
                    proc.join(10)
                    self.assertEqual(proc.exitcode, 0)
                self.assertIn("fallback test", capture.getvalue())

    def test_unclaimed_slot_is_reaped_on_exception(self):
        original = early._Slot
        slots = []

        def capture(*args):
            slot = original(*args)
            slots.append(slot.pid)
            return slot

        with (
            patch.object(early, "_Slot", side_effect=capture),
            self.assertRaisesRegex(RuntimeError, "cancelled"),
            early.prepared({"unused": spec(start_workers)}),
        ):
            raise RuntimeError("cancelled")
        self.assertEqual(len(slots), 1)
        with self.assertRaises(ChildProcessError):
            os.waitpid(slots[0], os.WNOHANG)

    def test_failure_during_transfer_never_retries_work(self):
        with (
            patch.object(mp.context.SpawnProcess, "_Popen") as normal,
            patch.object(early.reduction, "sendfds", side_effect=BrokenPipeError),
            early.prepared({"test": spec(report_to_parent)}),
            self.assertRaises(BrokenPipeError),
        ):
            self.ctx.Process(name="test", target=report_to_parent).start()
        normal.assert_not_called()


class QuickSpawnTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.plan = {
            "mode": "live", "quick": True, "early_spawn": {"spawn_entry.py": "sha"},
            "quick_compile_cache": False, "reuse_model_info": True, "order": ["R0", "00-0-B1"],
            "screen_workloads": [{"phase": "decode"}],
            "engine": {"tensor_parallel_size": 2, "language_model_only": True,
                       "safetensors_load_strategy": "lazy"},
        }
        self.enterContext(patch.dict(os.environ, clear=True))
        self.enterContext(patch.object(sys, "version_info", (3, 12)))

    def launch(self, arm, **changes):
        (self.root / "plan.json").write_text(json.dumps(dict(self.plan, **changes)))
        return entry.quick_context(self.root, arm)

    def test_reject_outside_eligible_pair_before_import(self):
        with patch.object(entry, "prepared") as prepare:
            for change in ({"quick": False}, {"mode": "verify"}, {"order": ["00-0-B1"]},
                           {"early_spawn": False}, {"tp2_shards": {}}, {"quick_compile_cache": True},
                           {"reuse_model_info": False}, {"engine": dict(self.plan["engine"], tensor_parallel_size=1)}):
                with self.subTest(change=change), self.assertRaises(ValueError):
                    self.launch("00-0-B1", **change)
            with self.assertRaises(ValueError):
                self.launch("profile")
            prepare.assert_not_called()

    def test_same_preparation_for_both_arms_without_previous_record(self):
        os.environ.update(LD_LIBRARY_PATH="/runtime", ASCEND_RT_VISIBLE_DEVICES="0,1",
                          VLLM_CACHE_ROOT="/per-arm", PYTHONPATH="/engine")
        with (patch.object(entry, "prepared") as prepare, patch.object(entry, "library_prefix", return_value="/cv:"),
              patch.object(entry.getpass, "getuser", return_value="local")):
            for arm in ("R0", "00-0-B1"):
                self.launch(arm)
                self.assertEqual(os.environ["VLLM_DISABLE_COMPILE_CACHE"], "1")
                self.assertEqual(os.environ["VLLM_USE_AOT_COMPILE"], "1")
            self.assertEqual(prepare.call_count, 2)
            self.assertEqual(*prepare.call_args_list)
            core = prepare.call_args.args[0][entry.CORE]
        self.assertIn((core["module"], core["target"]), entry.TARGETS[entry.CORE])
        self.assertTrue(core["check_runtime"])
        self.assertEqual(set(core["env"]), entry.ALLOWED)
        self.assertEqual(core["env"]["LD_LIBRARY_PATH"], "/cv:/runtime")
        self.assertEqual(Path(core["env"]["TORCHINDUCTOR_CACHE_DIR"]).name, "torchinductor_local")
        self.assertEqual(set(core["children"]), set(entry.RANKS))
        for spec in core["children"].values():
            self.assertEqual(spec["env"], {"LD_LIBRARY_PATH": "/cv:/cv:/runtime"})
            self.assertTrue(spec["check_runtime"])
        self.assertEqual(os.environ["LD_LIBRARY_PATH"], "/runtime")
        self.assertFalse(set(os.environ).intersection(entry.IMPORT_DEFAULTS))
        self.assertEqual(list(self.root.iterdir()), [self.root / "plan.json"])

    def test_explicit_configuration_is_inherited_without_overrides(self):
        os.environ.update(TORCHINDUCTOR_CACHE_DIR="/private", TORCHINDUCTOR_COMPILE_THREADS="3")
        with patch.object(entry, "library_prefix", return_value="/cv:"):
            env = entry.quick_specs()[entry.CORE]["env"]
        self.assertNotIn("TORCHINDUCTOR_CACHE_DIR", env)
        self.assertNotIn("TORCHINDUCTOR_COMPILE_THREADS", env)

    def test_unavailable_or_ambiguous_runtime_falls_back_without_spawning(self):
        with (redirect_stdout(io.StringIO()) as out, patch.object(early, "_Slot") as slot,
              patch.object(entry.subprocess, "check_output") as probe):
            for value in (None, "", "relative:", "/one:/two:", "/bad", "/bad\x00:"):
                probe.return_value = json.dumps(value).encode()
                with self.launch("R0"):
                    pass
            probe.side_effect = entry.subprocess.TimeoutExpired("cv2", 5)
            with self.launch("00-0-B1"):
                pass
            with patch.object(sys, "version_info", (3, 13)), self.launch("R0"):
                pass
            self.assertEqual(probe.call_count, 7)
            slot.assert_not_called()
        self.assertEqual(out.getvalue().count("RSI spawn fallback"), 8)


class ProbeTests(unittest.TestCase):
    def test_record_and_replay_the_actual_core_entrypoint(self):
        cores = [
            ("vllm.v1.engine.core", "EngineCoreProc.run_engine_core"),
            ("vllm_ascend.patch.platform.patch_dyntra_lb_core", "_dyntra_lb_run_engine_core"),
        ]
        worker = ("vllm.v1.executor.multiproc_executor", "WorkerProc.worker_main")
        for core in cores:
            with self.subTest(core=core), tempfile.TemporaryDirectory() as tmp:
                folder = Path(tmp)
                with patch.object(mp.context.SpawnProcess, "_Popen") as launch, entry.record(folder):
                    for name, (module, target) in {entry.CORE: core, **dict.fromkeys(entry.RANKS, worker)}.items():
                        fn = SimpleNamespace(__module__=module, __qualname__=target)
                        mp.context.SpawnProcess._Popen(SimpleNamespace(name=name, _target=fn))
                    self.assertEqual(launch.call_count, 3)
                spec = entry.specs(folder)[entry.CORE]
                self.assertEqual((spec["module"], spec["target"]), core)
                for rank in entry.RANKS:
                    child = spec["children"][rank]
                    self.assertEqual((child["module"], child["target"]), worker)
                    self.assertTrue(child["check_runtime"])
                self.assertTrue(spec["check_runtime"])

    def test_reject_unknown_target_during_record_and_preload(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            with patch.object(mp.context.SpawnProcess, "_Popen") as launch, entry.record(folder):
                with self.assertRaisesRegex(ValueError, "unexpected spawn target"):
                    mp.context.SpawnProcess._Popen(SimpleNamespace(name=entry.CORE, _target=start_workers))
                launch.assert_not_called()
            settings = {"module": "other", "target": "_dyntra_lb_run_engine_core", "env": {}}
            (folder / "EngineCore.env.json").write_text(json.dumps(settings))
            with self.assertRaisesRegex(ValueError, "unexpected recorded spawn target"):
                entry.specs(folder)

    def test_hub_workloads_without_local_captures(self):
        tasks = ["task-opp-prefill-comm-overlap", "task-decode-mm-allreduce-fused"]
        workloads = probe.load_workloads({}, [], tasks)
        self.assertEqual([w["phase"] for w in workloads], ["prefill", "decode"])
        with self.assertRaisesRegex(ValueError, "依次提供"):
            probe.load_workloads({}, [], tasks[::-1])
        with self.assertRaisesRegex(ValueError, "两个采集目录"):
            probe.load_workloads({}, [Path("ignored")], tasks)
        stale = dict(probe.lab.hub.get_task(tasks[0]), workload_sha256="stale")
        with patch.object(probe.lab.hub, "get_task", return_value=stale), self.assertRaisesRegex(ValueError, "哈希"):
            probe.load_workloads({}, [], tasks)

    def test_decorated_log_and_token_mismatch(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "0").mkdir()
            plan = {"rounds": 3, "screen_workloads": [
                {"phase": "prefill", "primary": "ttft_s", "batch": 1, "rounds": 3, "input_len": 8, "output_len": 1},
            ]}
            (root / "R1.log").write_text(
                "RSI spawn prepared EngineCore\n(EngineCore pid=10) RSI spawn prepared VllmWorker-0\n"
                "(EngineCore pid=10) RSI spawn prepared VllmWorker-1\n"
                "Loaded model info for class vllm.model_executor.models.qwen3_5.Qwen3_5MoeForConditionalGeneration from cache\n"
            )
            (root / "R1.timing.json").write_text(json.dumps({
                "before_engine_s": 1, "engine_init_s": 2, "warmup_s": 1, "measurement_s": 2, "rounds": 3,
            }))
            rows = [{"batch": 1, "round": i, "prompt_sha256": "x", "output_tokens_per_s": 2,
                     "requests": [{"tokens": [42], "ttft_s": .5}]} for i in range(3)]
            data = "\n".join(map(json.dumps, rows))
            (root / "0/R0.jsonl").write_text(data)
            (root / "0/R1.jsonl").write_text(data)
            row = probe.analyze(root, "R1", "early", plan, root, 7)
            self.assertEqual(set(row["prepared"]), probe.EXPECTED)
            self.assertTrue(row["model_info_hit"])
            self.assertEqual(row["primary_drift"], [0])
            (root / "0/R1.jsonl").write_text(data.replace("[42]", "[77]", 1))
            with self.assertRaisesRegex(ValueError, "token"):
                probe.analyze(root, "R1", "early", plan, root, 7)
            self.assertEqual(json.loads((root / "mismatch.json").read_text())["mismatches"], [[0, 0]])

    def test_capture_excludes_unspecified_env(self):
        self.assertEqual(entry.changes({"OTHER": "a"}, {"OTHER": "a", "TORCHINDUCTOR_COMPILE_THREADS": "1"}),
                         {"TORCHINDUCTOR_COMPILE_THREADS": "1"})
        with self.assertRaises(ValueError):
            entry.changes({}, {"ASCEND_RT_VISIBLE_DEVICES": "1,0"})
        with tempfile.TemporaryDirectory() as tmp:
            settings = {"module": "vllm.v1.engine.core", "target": "EngineCoreProc.run_engine_core",
                        "env": {"PYTHONPATH": "other"}}
            (Path(tmp) / "EngineCore.env.json").write_text(json.dumps(settings))
            with self.assertRaisesRegex(ValueError, "invalid launch settings"):
                entry.specs(Path(tmp))

    def test_cache_pairing_fallback_and_reference_drift(self):
        rows = [{"mode": mode, "arm": arm, "process_s": t, "model_info_hit": arm == "R1",
                 "prepared": list(probe.EXPECTED) if mode == "early" else [], "fallback": [],
                 "primary_drift": [0, 0]} for (mode, arm), t in zip(probe.ORDER, (300, 254, 240, 277), strict=True)]
        workloads = [{"noise_floor": .01}, {"noise_floor": .02}]
        result = probe.summarize(rows, workloads)
        self.assertIsNone(result["acceptance_passed"])
        self.assertEqual(result["process_saved_s"], {"miss": 46, "hit": 37})
        for i, key, bad in ((1, "fallback", ["core"]), (1, "prepared", []), (2, "model_info_hit", None),
                            (3, "primary_drift", [0, -.03])):
            with self.subTest(key=key), patch.dict(rows[i], {key: bad}):
                self.assertIsNone(probe.summarize(rows, workloads)["process_saved_s"])
        with self.assertRaises(ValueError):
            probe.summarize(rows[:3], workloads)
