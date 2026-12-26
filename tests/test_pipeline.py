import asyncio
import csv
import json
import os
import subprocess
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from rsi_lab.agent import analyst
from rsi_lab.core import catalog
import lab
import worker
from rsi_lab.core.alignment import align, scheduler_anchor
from rsi_lab.core.evidence import digest, save


def resolved_config():
    return SimpleNamespace(compilation_config=SimpleNamespace(
        cudagraph_mode="FULL_AND_PIECEWISE", cudagraph_capture_sizes=[1, 2, 4, 8],
        max_cudagraph_capture_size=8,
    ))


class Pipeline(unittest.TestCase):
    def test_qkv_launch_resolves_after_runtime_env(self):
        runtime = self.root / "runtime.env"
        runtime.write_text(
            'export VLLM_ASCEND_GDN_QKV_NORM=1\n'
            'python() { echo "${VLLM_ASCEND_GDN_QKV_NORM-unset} $VLLM_HUST_GDN_QKV_NORM"; }\n'
        )
        for flag, norm, code in (("0", "0", 0), ("1", "0", 0), ("1", "1", 2)):
            env = dict(os.environ, RSI_RUNTIME_ENV=str(runtime), VLLM_HUST_GDN_QKV_NORM=flag,
                       USE_DEFAULT_FLA_NORM=norm)
            result = subprocess.run(["bash", lab.ROOT / "launch.sh", self.root, "B1"],
                                    env=env, capture_output=True, text=True)
            self.assertEqual(result.returncode, code, result.stderr)
            if not code:
                self.assertEqual(result.stdout.strip(), f"unset {flag}")
            else:
                self.assertIn("USE_DEFAULT_FLA_NORM", result.stderr)

    def test_unified_hust_env_switches(self):
        for flag in (
            "VLLM_HUST_GDN_DECODE_PREPROCESS",
            "VLLM_HUST_GDN_PREFILL_FUSED",
            "VLLM_HUST_MOE_DECODE_DISPATCH",
            ["VLLM_HUST_GDN_PREFILL_FUSED", "VLLM_HUST_MOE_DECODE_DISPATCH"],
        ):
            keys = [flag] if isinstance(flag, str) else flag
            for active in (False, True):
                settings = catalog.switches(flag, active)
                self.assertFalse(any(k.startswith("qwen35_") for k in settings["additional_config"]))
                for k in keys:
                    self.assertEqual(settings["env"][k], "1" if active else "0")
        with self.assertRaises(ValueError):
            catalog.switches("qwen35_gdn_prefill_fused", True)
        good_envs = 'import os\nenv_variables = {\n    "VLLM_HUST_FOO": lambda: os.getenv("VLLM_HUST_FOO", "0") == "1",\n}\n'
        self.assertTrue(catalog.is_default_off_env_switch(good_envs, "VLLM_HUST_FOO"))
        bad_on = 'import os\nenv_variables = {\n    "VLLM_HUST_FOO": lambda: os.getenv("VLLM_HUST_FOO", "1") == "1",\n}\n'
        self.assertFalse(catalog.is_default_off_env_switch(bad_on, "VLLM_HUST_FOO"))
        bad_name = 'import os\nenv_variables = {\n    "VLLM_HUST_FOO": lambda: os.getenv("VLLM_HUST_BAR", "0") == "1",\n}\n'
        self.assertFalse(catalog.is_default_off_env_switch(bad_name, "VLLM_HUST_FOO"))

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.enterContext(patch.dict(lab.NODE_CFG, locks_dir=self.root / ".locks"))
        self.csv = {r: self.root / (r + ".csv") for r in ("0", "1")}
        self.write("0", [(1, 10), (2, 11), (3, 13)])
        self.write("1", [(1, 15), (2, 17), (3, 16)])

    def write(self, r, rows):
        with self.csv[r].open("w") as f:
            w = csv.writer(f)
            w.writerow(["Step", "Stage", "Computing", "Communication(Not Overlapped)", "Free"])
            for k, t in rows:
                w.writerow([k, t, 1, 2, 3])

    def test_same_requests_different_decode_progress(self):
        cached = SimpleNamespace(req_ids=["a", "b"], num_computed_tokens=[1, 1])
        out = SimpleNamespace(
            scheduled_cached_reqs=cached,
            scheduled_new_reqs=[],
            num_scheduled_tokens={"a": 1, "b": 1},
            total_num_scheduled_tokens=2,
        )
        first = scheduler_anchor(out, "full", {"a": 1, "b": 1})
        self.assertEqual(first["phase"], "decode")
        cached.num_computed_tokens = [2, 2]
        self.assertNotEqual(
            first["logical_step"], scheduler_anchor(out, "full", {"a": 1, "b": 1})["logical_step"]
        )
        cached.num_computed_tokens = [2, 0]
        self.assertEqual(scheduler_anchor(out, "full", {"a": 1, "b": 1})["phase"], "mixed")

    def test_joint_selection(self):
        x = align(self.root, self.csv)
        self.assertEqual(x["status"], "step_id_only")
        self.assertFalse(x["clock_aligned"])
        self.assertEqual(x["groups"][0]["p50_step"], "3")
        self.assertEqual(x["groups"][0]["worst_step"], "2")
        self.assertTrue(x["groups"][0]["small_sample"])

    def test_duplicate_and_unmatched(self):
        self.write("1", [(1, 10), (1, 21), (4, 30)])
        x = align(self.root, self.csv)
        self.assertEqual(x["matched_steps"], 0)
        self.assertEqual(len(x["excluded"]), 2)
        self.assertEqual(x["unmatched"]["1"], ["4"])

    def test_remap_and_context(self):
        def anchor(logical, start, tag):
            return {
                "logical_step": logical,
                "phase": "decode",
                "batch": 2,
                "tokens": 2,
                "graph": "full",
                "request_hash": tag,
                "start_us": start,
                "end_us": start + 10,
            }

        save(
            self.root / "step_map.json",
            {
                "clock_aligned": True,
                "evidence": "test",
                "ranks": {
                    "0": {"1": anchor("a", 10, "ok"), "2": anchor("b", 25, "no")},
                    "1": {"3": anchor("a", 11, "ok"), "2": anchor("b", 25, "different")},
                },
            },
        )
        x = align(self.root, self.csv)
        self.assertEqual(x["matched_steps"], 1)
        self.assertEqual(x["pairs"][0]["duration_us"], 11)
        self.assertEqual(x["pairs"][0]["ranks"]["1"]["step"], "3")
        self.assertIn("context_mismatch", [z["reason"] for z in x["excluded"]])

    def test_alias_and_duplicate(self):
        item = catalog.inventory()[0]
        target = self.root / "vllm_ascend" / item["target"]
        target.parent.mkdir(parents=True)
        target.touch()
        diag = dict.fromkeys(analyst.FIELDS, "ok")
        diag.update(target="vllm_ascend/" + item["target"], method=item["method"])
        for flag in item["flags"]:
            trial = {"flag": flag, "review": "checked", "action": "reuse"}
            self.assertEqual(catalog.review(self.root, diag, trial, "decode")["action"], "reuse")
            with self.assertRaises(ValueError):
                catalog.review(self.root, diag, trial, "prefill")
            with self.assertRaises(ValueError):
                catalog.review(
                    self.root, diag, dict(trial, action="new", flag="VLLM_HUST_DUPLICATE"), "decode"
                )
            off, on = catalog.switches(flag), catalog.switches(flag, True)
            delta = [k for key in on for k, v in on[key].items() if off[key][k] != v]
            self.assertEqual(delta, [flag])
        with self.assertRaises(ValueError):
            catalog.review(self.root, diag, dict(trial, flag="VLLM_HUST_UNREGISTERED"), "decode")

    def test_rejected_candidate_and_wrong_target(self):
        item = dict(catalog.inventory()[0], source="rejected")
        target = self.root / "vllm_ascend" / item["target"]
        target.parent.mkdir(parents=True)
        target.touch()
        other = target.with_name("other.py")
        other.touch()
        diag = dict.fromkeys(analyst.FIELDS, "ok")
        diag.update(target="vllm_ascend/" + item["target"], method=item["method"])
        trial = {"flag": item["flags"][0], "review": "checked", "action": "reuse"}
        with patch("rsi_lab.core.catalog.inventory", return_value=[item]), self.assertRaises(ValueError):
            catalog.review(self.root, diag, trial, "decode")
        with self.assertRaises(ValueError):
            catalog.review(self.root, dict(diag, target="vllm_ascend/ops/other.py"), trial, "decode")

    def test_agent_handoff(self):
        lab.handoff(self.root, lab.EXAMPLE, True)
        obj = dict.fromkeys(analyst.FIELDS, "")
        obj.update(observation="joint proxy", missing="timeline")

        def respond(command, **kwargs):
            self.assertEqual(command[command.index("--agent") + 1], "Profiler")
            self.assertEqual(command[command.index("--execute-approval-mode") + 1], "manual")
            trace = Path(command[command.index("--trace-jsonl") + 1])
            events = [
                {"type": "assistant_message", "content": json.dumps(obj)},
                {"type": "session_finished", "exit_code": 0},
            ]
            trace.write_text("".join(json.dumps(e) + "\n" for e in events))
            return SimpleNamespace(returncode=0)

        with (
            patch("rsi_lab.agent.analyst.binary", return_value="msagent"),
            patch("rsi_lab.agent.analyst.subprocess.run", side_effect=respond),
        ):
            analyst.diagnose(self.root, lab.ENGINE)
            outcome = lab.read(self.root / "diagnosis.json")
            self.assertEqual(outcome["author"], "msAgent/Profiler")
            self.assertEqual(outcome["target"], "")
            with self.assertRaisesRegex(ValueError, "拒绝覆盖"):
                analyst.diagnose(self.root, lab.ENGINE)

    def test_cli_trace(self):
        obj = dict.fromkeys(analyst.FIELDS, "OK")
        obj.update(target="", missing="trace")
        trace = self.root / "trace.jsonl"
        events = [
            {"type": "assistant_message", "content": json.dumps(obj)},
            {"type": "session_finished", "exit_code": 0},
        ]
        trace.write_text("".join(json.dumps(x) + "\n" for x in events))
        self.assertEqual(analyst.parse(trace), obj)
        events[0]["content_truncated"] = True
        trace.write_text("".join(json.dumps(x) + "\n" for x in events))
        with self.assertRaises(ValueError):
            analyst.parse(trace)

    def test_container_logic_ids(self):
        rows = "NPU ID Chip ID Chip Logic ID Chip Name\n5 0 0 Ascend 910B2\n5 1 - Mcu\n6 0 1 Ascend 910B2\n"
        with (
            patch("lab.Path.glob", return_value=[Path("/dev/davinci5")]),
            patch("lab.subprocess.check_output", return_value=rows),
        ):
            mapping = lab.device_map()
        self.assertEqual(mapping, {"0": "5", "1": "6"})
        plan = {
            "devices": "0,1",
            "baseline": catalog.switches(),
            "environment": {"runtime": {"logical_to_physical": mapping}},
        }
        with (
            patch("lab.subprocess.run") as proc,
            patch(
                "lab.Path.exists", autospec=True, side_effect=lambda p: p.name in ("davinci5", "davinci6")
            ),
        ):
            proc.return_value.returncode = 0
            lab.execute(self.root, "profile", plan)
            self.assertEqual(proc.call_args.kwargs["env"]["ASCEND_RT_VISIBLE_DEVICES"], "0,1")
            with self.assertRaises(RuntimeError):
                lab.execute(self.root, "R0", dict(plan, devices="5,6"), source=self.root / "clean")

    def test_capture_sizes_come_from_platform_and_match_across_arms(self):
        requested = lab.engine_config()["compilation_config"]
        self.assertEqual(requested["cudagraph_mode"], "FULL_AND_PIECEWISE")
        self.assertNotIn("cudagraph_capture_sizes", requested)
        self.assertNotIn("max_cudagraph_capture_size", requested)
        config = resolved_config().compilation_config
        worker.record_graph_config(self.root, "profile", config)
        worker.record_graph_config(self.root, "R0", config)
        self.assertEqual(lab.read(self.root / "profile.graph.json"), vars(config))
        config.cudagraph_capture_sizes = [1, 2, 8]
        with self.assertRaisesRegex(ValueError, "图配置不一致"):
            worker.record_graph_config(self.root, "00-0-B1", config)

    def test_independent_verification_uses_r0_graph(self):
        config = resolved_config().compilation_config
        worker.record_graph_config(self.root, "R0", config)
        config.cudagraph_mode = "NONE"
        with self.assertRaisesRegex(ValueError, "R0"):
            worker.record_graph_config(self.root, "AA0", config)

    def test_worker_timing_separates_warmup_and_measured_rounds(self):
        class FakeEngine:
            vllm_config = resolved_config()

            async def generate(self, prompt, params, ident):
                yield SimpleNamespace(outputs=[SimpleNamespace(token_ids=[1])])

            def shutdown(self, timeout):
                pass

        modules = {
            "vllm": SimpleNamespace(SamplingParams=SimpleNamespace),
            "vllm.engine.arg_utils": SimpleNamespace(AsyncEngineArgs=SimpleNamespace),
            "vllm.sampling_params": SimpleNamespace(RequestOutputKind=SimpleNamespace(CUMULATIVE=1)),
            "vllm.v1.engine.async_llm": SimpleNamespace(
                AsyncLLM=SimpleNamespace(from_engine_args=lambda args: FakeEngine())
            ),
        }
        save(self.root / "plan.json", {"batch": 1, "input_len": 1, "output_len": 1, "engine": {}, "rounds": 3})
        save(self.root / "R0.settings.json", {"env": {}, "additional_config": {}})
        paths = {"ASCEND_QWEN_SOURCE": str(self.root), "ASCEND_VLLM_HOST": str(self.root)}
        with (
            patch.dict("os.environ", paths, clear=True),
            patch.dict("sys.modules", modules),
            patch("worker.importlib.util.find_spec", return_value=SimpleNamespace(origin=self.root / "pkg")),
            patch("worker.time.perf_counter", side_effect=range(100)),
        ):
            asyncio.run(worker.run(self.root, "R0"))
        timing = lab.read(self.root / "R0.timing.json")
        self.assertEqual(lab.read(self.root / "R0.graph.json"), vars(FakeEngine.vllm_config.compilation_config))
        self.assertEqual(timing, {
            "before_engine_s": 1, "engine_init_s": 1, "warmup_s": 6, "measurement_s": 12.0,
            "rounds": 3, "shutdown_s": 1,
        })
        path = self.root / "R0.jsonl"
        rows = [json.loads(line) for line in path.read_text().splitlines()]
        self.assertEqual([r["elapsed_s"] for r in rows], [4, 4, 4])
        plan = dict(lab.read(self.root / "plan.json"), mode="live")
        self.assertEqual(lab.compare(path, path, plan)["median"]["input_tokens_per_s"], 1)

    def test_screen_reuses_engine_and_requires_reset(self):
        events = []

        class Engine:
            vllm_config = resolved_config()

            async def generate(self, prompt, params, ident):
                events.append((ident, params.max_tokens))
                yield SimpleNamespace(outputs=[SimpleNamespace(token_ids=[42] * params.max_tokens)])

            async def reset_prefix_cache(self):
                events.append("reset")
                return allow_reset

            def shutdown(self, timeout):
                events.append("shutdown")

        def create(args):
            events.append("start")
            return Engine()

        modules = {
            "vllm": SimpleNamespace(SamplingParams=SimpleNamespace),
            "vllm.engine.arg_utils": SimpleNamespace(AsyncEngineArgs=SimpleNamespace),
            "vllm.sampling_params": SimpleNamespace(RequestOutputKind=SimpleNamespace(CUMULATIVE=1)),
            "vllm.v1.engine.async_llm": SimpleNamespace(AsyncLLM=SimpleNamespace(from_engine_args=create)),
        }
        workloads = [{"batch": 1, "input_len": 32, "output_len": n, "rounds": 3} for n in (1, 2)]
        paths = {"ASCEND_QWEN_SOURCE": str(self.root), "ASCEND_VLLM_HOST": str(self.root)}
        with (
            patch.dict("os.environ", paths, clear=True),
            patch.dict("sys.modules", modules),
            patch("worker.importlib.util.find_spec", return_value=SimpleNamespace(origin=self.root / "pkg")),
        ):
            for allow_reset in (True, False):
                events.clear()
                folder = self.root / str(allow_reset)
                for index in ("0", "1"):
                    (folder / index).mkdir(parents=True)
                save(folder / "plan.json", {"quick": True, "engine": {}, "screen_workloads": workloads})
                save(folder / "R0.settings.json", {"env": {}, "additional_config": {}})
                if not allow_reset:
                    with self.assertRaisesRegex(RuntimeError, "KV"):
                        asyncio.run(worker.run(folder, "R0"))
                    self.assertEqual(events[-2:], ["reset", "shutdown"])
                    self.assertFalse((folder / "1/R0.jsonl").exists())
                    continue
                asyncio.run(worker.run(folder, "R0"))
                self.assertEqual(events, ["start", *[(f"0:{i}-0", 1) for i in range(-1, 3)], "reset",
                                          *[(f"1:{i}-0", 2) for i in range(-1, 3)], "shutdown"])
                timing = lab.read(folder / "R0.timing.json")
                self.assertEqual([w["rounds"] for w in timing["workloads"]], [3, 3])
                self.assertEqual(timing["rounds"], 6)

    def test_worker_batch_sync_enqueues_all_requests_while_paused(self):
        events = []

        class FakeCollector:
            def __init__(self, ident):
                self.ident = ident
                self.items = [
                    SimpleNamespace(outputs=[SimpleNamespace(token_ids=[11])], finished=False),
                    SimpleNamespace(outputs=[SimpleNamespace(token_ids=[11, 22])], finished=True),
                ]

            def get_nowait(self):
                return self.items.pop(0) if self.items else None

            async def get(self):
                return self.items.pop(0)

        class FakeBatchEngine:
            vllm_config = resolved_config()

            async def pause_generation(self, *, mode="abort", clear_cache=True):
                events.append(("pause", mode, clear_cache))

            async def add_request(self, ident, prompt, params):
                events.append(("add", ident))
                return FakeCollector(ident)

            async def resume_generation(self):
                events.append(("resume",))

            def shutdown(self, timeout):
                pass

        modules = {
            "vllm": SimpleNamespace(SamplingParams=SimpleNamespace),
            "vllm.engine.arg_utils": SimpleNamespace(AsyncEngineArgs=SimpleNamespace),
            "vllm.sampling_params": SimpleNamespace(RequestOutputKind=SimpleNamespace(CUMULATIVE=1)),
            "vllm.v1.engine.async_llm": SimpleNamespace(
                AsyncLLM=SimpleNamespace(from_engine_args=lambda args: FakeBatchEngine())
            ),
        }
        save(self.root / "plan.json", {"batch": 3, "input_len": 2, "output_len": 2, "engine": {}, "rounds": 1})
        save(self.root / "R0.settings.json", {"env": {}, "additional_config": {}})
        paths = {"ASCEND_QWEN_SOURCE": str(self.root), "ASCEND_VLLM_HOST": str(self.root)}
        with (
            patch.dict("os.environ", paths, clear=True),
            patch.dict("sys.modules", modules),
            patch("worker.importlib.util.find_spec", return_value=SimpleNamespace(origin=self.root / "pkg")),
            patch("worker.time.perf_counter", side_effect=range(100)),
        ):
            asyncio.run(worker.run(self.root, "R0"))
        # Warmup (-1) and round 0 both pause -> enqueue all 3 in order -> resume.
        self.assertEqual(
            events,
            [
                ("pause", "keep", False),
                ("add", "-1-0"),
                ("add", "-1-1"),
                ("add", "-1-2"),
                ("resume",),
                ("pause", "keep", False),
                ("add", "0-0"),
                ("add", "0-1"),
                ("add", "0-2"),
                ("resume",),
            ],
        )
        rows = [json.loads(line) for line in (self.root / "R0.jsonl").read_text().splitlines()]
        self.assertEqual(len(rows), 1)
        self.assertEqual([r["tokens"] for r in rows[0]["requests"]], [[11, 22]] * 3)
        self.assertEqual(rows[0]["output_tokens_per_s"], 6 / rows[0]["elapsed_s"])

    def test_real_runner_environment(self):
        arms = {
            name: catalog.switches("VLLM_HUST_GDN_DECODE_PREPROCESS", name == "B1") for name in ("B0", "B1")
        }
        save(self.root / "arms.json", arms)
        with (
            patch("lab.subprocess.run") as run,
            patch("lab.Path.exists", return_value=True),
            patch.dict(
                "os.environ",
                {"VLLM_HUST_GDN_DECODE_PREPROCESS": "1", "VLLM_HUST_GMM_ROUTE_TRACE_DIR": "/side"},
            ),
        ):
            run.return_value.returncode = 0
            for label in ("AA1", "00-1-B1"):
                lab.execute(self.root, label, {"devices": "0,1"})
                self.assertGreaterEqual(lab.read(self.root / f"{label}.command.json")["process_s"], 0)
                env = run.call_args.kwargs["env"]
                self.assertNotIn("VLLM_HUST_GMM_ROUTE_TRACE_DIR", env)
                self.assertEqual(env["VLLM_HUST_GDN_DECODE_PREPROCESS"], "0" if label == "AA1" else "1")

    def test_reference_does_not_receive_candidate_flag(self):
        settings = catalog.switches()
        save(self.root / "arms.json", {"B0": catalog.switches("VLLM_HUST_TRIAL")})
        plan = {"devices": "0,1", "baseline": settings}
        with patch("lab.subprocess.run") as proc, patch("lab.Path.exists", return_value=True):
            proc.return_value.returncode = 0
            with self.assertRaises(ValueError):
                lab.execute(self.root, "R0", plan)
            lab.execute(self.root, "R0", plan, source=self.root / "clean")
            self.assertEqual(proc.call_args.kwargs["env"]["ASCEND_QWEN_SOURCE"], str(self.root / "clean"))
            self.assertNotIn("VLLM_HUST_TRIAL", lab.read(self.root / "R0.settings.json")["env"])
            lab.execute(self.root, "AA0", plan)
            self.assertEqual(lab.read(self.root / "AA0.settings.json")["env"]["VLLM_HUST_TRIAL"], "0")

    def test_attribution(self):
        save(self.root / "manifest.json", {})
        save(self.root / "change.json", {"flag": "VLLM_HUST_TEST"})
        evidence = {
            "manifest_sha256": digest(self.root / "manifest.json"),
            "flag": "VLLM_HUST_TEST",
            "numerical_passed": True,
            "ranks": {
                r: {
                    "shape": [1, 2],
                    "file": f"{r}.csv",
                    "sha256": digest(self.csv[r]),
                    "expected": 3,
                    "B0": 0,
                    "B1": 3,
                    "fallback": 0,
                    "duration_us": 5,
                }
                for r in self.csv
            },
        }
        evidence["ranks"]["0"]["fallback"] = 1
        save(self.root / "l4.json", evidence)
        with patch(
            "lab.validate_result",
            return_value={
                "mode": "live",
                "verdict": "review_signal",
                "mismatches": [],
                "sign_test_p": 0.03125,
            },
        ):
            lab.attest(self.root, self.root / "l4.json")
            self.assertEqual(lab.read(self.root / "attribution.json")["verdict"], "not_activated")
