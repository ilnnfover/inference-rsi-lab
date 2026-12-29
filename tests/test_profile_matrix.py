import asyncio
import contextlib
import io
import json
import shutil
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import lab
import worker
from rsi_lab.core import alignment, dynamic_workload
from tests.hub_fixture import private_profile_parent
from tools.matrix import profile_matrix as matrix


class Matrix(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.enterContext(patch.object(lab, "RUNS", self.root))
        self.enterContext(patch.dict(lab.NODE_CFG, locks_dir=self.root / ".locks"))

    def test_preview_is_offline_and_uses_requested_shapes(self):
        with patch.object(lab, "execute") as execute, contextlib.redirect_stdout(io.StringIO()) as output:
            matrix.main(["sample"])
        execute.assert_not_called()
        self.assertEqual(list(self.root.iterdir()), [])
        rows = [json.loads(line) for line in output.getvalue().splitlines()]
        self.assertEqual([(r["batch"], r["input_len"], r["output_len"]) for r in rows[:3]],
                         [(1, 1024, 1), (32, 1024, 1), (8, 4096, 1)])
        self.assertEqual([(r["batch"], r["input_len"]) for r in rows[3:10]],
                         [(1, 1024), (8, 1024), (16, 1024), (32, 1024), (128, 512), (200, 512), (16, 4096)])
        self.assertTrue(all(r["output_len"] == 128 and r["decode_steps"] == 32 for r in rows[3:10]))
        self.assertEqual([(r["case"], r["batch"], r["request_count"]) for r in rows[10:]],
                         [("M1", 16, 16), ("M2", 32, 96)])

    def test_invalid_default_stops_matrix_before_cache_and_launch(self):
        private_profile_parent(self)
        lab._main(["workspace", "select", "v1"])
        choice = self.root / ".profile-parent/current.json"
        with patch.object(lab, "execute") as execute, patch.object(lab.profile_reuse, "select") as select:
            for contents in ("{}", "{", None):
                if contents is None:
                    choice.unlink()
                else:
                    choice.write_text(contents)
                for flags in ([], ["--execute"]):
                    with self.assertRaisesRegex(ValueError, "默认父版本"):
                        matrix.main(["bad", "--cases", "P1", "M1", "--reuse-profile", *flags])
            select.assert_not_called()
            execute.assert_not_called()
        self.assertFalse((self.root / ".matrix").exists())

    def test_reject_invalid_or_colliding_plans_before_launch(self):
        with patch.object(lab, "execute") as execute:
            (self.root / "old-D6").mkdir()
            for args in [["old", "--cases", "P1", "D6"], ["../bad"], ["sample", "--cases", "P1", "P1"]]:
                with self.assertRaises(ValueError):
                    matrix.main([*args, "--execute"])
            for field, value in [("max_num_seqs", 128), ("max_model_len", 4096),
                                 ("max_num_batched_tokens", 128)]:
                with self.assertRaises(ValueError):
                    matrix.scenarios("test", ["D6", "D7"], {**lab.engine_config(), field: value})
            execute.assert_not_called()
        self.assertFalse((self.root / ".matrix").exists())

    def test_shared_process_checks_kv_before_switching_to_dynamic(self):
        engine = SimpleNamespace(reset_prefix_cache=AsyncMock(return_value=False))
        plan = dict(engine=lab.engine_config(), matrix_workloads=[
            dict(case="D1", phase="decode"), dict(case="M1", phase="dynamic")])
        async def measure(engine, folder, arm, row, stats, prefix):
            stats.update(measurement_s=1, warmup_s=1, rounds=1)

        with (patch.object(worker, "run_workload", side_effect=measure) as fixed,
              patch.object(dynamic_workload, "run_dynamic", side_effect=measure) as dynamic):
            timing = dict(measurement_s=0, rounds=0)
            with self.assertRaisesRegex(RuntimeError, "KV"):
                asyncio.run(worker.matrix_r0(engine, self.root, "R0", plan, timing))
            dynamic.assert_not_called()
            engine.reset_prefix_cache.return_value = True
            timing = dict(measurement_s=0, rounds=0)
            asyncio.run(worker.matrix_r0(engine, self.root, "R0", plan, timing))
            self.assertEqual(timing["warmup_s"], 2)
            self.assertEqual(fixed.call_args.kwargs["prefix"], "matrix-0:")
            self.assertEqual(dynamic.call_args.kwargs["prefix"], "matrix-1:")
            with self.assertRaises(ValueError):
                asyncio.run(worker.matrix_r0(engine, self.root, "B1", plan, timing))

    def test_baseline_reenters_its_own_device_locks(self):
        from tools.matrix import matrix_runner

        # Stop inside the real lab.execute, after both device locks have been re-entered.
        class ReachedDeviceCheck(Exception):
            pass

        locks = lab.NODE_CFG["locks_dir"]
        for shared in (False, True):
            with self.subTest(shared=shared):
                root = self.root / ".matrix" / f"trial-{shared}"
                row = dict(case="D4", run=f"{root.name}-D4")
                run = self.root / row["run"]
                run.mkdir()
                plan = dict(node={}, devices="0,1", environment={}, baseline={"env": {}}, engine={}, rounds=7)
                graph = dict(cudagraph_mode="FULL", cudagraph_capture_sizes=[32], max_cudagraph_capture_size=32)
                for name, value in [("plan", plan), ("profile.graph", graph), ("alignment", {})]:
                    lab.save(run / f"{name}.json", value)
                lab.save(run / "inputs.json", lab.evidence_files(run))
                progress = root / "progress" / row["case"]
                progress.mkdir(parents=True)
                lab.save(progress / "ready.json", lab.digest(run / "inputs.json"))

                def device_check(cmd, *, _shared=shared, _row=row, **kwargs):
                    self.assertEqual(cmd, ["npu-smi", "info"])
                    for device in ("0", "1"):
                        owner = lab.read(locks / f"npu-{device}.lock")
                        self.assertEqual(owner["stage"], "matrix_baseline")
                        self.assertEqual(owner["arm"], "R0")
                        self.assertEqual(owner["run"], "shared" if _shared else _row["run"])
                    with self.assertRaisesRegex(RuntimeError, "占用"):
                        with lab.node.acquire_devices(["0", "1"], {"run": "unrelated"}, locks):
                            self.fail("another run entered the baseline reservation")
                    raise ReachedDeviceCheck

                with (
                    patch.object(matrix_runner, "check_source"),
                    patch.object(lab, "reference_source", return_value=contextlib.nullcontext(self.root / "clean")),
                    patch.object(lab.subprocess, "run", side_effect=device_check),
                    self.assertRaises(ReachedDeviceCheck),
                ):
                    matrix_runner.baseline(root, {"reuse_r0": shared}, [row])
                self.assertEqual(lab.node.inspect_locks(locks), {})

    def test_retry_archives_partial_exports_and_rejects_changed_capture(self):
        from tools.matrix import matrix_runner

        run = self.root / "retry-P1"
        run.mkdir()
        lab.save(run / "plan.json", {})
        for rank in ("0", "1"):
            raw = run / "raw" / rank
            raw.mkdir(parents=True)
            (raw / "input").write_text(rank)
        captured = lab.evidence_files(run)
        for rank in ("0", "1"):
            (run / "raw" / rank / "partial.csv").write_text(rank)
        with patch.object(matrix_runner, "check_source"):
            matrix_runner.restore_capture(self.root, run, captured)
            self.assertEqual(lab.evidence_files(run), captured)
            saved, = self.root.glob("interrupted-*")
            for rank in ("0", "1"):
                self.assertEqual((saved / run.name / "raw" / rank / "partial.csv").read_text(), rank)
            (run / "raw/0/input").write_text("changed")
            with self.assertRaises(ValueError):
                matrix_runner.restore_capture(self.root, run, captured)

    def test_fixed_cases_use_normal_profile_and_isolate_measurements(self):
        private_profile_parent(self, "ws-trial")
        lab._main(["workspace", "select", "ws-trial"])

        def execute(folder, arm, plan, *, source=None):
            self.assertEqual(lab.NODE_CFG["local_parent"], "ws-trial")
            self.assertEqual(plan["devices"], "2,3")
            self.assertEqual(set(lab.node.inspect_locks(self.root / ".locks")), {"2", "3"})
            lab.save(folder / f"{arm}.graph.json", {"cudagraph_mode": "FULL_AND_PIECEWISE"})
            n, length = plan["batch"], plan["output_len"]
            if arm == "profile":
                anchor = dict(phase=plan["phase"], batch=n, tokens=n)
                lab.save(folder / "alignment.json", {"matched_steps": 1, "pairs": [{"ranks": {"0": {"anchor": anchor}}}]})
                out = folder / "profile-rounds.jsonl"
                rounds = plan["profile_rounds"]
            else:
                self.assertEqual(arm, "R0")
                self.assertEqual(source, self.root / "clean")
                self.assertEqual(folder.parent, self.root / ".matrix/trial/baseline")
                out = folder / "R0.jsonl"
                rounds = plan["rounds"]
            with out.open("x") as log:
                for i in range(rounds):
                    t = 100 if arm == "profile" else i + 1
                    requests = [dict(ttft_s=.25, e2e_s=t, tokens=[1] * length) for _ in range(n)]
                    if arm == "profile" and i == 0:
                        requests[0]["tokens"][0] = 2
                    print(json.dumps(dict(batch=n, round=i, requests=requests, prompt_sha256=str(i), elapsed_s=t,
                                          input_tokens_per_s=n*plan["input_len"]/t,
                                          output_tokens_per_s=n*length/t)), file=log)

        with (
            patch.object(lab, "execute", side_effect=execute) as launch,
            patch.object(lab, "handoff", side_effect=[None, RuntimeError("export"), None]),
            patch.object(lab, "snapshot", return_value={}),
            patch.object(lab.catalog, "audit", return_value=[]),
            patch.object(lab, "reference_source", side_effect=lambda _: contextlib.nullcontext(self.root / "clean")),
        ):
            with self.assertRaisesRegex(RuntimeError, "export"):
                matrix.main(["trial", "--cases", "P2", "D6", "--devices", "2,3", "--execute", "--csv",
                             "--workspace", "ws-trial"])
            self.assertEqual(lab.read(self.root / ".matrix/trial/failures.jsonl")["category"], "analysis")
            launch.side_effect = RuntimeError("设备不可用")
            with self.assertRaisesRegex(RuntimeError, "设备"):
                matrix.main(["trial", "--execute", "--resume"])
            launch.side_effect = execute
            matrix.main(["trial", "--execute", "--resume"])
            self.assertEqual([c.args[1] for c in launch.call_args_list], ["profile", "R0", "profile", "R0", "R0"])
            self.assertEqual(len(list((self.root / ".matrix/trial").glob("interrupted-*/trial-D6"))), 1)
            self.assertNotIn("local_parent", lab.NODE_CFG)
        root = self.root / ".matrix/trial"
        for case in ("P2", "D6"):
            run = self.root / f"trial-{case}"
            self.assertEqual(lab.read(run / "plan.json")["workspace"], "ws-trial")
            self.assertFalse((run / "R0.jsonl").exists())
            self.assertFalse(lab.progress.measurement_started(run))
            result = lab.read(root / f"{case}.json")
            self.assertEqual(result["inputs_sha256"], lab.digest(run / "inputs.json"))
            self.assertEqual(result["baseline_inputs_sha256"], lab.digest(root / "baseline" / run.name / "inputs.json"))
            self.assertIsNone(result["acceptance_passed"])
            self.assertEqual(result["output_comparison"]["mismatched_request_ids"], [[0, 0]])
            self.assertEqual(result["baseline"]["elapsed_s"], 28)
        prefill = lab.read(root / "P2.json")
        self.assertEqual(prefill["output_comparison"]["compared_requests"], 160)
        self.assertIsNone(prefill["baseline"]["tpot_s"]["p95"])
        self.assertEqual(prefill["baseline"]["input_tokens_per_s"], 32 * 1024 / 4)
        self.assertEqual(result["baseline"]["tpot_s"]["samples"], 1400)
        self.assertAlmostEqual(result["baseline"]["tpot_s"]["mean"], 3.75 / 127)
        self.assertEqual(result["baseline"]["output_tokens_per_s"], 200 * 128 / 4)
        ref = root / "baseline" / run.name
        plan = lab.read(run / "plan.json")
        with self.assertRaisesRegex(ValueError, "不完整"):
            matrix.fixed_observation(run, ref, dict(plan, rounds=8))
        log = ref / "R0.jsonl"
        log.write_text(log.read_text().replace('"prompt_sha256": "0"', '"prompt_sha256": "1"'))
        with self.assertRaisesRegex(ValueError, "不匹配"):
            matrix.fixed_observation(run, ref, plan)

    def fixed_rounds(self):
        plan = dict(mode="live", batch=1, input_len=1024, output_len=2, rounds=3, profile_rounds=1)
        req = dict(tokens=[1, 2], ttft_s=.2, e2e_s=.8)
        rows = [dict(batch=1, round=i, prompt_sha256=str(i), requests=[req], elapsed_s=t,
                     input_tokens_per_s=1024 / t, output_tokens_per_s=2 / t) for i, t in enumerate((1, 2, 4))]
        lab.save(self.root / "profile.graph.json", {})
        lab.save(self.root / "alignment.json", dict(matched_steps=0, pairs=[]))
        (self.root / "profile-rounds.jsonl").write_text(json.dumps(rows[0]))
        return plan, rows

    def observe(self, plan, rows):
        log = self.root / "R0.jsonl"
        log.write_text("".join(json.dumps(row) + "\n" for row in rows))
        return matrix.fixed_observation(self.root, self.root, plan)["baseline"]

    def test_fixed_throughput_uses_recorded_windows_even_with_rounded_rates(self):
        plan, rows = self.fixed_rounds()
        for row in rows:
            row["input_tokens_per_s"] *= 1.0000001
            row["output_tokens_per_s"] *= 1.0000001
        result = self.observe(plan, rows)
        self.assertEqual(result["elapsed_s"], 7)
        self.assertEqual(result["output_tokens_per_s"], 6 / 7)
        self.assertEqual(result["input_tokens_per_s"], 3072 / 7)

    def test_fixed_and_paired_measurements_reject_the_same_invalid_windows(self):
        plan, rows = self.fixed_rounds()
        log = self.root / "R0.jsonl"
        for change in (
            dict(output_tokens_per_s=4, input_tokens_per_s=2048),
            dict(input_tokens_per_s=2048),
            dict(elapsed_s=.5, output_tokens_per_s=4, input_tokens_per_s=2048),
            dict(elapsed_s=0), dict(elapsed_s=float("nan")), dict(elapsed_s=float("inf")),
            dict(requests=[dict(rows[0]["requests"][0], ttft_s=.9)]),
        ):
            with self.subTest(change=change):
                with self.assertRaises(ValueError):
                    self.observe(plan, [dict(rows[0], **change), *rows[1:]])
                with self.assertRaises(ValueError):
                    lab.compare(log, log, plan)

    def test_fixed_legacy_windows_must_be_consistent_and_cover_requests(self):
        plan, rows = self.fixed_rounds()
        for row in rows:
            del row["elapsed_s"]
        self.assertEqual(self.observe(plan, rows)["elapsed_s"], 7)
        rows[1]["elapsed_s"] = 2
        with self.assertRaisesRegex(ValueError, "混用"):
            self.observe(plan, rows)
        del rows[1]["elapsed_s"]
        rows[0].update(output_tokens_per_s=4, input_tokens_per_s=2048)
        with self.assertRaisesRegex(ValueError, "请求时延"):
            self.observe(plan, rows)

    def test_prefill_coverage_is_bound_to_the_aligned_run(self):
        run = self.root / "trial-P1"
        raw = run / "raw"
        raw.mkdir(parents=True)
        lab.save(run / "plan.json", dict(phase="prefill", profile_rounds=2, input_len=8, batch=1))
        lab.save(run / "profile.graph.json", {"cudagraph_mode": "FULL_AND_PIECEWISE"})
        anchors = {}
        for i in (1, 2):
            request = SimpleNamespace(req_id=str(i), prompt_len=8, num_computed_tokens=0)
            out = SimpleNamespace(scheduled_cached_reqs=SimpleNamespace(req_ids=[], num_computed_tokens=[]),
                                  scheduled_new_reqs=[request], num_scheduled_tokens={str(i): 8},
                                  total_num_scheduled_tokens=8)
            anchors[str(i)] = alignment.scheduler_anchor(out, "full")
        for rank in ("0", "1"):
            dst = raw / f"rank{rank}"
            dst.mkdir()
            shutil.copy(lab.EXAMPLE / dst.name / "op_statistic.csv", dst)
            (dst / "step_trace_time.csv").write_text(
                "Step,Stage,Computing,Communication(Not Overlapped),Free\n1,10,6,2,2\n2,12,8,2,2\n"
            )
            lab.save(raw / f"anchors-{rank}.json", anchors)
        lab.complete_profile(run, True)
        result = matrix.observation(run)
        self.assertEqual(result["coverage"]["captured_tokens"], 16)
        self.assertEqual(result["coverage"]["completed_rounds"], 2)
        self.assertEqual(lab.read(run / "inputs.json")["prefill_coverage.json"],
                         lab.digest(run / "prefill_coverage.json"))

    def test_failure_retains_case_and_stops_before_next(self):
        with patch.object(lab, "_main", side_effect=ValueError("capacity")) as launch:
            with self.assertRaisesRegex(ValueError, "capacity"):
                matrix.main(["t", "--cases", "D6", "M1", "--execute"])
            launch.assert_called_once()
        self.assertEqual(lab.read(self.root / ".matrix/t/failures.jsonl")["stage"], "D6")
        self.assertFalse((self.root / ".matrix/t/D6.json").exists())

    def test_dynamic_window_does_not_relax_decode_requirements(self):
        dynamic = dict(mode="dynamic_profile", phase="dynamic", batch=2, trace_steps=2)
        window = alignment.ProfileWindow(dynamic)
        first = dict(phase="prefill", batch=1, tokens=128, logical_step="a")
        second = dict(phase="mixed", batch=2, tokens=129, logical_step="b")
        self.assertEqual(window.select(first), "record")
        self.assertEqual(window.select(second), "record")
        self.assertEqual(window.select(second), "stop")
        ranks = dict.fromkeys(("0", "1"), window.anchors)
        alignment.validate_capture(dynamic, ranks)
        with self.assertRaises(ValueError):
            alignment.validate_capture(dict(mode="live", phase="decode"), ranks)
        with self.assertRaises(ValueError):
            alignment.validate_capture(dynamic, {**ranks, "1": {"1": first}})
        for change in (dict(phase="unknown"), dict(batch=3), dict(tokens=0)):
            bad = {"1": {**first, **change}}
            with self.assertRaises(ValueError):
                alignment.validate_capture(dynamic, dict.fromkeys(("0", "1"), bad))

    def test_dynamic_loads_use_bounded_admission_and_uninstrumented_timing(self):
        class Engine:
            def __init__(self):
                self.events = []

            async def start_profile(self):
                self.events.append("profile")

            async def stop_profile(self):
                self.events.append("stop")

            async def generate(self, prompt, params, ident):
                self.events.append(("start", ident))
                await asyncio.sleep(0)
                self.events.append(("first", ident))
                yield SimpleNamespace(outputs=[SimpleNamespace(token_ids=[1])], finished=False)
                await asyncio.sleep(0)
                self.events.append(("end", ident))
                yield SimpleNamespace(outputs=[SimpleNamespace(token_ids=[1, 2], finish_reason="stop")], finished=True)

        for case in ("M1", "M2"):
            plan = matrix.scenarios("x", [case], lab.engine_config())[0]
            d = self.root / case
            d.mkdir()
            for arm in ("profile", "R0"):
                engine = Engine()
                with patch.dict("sys.modules", vllm=SimpleNamespace(SamplingParams=SimpleNamespace)):
                    asyncio.run(dynamic_workload.run_dynamic(engine, d, arm, plan, {}))
                events = engine.events
                self.assertEqual("profile" in events, arm == "profile")
                self.assertEqual("stop" in events, arm == "profile")
                if case == "M1":
                    self.assertLess(events.index(("first", "0")), events.index(("start", "8")))
                else:
                    self.assertLess(events.index(("end", "0")), events.index(("start", "32")))
                rows = lab.read(d / f"{arm}.requests.json")
                self.assertEqual(len(rows), len(plan["requests"]))
                self.assertLessEqual(dynamic_workload.summary(rows)["peak_in_flight"], plan["batch"])

    def test_single_token_exclusion_and_wall_time(self):
        rows = [dict(start_s=0, end_s=2, output_len=1, ttft_s=2, tpot_s=None, e2e_s=2),
                dict(start_s=1, end_s=4, output_len=3, ttft_s=1, tpot_s=1, e2e_s=3)]
        results = dynamic_workload.summary(rows)
        self.assertEqual(results["output_tokens_per_s"], 1)
        self.assertEqual(results["peak_in_flight"], 2)
        self.assertEqual(results["tpot_s"]["samples"], 1)
        self.assertEqual(results["ttft_s"]["p95"], 1.95)

    def test_dynamic_archive_keeps_missing_coverage_visible_and_uses_r0(self):
        private_profile_parent(self, "ws-dynamic")
        lab._main(["workspace", "select", "ws-dynamic"])

        def launch(run, arm, plan, *, source=None):
            self.assertEqual(lab.NODE_CFG["local_parent"], "ws-dynamic")
            self.assertEqual(set(lab.node.inspect_locks(self.root / ".locks")), {"0", "1"})
            lab.save(run / f"{arm}.graph.json", {"cudagraph_mode": "FULL_AND_PIECEWISE"})
            # Profile latency must not enter the independent baseline summary.
            seconds = 10 if arm == "profile" else 1
            rows = [dict(req, start_s=0, end_s=seconds, output_len=1, ttft_s=seconds,
                         output_sha256="same", finish_reason="stop",
                         tpot_s=None, e2e_s=seconds) for req in plan["requests"]]
            if arm == "profile":
                rows[7]["output_sha256"] = "different"
                rows[13].update(output_len=2, finish_reason="length")
            lab.save(run / f"{arm}.requests.json", rows)
            if arm == "R0":
                self.assertEqual(source, self.root / "clean")
                return
            raw = run / "raw"
            for rank in ("0", "1"):
                dst = raw / f"rank{rank}"
                dst.mkdir(parents=True)
                shutil.copy(lab.EXAMPLE / dst.name / "op_statistic.csv", dst)
                (dst / "step_trace_time.csv").write_text(
                    "Step,Stage,Computing,Communication(Not Overlapped),Free\n1,10,6,2,2\n"
                )
                lab.save(raw / f"anchors-{rank}.json", {"1": dict(
                    phase="prefill", batch=8, tokens=128, logical_step="1",
                    request_hash="req", cohort_hash="cohort", graph="FULL_AND_PIECEWISE",
                )})

        with (
            patch.object(lab, "execute", side_effect=launch) as execute,
            patch.object(lab, "snapshot", return_value={}),
            patch.object(lab, "reference_source", return_value=contextlib.nullcontext(self.root / "clean")),
        ):
            matrix.main(["diag", "--cases", "M1", "--execute", "--csv", "--devices", "0,1", "--reuse-profile"])
            self.assertNotIn("local_parent", lab.NODE_CFG)
            with contextlib.redirect_stdout(io.StringIO()) as out:
                matrix.main(["diag", "--resume"])
            preview = json.loads(out.getvalue())
            self.assertEqual(preview["planned_engine_starts"], 0)
            self.assertEqual(preview["parent"]["workspace"], "ws-dynamic")
            matrix.main(["diag", "--resume", "--execute"])
            lab.node.workspace_engine("base", lab.NODE_CFG).joinpath(".git").mkdir(parents=True)
            lab._main(["workspace", "select", "base"])
            with self.assertRaisesRegex(ValueError, "原矩阵"):
                matrix.main(["diag", "--resume", "--execute"])
        self.assertEqual([c.args[1] for c in execute.call_args_list], ["profile", "R0"])
        root = self.root / ".matrix/diag"
        self.assertEqual(lab.read(root / "diag-M1/plan.json")["workspace"], "ws-dynamic")
        result = lab.read(root / "M1.json")
        self.assertEqual(result["baseline"]["output_tokens_per_s"], 16)
        self.assertEqual(result["output_comparison"], {
            "mismatched_request_ids": [7, 13], "profile_tokens": 17, "R0_tokens": 16,
        })
        self.assertEqual(result["phase_counts"], {"prefill": 1})
        self.assertFalse(result["coverage"]["mixed_observed"])
        self.assertFalse(result["coverage"]["target_batch_observed"])
        lab.validate_files(root / "diag-M1", lab.read(root / "diag-M1/inputs.json"))
        plan = lab.read(root / "diag-M1/plan.json")
        plan["requests"][0]["seed"] += 1
        with self.assertRaisesRegex(ValueError, "动态请求与计划不符"):
            matrix.dynamic_observation(root / "diag-M1", plan)
        self.assertFalse((self.root / "diag-M1").exists())
