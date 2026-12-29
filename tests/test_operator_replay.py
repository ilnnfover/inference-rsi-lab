import csv
import signal
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import lab
from tools.matrix import matrix_report
from tools.replay import operator_replay as replay
from tools.replay import subgraph_replay as subgraphs


class TraceTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.profile = self.root / "profile"
        self.profile.mkdir()
        engine = {
            "dtype": "bfloat16",
            "tensor_parallel_size": 2,
            "compilation_config": {
                "cudagraph_mode": "FULL_AND_PIECEWISE",
                "cudagraph_capture_sizes": [32, 1024, 4096, 8192],
            },
        }
        self.plan = {
            "phase": "prefill",
            "batch": 6,
            "profile_rounds": 1,
            "rounds": 7,
            "input_len": 1024,
            "output_len": 1,
            "primary": "ttft_s",
            "blocks": 2,
            "noise_floor": 0.01,
            "mode": "live",
            "baseline": {},
            "engine": engine,
            "environment": {"commit": "base", "host_commit": "host"},
        }
        self.sub = {
            "submission_id": "s",
            "flag": replay.FLAG,
            "target": "ops/linear.py",
            "base_commit": "base",
            "host_commit": "host",
            "patch_sha256": "patch",
            "binding_sha256": "binding",
        }
        self.anchors = {
            r: {
                "phase": "prefill",
                "tokens": 6144,
                "batch": 6,
                "kv_lengths": [0] * 6,
                "prompt_lengths": [1024] * 6,
                "spec_tokens": 0,
                "prefill_chunks": [[str(i), 1024] for i in range(6)],
                "logical_step": "a",
                "request_hash": "a",
                "graph": "FULL_AND_PIECEWISE",
                "start_us": int(r),
                "end_us": int(r) + 10,
            }
            for r in ("0", "1")
        }
        for mocker in (
            patch.object(lab, "engine_config", return_value=engine),
            patch.object(lab.catalog, "switches", return_value={}),
            patch.object(lab, "RUNS", self.root / "runs"),
            patch.object(replay.quick, "load_groups", return_value=([([self.sub], None)], {})),
        ):
            mocker.start()
            self.addCleanup(mocker.stop)

    def test_subgraph_prefill_preserves_state_context_and_rejects_rank_drift(self):
        self.plan["devices"] = "2,3"
        self.plan["engine"]["model"] = "qwen"
        self.plan["environment"]["model_files"] = {"config.json": "model"}
        kwargs = {"Type": "ChunkGatedDeltaRule",
                  "Input Shapes": "6144,8,128;6144,8,128;6144,16,128;6144,16;6,16,128,128;6;6144,16",
                  "Input Data Types": "DT_BF16;" * 5 + "INT32;FLOAT",
                  "Input Formats": "NCL;NCL;NCL;ND;NCHW;ND;ND",
                  "Output Shapes": "6144,16,128;6,16,128,128", "Output Data Types": "DT_BF16;DT_BF16"}
        for rank in ("0", "1"):
            self.kernels(rank, count=30, **kwargs)
        self.save()
        case, = subgraphs.extract(self.profile, ["gdn"], 1)["cases"]
        self.assertEqual(case["state_rows"], 6)
        self.assertEqual(case["lengths"], [1024] * 6)
        self.assertEqual(case["rows"], 6144)
        with self.assertRaises(ValueError):
            subgraphs.extract(self.profile, ["gdn"], 2)
        with self.assertRaises(ValueError):
            subgraphs.extract(self.profile, ["moe_router"], 1)
        self.kernels("1", count=29, **kwargs)
        self.save()
        with self.assertRaisesRegex(ValueError, "调用次数"):
            subgraphs.extract(self.profile, ["gdn"], 1)
        kwargs["Input Data Types"] = "FLOAT;" * 5 + "INT32;FLOAT"
        self.kernels("1", count=30, **kwargs)
        self.save()
        with self.assertRaisesRegex(ValueError, "双卡"):
            subgraphs.extract(self.profile, ["gdn"], 1)
        self.kernels("0", count=30, **kwargs)
        self.save()
        with self.assertRaisesRegex(ValueError, "dtype"):
            subgraphs.extract(self.profile, ["gdn"], 1)

    def test_subgraph_report_requires_parity_and_complete_finite_rounds(self):
        plan = dict(cases=[dict(op="gdn")], candidate_sha256="sha", rounds=2)
        reports = [dict(rank=i, results=[dict(op="gdn", reference=[4, 4], candidate=[2, 2], validated=True)])
                   for i in (0, 1)]
        report = subgraphs.summarize(plan, reports)
        self.assertEqual(report["results"][0]["speedup"], 2)
        self.assertIsNone(report["acceptance_passed"])
        for change in (dict(validated=False), dict(candidate=[1]), dict(reference=[1, float("nan")])):
            row = dict(reports[1]["results"][0], **change)
            with self.assertRaises(ValueError):
                subgraphs.summarize(plan, [reports[0], dict(rank=1, results=[row])])

    def kernels(self, rank, rows=8192, count=40, **overrides):
        path = self.profile / f"raw/dp0_tp{rank}_ep0_rank{rank}_session/kernel_details.csv"
        path.parent.mkdir(parents=True, exist_ok=True)
        mm = {
            "Step Id": str(3 + int(rank)),
            "Model ID": "9",
            "Device_id": self.plan.get("devices", "0,1").split(",")[int(rank)],
            "Type": "MatMulV2" if rows == 32 else "MatMulV3",
            "Input Formats": "ND;ND",
            "Input Shapes": f'"{rows},2048;2048,2048"',
            "Input Data Types": "DT_BF16;DT_BF16",
            "Output Formats": "ND",
            "Output Data Types": "DT_BF16",
            "Output Shapes": f'"{rows},2048"',
        }
        ar = dict(mm, Type="hcom_allReduce_")
        with path.open("w", newline="") as out:
            writer = csv.DictWriter(out, fieldnames=list(mm))
            writer.writeheader()
            writer.writerows([mm, dict(mm, Type="Add"), ar, mm, dict(ar, **{"Model ID": "10"})])
            writer.writerows([dict(mm, **overrides), ar] * count)
        return path

    def save(self):
        ranks = {r: {"anchor": a, "step": str(3 + int(r))} for r, a in self.anchors.items()}
        alignment = {
            "status": "anchored",
            "matched_steps": 1,
            "excluded": [],
            "unmatched": {"0": [], "1": []},
            "pairs": [{"logical_step": "a", "ranks": ranks}],
        }
        self.sub["workload_sha256"] = lab.hub.workload_sha256(self.plan)
        for name in ("inputs", "plan", "alignment"):
            (self.profile / f"{name}.json").unlink(missing_ok=True)
        lab.save(self.profile / "plan.json", self.plan)
        lab.save(self.profile / "alignment.json", alignment)
        lab.save(self.profile / "inputs.json", lab.evidence_files(self.profile))

    def test_device_order_matrix_report(self):
        self.plan["devices"] = "2,3"
        for rank in self.anchors:
            self.kernels(rank)
        self.save()
        files = lab.read(self.profile / "inputs.json")
        pairs = lab.read(self.profile / "alignment.json")["pairs"]
        result = matrix_report.projection_padding(self.profile, files, pairs)
        self.assertEqual(result["padded_rows"], 2048)

    def test_device_order_legacy_replay(self):
        self.plan["devices"] = "3,2"
        for rank in self.anchors:
            self.kernels(rank)
        self.save()
        self.assertEqual(replay.extract(self.profile, self.sub)["steps"][0]["calls"], 40)

    def test_padded_rows_no_device_or_workspace_for_extraction(self):
        for rank in self.anchors:
            self.kernels(rank)
        self.save()
        with patch.object(lab.node, "acquire_devices") as lock, patch.object(lab.node, "prepare_workspace") as ws:
            folder = replay.run([("s", self.profile)], "0,1", extract_only=True)
            lock.assert_not_called()
            ws.assert_not_called()
        plan = lab.read(folder / "replay.json")
        self.assertIsNone(plan["trace_stride"])
        self.assertIsNone(plan["acceptance_passed"])
        self.assertEqual(
            plan["traces"][0]["steps"], [{"scheduled": 6144, "rows": 8192, "calls": 40, "logical_step": "a"}]
        )
        self.assertFalse((folder / "summary.json").exists())

    def test_platform_sizes_require_frozen_profile_graph(self):
        config = self.plan["engine"]["compilation_config"]
        config.pop("cudagraph_capture_sizes")
        self.plan.update(batch=1, input_len=129)
        for rank, anchor in self.anchors.items():
            anchor.update(tokens=129, batch=1, kv_lengths=[0], prompt_lengths=[129], prefill_chunks=[["0", 129]])
            self.kernels(rank, rows=136)
        graph = self.profile / "profile.graph.json"
        self.save()
        lab.save(graph, dict(config, cudagraph_capture_sizes=[128, 136, 144]))
        with self.assertRaisesRegex(ValueError, "图档位"):
            replay.extract(self.profile, self.sub)
        self.save()
        result = replay.extract(self.profile, self.sub)
        self.assertEqual(result["steps"][0]["rows"], 136)
        self.assertIn(graph.name, result["sources"])
        graph.write_text("{}")
        with self.assertRaisesRegex(ValueError, "已变化"):
            replay.extract(self.profile, self.sub)

    def test_prefill_rejects_missing_batch_even_when_both_ranks_agree(self):
        self.plan["profile_rounds"] = 2
        for rank in self.anchors:
            self.kernels(rank)
        self.save()
        with self.assertRaisesRegex(ValueError, "6/12.*6144/12288"):
            replay.extract(self.profile, self.sub)

    def test_decode_requires_full_window(self):
        self.plan.update(phase="decode", batch=32, decode_steps=1, output_len=64, primary="tpot_s")
        config = {"cudagraph_mode": "FULL_DECODE_ONLY"}
        self.plan["engine"]["compilation_config"] = config
        lab.save(self.profile / "profile.graph.json", dict(config, cudagraph_capture_sizes=[8, 16, 32]))
        for rank, anchor in self.anchors.items():
            anchor.update(
                graph=config["cudagraph_mode"],
                phase="decode",
                tokens=32,
                batch=32,
                cohort_hash="x",
                prompt_lengths=[1024] * 32,
                kv_lengths=[1024] * 32,
            )
            self.kernels(rank, rows=32)
        self.save()
        self.assertEqual(replay.extract(self.profile, self.sub)["steps"][0]["rows"], 32)
        self.plan["decode_steps"] = 2
        self.save()
        with self.assertRaisesRegex(ValueError, "连续窗口"):
            replay.extract(self.profile, self.sub)

    def test_reject_changed_evidence_and_wrong_workload(self):
        path = self.kernels("0")
        self.kernels("1")
        self.save()
        with self.assertRaisesRegex(ValueError, "负载"):
            replay.extract(self.profile, dict(self.sub, workload_sha256="stale"))
        path.write_text("modified")
        with self.assertRaisesRegex(ValueError, "已变化"):
            replay.extract(self.profile, self.sub)

    def test_reject_missing_rank_and_wrong_dtype(self):
        self.kernels("0")
        self.save()
        with self.assertRaisesRegex(ValueError, "缺少两卡"):
            replay.extract(self.profile, self.sub)
        self.kernels("1", **{"Input Data Types": "DT_FLOAT;DT_FLOAT"})
        self.save()
        with self.assertRaisesRegex(ValueError, "不匹配"):
            replay.extract(self.profile, self.sub)

    def test_reject_partial_even_when_both_ranks_agree(self):
        for rank in self.anchors:
            self.kernels(rank, count=39)
        self.save()
        with self.assertRaisesRegex(ValueError, "40"):
            replay.extract(self.profile, self.sub)

    def test_reject_shape_and_schedule_disagreement(self):
        for rank in self.anchors:
            self.kernels(rank, rows=4096)
        self.save()
        with self.assertRaisesRegex(ValueError, "执行行数"):
            replay.extract(self.profile, self.sub)

    def test_reject_mismatched_anchors(self):
        for rank in self.anchors:
            self.kernels(rank)
        self.anchors["1"]["request_hash"] = "b"
        self.save()
        with self.assertRaisesRegex(ValueError, "调度上下文"):
            replay.extract(self.profile, self.sub)

    def test_other_patch_never_launches(self):
        self.sub["flag"] = "other"
        with self.assertRaisesRegex(ValueError, "仅支持"), patch.object(replay, "launch") as launch:
            replay.run([("s", self.profile)], "0,1")
        launch.assert_not_called()


class ResultsTests(unittest.TestCase):
    def setUp(self):
        self.plan = {"rounds": 2, "shapes": [32]}
        self.reports = [
            {
                "rank": i,
                "results": [
                    {
                        "rows": 32,
                        "hit": True,
                        "fallback": True,
                        "graph_replayed": True,
                        "max_abs_error": 0.01,
                        "x_stride": [2048, 1],
                        "weight_stride": [2048, 1],
                        "samples_us": {"baseline": [4, 2] if i else [3, 4], "candidate": [2, 1] if i else [1, 2]},
                    }
                ],
            }
            for i in (0, 1)
        ]

    def test_compare_slowest_ranks_within_each_pair(self):
        result = replay.summarize(self.plan, self.reports)[32]
        self.assertEqual(result["baseline_us"], 4)
        self.assertEqual(result["candidate_us"], 2)
        self.assertEqual(result["paired_gain"], 0.5)

    def test_incomplete_or_failed_replay_is_not_a_speedup(self):
        with self.assertRaises(ValueError):
            replay.summarize(self.plan, self.reports[:1])
        row = self.reports[1]["results"][0]
        for key, bad in [
            ("hit", False),
            ("fallback", False),
            ("graph_replayed", False),
            ("rows", 64),
            ("x_stride", [4096, 2]),
            ("max_abs_error", float("nan")),
            ("samples_us", {"baseline": [1, -1]}),
            ("samples_us", {"baseline": [1]}),
        ]:
            with self.subTest(key=key), patch.dict(row, {key: bad}), self.assertRaises(ValueError):
                replay.summarize(self.plan, self.reports)

    def test_unknown_and_wrong_sign_never_gate(self):
        ids = {"submission_id": "s", "binding_sha256": "b", "workload_sha256": "w"}
        trace = dict(ids, phase="prefill", steps=[{"rows": 1024, "calls": 40}, {"rows": 8192, "calls": 120}])
        results = {1024: {"baseline_us": 10, "candidate_us": 20}, 8192: {"baseline_us": 20, "candidate_us": 10}}
        history = {
            "verdict": "within_noise",
            "gains": {"ttft_s": -0.02},
            "primary": "ttft_s",
            "mismatches_count": 0,
        }
        sub = dict(ids, workload={"primary": "ttft_s"}, dev_result=history)

        def comparison():
            (row,) = replay.shadow([trace], [sub], results)
            self.assertEqual(row["next"], "needs_engine")
            return row["comparison"]

        self.assertEqual(comparison(), "unknown")
        history["verdict"] = "regression"
        self.assertEqual(comparison(), "would_miss_regression")
        history.update(verdict="review_signal", gains={"ttft_s": 0.02})
        self.assertEqual(comparison(), "same_direction")
        results[8192]["candidate_us"] = 30
        self.assertEqual(comparison(), "would_miss_positive")
        history["mismatches_count"] = 1
        self.assertEqual(comparison(), "unknown")
        sub["binding_sha256"] = "different"
        with self.assertRaises(ValueError):
            comparison()

    def test_peer_failure_or_timeout_reaps_both_workers(self):
        trial = SimpleNamespace(plan={"baseline": {"env": {}}}, engine=Path("/tmp/source"))
        for code, now in ((1, 1), (None, 241)):
            workers = [Mock(pid=10), Mock(pid=11)]
            workers[0].poll.return_value = None
            workers[1].poll.return_value = code
            with (
                tempfile.TemporaryDirectory() as tmp,
                patch.object(lab, "runtime_env", return_value={}),
                patch.object(replay.subprocess, "Popen", side_effect=workers),
                patch.object(replay.os, "killpg") as kill,
                patch.object(replay.time, "monotonic", side_effect=[0, now]),
                self.assertRaisesRegex(RuntimeError, "回放超时"),
            ):
                replay.launch(Path(tmp), trial)
            kill.assert_any_call(10, signal.SIGKILL)
            self.assertEqual(kill.call_count, 1 if code else 2)
            for worker in workers:
                worker.wait.assert_called_once()
