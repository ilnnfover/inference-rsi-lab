"""CSV-only TP2 replay, including the two real msAgent prompt paths."""

import json
import os
import shutil
import statistics
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from rsi_lab.agent import analyst
from rsi_lab.core import evidence
from rsi_lab.core.step_hotspots import build_report


class StepHotspotsTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.run = self.root / "run"
        self.raw = self.run / "raw"
        self.mapping = {"evidence": "test", "ranks": {}}
        for rank in ("0", "1"):
            folder = self.raw / f"rank{rank}"
            folder.mkdir(parents=True)
            anchors = self.mapping["ranks"][rank] = {}
            steps = ["Step,Computing,Communication(Not Overlapped),Free,Stage"]
            kernels = ["Step Id,Type,Duration(us)", ",Fill,7", "888,Fill,9"]
            for i in range(1, 69):
                step = str(i + 100 * int(rank))
                anchors[step] = dict(
                    logical_step=f"L{i}", phase="decode", batch=1, tokens=1, spec_tokens=0,
                    graph="full", request_hash=f"req{i}", kv_lengths=[127 + i]
                )
                if i == 68:
                    anchors[step].update(batch=2, tokens=2, kv_lengths=[195, 195])
                # The slowest step lies after the old 64-step prompt cut-off.
                free, comm = (60, 30) if i == 67 else (1, 2)
                compute = (20 if i % 10 == 0 else 10) + int(rank)
                steps.append(f"{step},{compute},{comm},{free},{compute + comm + free}")
                kernels.extend([
                    f"{step},GroupedMatmul,2", f"{step},GroupedMatmul,{compute - 3}",
                    f"{step},AllReduce,{comm}", f"{step},Constant,1",
                ])
            (folder / "step_trace_time.csv").write_text("\n".join(steps))
            (folder / "kernel_details.csv").write_text("\n".join(kernels))
            (folder / "op_statistic.csv").write_text(
                "OP Type,Count,Total Time(us),Ratio(%)\nOther,1,99,100\n"
            )
        evidence.save(self.raw / "step_map.json", self.mapping)
        evidence.analyze(self.raw, self.run, None)

    def test_both_prompts_show_tail_after_step_64(self):
        engine = self.root / "engine"
        hub = self.root / "hub"
        analyst.prepare(self.run, engine, hub_root=hub)
        with (
            patch.dict(os.environ, MSAGENT_EVIDENCE_MODE="inline"),
            patch.object(analyst, "binary", return_value="stub"),
            patch.object(analyst, "_invoke_msagent", side_effect=RuntimeError("stop")) as invoke,
        ):
            for action in (analyst.diagnose, analyst.discover):
                with self.assertRaisesRegex(RuntimeError, "stop"):
                    if action == analyst.diagnose:
                        action(self.run, engine)
                    else:
                        action(self.run, engine, hub_root=hub, publish=False)
                prompt = invoke.call_args.args[1]
                for word in ("GroupedMatmul", "AllReduce", "167", "free_us", "59", "缺口"):
                    self.assertIn(word, prompt)

    def test_cross_rank_replay_by_local_step_with_csv_provenance(self):
        before = evidence.evidence_files(self.run)
        evidence.save(self.run / "inputs.json", before)
        proc = subprocess.run(
            [sys.executable, "-m", "rsi_lab.core.step_hotspots", str(self.run)],
            check=True, capture_output=True, text=True, timeout=20,
        )
        report = json.loads(proc.stdout)
        self.assertIsNone(report["acceptance_passed"])
        self.assertEqual(report["gaps"], [])
        self.assertEqual(before, {k: v for k, v in evidence.evidence_files(self.run).items()
                                  if k != "inputs.json"})
        first, other = report["groups"]
        self.assertEqual(first["context"], ["decode", 1, 1, "full", 0])
        self.assertEqual(first["kv_range"], [128, 194])
        self.assertEqual(first["samples"], 67)
        self.assertEqual(first["worst_step"], "L67")
        row = first["steps"][0]
        self.assertEqual(row["rank1_minus_rank0"]["stage_us"], 1)
        self.assertEqual(row["rank1_minus_rank0"]["kernels"]["GroupedMatmul"],
                         {"duration_us": 1, "calls": 0})
        self.assertEqual(row["ranks"]["1"]["step"], "101")
        self.assertEqual(row["ranks"]["1"]["kernels"]["GroupedMatmul"],
                         {"lines": [4, 5], "calls": 2, "duration_us": 10})
        source = report["sources"]["1"]
        self.assertEqual(source["kernel_sha256"], before["raw/rank1/kernel_details.csv"])
        self.assertEqual(source["skipped"], {
            "no_step": {"rows": 1, "duration_us": 7}, "unmatched": {"rows": 1, "duration_us": 9}
        })
        self.assertEqual(first["vs_p50"]["worst"]["1"]["free_us"], 59)
        self.assertEqual(first["vs_p50"]["worst"]["1"]["exposed_comm_us"], 28)
        self.assertEqual(first["vs_p50"]["worst"]["1"]["kernels"]["AllReduce"]["duration_us"], 28)
        self.assertEqual(first["vs_p50"]["p95"]["0"]["kernels"]["GroupedMatmul"]["duration_us"], 10)
        self.assertEqual(other["samples"], 1)
        self.assertIn("样本不足", other["statistics"]["1"]["GroupedMatmul"]["reason"])
        self.assertIn("无方差", first["statistics"]["1"]["Constant"]["reason"])
        stats = first["statistics"]["0"]["GroupedMatmul"]
        self.assertGreater(stats["stdev_us"], 0)
        self.assertEqual(stats["samples"], 67)
        # 60 × (9,13), 6 × (19,23), 1 × (9,100). Keep the last outlier in Pearson.
        self.assertAlmostEqual(stats["stage_pearson"], 0.2262234521)

    def test_minimal_copy_without_global_step_map_or_profile(self):
        (self.raw / "step_map.json").unlink()
        (self.run / "profile.json").unlink()
        report = build_report(self.run)
        self.assertIn("内嵌锚点", str(report["gaps"]))
        self.assertEqual(report["groups"][0]["steps"][0]["ranks"]["0"]["step"], "1")

    def test_missing_rank_or_op_is_not_a_zero_duration(self):
        (self.raw / "rank1/kernel_details.csv").unlink()
        path = self.raw / "rank0/kernel_details.csv"
        path.write_text(path.read_text().replace("67,AllReduce,30", "67,Other,30"))
        report = build_report(self.run)
        self.assertIn("rank1 缺少 kernel_details.csv", report["gaps"])
        group = report["groups"][0]
        self.assertEqual(group["statistics"]["1"], {})
        self.assertEqual(group["steps"][0]["rank1_minus_rank0"]["kernels"], {})
        self.assertNotIn("AllReduce", group["vs_p50"]["worst"]["0"]["kernels"])
        self.assertIn("AllReduce", group["vs_p50"]["worst"]["0"]["unpaired_types"])
        partial = group["statistics"]["0"]["AllReduce"]
        self.assertEqual(partial["samples"], 66)
        self.assertIsNone(partial["stage_pearson"])
        self.assertIn("部分步", partial["reason"])

    def test_reused_capture_checks_source_and_rejects_changed_kernels(self):
        evidence.save(self.run / "inputs.json", evidence.evidence_files(self.run))
        reuse = self.root / "reuse"
        reuse.mkdir()
        for name in ("alignment.json", "profile.json"):
            shutil.copy(self.run / name, reuse)
        reference = {"run": self.run.name, "inputs_sha256": evidence.digest(self.run / "inputs.json")}
        evidence.save(reuse / "plan.json", {"profile_source": reference})
        evidence.save(reuse / "inputs.json", evidence.evidence_files(reuse))
        self.assertEqual(build_report(self.run), build_report(reuse))
        (self.raw / "rank0/kernel_details.csv").write_text("tampered")
        with self.assertRaisesRegex(ValueError, "清单不匹配"):
            build_report(reuse)
        with self.assertRaisesRegex(ValueError, "清单不匹配"):
            analyst._batch_prompt(reuse, "test", self.root)

    def test_alignment_conflict_blocks_report_and_agent(self):
        path = self.run / "alignment.json"
        original = json.loads(path.read_text())
        for key, replacement in (("batch", 4), ("logical_step", "wrong")):
            with patch.dict(original["pairs"][2]["ranks"]["1"]["anchor"], {key: replacement}):
                path.write_text(json.dumps(original))
            with self.assertRaisesRegex(ValueError, "冲突"):
                build_report(self.run)
            with self.assertRaisesRegex(ValueError, "冲突"):
                analyst._batch_prompt(self.run, "test", self.root)

    def test_unanchored_replay_never_invents_mapping(self):
        (self.raw / "step_map.json").unlink()
        replay = self.root / "old"
        replay.mkdir()
        evidence.analyze(self.raw, replay, None)
        with self.assertRaisesRegex(ValueError, "锚定"):
            build_report(replay)
        prompt = analyst._batch_prompt(replay, "test", self.root)
        self.assertIn("缺少调度锚点", prompt)
        self.assertNotIn("GroupedMatmul", prompt)

    def test_invalid_kernel_durations_block_diagnostics(self):
        path = self.raw / "rank0/kernel_details.csv"
        for duration in ("-1", "nan", "inf"):
            path.write_text(f"Step Id,Type,Duration(us)\n1,K,{duration}")
            with self.assertRaisesRegex(ValueError, "耗时无效"):
                build_report(self.run)

    def test_external_analyze_preserves_shapes_and_first_step_outlier(self):
        for rank in ("0", "1"):
            path = self.raw / f"rank{rank}" / "step_trace_time.csv"
            path.write_text(path.read_text().replace(
                f"{1 + 100 * int(rank)},{10 + int(rank)},2,1,{13 + int(rank)}\n",
                f"{1 + 100 * int(rank)},{10 + int(rank)},31,70,{111 + int(rank)}\n", 1,
            ))
            kernel = path.with_name("kernel_details.csv")
            lines = kernel.read_text().splitlines()
            suffix = [",Input Shapes,Output Shapes"] + [",,"] * (len(lines) - 1)
            suffix[3] = suffix[4] = ',"8,1024","8,512"'
            kernel.write_text("\n".join(x + y for x, y in zip(lines, suffix, strict=True)))
        other = self.root / "offline"
        other.mkdir()
        evidence.analyze(self.raw, other, None)
        report = build_report(other)
        group = report["groups"][0]
        self.assertEqual(group["worst_step"], "L1")
        self.assertEqual(group["vs_p50"]["worst"]["1"]["free_us"], 69)
        self.assertEqual(group["vs_p50"]["worst"]["1"]["exposed_comm_us"], 29)
        self.assertEqual(group["vs_p50"]["p95"]["1"]["kernels"]["GroupedMatmul"]["duration_us"], 10)
        op = group["steps"][0]["ranks"]["1"]["kernels"]["GroupedMatmul"]
        self.assertEqual(op["shapes"]["Input Shapes"], {"8,1024": 2})
        self.assertEqual(op["shapes"]["Output Shapes"], {"8,512": 2})

    def test_bounded_summary_and_missing_step_table(self):
        kernel = self.raw / "rank1/kernel_details.csv"
        kernel.write_text(kernel.read_text().replace("GroupedMatmul", "乘" * 3000))
        extra = analyst._hotspot_prompt(self.run)
        self.assertLess(len(extra.encode()), 7000)
        self.assertIn("超出提示预算", extra)
        (kernel.parent / "step_trace_time.csv").unlink()
        with self.assertRaisesRegex(ValueError, "缺少双卡 step"):
            build_report(self.run)

    def test_historical_macro_prompt_survives_missing_tables_but_rejects_conflicts(self):
        evidence.save(self.run / "inputs.json", evidence.evidence_files(self.run))
        (self.raw / "rank1/step_trace_time.csv").unlink()
        for missing in ("step_trace_time.csv", "原始 CSV 目录"):
            if missing == "原始 CSV 目录":
                self.raw.rename(self.root / "archive")
            prompt = analyst._batch_prompt(self.run, "test", self.root)
            self.assertIn(missing, prompt)
            self.assertIn('["101",11.0,2.0,1.0,14.0]', prompt)
            self.assertNotIn("GroupedMatmul", prompt)
        self.raw.symlink_to(self.root / "archive")
        with self.assertRaisesRegex(ValueError, "无效"):
            analyst._batch_prompt(self.run, "test", self.root)
        self.raw.unlink()
        path = self.run / "alignment.json"
        path.write_text(path.read_text() + " ")
        with self.assertRaisesRegex(ValueError, "清单不匹配"):
            analyst._batch_prompt(self.run, "test", self.root)

    def test_consumed_csv_must_match_both_bindings(self):
        inputs = evidence.evidence_files(self.run)
        inputs["raw/trace_view.json"] = "1" * 64
        evidence.save(self.run / "inputs.json", inputs)
        manifest = evidence.evidence_files(self.run)
        manifest["raw/trace_view.json"] = "2" * 64
        path = self.run / "manifest.json"
        evidence.save(path, manifest)
        self.assertEqual(build_report(self.run)["gaps"], [])
        manifest["raw/rank0/kernel_details.csv"] = "0" * 64
        path.write_text(json.dumps(manifest))
        with self.assertRaisesRegex(ValueError, "清单不匹配 kernel_details.csv"):
            build_report(self.run)

    def test_hotspot_prompt_surfaces_tail_only_unpaired_kernel(self):
        path = self.raw / "rank0/kernel_details.csv"
        path.write_text(path.read_text() + "\n67,FallbackSlowOp,42")
        prompt = analyst._hotspot_prompt(self.run)
        self.assertIn("only_in_step", prompt)
        self.assertIn("FallbackSlowOp", prompt)

    def test_external_raw_under_symlinked_parent_resolves_while_direct_symlink_fails(self):
        ext_root = self.root / "real_storage"
        ext_raw = ext_root / "raw_copy"
        shutil.copytree(self.raw, ext_raw)
        parent_link = self.root / "linked_mount"
        parent_link.symlink_to(ext_root)
        other = self.root / "ext_run"
        other.mkdir()
        evidence.analyze(ext_raw, other, None)
        profile_path = other / "profile.json"
        profile = json.loads(profile_path.read_text())
        profile["raw"] = str(parent_link / "raw_copy")
        profile_path.write_text(json.dumps(profile))
        report = build_report(other)
        self.assertEqual(report["groups"][0]["worst_step"], "L67")

        direct_link = self.root / "direct_raw_link"
        direct_link.symlink_to(ext_raw)
        profile["raw"] = str(direct_link)
        profile_path.write_text(json.dumps(profile))
        with self.assertRaisesRegex(ValueError, "无效"):
            build_report(other)

    def test_missing_clock_aligned_and_statistics_error_degrade_cleanly(self):
        (self.raw / "step_map.json").unlink()
        align_path = self.run / "alignment.json"
        saved = json.loads(align_path.read_text())
        saved.pop("clock_aligned", None)
        align_path.write_text(json.dumps(saved))
        with patch("rsi_lab.core.step_hotspots.statistics.correlation", side_effect=statistics.StatisticsError("constant")):
            report = build_report(self.run)
        stats = report["groups"][0]["statistics"]["0"]["GroupedMatmul"]
        self.assertIsNone(stats["stage_pearson"])
        self.assertIn("无方差", stats["reason"])
