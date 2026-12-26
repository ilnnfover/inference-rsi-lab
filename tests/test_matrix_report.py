import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import lab
from rsi_lab.core.evidence import digest, evidence_files, save
from tools.matrix import matrix_report as report
from tools.matrix import profile_matrix


class MatrixFixture(unittest.TestCase):
    def setUp(self):
        self.runs = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.enterContext(patch.object(lab, "RUNS", self.runs))
        self.root = self.runs / ".matrix/sample"
        self.root.mkdir(parents=True)
        engine = lab.engine_config()
        self.plans = profile_matrix.scenarios("sample", ["P1", "P2", "D3"], engine)
        save(self.root / "matrix.json", dict(engine=engine, devices="0,1", plans=self.plans))

    def collect(self, index, seconds, *, old=False, commit="clean", graph="default", observed=None, extra_files=None):
        row = self.plans[index]
        run = self.runs / row["run"]
        run.mkdir()
        plan = dict(row, engine=lab.engine_config(), baseline={}, environment={"commit": commit},
                    devices="0,1", rounds=3, profile_rounds=1)
        save(run / "plan.json", plan)
        save(run / "profile.graph.json", {"graph": graph})
        save(run / "profile.json", {"ranks": {r: {"top": [{"op_type": "MatMul"}]} for r in "01"}})
        batch = row["batch"]
        anchor = dict(phase=row["phase"], batch=batch, tokens=observed or batch * row["input_len"], logical_step="L")
        ranks = {r: dict(step=r, stage_us=10 + int(r) + index, computing_us=6, exposed_comm_us=2,
                         free_us=2 + int(r), anchor=anchor) for r in "01"}
        save(run / "alignment.json", dict(status="anchored", matched_steps=1, duration_source="max_stage_proxy",
                                          pairs=[dict(ranks=ranks, duration_us=11, logical_step="L")]))
        record = {"run": run.name}
        if not old:
            ref = self.root / "baseline" / run.name
            ref.mkdir(parents=True)
            save(ref / "plan.json", plan)
            for arm in ("profile", "R0"):
                save(ref / f"{arm}.graph.json", {"graph": graph})
            requests = [dict(tokens=[1], ttft_s=seconds, e2e_s=seconds) for _ in range(batch)]
            rounds = [json.dumps(dict(batch=batch, round=i, requests=requests, prompt_sha256=str(i),
                                      input_tokens_per_s=batch*1024/seconds, output_tokens_per_s=batch/seconds))
                      for i in range(3)]
            (ref / "R0.jsonl").write_text("\n".join(rounds))
            (run / "profile-rounds.jsonl").write_text(rounds[0])
            save(ref / "inputs.json", evidence_files(ref))
            record["baseline_inputs_sha256"] = digest(ref / "inputs.json")
        for name, data in (extra_files or {}).items():
            save(run / name, data)
        save(run / "inputs.json", evidence_files(run))
        save(self.root / (row["case"] + ".json"), dict(record, inputs_sha256=digest(run / "inputs.json")))
        return run


class MatrixReport(MatrixFixture):
    def test_optional_evidence_must_match_the_capture_manifest(self):
        extras = {"inventory.json": [], "prefill_coverage.json": {"completed_requests": 1}}
        run = self.collect(0, 1, extra_files=extras)
        self.assertIsNone(report.build("sample")["cases"]["P1"]["analysis_blocker"])
        for name in extras:
            with self.subTest(name=name):
                (run / name).rename(self.runs / name)
                with self.assertRaisesRegex(ValueError, name):
                    report.build("sample")
                (self.runs / name).rename(run / name)
        legacy = self.collect(1, 2, old=True)
        self.assertIsNone(report.build("sample")["cases"]["P2"]["baseline"])
        save(legacy / "inventory.json", [])
        with self.assertRaisesRegex(ValueError, "清单缺项"):
            report.build("sample")

    def test_partial_matrix_reads_original_measurements_and_reports_ratios(self):
        self.collect(0, 1)
        self.collect(1, 2)
        data = report.build("sample")
        self.assertIsNone(data["acceptance_passed"])
        self.assertEqual(data["missing_cases"], ["D3"])
        ratios = data["comparisons"][0]["right_over_left"]
        self.assertEqual(ratios["ttft_s"], 2)
        self.assertEqual(ratios["input_tokens_per_s"], 16)
        self.assertNotIn("tpot_s", ratios)
        delta = data["comparisons"][0]["rank_delta_us"]
        self.assertEqual(delta["prefill"]["0"]["stage_us"], 1)
        self.assertIsNone(data["cases"]["P1"]["projection"])
        phase = data["cases"]["P2"]["phases"]["prefill"]
        self.assertEqual(phase["median_stage_gap_us"], 1)
        self.assertEqual(phase["rank_medians"]["1"]["free_us"], 3)
        folder = report.write(data)
        self.assertEqual(lab.read(folder / "report.json"), data)
        self.assertIn("P1 → P2", (folder / "REPORT.md").read_text())
        self.assertNotEqual(report.write(data), folder)
        (self.root / "baseline/sample-P1/R0.jsonl").write_text("changed")
        with self.assertRaisesRegex(ValueError, "证据已变化"):
            report.build("sample")

    def test_bound_but_inconsistent_batch_timing_stops_report(self):
        run = self.collect(0, 1)
        ref = self.root / "baseline" / run.name
        log = ref / "R0.jsonl"
        rows = [dict(json.loads(line), elapsed_s=2) for line in log.read_text().splitlines()]
        log.write_text("".join(json.dumps(row) + "\n" for row in rows))
        # Bind the inconsistent rates so the report has to validate the measurements themselves.
        manifest = ref / "inputs.json"
        manifest.write_text(json.dumps({**lab.read(manifest), log.name: digest(log)}))
        record = self.root / "P1.json"
        record.write_text(json.dumps(dict(lab.read(record), baseline_inputs_sha256=digest(manifest))))
        with self.assertRaisesRegex(ValueError, "输出吞吐与整批耗时"):
            report.build("sample")

    def test_old_profiles_never_supply_timing(self):
        run = self.collect(0, 1, old=True)
        self.collect(1, 2)
        data = report.build("sample")
        self.assertIsNone(data["cases"]["P1"]["baseline"])
        self.assertFalse(data["comparisons"][0]["right_over_left"])
        self.assertIn("|P1|—|", report.markdown(data))
        (run / "alignment.json").write_text("{}")
        with self.assertRaisesRegex(ValueError, "证据已变化"):
            report.build("sample")

    def test_reject_cross_environment_and_path_escape(self):
        self.collect(0, 1)
        self.collect(1, 2, commit="other")
        with self.assertRaisesRegex(ValueError, "禁止混合"):
            report.build("sample")
        with self.assertRaises(ValueError):
            report.build("../sample")

    def test_padding_requires_complete_matching_shapes_on_both_ranks(self):
        run = self.collect(0, 1)
        pairs = lab.read(run / "alignment.json")["pairs"]
        for r in "01":
            path = run / f"raw/dp0_tp{r}_ep0_rank{r}_test/kernel_details.csv"
            path.parent.mkdir(parents=True)
            path.touch()
        files = evidence_files(run)
        good = {("L", 1032): 40}
        with patch.object(report.operator_replay, "trace_counts", return_value=good):
            result = report.projection_padding(run, files, pairs)
            self.assertAlmostEqual(result["fraction"], 8 / 1032)
        for bad in [{("L", 1032): 39}, {("L", 1040): 40}, {}]:
            with patch.object(report.operator_replay, "trace_counts", side_effect=[good, bad]):
                self.assertIsNone(report.projection_padding(run, files, pairs))

    def test_partial_prefill_keeps_r0_but_cannot_generate_opportunities(self):
        from tools.matrix import matrix_discover
        self.collect(0, 1, observed=128)
        data = report.build("sample")
        case = data["cases"]["P1"]
        self.assertEqual(case["baseline"]["requests"], 3)
        self.assertIn("128/1024", case["analysis_blocker"])
        self.assertIn("跳过机会发现", report.markdown(data))
        with patch("rsi_lab.agent.analyst._invoke_msagent") as call:
            results = matrix_discover.discover(data, report.write(data))
            self.assertIn("128/1024", results["missing"]["P1"])
            call.assert_not_called()
