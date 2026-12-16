import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import lab
from evidence import digest, evidence_files, save
from tools import matrix_report as report
from tools import profile_matrix


class MatrixReport(unittest.TestCase):
    def setUp(self):
        self.runs = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.enterContext(patch.object(lab, "RUNS", self.runs))
        self.root = self.runs / ".matrix/sample"
        self.root.mkdir(parents=True)
        engine = lab.engine_config()
        self.plans = profile_matrix.scenarios("sample", ["P1", "P2", "D3"], engine)
        save(self.root / "matrix.json", dict(engine=engine, devices="0,1", plans=self.plans))

    def collect(self, index, seconds, *, old=False, commit="clean", graph="default"):
        row = self.plans[index]
        run = self.runs / row["run"]
        run.mkdir()
        plan = dict(row, engine=lab.engine_config(), baseline={}, environment={"commit": commit},
                    devices="0,1", rounds=3, profile_rounds=1)
        save(run / "plan.json", plan)
        save(run / "profile.graph.json", {"graph": graph})
        save(run / "profile.json", {"ranks": {r: {"top": [{"op_type": "MatMul"}]} for r in "01"}})
        batch = row["batch"]
        anchor = dict(phase=row["phase"], batch=batch, tokens=batch * row["input_len"], logical_step="L")
        ranks = {r: dict(step=r, stage_us=10 + int(r), computing_us=6, exposed_comm_us=2,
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
        save(run / "inputs.json", evidence_files(run))
        save(self.root / (row["case"] + ".json"), dict(record, inputs_sha256=digest(run / "inputs.json")))
        return run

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
