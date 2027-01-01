import json
import tempfile
import unittest
from pathlib import Path

import lab
from tools.probes.startup import report


class Startup(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def test_nested_and_incomplete(self):
        root = self.root
        lab.save(root / "plan.json", {"order": ["R0", "AA0", "AA1", "R1", "00-0-B0"], "rounds": 7})
        for arm in ("profile", "export", "R0", "AA0"):
            lab.save(root / f"{arm}.command.json", {
                "start": f"2026-01-01T00:{'05:03' if arm == 'AA0' else '00:00'}+00:00",
                "end": f"2026-01-01T00:{'10:03' if arm == 'AA0' else '05:00'}+00:00",
                "process_s": 300, "exit_code": 0,
            })
            lab.save(root / f"{arm}.timing.json", dict(
                engine_init_s=240, warmup_s=3, measurement_s=12, rounds=1 if arm == "AA0" else 7,
            ))
            (root / f"{arm}.log").write_text(
                "Loading weights took 68.12 seconds\nLoading weights took 72.82 seconds\n"
                "Model loading took 32 GiB memory and 77.14 seconds\n"
                "Model runner load_model total time: 78.12 seconds\n"
                "torch.compile takes 55.0 s in total\n"
                "No available shared memory broadcast block found in 60 seconds\n"
                "Graph capturing finished in 16 secs, took 1.09 GiB\n"
                "init engine (profile, create kv cache, warmup model) took 60.20 seconds\n"
            )
        lab.save(root / "AA1.command.json", {"exit_code": 1, "process_s": 60})
        (root / "R1.log").touch()
        (root / "R1.timing.json").write_text("{")
        before = lab.evidence_files(root)
        output = report(root)
        self.assertEqual(lab.evidence_files(root), before)
        a, b, c, d = output["arms"]
        self.assertEqual([a["weights_s"], a["load_model_s"], a["compile_s"], a["capture_s"],
                          a["init_engine_log_s"]], [72.82, 78.12, 55, 16, 60.2])
        self.assertTrue(a["broadcast_warning"])
        self.assertEqual(a["outside_worker_timers_s"], 45)
        self.assertEqual(b["gap_s"], 3)
        self.assertEqual([b["status"], c["status"], d["status"]], ["early_stop", "failed", "incomplete"])
        self.assertEqual(output["unobserved"], ["00-0-B0"])
        self.assertEqual(output["complete_arm_stats"]["weights_s"]["n"], 1)
        self.assertEqual(output["observed_process_card_min"], 22)
        self.assertIsNone(d["weights_s"])

    def test_resident_screen_estimate_requires_complete_pair(self):
        order = ["R0", "00-0-B1"]
        workloads = [{"phase": "prefill"}, {"phase": "decode"}]
        lab.save(self.root / "plan.json", {
            "quick": True, "screen_workloads": workloads, "order": order, "rounds": 14,
        })
        for arm in order:
            lab.save(self.root / f"{arm}.command.json", {"process_s": 300, "exit_code": 0})
            lab.save(self.root / f"{arm}.timing.json", {
                "rounds": 14, "engine_init_s": 240, "warmup_s": 5, "measurement_s": 30,
            })
            result = report(self.root)
            self.assertEqual(result["workload"], workloads)
            self.assertEqual(result["resident_screen"]["estimated_avoided_init_s"], None if arm == "R0" else 480)

    def test_resident_screen_accounts_for_text_control_once(self):
        plan = {
            "quick": True, "screen_workloads": [{"phase": "prefill"}, {"phase": "decode"}],
            "order": ["R0", "00-0-B1"], "rounds": 6,
        }
        lab.save(self.root / "plan.json", plan)
        lab.save(self.root / "quick.json", {"total_card_minutes": 31})
        lab.save(self.root / "text_check.json", {"tokens_match": True})
        control = self.root / "default"
        control.mkdir()
        lab.save(control / "plan.json", dict(plan, order=["R0"]))

        def record(folder, arm, start, end):
            lab.save(folder / f"{arm}.command.json", {
                "start": f"2026-01-01T00:{start}+00:00", "end": f"2026-01-01T00:{end}+00:00",
                "process_s": 300, "exit_code": 0,
            })
            lab.save(folder / f"{arm}.timing.json", {
                "rounds": 6, "engine_init_s": 250 if folder == control else 210, "warmup_s": 5, "measurement_s": 20,
            })

        record(self.root, "R0", "05:03", "10:03")
        record(self.root, "00-0-B1", "10:08", "15:08")
        partial = report(self.root)
        self.assertEqual(partial["unobserved"], ["default/R0"])
        self.assertIsNone(partial["resident_screen"]["estimated_avoided_init_s"])
        record(control, "R0", "00:00", "05:00")
        summary = report(self.root)
        self.assertEqual([r["arm"] for r in summary["arms"]], ["R0", "R0", "00-0-B1"])
        self.assertEqual(summary["arms"][0]["folder"], "default")
        self.assertEqual([r["gap_s"] for r in summary["arms"]], [None, 3, 5])
        self.assertEqual(summary["observed_process_card_min"], 30)
        self.assertEqual(summary["resident_screen"]["observed_processes"], 3)
        self.assertEqual(summary["resident_screen"]["extra_control_starts"], 1)
        self.assertEqual(summary["resident_screen"]["estimated_avoided_init_s"], 420)
        self.assertEqual(summary["resident_screen"]["total_card_minutes"], 31)
        self.assertTrue(summary["text_check"]["tokens_match"])
        (control / "R0.timing.json").unlink()
        self.assertIsNone(report(self.root)["resident_screen"]["estimated_avoided_init_s"])

    def test_startup_requires_explicit_valid_round_counts(self):
        plan = {
            "quick": True, "screen_workloads": [{"phase": "prefill"}, {"phase": "decode"}],
            "order": ["R0", "00-0-B1"], "rounds": 6,
        }
        timing = {"engine_init_s": 210, "warmup_s": 5, "measurement_s": 20}
        for arm in plan["order"]:
            lab.save(self.root / f"{arm}.command.json", {"process_s": 300, "exit_code": 0})
        lab.save(self.root / "R0.timing.json", dict(timing, rounds=6))
        for planned, actual in [(6, None), (None, 6), (6, 6.0), (6, True), (6, 7), (0, 0)]:
            with self.subTest(planned=planned, actual=actual):
                current = dict(plan, rounds=planned)
                if planned is None:
                    del current["rounds"]
                (self.root / "plan.json").write_text(json.dumps(current))
                (self.root / "00-0-B1.timing.json").write_text(
                    json.dumps(timing if actual is None else dict(timing, rounds=actual))
                )
                summary = report(self.root)
                self.assertEqual(summary["arms"][1]["status"], "incomplete")
                self.assertIsNone(summary["resident_screen"]["estimated_avoided_init_s"])

    def test_shared_report_separates_control_and_baseline(self):
        groups = [f"candidate-{i:02d}" for i in range(4)]
        lab.save(self.root / "batch.json", {"groups": groups, "text_check": True})
        for name in ["default", "baseline", *groups]:
            folder = self.root / name
            folder.mkdir()
            arms = ["00-0-B1"] if name in groups else ["R0"]
            if name == "baseline":
                arms.append("R1")
            lab.save(folder / "plan.json", {
                "quick": True, "order": arms, "rounds": 3, "screen_workloads": [{"phase": "prefill"}],
            })
            for label in arms:
                lab.save(folder / f"{label}.command.json", {"exit_code": 0, "process_s": 300})
                lab.save(folder / f"{label}.timing.json", {
                    "rounds": 3, "engine_init_s": 250 if name == "default" else 210,
                    "warmup_s": 5, "measurement_s": 20,
                })
        (self.root / "default/R0.log").write_text(
            "Multi-modal warmup completed in 38.5s\nReadonly multi-modal warmup completed in 3.3s\n"
        )
        summary = report(self.root)
        self.assertEqual([r["folder"] for r in summary["arms"]], ["default", "baseline", *groups, "baseline"])
        self.assertEqual(summary["arms"][0]["mm_warmup_s"], 38.5)
        self.assertEqual(summary["arms"][0]["readonly_mm_warmup_s"], 3.3)
        self.assertIsNone(summary["arms"][1]["mm_warmup_s"])
        self.assertEqual(summary["observed_process_card_min"], 70)
        self.assertEqual(summary["shared_screen"]["shared_starts"], 6)
        self.assertEqual(summary["shared_screen"]["estimated_avoided_init_s"], 420)
        cls = "vllm.model_executor.models.qwen3_5.Qwen3_5MoeForConditionalGeneration"
        (self.root / "baseline/R0.log").write_text(
            f"Loaded model info for class {cls}\nRegistry inspect model class: Elapsed time 23.45 secs\n"
        )
        (self.root / "baseline/R1.log").write_text(
            f"Loaded model info for class {cls} from cache\nRegistry inspect model class: Elapsed time 0.00012 secs\n"
        )
        (self.root / "candidate-00/00-0-B1.log").write_text("Quick model info seeded abc\n")
        warm = self.root / "baseline/R1.timing.json"
        warm.write_text(json.dumps(dict(lab.read(warm), engine_init_s=187)))
        summary = report(self.root)
        rows = summary["arms"]
        self.assertEqual([r["model_info_hit"] for r in rows], [None, False, None, None, None, None, True])
        self.assertEqual([rows[1]["registry_inspect_s"], rows[-1]["registry_inspect_s"]], [23.45, 0.00012])
        self.assertEqual(summary["shared_screen"]["estimated_avoided_init_s"], 3 * 210 - 187)
        timing = lab.read(warm)
        del timing["rounds"]
        warm.write_text(json.dumps(timing))
        self.assertIsNone(report(self.root)["shared_screen"]["estimated_avoided_init_s"])
        (self.root / "baseline/R1.timing.json").unlink()
        self.assertIsNone(report(self.root)["shared_screen"]["estimated_avoided_init_s"])


def test_r11_compile_scopes(tmp_path):
    from tools.probes.cache_audit import inspect_log

    log = tmp_path / "control.log"
    log.write_text(
        "(Worker_TP0 pid=1) torch.compile took 59.86 s in total\n"
        "(Worker_TP0 pid=1) torch.compile took 2.01 s in total\n"
        "(Worker_TP1 pid=2) torch.compile took 58.20 s in total\n"
        "Graph capturing finished in 309 secs\n"
        "init engine (profile, create kv cache, warmup model) took 718.94 s (compilation: 62.22 s)\n"
    )
    for read in (report, inspect_log):
        row = read(log)
        assert row["init_engine_log_s"] == 718.94
        assert row["capture_s"] == 309
        assert row["engine_compile_s"] == 62.22
        assert row["compile_s"] == 59.86
    assert inspect_log(log)["compile_by_rank_s"] == {"0": 59.86, "1": 58.2}
    log.write_text("torch.compile took 1.2 s\n")
    assert report(log)["engine_compile_s"] is None
    assert inspect_log(log)["cache_hit_log"] is None
