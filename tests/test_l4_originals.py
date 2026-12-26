"""Offline GDN rank receipts with separate run and evidence directories."""

import copy
import hashlib
import json
import tempfile
import unittest
from pathlib import Path

from rsi_lab import hub
import lab
from rsi_lab.delivery import split_batch
from rsi_lab.core.evidence import digest, evidence_files, save


class RankOriginals(unittest.TestCase):
    def setUp(self):
        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.run, self.proof = root / "formal", root / "proof"
        self.run.mkdir()
        self.proof.mkdir()
        self.flag = "VLLM_HUST_GDN_PREFILL_FUSED"
        self.result = {
            "mode": "live",
            "mismatches": [],
            "verdict": "review_signal",
            "sign_test_p": 0.25,
            "block_gains": [0.1, 0.1],
        }
        self.plan = {
            "phase": "prefill",
            "batch": 32,
            "input_len": 1024,
            "output_len": 1,
            "primary": "ttft_s",
            "blocks": 2,
            "rounds": 7,
            "noise_floor": 0.01,
            "devices": "2,3",
            "verification_of": "sub",
            "environment": {
                "runtime": {"logical_to_physical": {"2": "5", "3": "6"}},
                "model_files": {"config.json": "f" * 64},
            },
        }
        self.tokens = [[i] for i in range(32)]
        first = {"round": 0, "prompt_sha256": "a" * 64, "requests": [{"tokens": t} for t in self.tokens]}
        (self.run / "R0.jsonl").write_text(json.dumps(first) + "\n")
        save(self.run / "result.json", self.result)
        (self.run / "candidate.patch").write_bytes(b"change")
        self.prepare()

    def prepare(self):
        save(self.run / "plan.json", self.plan)
        save(self.run / "manifest.json", evidence_files(self.run))
        sha = digest(self.run / "manifest.json")
        self.record = {"manifest_sha256": sha, "flag": self.flag, "numerical_passed": True, "ranks": {}}
        for i in range(2):
            summary = {
                "shape": [8192, 4096],
                "expected": 120,
                "B0": 0,
                "B1": 120,
                "fallback": 0,
                "duration_us": 3.2 + i,
            }
            original = {
                "rank": i,
                "physical_device": str(5 + i),
                "run_id": "formal",
                "submission_id": "sub",
                "manifest_sha256": sha,
                "flag": self.flag,
                "result_sha256": digest(self.run / "result.json"),
                "workload_sha256": hub.workload_sha256(self.plan),
                "patch_sha256": digest(self.run / "candidate.patch"),
                "model_config_sha256": "f" * 64,
                "summary": summary,
                "B0": {
                    "totals": {"expected": 120, "hits": 0},
                    "steps": [{"expected_layers": 30, "hits": 0} for _ in range(4)],
                },
                "B1": {
                    "totals": {"expected": 120, "hits": 120, "fallback": 0},
                    "steps": [{"expected_layers": 30, "hits": 30, "fallback": 0} for _ in range(4)],
                },
                "numerical": {
                    "prompt_sha256": "a" * 64,
                    "ordered_token_lists_sha256": hashlib.sha256(json.dumps(self.tokens).encode()).hexdigest(),
                    "l4_round": 0,
                    "requests_per_arm": 32,
                    "change_numerical_passed": True,
                    "formal_mismatches": 0,
                    "B0_vs_R0": 0,
                    "B1_vs_B0": 0,
                    "B1_vs_R0": 0,
                },
            }
            # An arbitrary file extension must not disable content checks.
            path = self.proof / f"{i}.csv"
            path.write_text(json.dumps(original))
            self.record["ranks"][str(i)] = dict(summary, file=path.name, sha256=digest(path))

    def check(self):
        return lab._attribution_verdict(self.run, self.proof / "l4.json", self.result, self.record, self.flag)

    def test_partial_activation_must_balance_each_step(self):
        path = self.proof / "0.csv"
        doc = lab.read(path)
        arm = doc["B1"]
        row = self.record["ranks"]["0"]
        arm["steps"][0].update(hits=29, fallback=1)
        arm["totals"].update(hits=119, fallback=1)
        doc["summary"].update(B1=119, fallback=1)
        row.update(B1=119, fallback=1)
        path.write_text(json.dumps(doc))
        row["sha256"] = digest(path)
        self.assertEqual(self.check(), "not_activated")
        arm["steps"][0]["fallback"], arm["steps"][1]["fallback"] = 0, 1
        path.write_text(json.dumps(doc))
        row["sha256"] = digest(path)
        with self.assertRaisesRegex(ValueError, "GDN"):
            self.check()

    def test_step_errors_cannot_cancel_at_intake_or_export(self):
        path = self.proof / "0.csv"
        original = lab.read(path)
        for case in ("offset_hits", "missing_steps", "different_rank"):
            doc = copy.deepcopy(original)
            if case == "offset_hits":
                doc["B1"]["steps"][0]["hits"] = 29
                doc["B1"]["steps"][1]["hits"] = 31
            else:
                doc["B1"]["steps"] = [dict(expected_layers=120, hits=120, fallback=0)]
                if case == "different_rank":
                    doc["B0"]["steps"] = [dict(expected_layers=120, hits=0)]
            path.write_text(json.dumps(doc))
            self.record["ranks"]["0"]["sha256"] = digest(path)
            with self.subTest(case=case, stage="intake"), self.assertRaisesRegex(ValueError, "GDN"):
                self.check()
            saved = {"verdict": "verified_faster", "evidence": self.record}
            (self.run / "attribution.json").write_text(json.dumps(saved))
            with self.subTest(case=case, stage="export"), self.assertRaisesRegex(ValueError, "GDN"):
                split_batch.attribution(self.run, self.result, self.flag, self.proof)

    def test_rank_swap_summary_and_export(self):
        self.assertEqual(self.check(), "verified_faster")
        rows = self.record["ranks"]
        rows["0"], rows["1"] = rows["1"], rows["0"]
        with self.assertRaisesRegex(ValueError, "身份"):
            self.check()
        rows["0"], rows["1"] = rows["1"], rows["0"]
        original = rows["0"]
        for change in ({"expected": 1, "B1": 1}, {"shape": [1]}, {"duration_us": 1}):
            rows["0"] = dict(original, **change)
            with self.assertRaisesRegex(ValueError, "摘要"):
                self.check()
        save(self.run / "attribution.json", {"verdict": "verified_faster", "evidence": self.record})
        with self.assertRaisesRegex(ValueError, "摘要"):
            split_batch.attribution(self.run, self.result, self.flag, self.proof)

    def test_rehashed_wrong_original_and_combination(self):
        (self.run / "manifest.json").unlink()
        (self.run / "plan.json").unlink()
        self.plan.pop("verification_of")
        self.plan["combination"] = [{"id": "sub", "flag": self.flag}]
        self.prepare()
        self.assertEqual(self.check(), "verified_faster")
        path = self.proof / "0.csv"
        original = lab.read(path)
        for key in (
            "run_id",
            "submission_id",
            "rank",
            "physical_device",
            "manifest_sha256",
            "flag",
            "result_sha256",
            "patch_sha256",
            "workload_sha256",
            "model_config_sha256",
            "B1",
            "steps",
            "prompt_sha256",
            "ordered_token_lists_sha256",
            "numerical",
            "summary",
            "invalid_json",
        ):
            doc = copy.deepcopy(original)
            if key == "B1":
                doc[key]["totals"]["hits"] = 1
            elif key == "steps":
                doc["B1"]["steps"][0]["hits"] = 29
            elif key in ("prompt_sha256", "ordered_token_lists_sha256"):
                doc["numerical"][key] = "b" * 64
            elif key == "numerical":
                doc[key]["B1_vs_B0"] = 1
            elif key == "summary":
                del doc[key]
            else:
                doc[key] = "other"
            path.write_text(json.dumps(doc) if key != "invalid_json" else "bad")
            self.record["ranks"]["0"]["sha256"] = digest(path)
            with self.subTest(key=key), self.assertRaisesRegex(ValueError, "GDN"):
                self.check()
