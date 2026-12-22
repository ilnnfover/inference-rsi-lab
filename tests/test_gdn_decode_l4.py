"""D4 kernel windows and binding to the independent, empty-patch switch trial."""

import copy
import json
import tempfile
import unittest
from pathlib import Path

import evidence
from tools import gdn_decode_l4 as decode


def window(fused=False, step="1"):
    kinds = (
        ["_gdn_decode_preprocess"]
        if fused
        else ["Slice"] * 3
        + ["ConcatD", "fused_gdn_gating_kernel", "l2norm_fwd_kernel2", "l2norm_fwd_kernel2"]
    )
    rows = [
        {
            "Type": kind,
            "Device_id": "0",
            "Stream ID": "31",
            "Model ID": "103",
            "Step Id": step,
            "Start Time(us)": str(i * 3 + 1),
            "Task ID": str(i),
            "Duration(us)": "2.5",
            "Input Shapes": "N/A",
            "Output Shapes": "N/A",
            "Input Data Types": "N/A",
        }
        for i, kind in enumerate(["CausalConv1d", *kinds, "RecurrentGatedDeltaRule"])
    ]
    rows[0].update({"Output Shapes": '"32,4096"', "Output Data Types": "DT_BF16"})
    rows[-1].update(
        {
            "Input Shapes": '"32,8,128;32,8,128;32,16,128;32,16;1151,16,128,128;33;32;32,16"',
            "Input Data Types": "DT_BF16;DT_BF16;DT_BF16;DT_BF16;FLOAT;INT32;INT32;FLOAT",
        }
    )
    return rows


class DecodeWindows(unittest.TestCase):
    def test_original_fused_and_fallback(self):
        native = decode.parse_step(window(), "B0", 1)
        self.assertEqual((native["hits"], native["kernel_us"]), (0, 17.5))
        actual = decode.parse_step(window(True), "B1", 1)
        self.assertEqual((actual["hits"], actual["kernel_us"]), (1, 2.5))
        missed = decode.parse_step(window(), "B1", 1)
        self.assertEqual((missed["hits"], missed["fallback"]), (0, 1))

    def test_reject_unexpected_paths_and_missing_layers(self):
        for field, value, index in [
            ("Type", "Cast", 1),
            ("Type", "another_fusion", 1),
            ("Stream ID", "32", 1),
            ("Step Id", "2", 1),
            ("Model ID", "99", -1),
            ("Output Shapes", "31,4096", 0),
            ("Input Shapes", "1,8,128", -1),
            ("Duration(us)", "nan", 1),
        ]:
            rows = window(True)
            rows[index][field] = value
            with self.subTest(field=field), self.assertRaises(ValueError):
                decode.parse_step(rows, "B1", 1)
        with self.assertRaises(ValueError):
            decode.parse_step(window(True), "B0", 1)
        with self.assertRaises(ValueError):
            decode.parse_step(window(True), "B1", 2)
        with self.assertRaises(ValueError):
            decode.parse_step(window(True)[:-1], "B1", 1)
        for extra in ("TransData", "_gdn_decode_preprocess", "Cast", "Slice"):
            rows = window(True)
            rows.insert(1, {**rows[1], "Type": extra, "Start Time(us)": "3.6"})
            with self.subTest(extra=extra), self.assertRaises(ValueError):
                decode.parse_step(rows, "B1", 1)


class DecodeOriginals(unittest.TestCase):
    def setUp(self):
        root = self.enterContext(tempfile.TemporaryDirectory())
        self.run = Path(root) / "verify"
        self.run.mkdir()
        self.result = {
            "mode": "live",
            "mismatches": [],
            "verdict": "review_signal",
            "sign_test_p": 0.25,
            "block_gains": [0.1, 0.1],
        }
        plan = {
            "verification_of": "test-d4",
            "phase": "decode",
            "primary": "tpot_s",
            "batch": 32,
            "input_len": 1024,
            "output_len": 128,
            "decode_steps": 32,
            "rounds": 7,
            "blocks": 2,
            "noise_floor": 0.01,
            "devices": "0,1",
            "environment": {
                "runtime": {"logical_to_physical": {"0": "5", "1": "6"}},
                "model_files": {"config.json": "e" * 64},
            },
        }
        reference = {
            "round": 0,
            "requests": [{"tokens": [i] * 128} for i in range(32)],
            "prompt_sha256": "f" * 64,
        }
        (self.run / "R0.jsonl").write_text(json.dumps(reference) + "\n")
        (self.run / "candidate.patch").write_bytes(b"")
        evidence.save(self.run / "plan.json", plan)
        evidence.save(self.run / "result.json", self.result)
        evidence.save(self.run / "manifest.json", evidence.evidence_files(self.run))
        self.sha = evidence.digest(self.run / "manifest.json")
        self.flag = "qwen35_gdn_decode_preprocess"
        self.record = {
            "flag": self.flag,
            "manifest_sha256": self.sha,
            "numerical_passed": True,
            "ranks": {},
        }
        self.make_receipts()

    def make_receipts(self):
        identities, ref = evidence.gdn_rank_context(self.run, self.sha, self.flag)
        for rank, identity in enumerate(identities):
            doc = dict(identity)
            doc["numerical"] = dict(
                ref,
                formal_mismatches=0,
                change_numerical_passed=True,
                B0_vs_R0=0,
                B1_vs_B0=0,
                B1_vs_R0=0,
            )
            for arm in ("B0", "B1"):
                events = [
                    {
                        "step": i,
                        "expected_layers": 30,
                        "windows": [
                            {"path": "fused" if arm == "B1" else "original", "kernel_us": 1.0}
                            for _ in range(30)
                        ],
                        "hits": 30 if arm == "B1" else 0,
                        "fallback": 0,
                    }
                    for i in range(1, 33)
                ]
                doc[arm] = {
                    "steps": events,
                    "totals": {"expected": 960, "hits": 960 if arm == "B1" else 0, "fallback": 0},
                }
            doc["summary"] = {
                "shape": [32, 4096],
                "expected": 960,
                "B0": 0,
                "B1": 960,
                "fallback": 0,
                "duration_us": 960,
            }
            self.write(rank, doc)

    def write(self, rank, doc):
        path = self.run / f"l4-rank{rank}.json"
        path.write_text(json.dumps(doc))
        self.record["ranks"][str(rank)] = dict(
            doc["summary"], file=path.name, sha256=evidence.digest(path)
        )

    def check(self):
        return evidence.assess_attribution(
            self.result, self.record, self.sha, self.flag, evidence_dir=self.run
        )

    def test_validate_both_originals(self):
        self.assertEqual(self.check(), ("verified_faster", True))
        backup = copy.deepcopy(self.record)
        del self.record["ranks"]["1"]
        with self.assertRaises(ValueError):
            self.check()
        self.record = backup
        doc = json.loads((self.run / "l4-rank0.json").read_bytes())
        self.write(1, doc)
        with self.assertRaises(ValueError):
            self.check()

    def test_conflicting_patch_and_output(self):
        doc = json.loads((self.run / "l4-rank1.json").read_bytes())
        for changed in (
            dict(doc, patch_sha256="a" * 64),
            dict(doc, numerical=dict(doc["numerical"], ordered_token_lists_sha256="d" * 64)),
        ):
            self.write(1, changed)
            with self.assertRaises(ValueError):
                self.check()

    def test_window_conflicts_with_summary(self):
        doc = json.loads((self.run / "l4-rank0.json").read_bytes())
        for path in ("unknown", "original"):
            doc["B1"]["steps"][0]["windows"][0]["path"] = path
            self.write(0, doc)
            with self.assertRaises(ValueError):
                self.check()

    def test_valid_fallback_never_counts_as_full_activation(self):
        doc = json.loads((self.run / "l4-rank0.json").read_bytes())
        step = doc["B1"]["steps"][0]
        step["windows"][0]["path"] = "original"
        step.update(hits=29, fallback=1)
        doc["B1"]["totals"].update(hits=959, fallback=1)
        doc["summary"].update(B1=959, fallback=1, duration_us=959)
        self.write(0, doc)
        self.assertEqual(self.check(), ("not_activated", False))

    def test_cannot_shrink_both_denominators(self):
        for rank in (0, 1):
            doc = json.loads((self.run / f"l4-rank{rank}.json").read_bytes())
            for arm in ("B0", "B1"):
                doc[arm]["steps"].pop()
                doc[arm]["totals"].update(expected=930, hits=930 if arm == "B1" else 0)
            doc["summary"].update(expected=930, B1=930)
            self.write(rank, doc)
        with self.assertRaises(ValueError):
            self.check()

    def test_preview_validates_sources_and_conflicts_leave_originals_intact(self):
        docs = {str(i): json.loads((self.run / f"l4-rank{i}.json").read_bytes()) for i in range(2)}
        (self.run / "l4-rank0.json").unlink()
        before = evidence.evidence_files(self.run)
        decode.emit(self.run, self.record, docs, write=False)
        self.assertEqual(evidence.evidence_files(self.run), before)
        with self.assertRaises(FileExistsError):
            decode.emit(self.run, self.record, docs, write=True)
        self.assertEqual(evidence.evidence_files(self.run), before)
        (self.run / "l4-rank1.json").unlink()
        decode.emit(self.run, self.record, docs, write=True)
        self.assertEqual(self.check(), ("verified_faster", True))
