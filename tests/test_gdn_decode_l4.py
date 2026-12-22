"""D4 kernel windows and binding to the independent, empty-patch switch trial."""

import copy
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import catalog
import evidence
import lab
import split_batch
from tests import gdn_decode_fixture as fixture
from tests.gdn_decode_fixture import configure, profiles, window
from tools import gdn_decode_l4 as decode


class DecodeWindows(unittest.TestCase):
    def test_original_fused_and_fallback(self):
        native = decode.parse_step(window(), "B0", 1)
        self.assertEqual((native["hits"], native["kernel_us"]), (0, 17.5))
        actual = decode.parse_step(window(True), "B1", 1)
        self.assertEqual((actual["hits"], actual["kernel_us"]), (1, 2.5))
        missed = decode.parse_step(window(), "B1", 1)
        self.assertEqual((missed["hits"], missed["fallback"]), (0, 1))

    def test_serial_windows_reject_backdated_events_and_overlap(self):
        rows = window(True)
        cast = {**rows[1], "Type": "Cast", "Start Time(us)": "3.5", "Duration(us)": "0.5"}
        with self.assertRaises(ValueError):
            decode.parse_step([*rows, cast], "B1", 1)
        for index, duration in ((0, "3.1"), (1, "100000")):
            changed = window(True)
            changed[index]["Duration(us)"] = duration
            with self.subTest(index=index), self.assertRaises(ValueError):
                decode.parse_step(changed, "B1", 1)
        rows[1]["Duration(us)"] = "3"
        other = {**cast, "Stream ID": "32"}
        self.assertEqual(decode.parse_step([*rows, other], "B1", 1)["hits"], 1)

    def test_recurrent_layout_and_model_are_complete(self):
        rows = window(True)
        rows[1]["Model ID"] = "4294967295"  # Unspecified Triton model.
        rows[-1]["Input Shapes"] = rows[-1]["Input Shapes"].replace("1151", "1024")
        self.assertEqual(decode.parse_step(rows, "B1", 1)["hits"], 1)
        for key, old, new in (
            ("Input Shapes", "1151,16,128,128;33;32;32,16", ""),
            ("Input Shapes", "1151", "0"),
            ("Input Shapes", "1151,16", "1151,8"),
            ("Input Shapes", "33;32", "32;33"),
            ("Input Shapes", ";32;32,16", ";32;32,8"),
            ("Input Data Types", "FLOAT;INT32;INT32;FLOAT", ""),
            ("Input Data Types", "INT32", "FLOAT"),
        ):
            changed = window(True)
            changed[-1][key] = changed[-1][key].replace(old, new)
            with self.subTest(key=key, old=old), self.assertRaises(ValueError):
                decode.parse_step(changed, "B1", 1)
        rows[1]["Model ID"] = "999"
        with self.assertRaises(ValueError):
            decode.parse_step(rows, "B1", 1)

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
        with self.assertRaises(ValueError):
            decode.parse_step(window(True) * 2, "B1", 2)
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
            "mode": "live",
            "protocol": "switch",
            "baseline": catalog.switches(),
            "order": evidence.schedule(2, "switch"),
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
            "batch": 32,
            "requests": [{"tokens": [i] * 128} for i in range(32)],
            "prompt_sha256": "f" * 64,
        }
        self.prepare(plan, reference)

    def prepare(self, plan, reference):
        self.flag = "qwen35_gdn_decode_preprocess"
        arms = {
            "reference": plan["baseline"],
            "B0": catalog.switches(self.flag),
            "B1": catalog.switches(self.flag, True),
        }
        configure(self.run, plan, arms)
        for label in plan["order"]:
            (self.run / f"{label}.jsonl").write_text(json.dumps(reference) + "\n")
        (self.run / "candidate.patch").write_bytes(b"")
        evidence.save(self.run / "arms.json", arms)
        evidence.save(self.run / "change.json", {"flag": self.flag, "numerical_passed": True})
        evidence.save(self.run / "plan.json", plan)
        evidence.save(self.run / "result.json", self.result)
        evidence.save(self.run / "manifest.json", evidence.evidence_files(self.run))
        self.sha = evidence.digest(self.run / "manifest.json")
        self.make_receipts()

    def make_receipts(self, *, fallback=False):
        profiles(self.run, fallback=fallback)
        rec = {"flag": self.flag, "manifest_sha256": self.sha}
        bound = (lab.read(self.run / "plan.json"), rec, self.result)
        with patch.object(decode.l4_capture, "bound_result", return_value=bound):
            self.record, docs = decode.build(self.run)
        for rank, doc in docs.items():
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
        for row in self.record["ranks"].values():
            counts = tuple(row[k] for k in ("expected", "B0", "B1", "fallback"))
            self.assertEqual(counts, (960, 0, 960, 0))
            self.assertEqual(row["duration_us"], 960.0)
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

    def test_rehashed_source_conflict_stops_intake_and_export(self):
        original = lab.read(self.run / "l4-rank1.json")
        for key in ("capture", "csv", "kv", "stream", "flag", "patch", "physical_device"):
            doc = copy.deepcopy(original)
            step = doc["B1"]["steps"][0]
            if key == "capture":
                doc["capture_inputs_sha256"] = {"B0": "a" * 64, "B1": "b" * 64}
            elif key == "csv":
                doc["B1"]["kernel_details_sha256"] = "b" * 64
            elif key == "kv":
                step["kv_before"] = [1] * 32
            elif key == "stream":
                step["windows"][0]["stream"] = "bad"
            elif key == "patch":
                doc["patch_sha256"] = "0" * 64
            else:
                doc[key] = "other"
            self.write(1, doc)
            saved = {"verdict": "verified_faster", "evidence": self.record}
            (self.run / "attribution.json").write_text(json.dumps(saved))
            with self.subTest(key=key, stage="intake"), self.assertRaises(ValueError):
                lab._attribution_verdict(
                    self.run, self.run / "l4.json", self.result, self.record, self.flag
                )
            with self.subTest(key=key, stage="export"), self.assertRaises(ValueError):
                split_batch.attribution(self.run, self.result, self.flag, None)

    def test_unanchored_rows_cannot_hide_an_extra_kernel(self):
        original = fixture._kernel_rows
        root = self.run.parent / ".l4" / self.run.name

        def inject(rank, step, batch, layer, fused):
            rows = original(rank, step, batch, layer, fused)
            if (rank, step, layer, fused) == ("1", "1", 0, True):
                cast = {
                    **rows[1],
                    "Type": "Cast",
                    "Step Id": "",
                    "Task ID": "9",
                    "Start Time(us)": start,
                    "Duration(us)": "0.5",
                }
                rows.insert(index, cast)
            return rows

        with patch.object(fixture, "_kernel_rows", inject):
            for index, start in ((3, "8"), (1, "2"), (3, "2")):
                root.rename(root.with_name(f"control-{index}-{start}"))
                profiles(self.run)
                with self.subTest(index=index, start=start):
                    if start == "8":
                        docs, _ = evidence.decode_originals(self.run, self.sha, self.flag)
                        self.assertEqual(docs[1]["summary"]["B1"], 960)
                    else:
                        with self.assertRaises(ValueError):
                            evidence.decode_originals(self.run, self.sha, self.flag)

    def test_swapped_windows_cannot_cancel_across_steps(self):
        original = fixture._kernel_rows
        root = self.run.parent / ".l4" / self.run.name

        def swapped(rank, step, batch, layer, fused):
            if (rank, layer, fused) != ("1", 1, True) or step not in ("1", "2"):
                return original(rank, step, batch, layer, fused)
            other = "2" if step == "1" else "1"
            # In the control only CSV order changes. The events retain their device times.
            source = other if case == "interleaved" else step
            rows = original(rank, source, batch, layer, fused)
            for row in rows:
                row["Step Id"] = other
                if case != "same_stream":
                    row["Stream ID"] = "4" + step
            return rows

        with patch.object(fixture, "_kernel_rows", swapped):
            for case in ("interleaved", "same_stream", "different_streams"):
                root.rename(root.with_name(case))
                profiles(self.run)
                with self.subTest(case=case):
                    if case == "interleaved":
                        docs, _ = evidence.decode_originals(self.run, self.sha, self.flag)
                        self.assertEqual(docs[1]["summary"]["B1"], 960)
                    else:
                        with self.assertRaisesRegex(ValueError, "步序"):
                            evidence.decode_originals(self.run, self.sha, self.flag)

    def test_decode_kv_must_fit_remaining_output(self):
        root = self.run.parent / ".l4" / self.run.name
        # Last pre-step KV can be 1024 + 128 - 2. The prompt yields the first output.
        for offset in (94, 95, 3072):
            root.rename(root.with_name(f"control-{offset}"))
            profiles(self.run, kv_offset=offset)
            with self.subTest(offset=offset):
                if offset == 94:
                    docs, _ = evidence.decode_originals(self.run, self.sha, self.flag)
                    self.assertEqual(max(docs[0]["B1"]["steps"][-1]["kv_before"]), 1150)
                else:
                    with self.assertRaises(ValueError):
                        evidence.decode_originals(self.run, self.sha, self.flag)

    def test_rehashed_csv_with_extra_transform_stops_reconstruction(self):
        root = self.run.parent / ".l4" / self.run.name
        path = root / "B1"
        csv = next(path.glob("raw/*_tp1_*/*/kernel_details.csv"))
        data = csv.read_bytes()
        csv.write_bytes(data.replace(b"_gdn_decode_preprocess", b"Cast", 1))
        inputs = lab.read(path / "inputs.json")
        inputs[csv.relative_to(path).as_posix()] = evidence.digest(csv)
        (path / "inputs.json").write_text(json.dumps(inputs))
        captured = lab.read(root / "captured.json")
        captured["B1"] = evidence.digest(path / "inputs.json")
        (root / "captured.json").write_text(json.dumps(captured))
        with self.assertRaisesRegex(ValueError, "未知预处理路径"):
            self.check()

    def test_history_without_originals_cannot_create_a_new_verdict(self):
        root = self.run.parent / ".l4" / self.run.name
        root.rename(root.with_name("not-available"))
        with self.assertRaises(ValueError):
            self.check()
        self.assertEqual(
            evidence.assess_attribution(
                self.result, self.record, self.sha, self.flag, saved_verdict="needs_retest"
            ),
            ("needs_retest", True),
        )
        for saved in (None, "not_activated"):
            with self.subTest(saved=saved), self.assertRaises(ValueError):
                evidence.assess_attribution(
                    self.result, self.record, self.sha, self.flag, saved_verdict=saved
                )

    def test_valid_fallback_never_counts_as_full_activation(self):
        root = self.run.parent / ".l4" / self.run.name
        root.rename(root.with_name("control"))
        self.make_receipts(fallback=True)
        row = self.record["ranks"]["0"]
        self.assertEqual((row["B1"], row["fallback"], row["duration_us"]), (959, 1, 959))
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
