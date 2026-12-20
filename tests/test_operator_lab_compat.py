"""Legacy compatibility and T13 aggregation distinction tests."""

from __future__ import annotations

import json
import unittest
from pathlib import Path

from tools.operator_lab import compat, stats

FIXTURES = Path(__file__).resolve().parent / "fixtures" / "operator_lab"


class LegacyCompatTests(unittest.TestCase):
    def test_t13_legacy_subgraph_vs_new_paired_slow_rank(self):
        fixture = json.loads((FIXTURES / "legacy_subgraph_replay.json").read_text(encoding="utf-8"))
        legacy = compat.recompute_legacy_subgraph(fixture["plan"], fixture["reports"])
        self.assertEqual(legacy["scope"], "synthetic_subgraph")
        self.assertIsNone(legacy["acceptance_passed"])
        row = legacy["results"][0]
        self.assertEqual(row["reference_us"], fixture["expected_legacy_reference_us"])
        self.assertEqual(row["candidate_us"], fixture["expected_legacy_candidate_us"])

        r0_ref = fixture["reports"][0]["results"][0]["reference"]
        r1_ref = fixture["reports"][1]["results"][0]["reference"]
        r0_cand = fixture["reports"][0]["results"][0]["candidate"]
        r1_cand = fixture["reports"][1]["results"][0]["candidate"]
        self.assertEqual(stats.paired_slow_rank_median(r0_ref, r1_ref), fixture["expected_new_slow_rank_reference_us"])
        self.assertEqual(stats.paired_slow_rank_median(r0_cand, r1_cand), fixture["expected_new_slow_rank_candidate_us"])

    def test_legacy_operator_replay_recompute_and_four_way_direction(self):
        fixture = json.loads((FIXTURES / "legacy_operator_replay.json").read_text(encoding="utf-8"))
        summary = compat.recompute_legacy_mmar(fixture["plan"], fixture["reports"])
        self.assertEqual(summary["scope"], "operator_replay")
        self.assertIsNone(summary["acceptance_passed"])
        for shape, exp in fixture["expected_summary"].items():
            got = summary["results"][shape]
            for k, v in exp.items():
                self.assertAlmostEqual(got[k], v, places=12)

        for case in fixture["shadow_cases"]:
            got = compat.compare_history_direction(
                operator_gain=case["operator_gain"],
                dev_verdict=case["dev_verdict"],
                dev_gain=case["dev_gain"],
                mismatches_count=case["mismatches_count"],
                primary_match=case["primary_match"],
            )
            self.assertEqual(got, case["expected"], case["name"])

    def test_legacy_decoders_reject_wrong_scope_or_new_schema_version(self):
        sub_fix = json.loads((FIXTURES / "legacy_subgraph_replay.json").read_text(encoding="utf-8"))
        mmar_fix = json.loads((FIXTURES / "legacy_operator_replay.json").read_text(encoding="utf-8"))

        bad_sub = dict(sub_fix["plan"], schema_version=1)
        with self.assertRaises(ValueError):
            compat.recompute_legacy_subgraph(bad_sub, sub_fix["reports"])

        wrong_scope = dict(sub_fix["plan"], scope="operator_lab")
        with self.assertRaises(ValueError):
            compat.recompute_legacy_subgraph(wrong_scope, sub_fix["reports"])

        bad_mmar = dict(mmar_fix["plan"], schema_version=1)
        with self.assertRaises(ValueError):
            compat.recompute_legacy_mmar(bad_mmar, mmar_fix["reports"])

        with self.assertRaises(ValueError):
            compat.recompute_legacy_mmar(mmar_fix["plan"], list(reversed(mmar_fix["reports"])))


if __name__ == "__main__":
    unittest.main()
