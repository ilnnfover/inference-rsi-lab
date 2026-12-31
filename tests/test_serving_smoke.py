"""Unit tests for Phase 2 Serving Smoke (mixed-traffic + deterministic QA gate)."""

import hashlib
import json
import unittest

from rsi_lab.core.dynamic_workload import evaluate_serving_smoke, requests_for


def _make_rows(
    *,
    ttft_scale=1.0,
    tpot_scale=1.0,
    long_ttft_scale=1.0,
    mismatch_id=None,
):
    rows = []
    t = 0.0
    for req in requests_for("SMOKE"):
        is_long = (req.get("input_len") or 0) >= 2048
        ttft = (0.40 if is_long else 0.08) * ttft_scale * (long_ttft_scale if is_long else 1.0)
        tpot = 0.02 * tpot_scale
        out_len = req["max_tokens"]
        e2e = ttft + tpot * max(out_len - 1, 1)
        tokens = [100 + req["id"], 200 + req["id"], 300]
        if mismatch_id == req["id"]:
            tokens = [999, 200 + req["id"], 300]
        rows.append(
            {
                **req,
                "start_s": t,
                "end_s": t + e2e,
                "ttft_s": ttft,
                "tpot_s": tpot,
                "e2e_s": e2e,
                "output_len": out_len,
                "finish_reason": "length",
                "output_sha256": hashlib.sha256(json.dumps(tokens).encode()).hexdigest(),
                "tokens_head": tokens,
            }
        )
        t += 0.01
    return rows


class ServingSmokeCoreTests(unittest.TestCase):
    def test_requests_for_smoke_has_mixed_and_qa(self):
        reqs = requests_for("SMOKE")
        mixed = [r for r in reqs if r["kind"] == "mixed"]
        qa = [r for r in reqs if r["kind"] == "qa"]
        self.assertEqual(len(mixed), 12)
        self.assertEqual(len(qa), 4)
        self.assertTrue(any(r["input_len"] >= 2048 for r in mixed))
        self.assertTrue(all(isinstance(r["prompt"], str) and r["prompt"] for r in qa))

    def test_evaluate_pass_and_small_improvement(self):
        b0 = _make_rows()
        b1 = _make_rows(ttft_scale=0.97, tpot_scale=0.96)
        res = evaluate_serving_smoke(b0, b1, max_regression=0.02)
        self.assertEqual(res["status"], "pass")
        self.assertEqual(res["reasons"], [])
        self.assertEqual(res["mismatches_count"], 0)
        self.assertGreater(res["metrics"]["ttft_p95"]["gain"], 0.02)
        self.assertGreater(res["metrics"]["tpot_p95"]["gain"], 0.03)

    def test_evaluate_fails_on_qa_token_mismatch(self):
        b0 = _make_rows()
        b1 = _make_rows(mismatch_id=12)  # first QA request
        res = evaluate_serving_smoke(b0, b1, max_regression=0.02)
        self.assertEqual(res["status"], "fail")
        self.assertEqual(res["mismatches_count"], 1)
        self.assertEqual(res["qa_mismatches_count"], 1)
        self.assertEqual(res["mixed_mismatches_count"], 0)
        self.assertTrue(any(r.startswith("token_mismatch:") for r in res["reasons"]))

    def test_evaluate_fails_on_long_ttft_regression(self):
        b0 = _make_rows()
        b1 = _make_rows(long_ttft_scale=1.08)
        res = evaluate_serving_smoke(b0, b1, max_regression=0.02)
        self.assertEqual(res["status"], "fail")
        self.assertTrue(any(r.startswith("long_ttft_p95_regression:") for r in res["reasons"]))

    def test_evaluate_fails_on_tpot_regression(self):
        b0 = _make_rows()
        b1 = _make_rows(tpot_scale=1.05)
        res = evaluate_serving_smoke(b0, b1, max_regression=0.02)
        self.assertEqual(res["status"], "fail")
        self.assertTrue(any(r.startswith("tpot_p95_regression:") for r in res["reasons"]))
