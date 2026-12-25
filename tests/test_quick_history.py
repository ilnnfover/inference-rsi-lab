import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import lab
from tools.quick import quick_history


class QuickHistory(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = self.run_dir = Path(tmp.name)
        plan = {
            "mode": "live",
            "batch": 1,
            "input_len": 8,
            "output_len": 1,
            "blocks": 2,
            "phase": "prefill",
            "primary": "ttft_s",
            "rounds": 3,
            "noise_floor": 0.01,
            "order": lab.schedule(2),
            "devices": "0,1",
            "engine": {"tensor_parallel_size": 2},
            "baseline": {"flag": False},
        }
        lab.save(root / "plan.json", plan)
        lab.save(root / "arms.json", {"B1": {"flag": True}})
        for arm in plan["order"]:
            on = arm.endswith("-B1")
            source = "clean" if arm.startswith("R") else "candidate"
            lab.save(root / f"{arm}.settings.json", {"flag": on})
            lab.save(
                root / f"{arm}.command.json",
                {"process_s": 30, "exit_code": 0, "source_kind": source},
            )
            lab.save(
                root / f"{arm}.timing.json",
                {"rounds": 3, "engine_init_s": 16, "warmup_s": 2, "measurement_s": 5},
            )
            with (root / f"{arm}.jsonl").open("w") as out:
                for i in range(3):
                    req = {"tokens": [42], "ttft_s": 0.8 if on else 1}
                    print(
                        json.dumps(
                            {
                                "batch": 1,
                                "round": i,
                                "requests": [req],
                                "prompt_sha256": "same",
                                "output_tokens_per_s": 1,
                            }
                        ),
                        file=out,
                    )
        lab.save(root / "result.json", lab.evaluate(root, plan))
        lab.save(root / "manifest.json", lab.evidence_files(root))
        self.sub = {
            "schema_version": 4,
            "submission_kind": "verified_run",
            "workload_sha256": lab.hub.workload_sha256(plan),
            "evidence_digests": lab.hub.collect_evidence_digests(root),
        }

    def read(self):
        with patch.object(lab.hub, "load_submission", return_value=(self.sub, None)):
            return quick_history.history(self.run_dir, "one")

    def test_development_only(self):
        before = lab.evidence_files(self.run_dir)
        row = self.read()
        self.assertEqual(lab.evidence_files(self.run_dir), before)
        self.assertEqual(row["dev_verdict"], "review_signal")
        self.assertAlmostEqual(row["proxy_gain"], 0.2)
        self.assertEqual(row["pair_process_card_min"], 2)
        self.assertEqual(row["process_card_min"], 12)
        self.assertEqual(row["seconds"]["measurement_s"], 60)
        with self.assertRaises(ValueError):
            quick_history.summarize([row, row])

    def test_bound_inline_documents_are_recomputed_for_current_submissions(self):
        docs = {name: {"text": name} for name in lab.hub.SUBMISSION_DOCUMENTS}
        for name, doc in docs.items():
            lab.save(self.run_dir / f"{name}.json", doc)
        bound = lab.hub.collect_evidence_digests(self.run_dir)
        bound["inline_sha256"] = lab.hub.canonical_sha256(docs)
        self.sub["evidence_digests"] = bound
        self.assertAlmostEqual(self.read()["proxy_gain"], .2)
        bound["inline_sha256"] = "0" * 64
        with self.assertRaisesRegex(ValueError, "摘要"):
            self.read()

    def test_reject_changed_timing_or_wrong_submission(self):
        path = self.run_dir / "R0.timing.json"
        path.write_text(path.read_text() + " ")
        with self.assertRaisesRegex(ValueError, "证据已变化"):
            self.read()
        self.sub["evidence_digests"]["files"]["plan.json"] = "wrong"
        with self.assertRaisesRegex(ValueError, "摘要"):
            self.read()

    def test_cost_and_signal_at_risk_without_looking_ahead(self):
        a = dict(self.read(), proxy_gain=-0.005)
        b = dict(
            a,
            submission_id="two",
            manifest_sha256="second",
            dev_verdict="within_noise",
            proxy_gain=-0.02,
        )
        c = dict(a, submission_id="three", manifest_sha256="third", proxy_gain=None)
        result = quick_history.summarize([a, b, c])
        for key in (
            "formal_miss_rate",
            "measured_net_card_min_saved",
            "acceptance_passed",
        ):
            self.assertIsNone(result[key])
        strict = result["scenarios"]["at_or_below_negative_floor"]
        self.assertEqual(strict["deferred"], ["two"])
        self.assertEqual(strict["unresolved"], ["two"])
        broad = result["scenarios"]["not_above_floor"]
        self.assertEqual(broad["deferred"], ["one", "two"])
        self.assertEqual(broad["at_risk_dev_signals"], ["one"])
        self.assertEqual(broad["estimated_net_process_card_min_saved_no_audit"], 18)
        self.assertEqual(broad["estimated_net_process_card_min_saved_audit_all"], -6)
