"""Unit tests for Phase 2 Serving Smoke (mixed-traffic + deterministic QA gate)."""

import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import lab
from rsi_lab import hub
from rsi_lab.core.dynamic_workload import evaluate_serving_smoke, requests_for
from tools import pipeline
from tools.quick import serving_smoke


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


class ServingSmokeHubIntegrationTests(unittest.TestCase):
    def _setup_verified_submission(self, root: Path):
        hub_root = root / "hub"
        hub.ensure_layout(hub_root)
        pin = lab.catalog.read("baseline")
        author = {
            "node_id": "node-a",
            "agent_id": "dev-1",
            "hardware_tag": "910B2",
            "model_provider": "openai",
            "model_name": "gpt-5.4",
            "agent_harness": "codex",
        }
        verifier = {
            "node_id": "node-b",
            "agent_id": "ver-1",
            "hardware_tag": "910B2",
            "model_provider": "openai",
            "model_name": "gpt-5.4",
            "agent_harness": "codex",
        }
        task = hub.create_task(
            "t-smoke",
            title="Smoke test task",
            mode="solo",
            phase="decode",
            target="ops/foo.py",
            method="fuse",
            hypothesis="reduce launch overhead",
            workload={"phase": "decode", "batch": 16, "input_len": 1024, "output_len": 64, "decode_steps": 32},
            author=author,
            hub_root=hub_root,
        )
        claim = hub.claim_task("t-smoke", author=author, hub_root=hub_root)

        run_dir = root / "runs" / "dev-run"
        run_dir.mkdir(parents=True)
        plan = {
            "mode": "live",
            "task_id": "t-smoke",
            "phase": "decode",
            "batch": 16,
            "input_len": 1024,
            "output_len": 64,
            "decode_steps": 32,
            "primary": "tpot_s",
            "rounds": 7,
            "blocks": 1,
            "noise_floor": 0.01,
            "environment": {"commit": pin["development"], "host_commit": pin["host"], "runtime": {"versions": {}}},
        }
        lab.save(run_dir / "plan.json", plan)
        lab.save(run_dir / "diagnosis.json", {"observation": "obs", "hypothesis": "hyp", "falsifier": "fal"})
        lab.save(
            run_dir / "change.json",
            {
                "action": "new",
                "flag": "VLLM_HUST_TEST_SMOKE",
                "change": "opt",
                "test": "pytest ok",
                "numerical_passed": True,
            },
        )
        lab.save(
            run_dir / "review.json",
            {"target": "ops/foo.py", "method": "fuse", "flag": "VLLM_HUST_TEST_SMOKE"},
        )
        patch_bytes = b"diff --git a/a.py b/a.py\n--- a/a.py\n+++ b/a.py\n@@ -1 +1 @@\n-x = 1\n+x = 2\n"
        sub = hub.publish_submission(
            run_dir,
            submission_id="sub-smoke-1",
            task_id="t-smoke",
            patch_bytes=patch_bytes,
            claim_id=claim["claim_id"],
            author=author,
            pre_verify=True,
            hub_root=hub_root,
        )

        vplan = dict(plan, blocks=2, devices="0,1")
        vresult = {
            "verdict": "review_signal",
            "primary": "tpot_s",
            "gains": {"tpot_s": 0.05},
            "median": {"tpot_s": {"B0": 0.02, "B1": 0.019}},
            "noise": {"tpot_s": 0.005},
            "block_gains": [0.05, 0.05],
            "baseline_check": {"verdict": "within_noise"},
            "sign_test_p": 0.015625,
            "mismatches": [],
            "requests": 16,
        }
        ev_digests = {
            "files": {
                "candidate.patch": sub["patch_sha256"],
                "result.json": "a" * 64,
                "manifest.json": "b" * 64,
            },
            "arm_jsonl": {"00-0-B0.jsonl": "c" * 64},
        }
        ver = hub.record_verification(
            sub,
            verify_id="ver-1",
            run_id="run-ver-1",
            verifier=verifier,
            plan=vplan,
            result=vresult,
            manifest_sha256="b" * 64,
            result_sha256="a" * 64,
            evidence_digests=ev_digests,
            attribution_verdict="verified_faster",
            attribution_sha256="d" * 64,
            hub_root=hub_root,
        )
        return hub_root, task, sub, ver

    def test_attach_serving_smoke_pass_and_require_smoke_gate(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            hub_root, _, sub, ver = self._setup_verified_submission(root)
            reg_dir = root / "registry"
            reg_dir.mkdir()
            (reg_dir / "local.json").write_text("[]\n")

            # Without serving_smoke, --require-smoke blocks promotion
            with self.assertRaisesRegex(ValueError, "Serving Smoke"):
                hub.promotion_evidence(
                    sub["submission_id"], hub_root, require_smoke=True, runs_dir=root / "runs"
                )

            # Attach passing serving smoke
            smoke = {
                "trial": "smoke-abc123",
                "status": "pass",
                "flag": sub["flag"],
                "devices": "0,1",
                "patch_sha256": sub["patch_sha256"],
                "smoke_sha256": "e" * 64,
                "manifest_sha256": "f" * 64,
                "requests": 16,
                "qa_requests": 4,
                "mixed_requests": 12,
                "mismatches_count": 0,
                "qa_mismatches_count": 0,
                "mixed_mismatches_count": 0,
                "max_regression": 0.02,
                "long_input_threshold": 2048,
                "reasons": [],
                "metrics": {},
            }
            updated = hub.attach_serving_smoke(sub["submission_id"], ver["verify_id"], smoke, hub_root=hub_root)
            self.assertEqual(updated["serving_smoke"]["status"], "pass")

            # Idempotent re-attach succeeds; conflicting attach fails
            hub.attach_serving_smoke(sub["submission_id"], ver["verify_id"], smoke, hub_root=hub_root)
            with self.assertRaisesRegex(ValueError, "拒绝覆盖"):
                hub.attach_serving_smoke(
                    sub["submission_id"], ver["verify_id"], {**smoke, "trial": "smoke-other"}, hub_root=hub_root
                )

            # Promotion with require_smoke=True now passes
            res = hub.promote_submission(
                sub["submission_id"],
                registry_dir=reg_dir,
                hub_root=hub_root,
                require_smoke=True,
                runs_dir=root / "runs",
            )
            self.assertEqual(res["task"], "t-smoke")

    def test_failed_serving_smoke_vetoes_promotion_even_without_require_smoke(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            hub_root, _, sub, ver = self._setup_verified_submission(root)
            smoke_fail = {
                "trial": "smoke-fail01",
                "status": "fail",
                "flag": sub["flag"],
                "devices": "0,1",
                "patch_sha256": sub["patch_sha256"],
                "smoke_sha256": "e" * 64,
                "manifest_sha256": "f" * 64,
                "requests": 16,
                "qa_requests": 4,
                "mixed_requests": 12,
                "mismatches_count": 1,
                "qa_mismatches_count": 1,
                "mixed_mismatches_count": 0,
                "max_regression": 0.02,
                "long_input_threshold": 2048,
                "reasons": ["token_mismatch:1/16"],
                "metrics": {},
            }
            hub.attach_serving_smoke(sub["submission_id"], ver["verify_id"], smoke_fail, hub_root=hub_root)
            with self.assertRaisesRegex(ValueError, "禁止晋升"):
                hub.promotion_evidence(
                    sub["submission_id"], hub_root, require_smoke=False, runs_dir=root / "runs"
                )

    def test_runner_preview_and_execute_mocked(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            runs = root / "runs"
            locks = root / "locks"
            runs.mkdir()
            locks.mkdir()
            runtime_env = root / "env.sh"
            runtime_env.write_text("#!/bin/sh\n")

            cfg = dict(
                lab.NODE_CFG,
                runs_dir=str(runs),
                locks_dir=str(locks),
                runtime_env=str(runtime_env),
            )
            b0 = _make_rows()
            b1 = _make_rows(ttft_scale=0.98, tpot_scale=0.98)

            def fake_execute(folder, arm, plan, *, engine=None, **kwargs):
                rows = b0 if arm == "smoke-B0" else b1
                lab.save(folder / f"{arm}.requests.json", rows)
                lab.save(folder / f"{arm}.graph.json", {"cudagraph_mode": "FULL_DECODE_ONLY"})

            with (
                mock.patch.object(lab, "NODE_CFG", cfg),
                mock.patch.object(lab, "RUNS", runs),
                mock.patch.object(lab, "snapshot", return_value={"commit": "abc", "host_commit": "def"}),
                mock.patch.object(lab, "execute", side_effect=fake_execute),
                mock.patch.object(lab.profile_reuse, "runtime_settings", return_value={"ok": True}),
            ):
                preview = serving_smoke.run_smoke(flag="VLLM_HUST_DEMO_SMOKE", devices="0,1", execute=False)
                self.assertEqual(preview["scope"], "serving_smoke")
                self.assertEqual(preview["engine_starts"], 2)
                self.assertEqual(preview["requests"], 16)

                out = serving_smoke.run_smoke(flag="VLLM_HUST_DEMO_SMOKE", devices="0,1", execute=True)
                self.assertEqual(out["status"], "pass")
                self.assertFalse(out["attached"])
                trial_dir = Path(out["trial"])
                self.assertTrue((trial_dir / "smoke.json").is_file())
                self.assertTrue((trial_dir / "manifest.json").is_file())

    def test_pipeline_cli_parses_smoke_subcommand(self):
        parser = pipeline.build_parser()
        args = parser.parse_args(["smoke", "--flag", "VLLM_HUST_DEMO_SMOKE", "--devices", "0,1", "--max-regression", "0.03"])
        self.assertEqual(args.stage, "smoke")
        self.assertEqual(args.flag, "VLLM_HUST_DEMO_SMOKE")
        self.assertEqual(args.max_regression, 0.03)
        self.assertFalse(args.execute)


if __name__ == "__main__":
    unittest.main()
