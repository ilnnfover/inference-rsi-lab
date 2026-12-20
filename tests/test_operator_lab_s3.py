"""S3 tests: B1 registry selection, B2 versioned replay/failure semantics, B3 experience/history, pipeline CLI (T14/T15)."""

from __future__ import annotations

import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

import experience
import history
import lab
from evidence import digest, save
from tools import operator_replay as replay, pipeline, pipeline_matrix as matrix
from tools.operator_lab import artifacts, registry, runner, service


def _create_fake_run(root: Path, name: str, *, target: str, method: str, flag: str, phase: str = "decode") -> tuple[Path, dict]:
    run = root / name
    run.mkdir(parents=True, exist_ok=True)
    plan = {
        "mode": "live",
        "phase": phase,
        "batch": 32,
        "input_len": 1024,
        "output_len": 128,
        "decode_steps": 32 if phase == "decode" else None,
        "primary": "tpot_s" if phase == "decode" else "ttft_s",
        "rounds": 3,
        "blocks": 1,
        "noise_floor": 0.01,
        "devices": "0,1",
        "engine": {
            "max_num_seqs": 1024,
            "max_model_len": 8192,
            "max_num_batched_tokens": 8192,
            "dtype": "bfloat16",
            "tensor_parallel_size": 2,
        },
        "environment": {"commit": "base", "host_commit": "host"},
        "node": {"node_id": "n1", "agent_id": "a1", "hardware_tag": "Ascend910B2"},
    }
    save(run / "plan.json", plan)
    save(run / "diagnosis.json", {"target": f"vllm_ascend/{target}", "method": method})
    save(run / "change.json", {"flag": flag, "action": "new", "numerical_passed": True})
    return run, plan


class S3PipelineIntegrationTests(unittest.TestCase):
    def test_t14_pipeline_matrix_select_uses_registry_and_rejects_conflicts(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            # MMAR with free-form diagnosis method "Fuse" resolves cleanly
            r_mmar, p_mmar = _create_fake_run(root, "mmar", target="ops/linear.py", method="Fuse", flag=replay.FLAG)
            sel = matrix.select(r_mmar, p_mmar, limit=1)
            self.assertTrue(sel["replay_supported"])
            self.assertEqual(sel["replay_adapter"]["adapter_id"], "mm_allreduce")

            # GDN decode preprocess via config flag and env alias
            for flag in ("qwen35_gdn_decode_preprocess", "VLLM_HUST_GDN_DECODE_PREPROCESS"):
                r_gdn, p_gdn = _create_fake_run(root, f"gdn-{flag}", target="ops/gdn.py", method="pack-norm-gates", flag=flag)
                sel_gdn = matrix.select(r_gdn, p_gdn, limit=1)
                self.assertTrue(sel_gdn["replay_supported"])
                self.assertEqual(sel_gdn["replay_adapter"]["adapter_id"], "gdn_decode_preprocess")

            # Sibling GDN ops and prefill must NOT match gdn_decode_preprocess
            r_conv, p_conv = _create_fake_run(root, "conv", target="ops/gdn.py", method="pack-conv-weights", flag="VLLM_HUST_D4_CONV_PACK")
            self.assertFalse(matrix.select(r_conv, p_conv, limit=1)["replay_supported"])

            r_pre, p_pre = _create_fake_run(root, "pre", target="ops/gdn.py", method="pack-norm-gates", flag="qwen35_gdn_decode_preprocess", phase="prefill")
            self.assertFalse(matrix.select(r_pre, p_pre, limit=1)["replay_supported"])

            # Identity conflict must raise ConfigConflictError loudly
            r_bad, p_bad = _create_fake_run(root, "bad", target="ops/gdn.py", method="pack-norm-gates", flag=replay.FLAG)
            with self.assertRaises(registry.ConfigConflictError):
                matrix.select(r_bad, p_bad, limit=1)

    def test_t14_failure_semantics_distinguish_missing_coverage_from_tampering(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            run, plan = _create_fake_run(root, "one", target="ops/linear.py", method="Fuse", flag=replay.FLAG)
            entry = {
                "run": "one",
                "binding": {"patch_sha256": "abc"},
                "replay_supported": True,
                "replay_adapter": {"adapter_id": "mm_allreduce"},
            }
            trial = type("T", (), {"folder": root / "trial", "plan": {"patch_sha256": "abc"}})()
            (root / "trial").mkdir()

            with patch.object(lab, "RUNS", root):
                # Explicit skip
                self.assertEqual(pipeline.run_replay(trial, entry, True), {"status": "skipped", "reason": "explicit"})

                # Genuine missing coverage skips cleanly
                with patch.object(replay, "extract", side_effect=ValueError("缺少两卡 kernel_details.csv，请转整机验证")):
                    res = pipeline.run_replay(trial, entry, False)
                    self.assertEqual(res["status"], "skipped")
                    self.assertIn("kernel_details.csv", res["reason"])

                # Tampering MUST propagate, never disguised as skipped
                with patch.object(replay, "extract", side_effect=ValueError("采集输入或证据已变化 alignment.json")):
                    with self.assertRaisesRegex(ValueError, "已变化"):
                        pipeline.run_replay(trial, entry, False)

                # Patch/baseline mismatch MUST propagate
                with patch.object(replay, "extract", side_effect=ValueError("采集基线或负载与提交不符")):
                    with self.assertRaisesRegex(ValueError, "不符"):
                        pipeline.run_replay(trial, entry, False)

                # Identity conflict MUST propagate
                with patch.object(replay, "extract", side_effect=registry.ConfigConflictError("歧义")):
                    with self.assertRaises(registry.ConfigConflictError):
                        pipeline.run_replay(trial, entry, False)

    def test_t15_v1_replay_result_recompute_tamper_and_experience_history(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            replay_dir = root / "replay"
            service.create_demo(replay_dir)
            plan = artifacts.load_json(replay_dir / "plan.json")
            plan["pipeline_binding"] = {"run": "one", "patch_sha256": "patch-xyz", "binding_sha256": "bind-xyz"}
            artifacts.save_json(replay_dir / "plan.json", plan)
            service.fit_experiment(replay_dir)

            # Valid v1 recompute from raw samples
            res = pipeline.replay_result(replay_dir, "patch-xyz")
            self.assertEqual(res["scope"], "operator_lab")
            self.assertEqual(res["schema_version"], 1)
            self.assertEqual(res["status"], "measured")
            self.assertEqual(res["adapter_id"], "gdn_decode_preprocess")
            self.assertEqual(res["policy_status"], "proposed")
            self.assertNotIn("gain_by_rows", res)
            self.assertIn("demo-1", res["cases"])

            # Wrong patch rejected
            with self.assertRaisesRegex(ValueError, "补丁不匹配"):
                pipeline.replay_result(replay_dir, "wrong-patch")

            # Unknown schema_version rejected
            bad_plan = dict(plan, schema_version=99)
            artifacts.save_json(replay_dir / "plan.json", bad_plan)
            with self.assertRaisesRegex(ValueError, "schema_version"):
                pipeline.replay_result(replay_dir, "patch-xyz")
            artifacts.save_json(replay_dir / "plan.json", plan)

            # Re-fit after restoring plan.json then tamper with raw sample
            service.fit_experiment(replay_dir)
            r0_path = replay_dir / "batches" / "batch-heldout" / "samples" / "rank-0.jsonl"
            orig = r0_path.read_text(encoding="utf-8")
            r0_path.write_text(orig + "\n", encoding="utf-8")
            with self.assertRaises(ValueError):
                pipeline.replay_result(replay_dir, "patch-xyz")
            r0_path.write_text(orig, encoding="utf-8")

            # B3: experience.remember writes operator_replay_summary without gain_by_rows,
            # and history._observations surfaces it clearly as local-only.
            exp_root = root / "runs"
            run_dir, run_plan = _create_fake_run(exp_root, "cand1", target="ops/gdn.py", method="pack-norm-gates", flag="qwen35_gdn_decode_preprocess")
            save(run_dir / "review.json", {"target": "ops/gdn.py", "method": "pack-norm-gates", "flag": "qwen35_gdn_decode_preprocess"})
            trial_dir = exp_root / ".pipeline" / "trial-abc"
            trial_dir.mkdir(parents=True)
            save(trial_dir / "manifest.json", {"dummy": "ok"})
            wl = {
                "phase": "decode", "batch": 32, "input_len": 1024, "output_len": 128,
                "decode_steps": 32, "primary": "tpot_s", "rounds": 3, "blocks": 1, "noise_floor": 0.01,
            }
            fake_report = {"workloads": [wl]}
            fake_cand = {
                "run": "cand1",
                "patch_sha256": "patch-xyz",
                "recommendation": "verify",
                "replay": res,
                "cases": [
                    {
                        "selected_as": "source",
                        "next": "needs_full_verify",
                        "gain_vs_R0": 0.03,
                        "mismatches": [],
                        "requests": 1,
                        "planned": 1,
                    }
                ],
            }
            with patch.object(lab, "RUNS", exp_root):
                experience.remember(run_dir, pipeline=(trial_dir, fake_report, fake_cand))
                saved = [json.loads(p.read_text(encoding="utf-8")) for p in (exp_root / ".experience").glob("*.json")]
                self.assertEqual(len(saved), 1)
                self.assertNotIn("operator_replay_gain_by_rows", saved[0])
                self.assertEqual(saved[0]["operator_replay_summary"]["adapter_id"], "gdn_decode_preprocess")
                self.assertEqual(saved[0]["operator_replay_summary"]["schema_version"], 1)

                obs = list(
                    history._observations(
                        dict(wl, phase="decode"),
                        exp_root,
                        (set(), {"ops/gdn.py"}, {"pack-norm-gates", "qwen35_gdn_decode_preprocess"}, set(), set()),
                        current_run="other_run",
                    )
                )
                self.assertEqual(len(obs), 1)
                self.assertIn("算子实验[gdn_decode_preprocess:proposed]", obs[0][5])
                self.assertIn("仅局部", obs[0][5])

    def test_pipeline_cli_parser_and_analyze_dispatch_commands(self):
        parser = pipeline.build_parser()
        sub = next(a.choices for a in parser._actions if a.dest == "stage")
        self.assertTrue({"plan", "screen", "report", "verify", "confirm", "replay", "analyze", "dispatch"}.issubset(sub.keys()))

        with tempfile.TemporaryDirectory() as tmp:
            demo_dir = Path(tmp) / "demo"
            service.create_demo(demo_dir)
            with redirect_stdout(io.StringIO()) as out1:
                pipeline.main(["analyze", str(demo_dir)])
            fit_res = json.loads(out1.getvalue())
            self.assertEqual(fit_res["status"], "fitted")

            with redirect_stdout(io.StringIO()) as out2:
                pipeline.main(["dispatch", str(demo_dir), "--test-only"])
            disp_res = json.loads(out2.getvalue())
            self.assertEqual(disp_res["status"], "rendered")
            self.assertTrue(disp_res["test_only"])


if __name__ == "__main__":
    unittest.main()
