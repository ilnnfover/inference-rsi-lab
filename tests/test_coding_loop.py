"""Unit tests for Phase 3 bounded auto-repair + Operator Lab feedback loop in coding.py."""

import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from rsi_lab import hub
from rsi_lab.agent import coding, experience
from rsi_lab.core.evidence import save


def _seed_run(root: Path, *, name="run-loop"):
    runs = root / "runs"
    run = runs / name
    run.mkdir(parents=True)
    hub_root = root / "hub"
    hub.ensure_layout(hub_root)
    ws_dir = root / "workspace"
    ws_dir.mkdir()
    rules_dir = root / "rules"
    rules_dir.mkdir()

    plan = {
        "mode": "live",
        "phase": "decode",
        "batch": 32,
        "input_len": 1024,
        "output_len": 64,
        "decode_steps": 32,
        "primary": "tpot_s",
        "rounds": 7,
        "blocks": 1,
        "noise_floor": 0.01,
        "devices": "0,1",
        "node": {"node_id": "node-a", "agent_id": "agent-a", "hardware_tag": "910B2"},
        "environment": {
            "commit": "a" * 40,
            "host_commit": "b" * 40,
            "model_files": {"config.json": "c" * 64},
        },
    }
    save(run / "plan.json", plan)
    prompt_file = root / "task.md"
    prompt_file.write_text("Implement fused decode preprocess with strict numerical parity.", encoding="utf-8")
    cfg = {
        "node_id": "node-a",
        "agent_id": "agent-a",
        "hardware_tag": "910B2",
        "model_provider": "openai",
        "model_name": "gpt-6.3-astra",
        "agent_harness": "codex",
        "workspaces_dir": str(root / "workspaces"),
    }
    return runs, run, hub_root, ws_dir, rules_dir, prompt_file, cfg


class CodingFeedbackLoopTests(unittest.TestCase):
    def test_pass_on_first_iteration_with_test_cmd(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            runs, run, hub_root, ws_dir, rules_dir, prompt_file, cfg = _seed_run(root)

            def fake_invoke(folder, stage, prompt_bytes, study, timeout):
                reply = {"answer": f"implemented {stage}", "decisions": []}
                save(folder / "reply.json", reply)
                return reply

            with (
                mock.patch.object(hub, "HUB", hub_root),
                mock.patch.object(coding, "_invoke", side_effect=fake_invoke) as mocked_invoke,
                mock.patch.object(coding, "_resolve_workspace_engine", return_value=ws_dir),
            ):
                res = coding.command(
                    [
                        run.name,
                        "code",
                        "--prompt",
                        str(prompt_file),
                        "--max-iters",
                        "3",
                        "--test-cmd",
                        f"{sys.executable} -c 'print(\"ok\")'",
                    ],
                    runs,
                    cfg,
                    rules_dir,
                )
            self.assertEqual(mocked_invoke.call_count, 1)
            self.assertEqual(res["loop"]["status"], "ready_for_quick")
            self.assertTrue(res["loop"]["ready_for_quick"])
            self.assertEqual(res["loop"]["completed_iters"], 1)
            self.assertTrue((runs / ".coding" / run.name / "loop.json").is_file())
            # Receipts integrity check must pass
            recs = list(coding.receipts(run))
            self.assertEqual(len(recs), 1)
            self.assertEqual(recs[0]["stage"], "code1")

    def test_test_failure_feeds_back_and_repairs_on_iter_2(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            runs, run, hub_root, ws_dir, rules_dir, prompt_file, cfg = _seed_run(root)
            seen_prompts = []
            flag_file = ws_dir / "fixed.txt"

            def fake_invoke(folder, stage, prompt_bytes, study, timeout):
                seen_prompts.append(prompt_bytes.decode("utf-8"))
                if stage == "code2":
                    flag_file.write_text("fixed", encoding="utf-8")
                reply = {"answer": f"attempt {stage}", "decisions": []}
                save(folder / "reply.json", reply)
                return reply

            test_cmd = (
                f"{sys.executable} -c "
                "'import pathlib, sys; "
                "p = pathlib.Path(\"fixed.txt\"); "
                "print(\"AssertionError: max_abs_err=0.05\") if not p.exists() else print(\"PASS\"); "
                "sys.exit(0 if p.exists() else 1)'"
            )
            with (
                mock.patch.object(hub, "HUB", hub_root),
                mock.patch.object(coding, "_invoke", side_effect=fake_invoke),
                mock.patch.object(coding, "_resolve_workspace_engine", return_value=ws_dir),
            ):
                res = coding.command(
                    [
                        run.name,
                        "code",
                        "--prompt",
                        str(prompt_file),
                        "--max-iters",
                        "3",
                        "--test-cmd",
                        test_cmd,
                    ],
                    runs,
                    cfg,
                    rules_dir,
                )
            self.assertEqual(res["loop"]["status"], "ready_for_quick")
            self.assertEqual(res["loop"]["completed_iters"], 2)
            self.assertEqual(res["loop"]["iterations"][0]["status"], "test_failed")
            self.assertEqual(res["loop"]["iterations"][1]["status"], "passed")
            # Iter 2 prompt must contain the failure traceback from iter 1
            self.assertIn("AssertionError: max_abs_err=0.05", seen_prompts[1])
            # Both receipts must pass cryptographic verification (prompt ends with refs!)
            recs = list(coding.receipts(run))
            self.assertEqual([r["stage"] for r in recs], ["code1", "code2"])

    def test_oplab_regression_feeds_back_table_and_succeeds_on_iter_3(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            runs, run, hub_root, ws_dir, rules_dir, prompt_file, cfg = _seed_run(root)
            seen_prompts = []

            def fake_invoke(folder, stage, prompt_bytes, study, timeout):
                seen_prompts.append(prompt_bytes.decode("utf-8"))
                reply = {"answer": f"attempt {stage}", "decisions": []}
                save(folder / "reply.json", reply)
                return reply

            oplab_outcomes = [
                {
                    "status": "regression",
                    "passed": False,
                    "adapter_id": "gdn_decode_preprocess",
                    "cases": [
                        {
                            "case_id": "c-16",
                            "op_rows": 16,
                            "status": "slower",
                            "median_gain": -0.045,
                            "delta": 0.01,
                            "abs_saved_us": -3.2,
                            "reason_codes": ["regressed"],
                        }
                    ],
                },
                {
                    "status": "no_signal",
                    "passed": False,
                    "adapter_id": "gdn_decode_preprocess",
                    "cases": [
                        {
                            "case_id": "c-16",
                            "op_rows": 16,
                            "status": "within_noise",
                            "median_gain": 0.004,
                            "delta": 0.01,
                            "abs_saved_us": 0.3,
                            "reason_codes": ["within_noise"],
                        }
                    ],
                },
                {
                    "status": "faster",
                    "passed": True,
                    "adapter_id": "gdn_decode_preprocess",
                    "cases": [
                        {
                            "case_id": "c-16",
                            "op_rows": 16,
                            "status": "faster",
                            "median_gain": 0.085,
                            "delta": 0.01,
                            "abs_saved_us": 6.4,
                            "reason_codes": ["pass"],
                        }
                    ],
                },
            ]

            with (
                mock.patch.object(hub, "HUB", hub_root),
                mock.patch.object(coding, "_invoke", side_effect=fake_invoke),
                mock.patch.object(coding, "_resolve_workspace_engine", return_value=ws_dir),
                mock.patch.object(coding, "_run_operator_lab", side_effect=oplab_outcomes),
            ):
                res = coding.command(
                    [
                        run.name,
                        "code",
                        "--prompt",
                        str(prompt_file),
                        "--max-iters",
                        "4",
                        "--op-lab",
                    ],
                    runs,
                    cfg,
                    rules_dir,
                )
            self.assertEqual(res["loop"]["status"], "ready_for_quick")
            self.assertEqual(res["loop"]["completed_iters"], 3)
            self.assertIn("-4.50%", seen_prompts[1])
            self.assertIn("within_noise", seen_prompts[2])
            self.assertEqual([r["stage"] for r in coding.receipts(run)], ["code1", "code2", "code3"])

    def test_budget_exhausted_records_experience_failure(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            runs, run, hub_root, ws_dir, rules_dir, prompt_file, cfg = _seed_run(root)

            def fake_invoke(folder, stage, prompt_bytes, study, timeout):
                reply = {"answer": f"still broken {stage}", "decisions": []}
                save(folder / "reply.json", reply)
                return reply

            with (
                mock.patch.object(hub, "HUB", hub_root),
                mock.patch.object(coding, "_invoke", side_effect=fake_invoke),
                mock.patch.object(coding, "_resolve_workspace_engine", return_value=ws_dir),
            ):
                res = coding.command(
                    [
                        run.name,
                        "code",
                        "--prompt",
                        str(prompt_file),
                        "--max-iters",
                        "2",
                        "--test-cmd",
                        f"{sys.executable} -c 'import sys; print(\"boom\"); sys.exit(1)'",
                    ],
                    runs,
                    cfg,
                    rules_dir,
                )
            self.assertEqual(res["loop"]["status"], "budget_exhausted")
            self.assertFalse(res["loop"]["ready_for_quick"])
            self.assertEqual(res["loop"]["completed_iters"], 2)
            self.assertTrue((run / "failures.jsonl").is_file())
            exp_files = list((runs / ".experience").glob("*.json"))
            self.assertEqual(len(exp_files), 1)
            obs = json.loads(exp_files[0].read_text(encoding="utf-8"))
            self.assertEqual(obs["stage"], "failure")
            self.assertEqual(obs["operation"], "coding-loop")
            self.assertEqual(obs["run"], run.name)
            # Confirm experience.observations reads it cleanly
            with mock.patch.object(hub, "HUB", hub_root):
                entries = list(experience.observations(runs, "decode"))
                self.assertTrue(any(row.get("operation") == "coding-loop" for _, row in entries))

    def test_unsupported_oplab_adapter_passes_through(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            runs, run, hub_root, ws_dir, rules_dir, prompt_file, cfg = _seed_run(root)

            def fake_invoke(folder, stage, prompt_bytes, study, timeout):
                reply = {"answer": "done", "decisions": []}
                save(folder / "reply.json", reply)
                return reply

            with (
                mock.patch.object(hub, "HUB", hub_root),
                mock.patch.object(coding, "_invoke", side_effect=fake_invoke),
                mock.patch.object(coding, "_resolve_workspace_engine", return_value=ws_dir),
            ):
                res = coding.command(
                    [
                        run.name,
                        "code",
                        "--prompt",
                        str(prompt_file),
                        "--max-iters",
                        "2",
                        "--op-lab",
                    ],
                    runs,
                    cfg,
                    rules_dir,
                )
            self.assertEqual(res["loop"]["status"], "ready_for_quick")
            self.assertEqual(res["loop"]["iterations"][0]["op_lab"]["status"], "unsupported")

    def test_preview_and_cli_validation(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            runs, run, hub_root, ws_dir, rules_dir, prompt_file, cfg = _seed_run(root)

            with mock.patch.object(hub, "HUB", hub_root):
                prev = coding.command(
                    [
                        run.name,
                        "code",
                        "--prompt",
                        str(prompt_file),
                        "--max-iters",
                        "3",
                        "--test-cmd",
                        "pytest -q",
                        "--op-lab",
                        "--preview",
                    ],
                    runs,
                    cfg,
                    rules_dir,
                )
                self.assertIn("loop_config", prev)
                self.assertEqual(prev["loop_config"]["stages"], ["code1", "code2", "code3"])
                self.assertTrue(prev["loop_config"]["op_lab"])

                with self.assertRaises(SystemExit):
                    coding.command(
                        [run.name, "design", "--prompt", str(prompt_file), "--max-iters", "2"],
                        runs,
                        cfg,
                        rules_dir,
                    )
                with self.assertRaises(SystemExit):
                    coding.command(
                        [run.name, "code", "--prompt", str(prompt_file), "--max-iters", "99"],
                        runs,
                        cfg,
                        rules_dir,
                    )


if __name__ == "__main__":
    unittest.main()
