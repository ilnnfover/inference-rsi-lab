"""S3 tests: B1 registry selection, B2 versioned replay/failure semantics, B3 experience/history, pipeline CLI (T14/T15)."""

from __future__ import annotations

import hashlib
import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

from rsi_lab.agent import experience
from rsi_lab.agent import history
from rsi_lab import hub
import lab
from rsi_lab.core.evidence import digest, save
from tools.replay import operator_replay as replay
from tools import pipeline
from tools.matrix import pipeline_matrix as matrix
from tools.operator_lab import artifacts, registry, runner, service


EMPTY_PATCH = hashlib.sha256(b"").hexdigest()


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
            plan["pipeline_binding"] = {
                "run": "one", "adapter_id": plan["operator_id"], "patch_sha256": EMPTY_PATCH,
                "binding_sha256": hub.canonical_sha256({"patch_sha256": EMPTY_PATCH}),
            }
            artifacts.save_json(replay_dir / "plan.json", plan)
            service.fit_experiment(replay_dir)

            # Valid v1 recompute from raw samples
            res = pipeline.replay_result(replay_dir, EMPTY_PATCH)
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

            # The same patch may be shared by different screened candidates.
            entry = {
                "run": "one", "replay_adapter": {"adapter_id": plan["operator_id"]},
                "binding": {"patch_sha256": EMPTY_PATCH},
            }
            self.assertEqual(pipeline.replay_result(replay_dir, EMPTY_PATCH, entry=entry), res)
            for field, value in (("run", "other"), ("adapter_id", "mm_allreduce"), ("binding_sha256", "b" * 64)):
                with self.subTest(field=field):
                    changed = dict(plan["pipeline_binding"], **{field: value})
                    artifacts.save_json(replay_dir / "plan.json", dict(plan, pipeline_binding=changed))
                    with self.assertRaisesRegex(ValueError, "pipeline_binding"):
                        pipeline.replay_result(replay_dir, EMPTY_PATCH, entry=entry)
            artifacts.save_json(replay_dir / "plan.json", plan)

            # Unknown schema_version rejected
            bad_plan = dict(plan, schema_version=99)
            artifacts.save_json(replay_dir / "plan.json", bad_plan)
            with self.assertRaisesRegex(ValueError, "schema_version"):
                pipeline.replay_result(replay_dir, EMPTY_PATCH)
            artifacts.save_json(replay_dir / "plan.json", plan)

            # Re-fit after restoring plan.json then tamper with raw sample
            service.fit_experiment(replay_dir)
            r0_path = replay_dir / "batches" / "batch-heldout" / "samples" / "rank-0.jsonl"
            orig = r0_path.read_text(encoding="utf-8")
            r0_path.write_text(orig + "\n", encoding="utf-8")
            with self.assertRaises(ValueError):
                pipeline.replay_result(replay_dir, EMPTY_PATCH)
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
                "patch_sha256": EMPTY_PATCH,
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


    def test_pr126_p1_pipeline_replay_cli_gdn_mmar_and_reuse_checks(self):
        from types import SimpleNamespace
        from tests.test_operator_lab_s2 import _make_profile

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            runs_dir = root / "runs"
            runs_dir.mkdir()
            patch_bytes = b"diff --git a/x.py b/x.py\n--- a/x.py\n+++ b/x.py\n@@ -1 +1 @@\n-a=1\n+a=2\n"
            patch_sha = hashlib.sha256(patch_bytes).hexdigest()

            gdn_run = _make_profile(runs_dir, "gdn-r", batch=32, op_rows=32)
            save(gdn_run / "diagnosis.json", {"target": "vllm_ascend/ops/gdn.py", "method": "pack-norm-gates"})
            save(gdn_run / "change.json", {"flag": "qwen35_gdn_decode_preprocess", "action": "new", "numerical_passed": True})
            frozen_gdn = {"plan.json": digest(gdn_run / "plan.json")}

            mmar_run = _make_profile(runs_dir, "mmar-r", batch=32, op_rows=32)
            save(mmar_run / "diagnosis.json", {"target": "vllm_ascend/ops/linear.py", "method": "mm-allreduce"})
            save(mmar_run / "change.json", {"flag": replay.FLAG, "action": "new", "numerical_passed": True})
            frozen_mmar = {"plan.json": digest(mmar_run / "plan.json")}

            out_gdn = root / "out-gdn"
            out_mmar = root / "out-mmar"

            with patch.object(lab, "RUNS", runs_dir),                  patch.object(pipeline, "workspace", lambda *a, **kw: __import__("contextlib").nullcontext()),                  patch.object(lab, "checked_candidate", return_value=(lab.read(gdn_run / "plan.json"), {}, patch_bytes, frozen_gdn)):
                args_gdn = SimpleNamespace(
                    run="gdn-r", devices="0,1", out=out_gdn, execute=False,
                    rounds=8, repeats=1, allow_derived_layout=True, replay_stage="discovery",
                )
                prev_gdn = pipeline._pipeline_replay_cmd(args_gdn)
                self.assertEqual(prev_gdn["status"], "preview")
                self.assertEqual(prev_gdn["adapter_id"], "gdn_decode_preprocess")
                saved_plan = artifacts.load_json(out_gdn / "plan.json")
                self.assertEqual(saved_plan["pipeline_binding"]["run"], "gdn-r")
                self.assertEqual(saved_plan["pipeline_binding"]["patch_sha256"], patch_sha)
                self.assertEqual(saved_plan["candidate_patch"]["sha256"], patch_sha)

                # Reusing the exact same run/binding succeeds.
                self.assertEqual(pipeline._pipeline_replay_cmd(args_gdn)["status"], "preview")

            # Reusing out_gdn for MMAR must be rejected BEFORE preview or execution.
            with patch.object(lab, "RUNS", runs_dir),                  patch.object(pipeline, "workspace", lambda *a, **kw: __import__("contextlib").nullcontext()),                  patch.object(lab, "checked_candidate", return_value=(lab.read(mmar_run / "plan.json"), {}, patch_bytes, frozen_mmar)):
                args_mismatch = SimpleNamespace(
                    run="mmar-r", devices="0,1", out=out_gdn, execute=False,
                    rounds=8, repeats=1, allow_derived_layout=True, replay_stage="discovery",
                )
                with self.assertRaisesRegex(ValueError, "不一致"):
                    pipeline._pipeline_replay_cmd(args_mismatch)

                # Fresh MMAR preview passes patch_path automatically (no missing --patch error).
                args_mmar = SimpleNamespace(
                    run="mmar-r", devices="0,1", out=out_mmar, execute=False,
                    rounds=8, repeats=1, allow_derived_layout=True, replay_stage="discovery",
                )
                # Build might reject if fake profile lacks MMAR kernel rows; assert it is NOT missing --patch error!
                try:
                    prev_mmar = pipeline._pipeline_replay_cmd(args_mmar)
                    self.assertEqual(prev_mmar["adapter_id"], "mm_allreduce")
                except ValueError as exc:
                    self.assertNotIn("必须通过 --patch", str(exc))
                    self.assertFalse((out_mmar / "plan.json").exists())

            # Unbound existing plan.json must be rejected on reuse.
            unbound_plan = artifacts.load_json(out_gdn / "plan.json")
            unbound_plan.pop("pipeline_binding", None)
            artifacts.save_json(out_gdn / "plan.json", unbound_plan)
            with patch.object(lab, "RUNS", runs_dir),                  patch.object(pipeline, "workspace", lambda *a, **kw: __import__("contextlib").nullcontext()),                  patch.object(lab, "checked_candidate", return_value=(lab.read(gdn_run / "plan.json"), {}, patch_bytes, frozen_gdn)):
                with self.assertRaisesRegex(ValueError, "pipeline_binding"):
                    pipeline._pipeline_replay_cmd(args_gdn)

    def test_pr126_p1_run_replay_isolates_trial_engine_and_patch(self):
        from types import SimpleNamespace
        from tests.test_operator_lab_s2 import _make_profile

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            runs_dir = root / "runs"
            runs_dir.mkdir()
            gdn_run = _make_profile(runs_dir, "gdn-r2", batch=32, op_rows=32)
            _p = lab.read(gdn_run / "plan.json"); _p["devices"] = "0,1"; artifacts.save_json(gdn_run / "plan.json", _p)
            _inp = lab.read(gdn_run / "inputs.json"); _inp["plan.json"] = digest(gdn_run / "plan.json"); artifacts.save_json(gdn_run / "inputs.json", _inp)
            eng0 = root / "eng0"
            eng1 = root / "eng1"
            eng0.mkdir()
            eng1.mkdir()
            trial_dir = root / "candidate-1"
            trial_dir.mkdir()
            patch1 = b"diff --git a/g.py b/g.py\n--- a/g.py\n+++ b/g.py\n@@ -1 +1 @@\n-1\n+2\n"
            patch1_sha = hashlib.sha256(patch1).hexdigest()
            (trial_dir / "candidate.patch").write_bytes(patch1)
            trial = SimpleNamespace(folder=trial_dir, engine=eng1, plan={"patch_sha256": patch1_sha})
            entry = {
                "run": "gdn-r2",
                "target": "ops/gdn.py",
                "method": "pack-norm-gates",
                "flag": "qwen35_gdn_decode_preprocess",
                "replay_supported": True,
                "replay_adapter": {"adapter_id": "gdn_decode_preprocess"},
                "binding": {"plan.json": digest(gdn_run / "plan.json"), "patch_sha256": patch1_sha},
            }
            captured = {}

            def _fake_run_exp(folder, *, devices, stage, execute, timeout_s=240.0, engine_override=None):
                captured["engine_override"] = engine_override
                captured["plan"] = artifacts.load_json(folder / "plan.json")
                raise RuntimeError("stop_after_capture")

            with patch.object(lab, "RUNS", runs_dir),                  patch.object(lab, "ENGINE", eng0),                  patch.object(pipeline, "validate_candidate", lambda *a: None),                  patch.object(pipeline.op_service, "run_experiment", side_effect=_fake_run_exp):
                with self.assertRaisesRegex(RuntimeError, "stop_after_capture"):
                    pipeline.run_replay(trial, entry, skip=False)

            self.assertEqual(captured["engine_override"], eng1)
            self.assertEqual(captured["plan"]["candidate_patch"]["sha256"], patch1_sha)
            self.assertEqual(captured["plan"]["pipeline_binding"]["patch_sha256"], patch1_sha)

    def test_pr126_p1_numerical_failure_blocks_recommend_submission(self):
        from tests.test_operator_lab_s2 import _FAKE_WORKER_SRC, _make_profile

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            p = _make_profile(root, "d4", batch=32, op_rows=32)
            exp = root / "exp"
            service.build_experiment(op="gdn_decode_preprocess", profiles=[p], out_root=exp, allow_derived_layout=True)
            plan = artifacts.load_json(exp / "plan.json")
            plan["pipeline_binding"] = {
                "run": "d4", "adapter_id": plan["operator_id"], "patch_sha256": EMPTY_PATCH,
                "binding_sha256": hub.canonical_sha256({"patch_sha256": EMPTY_PATCH}),
            }
            artifacts.save_json(exp / "plan.json", plan)

            bad_num_worker = root / "num_fail_worker.py"
            bad_num_worker.write_text(
                _FAKE_WORKER_SRC.replace('"numerical_status": "ok"', '"numerical_status": "failed" if arm == "candidate" else "ok"'),
                encoding="utf-8",
            )
            runner.run_batch(
                exp, devices="0,1", stage="discovery", execute=True,
                worker_override=bad_num_worker, env_override={}, acquire_lock=False, use_env_wrapper=False,
            )
            service.fit_experiment(exp)
            res = pipeline.replay_result(exp, EMPTY_PATCH)
            self.assertEqual(res["status"], "numerical_failed")
            self.assertTrue(res["numerical_failed"])
            self.assertTrue(res["global_blocked"])

            # Feed positive, clean Quick row into recommend(); numerical_failed MUST block submission!
            wl_dir = root / "quick_folder"
            (wl_dir / "0").mkdir(parents=True)
            (wl_dir / "0" / "R0.jsonl").write_text(json.dumps({"requests": [{"e2e_s": 1.0}]}) + "\n", encoding="utf-8")
            (wl_dir / "0" / f"{pipeline.B1}.jsonl").write_text(json.dumps({"requests": [{"e2e_s": 0.8}]}) + "\n", encoding="utf-8")
            entry = {
                "run": "d4",
                "flag": "qwen35_gdn_decode_preprocess",
                "binding": {"patch_sha256": EMPTY_PATCH},
                "workloads": [{"index": 0, "case": "source"}],
                "optional_development_order": [],
                "replay": res,
            }
            rows = [{"next": "needs_full_verify", "requests": 1, "planned": 1, "gain_vs_R0": 0.15}]
            workloads = [{"noise_floor": 0.01}]
            rec = pipeline.recommend(entry, rows, workloads, wl_dir)
            self.assertEqual(rec["recommendation"], "blocked")
            self.assertEqual(rec["next_step"], "inspect")

    def test_pr126_p2_tampered_kernel_details_csv_raises_never_skips(self):
        from types import SimpleNamespace
        from tests.test_operator_lab_s2 import _make_profile

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            runs_dir = root / "runs"
            runs_dir.mkdir()
            gdn_run = _make_profile(runs_dir, "d4-csv", batch=32, op_rows=32)
            _p = lab.read(gdn_run / "plan.json"); _p["devices"] = "0,1"; artifacts.save_json(gdn_run / "plan.json", _p)
            _inp = lab.read(gdn_run / "inputs.json"); _inp["plan.json"] = digest(gdn_run / "plan.json"); artifacts.save_json(gdn_run / "inputs.json", _inp)
            # Append a single newline to the registered kernel_details.csv.
            csv_path = next(gdn_run.rglob("kernel_details.csv"))
            csv_path.write_text(csv_path.read_text(encoding="utf-8") + "\n", encoding="utf-8")

            for adapter_id, flag, target, method in (
                ("gdn_decode_preprocess", "qwen35_gdn_decode_preprocess", "ops/gdn.py", "pack-norm-gates"),
                ("mm_allreduce", replay.FLAG, "ops/linear.py", "mm-allreduce"),
            ):
                trial = SimpleNamespace(folder=root / f"trial-{adapter_id}", engine=root, plan={"patch_sha256": "abc"})
                trial.folder.mkdir()
                entry = {
                    "run": "d4-csv",
                    "target": target,
                    "method": method,
                    "flag": flag,
                    "replay_supported": True,
                    "replay_adapter": {"adapter_id": adapter_id},
                    "binding": {"plan.json": digest(gdn_run / "plan.json")},
                }
                with patch.object(lab, "RUNS", runs_dir):
                    with self.assertRaises(ValueError):
                        pipeline.run_replay(trial, entry, skip=False)

            self.assertFalse(pipeline._is_missing_coverage_error(ValueError("采集输入或证据已变化 raw/kernel_details.csv")))


class ReplayBindingTests(unittest.TestCase):
    def setUp(self):
        from tests.test_operator_lab_s2 import _make_profile

        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.run_dir = _make_profile(self.root, "gdn")
        self.out = self.root / "out"
        source = lab.read(self.run_dir / "plan.json")
        source.update(devices="0,1", workspace="gdn-work")
        artifacts.save_json(self.run_dir / "plan.json", source)
        inputs = lab.read(self.run_dir / "inputs.json")
        inputs["plan.json"] = digest(self.run_dir / "plan.json")
        artifacts.save_json(self.run_dir / "inputs.json", inputs)
        artifacts.save_json(self.run_dir / "diagnosis.json", {"target": "ops/gdn.py", "method": "pack-norm-gates"})
        artifacts.save_json(self.run_dir / "change.json", {"flag": "qwen35_gdn_decode_preprocess", "action": "new"})
        frozen = {name: digest(self.run_dir / name) for name in ("plan.json", "inputs.json")}
        self.engine = self.root / "engine"
        self.engine.mkdir()
        self.enterContext(patch.object(lab, "RUNS", self.root))
        self.enterContext(patch.object(lab, "_select_workspace", side_effect=lambda *a, **kw: setattr(lab, "ENGINE", self.engine)))
        self.checked = self.enterContext(patch.object(lab, "checked_candidate", return_value=(source, {}, b"patch", frozen)))

    def command(self, *args):
        opts = pipeline.build_parser().parse_args(["replay", "gdn", "--out", str(self.out), *args])
        return pipeline._pipeline_replay_cmd(opts)

    def test_reuse_requires_bound_patch_and_file_before_execution(self):
        self.command()
        path = self.out / "candidate.patch"
        with patch.object(service, "run_experiment") as execute:
            path.write_bytes(b"different")
            with self.assertRaisesRegex(ValueError, "candidate.patch"):
                self.command("--execute")
            path.unlink()
            with self.assertRaisesRegex(ValueError, "candidate.patch"):
                self.command("--execute")
            plan = lab.read(self.out / "plan.json")
            del plan["candidate_patch"]
            artifacts.save_json(self.out / "plan.json", plan)
            with self.assertRaisesRegex(ValueError, "candidate_patch"):
                self.command("--execute")
            execute.assert_not_called()

    def test_reuse_empty_patch_preserves_selected_workspace(self):
        source, review, _, frozen = self.checked.return_value
        self.checked.return_value = (source, review, b"", frozen)
        previous = lab.ENGINE
        self.command()
        with patch.object(service, "run_experiment", side_effect=lambda *a, **kw: lab.ENGINE):
            self.assertEqual(self.command("--execute"), self.engine)
        self.assertEqual(lab.ENGINE, previous)
        (self.out / "candidate.patch").write_bytes(b"stale")
        with self.assertRaisesRegex(ValueError, "candidate.patch"):
            self.command("--execute")

    def test_reuse_inherits_omitted_options_only(self):
        explicit = ("--rounds", "10", "--repeats", "20", "--devices", "2,3")
        self.command(*explicit)
        inherited = self.command()
        self.assertEqual((inherited["rounds"], inherited["repeats"], inherited["devices"]), (10, 20, "2,3"))
        self.assertEqual(self.command(*explicit), inherited)
        for conflicting in (("--rounds", "8"), ("--repeats", "1"), ("--devices", "0,1"), ("--allow-derived-layout",)):
            with self.subTest(conflicting=conflicting), self.assertRaisesRegex(ValueError, "冻结值"):
                self.command(*conflicting)

    def test_skip_only_when_both_gdn_windows_are_absent(self):
        from types import SimpleNamespace

        trial = SimpleNamespace(folder=self.root / "trial", plan={"patch_sha256": EMPTY_PATCH})
        entry = {
            "run": "gdn", "replay_supported": True, "replay_adapter": {"adapter_id": "gdn_decode_preprocess"},
            "binding": trial.plan,
        }
        with patch.object(service, "build_experiment", side_effect=ValueError("双卡 GDN 预处理窗口数量或形状不一致")):
            with self.assertRaisesRegex(ValueError, "不一致"):
                pipeline.run_replay(trial, entry, False)
        with patch.object(service, "build_experiment", side_effect=ValueError("双卡均缺少 GDN 预处理窗口")):
            self.assertEqual(pipeline.run_replay(trial, entry, False)["status"], "skipped")


if __name__ == "__main__":
    unittest.main()
