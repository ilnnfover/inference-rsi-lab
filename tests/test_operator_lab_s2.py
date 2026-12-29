"""S2 tests: A1 delegation, multi-profile dedup, GDN/MMAR adapters, PR #125 fixes, build/run CLI."""

from __future__ import annotations

import csv
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from rsi_lab.core.evidence import digest
from tools.operator_lab import artifacts, runner, service, sources
from tools.operator_lab.adapters import get_adapter
from tools.operator_lab.workers import gdn_preprocess_worker as gw
from tools.operator_lab.workers import mmar_lab_worker as mw
from tools.replay import operator_replay as replay


def _write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = [
        "Step Id", "Device_id", "Model ID", "Stream ID", "Name", "Type",
        "Duration(us)", "Input Shapes", "Input Data Types", "Input Formats",
        "Output Shapes", "Output Data Types", "Output Formats",
    ]
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k, "") for k in fields})


def _make_profile(
    root: Path,
    name: str,
    *,
    batch: int = 32,
    op_rows: int = 32,
    hardware_tag: str = "Ascend910B2",
    chain: str = "baseline",
    phase: str = "decode",
    dynamic: bool = False,
    devices: str | None = None,
    csv_devices: str = "0,1",
    extra_device: str | None = None,
) -> Path:
    prof = root / name
    prof.mkdir(parents=True, exist_ok=True)
    engine = {
        "dtype": "bfloat16",
        "tensor_parallel_size": 2,
        "enable_expert_parallel": False,
        "compilation_config": {
            "cudagraph_mode": "FULL_AND_PIECEWISE",
            "cudagraph_capture_sizes": [1, 2, 4, 8, 16, 32, 64, 128],
        },
    }
    plan = {
        "mode": "live",
        "phase": phase,
        "batch": batch,
        "profile_rounds": 1,
        "rounds": 7,
        "input_len": 1024,
        "output_len": 128,
        "decode_steps": 1 if phase == "decode" else None,
        "primary": "tpot_s",
        "blocks": 1,
        "noise_floor": 0.01,
        "baseline": {"env": {"VLLM_HUST_GDN_DECODE_PREPROCESS": "0"}},
        "engine": engine,
        "environment": {
            "commit": "432430529560260f942b880c609c590fe2ba7752",
            "host_commit": "f18cf803c5f63625e2c71253ddaf8b0bad0bad1a",
        },
        "node": {"hardware_tag": hardware_tag},
    }
    if devices is not None:
        plan["devices"] = devices
        plan["environment"]["runtime"] = {"logical_to_physical": {"0": "0", "1": "3", "2": "5", "3": "6"}}
    if dynamic:
        plan["dynamic"] = True

    anchor = {
        "logical_step": "step-1",
        "phase": phase,
        "tokens": batch,
        "batch": batch,
        "kv_lengths": [1024] * batch,
        "prompt_lengths": [1024] * batch,
        "spec_tokens": 0,
        "graph": "FULL_AND_PIECEWISE",
        "request_hash": "req-1",
        "cohort_hash": "coh-1",
    }
    aligned = {
        "status": "anchored",
        "matched_steps": 1,
        "unmatched": {"0": [], "1": []},
        "excluded": [],
        "pairs": [
            {
                "logical_step": "step-1",
                "duration_us": 1000.0,
                "ranks": {
                    "0": {"step": "1", "anchor": dict(anchor, start_us=0.0, end_us=1000.0)},
                    "1": {"step": "1", "anchor": dict(anchor, start_us=0.0, end_us=1000.0)},
                },
            }
        ],
    }
    artifacts.save_json(prof / "plan.json", plan)
    artifacts.save_json(prof / "alignment.json", aligned)

    manifest = {
        "plan.json": digest(prof / "plan.json"),
        "alignment.json": digest(prof / "alignment.json"),
    }
    for r in ("0", "1"):
        rel = f"raw/dp0_pp0_tp{r}_dcp0_ep0_rank{r}_1_ascend_pt/ASCEND_PROFILER_OUTPUT/kernel_details.csv"
        rows = [
            {
                "Step Id": "1", "Device_id": r, "Model ID": "2135", "Stream ID": "1",
                "Type": "CausalConv1d", "Name": "CausalConv1d", "Duration(us)": "5.0",
                "Output Shapes": f'"{op_rows},4096"', "Output Data Types": "DT_BF16",
            }
        ]
        if chain == "baseline":
            for kt in ("Slice", "Slice", "Slice", "ConcatD"):
                rows.append({"Step Id": "1", "Device_id": r, "Model ID": "2135", "Stream ID": "1", "Type": kt, "Duration(us)": "1.0"})
            for kt in ("fused_gdn_gating_kernel", "l2norm_fwd_kernel2", "l2norm_fwd_kernel2"):
                rows.append({"Step Id": "1", "Device_id": r, "Model ID": "4294967295", "Stream ID": "1", "Type": kt, "Duration(us)": "2.0"})
        else:
            rows.append({"Step Id": "1", "Device_id": r, "Model ID": "4294967295", "Stream ID": "1", "Type": "gdn_decode_preprocess", "Duration(us)": "3.0"})
        rows.append(
            {
                "Step Id": "1", "Device_id": r, "Model ID": "2135", "Stream ID": "1",
                "Type": "RecurrentGatedDeltaRule", "Name": "RecurrentGatedDeltaRule", "Duration(us)": "10.0",
                "Input Shapes": f'"{op_rows},8,128;{op_rows},8,128;{op_rows},16,128;{op_rows},16;100,16,128,128;{op_rows+1};{op_rows};{op_rows},16"',
                "Input Data Types": "DT_BF16;DT_BF16;DT_BF16;DT_BF16;FLOAT;INT32;INT32;FLOAT",
            }
        )
        for _ in range(40):
            rows.append(
                {
                    "Step Id": "1", "Device_id": r, "Model ID": "2135", "Stream ID": "1",
                    "Type": "MatMulV2", "Input Shapes": f'"{op_rows},2048;2048,2048"',
                    "Input Formats": "ND;ND", "Input Data Types": "DT_BF16;DT_BF16",
                    "Output Shapes": f'"{op_rows},2048"', "Output Formats": "ND", "Output Data Types": "DT_BF16",
                }
            )
            rows.append({"Step Id": "1", "Device_id": r, "Model ID": "2135", "Stream ID": "1", "Type": "hcom_allReduce_"})
        for row in rows:
            row["Device_id"] = csv_devices.split(",")[int(r)]
        if extra_device is not None and r == "0":
            rows.append({"Step Id": "2", "Type": "Other", "Device_id": extra_device})
        _write_csv(prof / rel, rows)
        manifest[rel] = digest(prof / rel)

    artifacts.save_json(prof / "inputs.json", manifest)
    return prof


_FAKE_WORKER_SRC = """
import json, sys
from pathlib import Path
folder, rank = Path(sys.argv[1]), int(sys.argv[2])
bp = json.loads((folder / "batch_plan.json").read_text())
rows = []
for wl in bp["workloads"]:
    src = wl["occurrences"][0]["inputs_sha256"]
    sel_only = bp.get("selected_variants_only")
    for pid in range(bp["rounds"]):
        order = "AB" if pid % 2 == 0 else "BA"
        for arm in ("a0", "a1"):
            rows.append({"batch_id": bp["batch_id"], "stage": bp["stage"], "case_id": wl["case_id"],
                         "variant_id": "__aa__", "rank": rank, "pair_id": pid, "arm": arm, "order": order,
                         "seed": pid, "repeats": 1, "elapsed_us": 20.0, "hit": False,
                         "numerical_status": "ok", "source_sha256": src})
        if sel_only is not None and sel_only.get(wl["route_key_id"], "baseline") == "baseline":
            for arm in ("baseline", "fallback"):
                rows.append({"batch_id": bp["batch_id"], "stage": bp["stage"], "case_id": wl["case_id"],
                             "variant_id": "baseline", "rank": rank, "pair_id": pid, "arm": arm, "order": order,
                             "seed": pid, "repeats": 1, "elapsed_us": 20.0, "hit": False,
                             "numerical_status": "ok", "source_sha256": src})
        else:
            for v in bp["variants"]:
                if v["variant_id"] == "baseline":
                    continue
                for arm, val in (("baseline", 20.0), ("candidate", 12.0)):
                    rows.append({"batch_id": bp["batch_id"], "stage": bp["stage"], "case_id": wl["case_id"],
                                 "variant_id": v["variant_id"], "rank": rank, "pair_id": pid, "arm": arm, "order": order,
                                 "seed": pid, "repeats": 1, "elapsed_us": val, "hit": arm == "candidate",
                                 "numerical_status": "ok", "source_sha256": src})
(folder / "samples" / f"rank-{rank}.jsonl").write_text("\\n".join(json.dumps(r) for r in rows) + "\\n")
"""


class S2Tests(unittest.TestCase):
    def test_device_order_matches_both_adapters(self):
        with tempfile.TemporaryDirectory() as tmp:
            for order in ("0,1", "2,3", "3,2"):
                p = _make_profile(Path(tmp), order, devices=order, csv_devices=order)
                profiles, _ = sources.load_profiles([p])
                for op, count in (("gdn_decode_preprocess", 1), ("mm_allreduce", 40)):
                    with self.subTest(order=order, op=op):
                        result = get_adapter(op).extract_workloads(profiles, context_id="test")
                        self.assertEqual(result.diagnostics["total_business_calls"], count)

    def test_device_order_rejects_wrong_missing_and_mixed_rows(self):
        with tempfile.TemporaryDirectory() as tmp:
            for index, (order, actual, extra) in enumerate((
                ("2,3", "3,2", None), ("2,3", "5,6", None), ("2,3", "0,1", None),
                ("0,1", "0,1", "1"), ("0,1", "0,1", ""), (None, "2,3", None),
                ("2,2", "0,1", None), ("0", "0,1", None), ("0,9", "0,9", None),
            )):
                p = _make_profile(Path(tmp), str(index), devices=order, csv_devices=actual, extra_device=extra)
                for op in ("gdn_decode_preprocess", "mm_allreduce"):
                    with self.subTest(index=index, op=op), self.assertRaisesRegex(ValueError, "Device_id|TP2"):
                        profiles, _ = sources.load_profiles([p])
                        get_adapter(op).extract_workloads(profiles, context_id="test")

    def test_device_order_requires_matching_bound_command(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = _make_profile(Path(tmp), "p", devices="2,3", csv_devices="2,3")
            command = artifacts.save_json(p / "profile.command.json", {"devices": "3,2", "exit_code": 0})
            manifest = artifacts.load_json(p / "inputs.json")
            manifest[command.name] = digest(command)
            artifacts.save_json(p / "inputs.json", manifest)
            with self.assertRaisesRegex(ValueError, "TP2"):
                sources.profile_inputs(p)
            artifacts.save_json(command, {"devices": "2,3", "exit_code": 0})
            with self.assertRaisesRegex(ValueError, "profile.command.json"):
                sources.profile_inputs(p)

    def test_a1_operator_replay_delegates_to_sources_and_runner(self):
        with tempfile.TemporaryDirectory() as tmp:
            prof = _make_profile(Path(tmp), "p1")
            with patch.object(sources, "profile_inputs", wraps=sources.profile_inputs) as sp:
                replay.profile_inputs(prof)
                sp.assert_called_once()

            p0 = SimpleNamespace(pid=101, poll=lambda: 1, wait=lambda: 1)
            p1 = SimpleNamespace(pid=102, poll=lambda: None, wait=lambda: -9)
            trial = SimpleNamespace(plan={"baseline": {"env": {}}}, engine=Path(tmp))
            with (
                patch("lab.runtime_env", return_value={}),
                patch.object(replay.subprocess, "Popen", side_effect=[p0, p1]),
                patch.object(replay.os, "killpg") as kill,
                patch.object(replay.time, "monotonic", side_effect=[0, 1]),
                self.assertRaises(RuntimeError),
            ):
                replay.launch(Path(tmp), trial)
            kill.assert_called_once()

    def test_multi_profile_dedup_symlink_and_cross_context_reject(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            p1 = _make_profile(root, "d4", batch=32, op_rows=32)
            link = root / "d4-symlink"
            link.symlink_to(p1)
            p2 = _make_profile(root, "d5", batch=128, op_rows=128)
            loaded, dedup = sources.load_profiles([p1, link, p2])
            self.assertEqual(len(loaded), 2)
            self.assertEqual(len(dedup), 1)
            self.assertEqual(dedup[0]["reason"], "identical_inputs_digest")

            p_other = _make_profile(root, "other", batch=32, op_rows=32, hardware_tag="Ascend910B3")
            with self.assertRaisesRegex(ValueError, "跨上下文"):
                sources.load_profiles([p1, p_other])

            p_dyn = _make_profile(root, "dyn", batch=32, op_rows=32, dynamic=True)
            with self.assertRaisesRegex(ValueError, "动态"):
                sources.load_profiles([p_dyn])

    def test_gdn_extractor_separates_op_rows_logical_tokens_and_chains(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            p_base = _make_profile(root, "d4", batch=31, op_rows=32, chain="baseline")
            p_fused = _make_profile(root, "d4f", batch=32, op_rows=32, chain="fused")
            out_dir = root / "exp"
            res = service.build_experiment(op="gdn_decode_preprocess", profiles=[p_base, p_fused], out_root=out_dir)
            self.assertEqual(res["source_kind"], "unknown")
            self.assertEqual(res["cases"], 1)
            self.assertEqual(res["diagnostics"]["chain_counts"]["baseline_7_chain"], 1)
            self.assertEqual(res["diagnostics"]["chain_counts"]["fused_preprocess"], 1)
            wl = artifacts.load_jsonl(out_dir / "workloads.jsonl")[0]
            self.assertEqual(wl["op_rows"], 32)
            self.assertEqual(wl["observed_logical_tokens"], [31, 32])
            self.assertEqual(wl["weight"], 2.0)
            self.assertIn("packed_stride", wl["missing_required_fields"])

            out_der = root / "exp_der"
            res2 = service.build_experiment(op="gdn_decode_preprocess", profiles=[p_base], out_root=out_der, allow_derived_layout=True)
            self.assertEqual(res2["source_kind"], "derived")
            wl2 = artifacts.load_jsonl(out_der / "workloads.jsonl")[0]
            self.assertEqual(wl2["packed_stride"], [4096, 1])
            self.assertEqual(wl2["a_stride"], [16, 1])
            self.assertEqual(wl2["b_stride"], [16, 1])

    def test_pr125_p1_mm_allreduce_requires_real_patch(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            p = _make_profile(root, "d4", batch=32, op_rows=32)
            out = root / "mmar"
            with self.assertRaisesRegex(ValueError, "--patch"):
                service.build_experiment(op="mm_allreduce", profiles=[p], out_root=out, allow_derived_layout=True)
            patch_file = root / "cand.patch"
            patch_file.write_text("diff --git a/x b/x\n", encoding="utf-8")
            res = service.build_experiment(op="mm_allreduce", profiles=[p], out_root=out, allow_derived_layout=True, patch_path=patch_file)
            self.assertEqual(res["adapter_id"], "mm_allreduce")
            self.assertEqual(res["diagnostics"]["total_business_calls"], 40)
            plan = artifacts.load_json(out / "plan.json")
            self.assertEqual(plan["candidate_patch"]["sha256"], digest(patch_file))
            self.assertTrue((out / "candidate.patch").is_file())

    def test_pr125_p1_seq_lengths_strides_and_mmar_fallback_helpers(self):
        fvars = [{"variant_id": "v1"}, {"variant_id": "v2"}]
        self.assertEqual(mw.plan_mmar_case_targets("rk1", fvars, {"rk1": "baseline"}), ("fallback", []))
        self.assertEqual(mw.plan_mmar_case_targets("rk1", fvars, {"rk1": "v2"}), ("candidate", [{"variant_id": "v2"}]))
        self.assertEqual(mw.plan_mmar_case_targets("rk1", fvars, None), ("candidate", fvars))

        class _FakeTensor:
            def __init__(self, data, shape=None, stride=None):
                self._data = data
                self._shape = shape or ((len(data),) if isinstance(data, list) else ())
                self._stride = stride or (1,)

            def item(self):
                return self._data[0] if isinstance(self._data, list) else self._data

            def __getitem__(self, sl):
                if isinstance(sl, tuple):
                    rows, _ = self._shape
                    w = sl[1].stop
                    return _FakeTensor(self._data, shape=(rows, w), stride=(self._stride[0], 1))
                return _FakeTensor(self._data[sl])

            def sum(self):
                return _FakeTensor(sum(self._data))

            def stride(self):
                return self._stride

        class _FakeTorch:
            int32 = "int32"
            bfloat16 = "bf16"

            @staticmethod
            def tensor(data, dtype=None, device=None):
                return _FakeTensor(list(data))

            @staticmethod
            def randn(shape, dtype=None, device=None):
                return _FakeTensor([], shape=shape, stride=(shape[1], 1))

        ft = _FakeTorch()
        for total in (2, 32, 128):
            sl = gw.build_decode_seq_lengths(ft, total, total, "cpu")
            self.assertEqual(sl._data, [0] + [1] * total)
        padded = gw.build_decode_seq_lengths(ft, 5, 8, "cpu")
        self.assertEqual(padded._data, [0, 1, 1, 1, 1, 1, 0, 0, 0])

        packed, a, b = gw.allocate_gdn_inputs(
            ft, tokens=32, key_heads=8, value_heads=16, dim=128,
            packed_stride=[4096, 1], a_stride=[16, 1], b_stride=[16, 1], device="cpu",
        )
        self.assertEqual(list(packed.stride()), [4096, 1])
        self.assertEqual(list(a.stride()), [16, 1])
        self.assertEqual(list(b.stride()), [16, 1])

    def test_pr125_p2_ordering_attempt_isolation_and_e2e(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            p = _make_profile(root, "d4", batch=32, op_rows=32)
            exp = root / "exp"
            service.build_experiment(op="gdn_decode_preprocess", profiles=[p], out_root=exp, allow_derived_layout=True)

            prev = service.run_experiment(exp, devices="0,1", execute=False)
            self.assertEqual(prev["status"], "preview")
            self.assertFalse(prev["will_execute"])

            # Failed attempt must NOT pollute batches/
            bad = root / "bad_worker.py"
            bad.write_text("import sys; sys.exit(2)\n", encoding="utf-8")
            with self.assertRaises(RuntimeError):
                runner.run_batch(exp, devices="0,1", stage="discovery", execute=True, worker_override=bad, env_override={}, acquire_lock=False, use_env_wrapper=False)
            self.assertFalse((exp / "batches").exists())
            self.assertTrue((exp / "attempts").is_dir())

            # Held-out before discovery/fit must be rejected
            with self.assertRaisesRegex(ValueError, "selection.json"):
                runner.run_batch(exp, devices="0,1", stage="heldout", execute=True, worker_override=bad, env_override={}, acquire_lock=False, use_env_wrapper=False)

            fake = root / "fake_worker.py"
            fake.write_text(_FAKE_WORKER_SRC, encoding="utf-8")
            r1 = runner.run_batch(exp, devices="0,1", stage="discovery", execute=True, worker_override=fake, env_override={}, acquire_lock=False, use_env_wrapper=False)
            self.assertEqual(r1["status"], "completed")

            # Duplicate published batch for same stage must be rejected
            with self.assertRaisesRegex(ValueError, "重复写入"):
                runner.run_batch(exp, devices="0,1", stage="discovery", execute=True, worker_override=fake, env_override={}, acquire_lock=False, use_env_wrapper=False)

            self.assertEqual(service.fit_experiment(exp)["status"], "awaiting_heldout")
            r2 = runner.run_batch(exp, devices="0,1", stage="heldout", execute=True, worker_override=fake, env_override={}, acquire_lock=False, use_env_wrapper=False)
            self.assertEqual(r2["status"], "completed")
            self.assertEqual(service.fit_experiment(exp)["status"], "fitted")
            self.assertEqual(service.audit_experiment(exp)["status"], "ok")
            with self.assertRaises(ValueError):
                service.render_policy(exp, mode="experiment")
            self.assertEqual(service.render_policy(exp, mode="test-only")["status"], "rendered")


    def test_pr125_r2_p1_patched_checkout_with_new_file_and_cleanup(self):
        import hashlib
        import subprocess
        from unittest import mock

        import lab

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            repo = root / "seed_engine"
            repo.mkdir()
            subprocess.run(["git", "init", "-q", str(repo)], check=True)
            subprocess.run(["git", "-C", str(repo), "config", "user.email", "t@example.com"], check=True)
            subprocess.run(["git", "-C", str(repo), "config", "user.name", "t"], check=True)
            (repo / "vllm_ascend").mkdir()
            (repo / "vllm_ascend" / "__init__.py").write_text("", encoding="utf-8")
            (repo / "a.py").write_text("x = 1\n", encoding="utf-8")
            subprocess.run(["git", "-C", str(repo), "add", "a.py", "vllm_ascend/__init__.py"], check=True)
            subprocess.run(["git", "-C", str(repo), "commit", "-q", "-m", "init"], check=True)
            commit = subprocess.check_output(["git", "-C", str(repo), "rev-parse", "HEAD"], text=True).strip()

            # Build a patch that BOTH edits a.py AND adds a brand-new untracked file new_test.py.
            (repo / "a.py").write_text("x = 2\n", encoding="utf-8")
            (repo / "new_test.py").write_text("def test_ok(): pass\n", encoding="utf-8")
            subprocess.run(["git", "-C", str(repo), "add", "-N", "new_test.py"], check=True)
            patch_bytes = subprocess.check_output(["git", "-C", str(repo), "diff", "--binary", "HEAD"])
            patch_sha = hashlib.sha256(patch_bytes).hexdigest()
            subprocess.run(["git", "-C", str(repo), "reset", "--hard", "-q", "HEAD"], check=True)
            (repo / "new_test.py").unlink(missing_ok=True)

            exp = root / "exp"
            exp.mkdir()
            (exp / "candidate.patch").write_bytes(patch_bytes)
            plan = {
                "operator_id": "mm_allreduce",
                "candidate_patch": {"file": "candidate.patch", "sha256": patch_sha},
                "context": {"engine_commit": commit, "host_commit": commit},
            }
            fake_baseline = {"development": "other", "reference": commit, "repository": str(repo)}
            ws_cfg = dict(lab.NODE_CFG, workspaces_dir=str(root / "workspaces"), va_base=str(repo))
            with (
                mock.patch.object(lab, "ENGINE", repo),
                mock.patch.object(lab, "HOST", repo),
                mock.patch.object(lab, "NODE_CFG", ws_cfg),
                mock.patch.object(lab.catalog, "read", return_value=fake_baseline),
            ):
                with runner._prepare_patched_checkout(exp, plan) as ws_engine:
                    self.assertTrue((ws_engine / "new_test.py").is_file())
                    self.assertEqual((ws_engine / "a.py").read_text(encoding="utf-8"), "x = 2\n")
                # Temp workspace must be cleaned after exit.
                self.assertEqual(list((root / "workspaces").glob("oplab-patch-*")), [])

                # Bad patch must also clean up the temp workspace.
                (exp / "candidate.patch").write_bytes(b"not a valid patch\n")
                plan_bad = dict(plan, candidate_patch={"file": "candidate.patch", "sha256": hashlib.sha256(b"not a valid patch\n").hexdigest()})
                with self.assertRaises((subprocess.CalledProcessError, ValueError)):
                    with runner._prepare_patched_checkout(exp, plan_bad):
                        pass
                self.assertEqual(list((root / "workspaces").glob("oplab-patch-*")), [])

    def test_pr125_r2_p1_gdn_worker_guard_rejects_fp16_dim64_and_flag(self):
        from tools.operator_lab.workers import gdn_preprocess_worker as gw

        class _Tensor:
            def stride(self, dim):
                return 1

        t = _Tensor()
        supported = lambda kh, vh: kh == 8 and vh == 16
        ok_wl = {"op_rows": 32, "key_heads": 8, "value_heads": 16, "head_dim": 128, "dtype": "bfloat16", "in_native_guard": True}
        self.assertTrue(gw.check_gdn_native_guard(ok_wl, t, t, t, supported_fn=supported))
        self.assertFalse(gw.check_gdn_native_guard(dict(ok_wl, dtype="float16"), t, t, t, supported_fn=supported))
        self.assertFalse(gw.check_gdn_native_guard(dict(ok_wl, head_dim=64), t, t, t, supported_fn=supported))
        self.assertFalse(gw.check_gdn_native_guard(dict(ok_wl, in_native_guard=False), t, t, t, supported_fn=supported))

        class _FakeTorch:
            bfloat16 = "BF16"
            float16 = "FP16"
            float32 = "FP32"
        self.assertEqual(gw.resolve_torch_dtype(_FakeTorch, "float16"), ("FP16", "float16"))
        with self.assertRaises(ValueError):
            gw.resolve_torch_dtype(_FakeTorch, "int8")

    def test_pr125_r2_p2_gdn_default_variants_binds_patch_sha(self):
        from tools.operator_lab.adapters.gdn_decode_preprocess import GdnDecodePreprocessAdapter

        ad = GdnDecodePreprocessAdapter()
        ctx = {"engine_commit": "432430529560260f942b880c609c590fe2ba7752"}
        v_none = ad.default_variants(ctx, patch_sha256=None)[1]
        v_a = ad.default_variants(ctx, patch_sha256="a" * 64)[1]
        v_b = ad.default_variants(ctx, patch_sha256="b" * 64)[1]
        self.assertEqual(len({v_none["variant_id"], v_a["variant_id"], v_b["variant_id"]}), 3)
        self.assertEqual(v_a["patch_sha256"], "a" * 64)
        self.assertEqual(v_b["patch_sha256"], "b" * 64)

    def test_pr125_r2_p2_non_fixture_heldout_requires_selection_and_discovery_binding(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            p = _make_profile(root, "d4", batch=32, op_rows=32)
            exp = root / "exp"
            service.build_experiment(op="gdn_decode_preprocess", profiles=[p], out_root=exp, allow_derived_layout=True)
            fake = root / "fake_worker.py"
            fake.write_text(_FAKE_WORKER_SRC, encoding="utf-8")
            runner.run_batch(exp, devices="0,1", stage="discovery", execute=True, worker_override=fake, env_override={}, acquire_lock=False, use_env_wrapper=False)
            service.fit_experiment(exp)
            r2 = runner.run_batch(exp, devices="0,1", stage="heldout", execute=True, worker_override=fake, env_override={}, acquire_lock=False, use_env_wrapper=False)
            bdir = Path(r2["batch_dir"])

            # Strip selection_sha256 & tamper discovery_digest on non-fixture heldout manifest + batch_plan.
            mp = bdir / "manifest.json"
            m = artifacts.load_json(mp)
            m["batch"].pop("selection_sha256", None)
            m["batch"]["discovery_digest"] = "deadbeef"
            artifacts.save_json(mp, m)
            bpp = bdir / "batch_plan.json"
            bp = artifacts.load_json(bpp)
            bp.pop("selection_sha256", None)
            bp["discovery_digest"] = "deadbeef"
            artifacts.save_json(bpp, bp)
            m["files"]["batch_plan.json"] = __import__("rsi_lab.core.evidence", fromlist=["digest"]).digest(bpp)
            artifacts.save_json(mp, m)

            with self.assertRaisesRegex(ValueError, "selection_sha256|discovery_digest"):
                service.fit_experiment(exp)

    def test_pr125_r2_p2_empty_sample_batch_stays_in_attempts_and_allows_retry(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            p = _make_profile(root, "d4", batch=32, op_rows=32)
            exp = root / "exp"
            service.build_experiment(op="gdn_decode_preprocess", profiles=[p], out_root=exp, allow_derived_layout=True)

            empty_w = root / "empty_worker.py"
            empty_w.write_text(
                "import sys; from pathlib import Path\n"
                "f, r = Path(sys.argv[1]), int(sys.argv[2])\n"
                "(f / 'samples' / f'rank-{r}.jsonl').write_text('', encoding='utf-8')\n",
                encoding="utf-8",
            )
            with self.assertRaisesRegex(ValueError, "为空|缺少"):
                runner.run_batch(exp, devices="0,1", stage="discovery", execute=True, worker_override=empty_w, env_override={}, acquire_lock=False, use_env_wrapper=False)
            self.assertFalse((exp / "batches").exists())
            self.assertTrue((exp / "attempts").is_dir())

            # Retry with valid worker must succeed cleanly.
            fake = root / "fake_worker.py"
            fake.write_text(_FAKE_WORKER_SRC, encoding="utf-8")
            r1 = runner.run_batch(exp, devices="0,1", stage="discovery", execute=True, worker_override=fake, env_override={}, acquire_lock=False, use_env_wrapper=False)
            self.assertEqual(r1["status"], "completed")


if __name__ == "__main__":
    unittest.main()
