"""RMSNorm trial. Exercise both legacy replay and the opt-in multi-step path."""

from __future__ import annotations

import copy
import csv
import io
import json
import os
import sys
import tempfile
import unittest
from contextlib import nullcontext, redirect_stdout
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, Mock, patch

import lab
from evidence import digest
from hub_records import canonical_sha256
from tests.test_operator_lab_s4_s6 import _make_subgraph_profile, _write_csv
from tools import subgraph_replay
from tools.operator_lab import __main__ as cli
from tools.operator_lab import artifacts, registry, runner, service
from tools.operator_lab.compat.legacy import recompute_legacy_subgraph
from tools.operator_lab.workers import rmsnorm_worker


def _profile(root: Path) -> tuple[Path, dict]:
    prof, engine = _make_subgraph_profile(
        root, "capture", phase="decode", batch=4, lengths=[1] * 4, kv_lengths=[1024] * 4
    )
    config = root / "config.json"
    config.write_text("{}")
    ext = root / "vllm_ascend/vllm_ascend_C.so"
    ext.parent.mkdir()
    ext.touch()
    plan = lab.read(prof / "plan.json")
    plan["decode_steps"] = 2
    plan["engine"]["model"] = engine["model"] = str(root)
    plan["environment"]["model_files"]["config.json"] = digest(config)
    plan["environment"]["runtime"]["extensions"][ext.name] = digest(ext)
    artifacts.save_json(prof / "plan.json", plan)

    aligned = lab.read(prof / "alignment.json")
    second = copy.deepcopy(aligned["pairs"][0])
    second["logical_step"] = "step-2"
    for rank, record in second["ranks"].items():
        record["step"] = "2" if rank == "0" else "3"
        record["anchor"].update(logical_step="step-2", kv_lengths=[1025] * 4)
        path = next(prof.rglob(f"*tp{rank}_*/**/kernel_details.csv"))
        with path.open(encoding="utf-8-sig") as stream:
            rows = list(csv.DictReader(stream))
        for row in rows:
            if row["Type"] == "AddRmsNormBias":
                row["Output Formats"] = "ND;ND;ND"
        _write_csv(path, rows + [dict(row, **{"Step Id": record["step"]}) for row in rows])
    aligned["pairs"].append(second)
    aligned["matched_steps"] = 2
    artifacts.save_json(prof / "alignment.json", aligned)
    _rebind(prof)
    return prof, engine


def _rebind(prof: Path) -> None:
    paths = lab.read(prof / "inputs.json")
    artifacts.save_json(prof / "inputs.json", {key: digest(prof / key) for key in paths})


class RmsNormTrialTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.prof, self.engine = _profile(self.root)
        self.enterContext(patch.object(lab, "engine_config", return_value=self.engine))
        self.enterContext(patch.object(lab.catalog, "switches", return_value={}))
        self.candidate = self.root / "trusted.py"
        self.candidate.write_text("raise AssertionError('imported outside --execute')\n")
        self.out = self.root / "trial"

    def _build(self):
        return service.build_experiment(
            op="rmsnorm",
            profiles=[self.prof],
            out_root=self.out,
            step="all",
            candidate_path=self.candidate,
            use_graph=False,
        )

    def test_legacy_single_step_preview_and_archives_remain_replay_only(self):
        service.build_experiment(op="rmsnorm", profiles=[self.prof], out_root=self.out)
        self.assertIs(service.run_experiment(self.out)["replay_only"], True)
        self.assertEqual(service.fit_experiment(self.out)["status"], "replay_only")
        with redirect_stdout(io.StringIO()) as stdout:
            subgraph_replay.main([str(self.prof), "--op", "rmsnorm", "--step", "2"])
        self.assertEqual(json.loads(stdout.getvalue())["logical_step"], "step-2")
        archive = lab.read(
            Path(__file__).parent / "fixtures/operator_lab/legacy_subgraph_replay.json"
        )
        result = recompute_legacy_subgraph(archive["plan"], archive["reports"])
        self.assertEqual(result["results"][0]["reference_us"], 10)

    def test_aligned_steps_keep_real_shapes_and_mark_missing_strides_and_values(self):
        built = self._build()
        self.assertIs(built["replay_only"], False)
        workloads = artifacts.load_jsonl(self.out / "workloads.jsonl")
        self.assertEqual(len(workloads), 2)
        for i, case in enumerate(workloads, 1):
            self.assertEqual(case["occurrences"][0]["logical_step"], f"step-{i}")
            self.assertEqual((case["op_rows"], case["logical_tokens"], case["weight"]), (4, 4, 80))
            self.assertEqual(case["field_origins"]["op_rows"], "observed")
            self.assertEqual(case["field_origins"]["stride"], "unknown")
            self.assertEqual(case["field_origins"]["activations"], "synthetic")
            self.assertEqual(case["route_key"]["runtime_mode"], "UNKNOWN")
        self.assertEqual(workloads[0]["route_key_id"], workloads[1]["route_key_id"])
        self.assertNotEqual(workloads[0]["case_id"], workloads[1]["case_id"])

    def test_cli_preview_never_imports_candidate_or_locks_devices(self):
        args = [
            "build",
            "--op",
            "rmsnorm",
            "--profile",
            str(self.prof),
            "--step",
            "all",
            "--candidate",
            str(self.candidate),
            "--no-graph",
            "--out",
            str(self.out),
        ]
        with patch.object(lab.node, "acquire_devices", side_effect=AssertionError):
            with redirect_stdout(io.StringIO()):
                self.assertEqual(cli.main(args), 0)
            with redirect_stdout(io.StringIO()) as output:
                self.assertEqual(cli.main(["run", str(self.out)]), 0)
            self.assertIs(json.loads(output.getvalue())["will_execute"], False)
            self.assertFalse((self.out / "attempts").exists())

    def _edit_later_step(self, rank, changes):
        path = next(self.prof.rglob(f"*tp{rank}_*/**/kernel_details.csv"))
        with path.open(encoding="utf-8-sig") as stream:
            rows = list(csv.DictReader(stream))
        target = [r for r in rows if r["Type"] == "AddRmsNormBias" and r["Step Id"] != "1"]
        if changes is None:
            rows.remove(target[0])
        else:
            for row in target:
                row.update(changes)
        _write_csv(path, rows)
        _rebind(self.prof)

    def test_rejects_wrong_dtype_stride_and_padded_rows_even_after_first_step(self):
        for changes in (
            {"Input Data Types": "FLOAT;DT_BF16;DT_BF16;DT_UNDEFINED"},
            {"Input Strides": "2048,1;4096,1;1;"},
            {"Output Data Types": "DT_BF16;DT_BF16;DT_BF16"},
            {"Input Shapes": "8,2048;8,2048;2048;", "Output Shapes": "8,2048;8,1;8,2048"},
        ):
            with self.subTest(changes=changes):
                with tempfile.TemporaryDirectory() as tmp:
                    self.prof, self.engine = _profile(Path(tmp))
                    with patch.object(lab, "engine_config", return_value=self.engine):
                        for rank in (0, 1):
                            self._edit_later_step(rank, changes)
                        with self.assertRaises(ValueError):
                            self._build()
                self.assertFalse((self.out / "plan.json").exists())

    def test_observed_stride_requires_agreement_between_ranks(self):
        fields = {"Input Strides": "2048,1;2048,1;1;"}
        self._edit_later_step(1, fields)
        with self.assertRaisesRegex(ValueError, "双卡"):
            self._build()
        self._edit_later_step(0, fields)
        self._build()
        wl = artifacts.load_jsonl(self.out / "workloads.jsonl")[1]
        self.assertEqual(wl["field_origins"]["stride"], "observed")
        self.assertEqual(wl["field_origins"]["activations"], "synthetic")

    def test_single_incomplete_step_rejects_whole_capture(self):
        self._edit_later_step(1, None)
        with self.assertRaisesRegex(ValueError, "调用数"):
            self._build()

    def test_candidate_change_or_original_loss_blocks_before_lock(self):
        self._build()
        with patch.object(lab.node, "acquire_devices", side_effect=AssertionError):
            with self.assertRaisesRegex(ValueError, "candidate"):
                service.run_experiment(self.out, execute=True)
            self.candidate.write_text("# different\n")
            with self.assertRaisesRegex(ValueError, "摘要"):
                service.run_experiment(self.out, execute=True, candidate_path=self.candidate)
            next(self.prof.rglob("kernel_details.csv")).unlink()
            with self.assertRaisesRegex(ValueError, "已变化"):
                service.run_experiment(self.out)
        self.assertFalse((self.out / "attempts").exists())

    def test_paired_capability_limited_to_decode_and_explicit_candidate(self):
        for op, phase in (("rmsnorm", "prefill"), ("rope", "decode"), ("gdn", "decode")):
            result = registry.resolve(
                dict(operator_id=op, phase=phase, required_capabilities=["paired_eager"])
            )
            self.assertEqual(result.status, "unsupported")
        result = registry.resolve(
            dict(operator_id="rmsnorm", phase="decode", required_capabilities=["paired_eager"])
        )
        self.assertEqual(result.backend, "tp2_independent")
        self.assertNotIn("dispatch", result.capabilities)
        for overrides in (
            {"candidate_path": None},
            {"use_graph": True},
            {"repeats": 2},
            {"rounds": 3},
        ):
            options = dict(
                op="rmsnorm",
                step="all",
                profiles=[self.prof],
                out_root=self.out,
                candidate_path=self.candidate,
                use_graph=False,
            )
            with self.subTest(overrides=overrides), self.assertRaises(ValueError):
                service.build_experiment(**(options | overrides))

    def _mock_hardware(self):
        clock = Clock()
        env = lab.read(self.prof / "plan.json")["environment"]

        def git(source, cmd, *_):
            if cmd == "status":
                return b""
            return env["commit" if source == self.root else "host_commit"].encode()

        def launch(folder, *, worker, **_):
            self.assertEqual(worker, Path(rmsnorm_worker.__file__).resolve())
            self.assertEqual(digest(folder / "candidate.py"), digest(self.candidate))
            for rank in (0, 1):
                rmsnorm_worker.main(folder, rank)
            return {"0": 0, "1": 0}

        self.candidate.write_text(
            "import torch_npu\ndef run(case, inputs):\n    return torch_npu.trial(inputs)\n"
        )
        self.enterContext(patch.object(lab, "ENGINE", self.root))
        self.enterContext(patch.object(lab, "git", side_effect=git))
        self.enterContext(patch.object(lab, "runtime_env", return_value={}))
        self.enterContext(patch.object(lab.node, "acquire_devices", return_value=nullcontext()))
        self.enterContext(patch.object(runner, "launch_dual_rank", side_effect=launch))
        self.enterContext(patch.object(rmsnorm_worker, "time", clock))
        self.enterContext(patch.dict(sys.modules, torch=FakeTorch(), torch_npu=clock))
        self.enterContext(patch.dict(os.environ, ASCEND_RT_VISIBLE_DEVICES="0,1"))
        self._build()
        return clock

    def _run(self, stage):
        result = service.run_experiment(
            self.out, stage=stage, execute=True, candidate_path=self.candidate
        )
        self.assertEqual(result["sample_count"], 2 * 2 * 4 * 8)
        return Path(result["batch_dir"])

    def test_two_ranks_faster_candidate_still_falls_back_and_cannot_export(self):
        clock = self._mock_hardware()
        self._run("discovery")
        self.assertEqual(service.fit_experiment(self.out)["status"], "awaiting_heldout")
        selected = lab.read(self.out / "selection.json")
        (route,) = selected["decisions"].values()
        (summary,) = route["candidate_summary"].values()
        self.assertTrue(summary["all_discovery_win"])
        self.assertEqual(route["frozen_winner"], "baseline")
        self.assertEqual(route["reason"], "unsafe_or_incomplete")
        self.assertIn("missing_class:real_activations", route["envelope_reasons"])
        calls = clock.trial_calls
        self.assertGreater(calls, 0)
        held = self._run("heldout")
        self.assertEqual(clock.trial_calls, calls)
        self.assertEqual(service.fit_experiment(self.out)["aggregate"]["hit_count"], 0)
        self.assertEqual(service.audit_experiment(self.out)["status"], "ok")
        self.assertEqual(service.fit_experiment(self.out)["status"], "fitted")
        case = route["required_cases"][0]
        self.assertEqual(service.explain_case(self.out, case)["selected_variant"], "baseline")
        with self.assertRaisesRegex(ValueError, "rmsnorm_synthetic_activations"):
            service.render_policy(self.out, mode="experiment")
        self.assertFalse((self.out / "exports").exists())
        (held / "samples/rank-1.jsonl").unlink()
        with self.assertRaises(ValueError):
            service.audit_experiment(self.out)

    def test_rebound_incomplete_numerical_evidence_and_false_success_are_rejected(self):
        self._mock_hardware()
        folder = self._run("discovery")
        name = "samples/rank-1.jsonl"
        rows = artifacts.load_jsonl(folder / name)
        for change in (
            {"max_abs_error": None},
            {"max_scaled_error": [0, 1.5, 0]},
            {"max_abs_error": [0, 0.001, 0], "max_scaled_error": [0, 0, 0]},
            {"max_abs_error": [0, 0.001, 0], "max_scaled_error": [0, 0.8, 0]},
            {"rmsnorm_runtime": {}},
            {"source_sha256": "x"},
            {"seed": 0},
            {"numerical_status": "unknown"},
        ):
            with self.subTest(change=change):
                artifacts.save_jsonl(folder / name, [rows[0] | change, *rows[1:]])
                manifest = lab.read(folder / "manifest.json")
                manifest["files"][name] = digest(folder / name)
                artifacts.save_json(folder / "manifest.json", manifest)
                with self.assertRaisesRegex(ValueError, "RMSNorm"):
                    service.fit_experiment(self.out)
        self.assertFalse((self.out / "selection.json").exists())

    def test_single_rank_error_blocks_all_routes_even_if_evidence_is_complete(self):
        self._mock_hardware()
        folder = self._run("discovery")
        name = "samples/rank-1.jsonl"
        rows = artifacts.load_jsonl(folder / name)
        row = next(r for r in rows if r["arm"] == "candidate")
        row.update(
            numerical_status="failed",
            max_abs_error=[0.0, 0.001, 0.0],
            max_scaled_error=[0.0, 50.0, 0.0],
            reference_max_abs=[0.0, 1.0, 0.0],
        )
        artifacts.save_jsonl(folder / name, rows)
        manifest = lab.read(folder / "manifest.json")
        manifest["files"][name] = digest(folder / name)
        artifacts.save_json(folder / "manifest.json", manifest)
        service.fit_experiment(self.out)
        selection = lab.read(self.out / "selection.json")
        self.assertEqual(selection["numerical_failures"], [row["case_id"]])
        self._run("heldout")
        service.fit_experiment(self.out)
        self.assertTrue(lab.read(self.out / "policy.json")["global_blocked"])
        self.assertEqual(service.audit_experiment(self.out)["status"], "ok")

    def test_post_warmup_mutation_leaves_only_a_failed_attempt(self):
        clock = self._mock_hardware()
        original = clock.trial

        def mutate_late(inputs):
            if clock.trial_calls >= 3:
                inputs["gamma"]._version += 1
            return original(inputs)

        clock.trial = mutate_late
        with self.assertRaisesRegex(ValueError, "被修改"):
            self._run("discovery")
        self.assertFalse((self.out / "batches").exists())
        (attempt,) = (self.out / "attempts").iterdir()
        self.assertEqual(lab.read(attempt / "cost.json")["status"], "failed")

    def _replace_inputs(self, plan, workloads):
        # Even a reissued receipt cannot replace the independent raw TP2 sources.
        artifacts.save_json(self.out / "plan.json", plan)
        artifacts.save_jsonl(self.out / "workloads.jsonl", workloads)
        report = lab.read(self.out / "build_report.json")
        report["rmsnorm_inputs_sha256"] = canonical_sha256({"plan": plan, "workloads": workloads})
        artifacts.save_json(self.out / "build_report.json", report)
        artifacts.write_manifest(self.out, ["plan.json", "workloads.jsonl", "build_report.json"])

    def test_reconstruct_all_steps_variants_and_constraints_before_preview_or_launch(self):
        self._mock_hardware()
        plan = lab.read(self.out / "plan.json")
        workloads = artifacts.load_jsonl(self.out / "workloads.jsonl")
        for target in ("rows", "step", "rank", "dropped", "variant", "mode", "rounds", "context"):
            changed = copy.deepcopy(plan)
            cases = copy.deepcopy(workloads)
            changes = {
                "rows": lambda: cases[0]["legacy_case"].update(rows=8),
                "step": lambda: cases[0]["occurrences"][0].update(logical_step="absent"),
                "rank": lambda: cases[0]["occurrences"][0]["rank_steps"].update({"1": "999"}),
                "dropped": lambda: cases.pop(),
                "variant": lambda: changed["variants"][1].update(variant_id="var-incorrect"),
                "mode": lambda: changed["rmsnorm"].update(mode="graph"),
                "rounds": lambda: changed["thresholds"].update(min_rounds=3),
                "context": lambda: changed["context"].update(dtype="float32"),
            }
            changes[target]()
            self._replace_inputs(changed, cases)
            for execute in (False, True):
                with (
                    self.subTest(target=target, execute=execute),
                    self.assertRaisesRegex(ValueError, "RMSNorm"),
                ):
                    service.run_experiment(self.out, execute=execute, candidate_path=self.candidate)
            self.assertFalse((self.out / "attempts").exists())

    def test_relabeling_synthetic_evidence_cannot_export(self):
        self._mock_hardware()
        self._run("discovery")
        service.fit_experiment(self.out)
        self._run("heldout")
        service.fit_experiment(self.out)
        plan = lab.read(self.out / "plan.json")
        cases = artifacts.load_jsonl(self.out / "workloads.jsonl")
        for label in ("RMSNORM", "mm_allreduce"):
            plan.update(operator_id=label, source_kind="observed")
            for case in cases:
                case.update(operator_id=label, source_kind="observed")
                case["field_origins"] = dict.fromkeys(case["field_origins"], "observed")
            self._replace_inputs(plan, cases)
            for call in (service.fit_experiment, service.audit_experiment):
                with (
                    self.subTest(label=label, call=call),
                    self.assertRaisesRegex(ValueError, "RMSNorm"),
                ):
                    call(self.out)
            with self.assertRaisesRegex(ValueError, "RMSNorm"):
                service.render_policy(self.out, mode="experiment")
            self.assertFalse((self.out / "exports").exists())

    def test_absolute_error_above_atol_can_pass_with_a_large_reference(self):
        self._mock_hardware()
        folder = self._run("discovery")
        name = "samples/rank-1.jsonl"
        rows = artifacts.load_jsonl(folder / name)
        row = next(r for r in rows if r["arm"] == "candidate")
        row.update(
            max_abs_error=[0.02, 0, 0],
            max_scaled_error=[0.625, 0, 0],
            reference_max_abs=[1, 0, 0],
        )
        artifacts.save_jsonl(folder / name, rows)
        manifest = lab.read(folder / "manifest.json")
        manifest["files"][name] = digest(folder / name)
        artifacts.save_json(folder / "manifest.json", manifest)
        self.assertEqual(service.fit_experiment(self.out)["status"], "awaiting_heldout")

    def test_cost_identity_requires_this_batch_stage_and_zero_model_starts(self):
        self._mock_hardware()
        folder = self._run("discovery")
        cost = lab.read(folder / "cost.json")
        for change in (
            {"batch_id": "other"},
            {"stage": "heldout"},
            {"model_starts": 1},
            {"rank_exit_codes": {"0": False, "1": 0}},
        ):
            artifacts.save_json(folder / "cost.json", cost | change)
            manifest = lab.read(folder / "manifest.json")
            manifest["files"]["cost.json"] = digest(folder / "cost.json")
            artifacts.save_json(folder / "manifest.json", manifest)
            with self.subTest(change=change), self.assertRaisesRegex(ValueError, "RMSNorm"):
                service.fit_experiment(self.out)

    def test_retained_residual_output_must_survive_next_call(self):
        clock = self._mock_hardware()
        original = clock.trial
        result = None

        def cached(inputs):
            nonlocal result
            if result is None:
                result = original(inputs)
            result[2]._version += 1
            return result

        clock.trial = cached
        with self.assertRaisesRegex(ValueError, "前次调用输出"):
            self._run("discovery")
        self.assertFalse((self.out / "batches").exists())

    def test_rebound_synthetic_origin_cannot_be_promoted(self):
        self._mock_hardware()
        self._run("discovery")
        workloads = artifacts.load_jsonl(self.out / "workloads.jsonl")
        workloads[0]["field_origins"]["activations"] = "observed"
        artifacts.save_jsonl(self.out / "workloads.jsonl", workloads)
        artifacts.write_manifest(self.out, ["plan.json", "workloads.jsonl"])
        with self.assertRaisesRegex(ValueError, "RMSNorm"):
            service.run_experiment(self.out, stage="heldout")


class Tensor:
    """Minimal scalar-backed tensor for standard-library contract tests."""

    def __init__(self, shape, dtype, *, ptr=None):
        self.shape = shape
        self.dtype = dtype
        self.device = "mock"
        self._version = 0
        self._ptr = ptr or id(self)
        self._stride = (1,) if len(shape) == 1 else (shape[1], 1)

    def clone(self):
        return Tensor(self.shape, self.dtype)

    def stride(self):
        return self._stride

    def untyped_storage(self):
        return SimpleNamespace(data_ptr=lambda: self._ptr)

    def float(self):
        return self

    def abs(self):
        return self

    def __sub__(self, other):
        return self

    def __mul__(self, other):
        return self

    def __radd__(self, other):
        return self

    def __truediv__(self, other):
        return self

    def max(self):
        return SimpleNamespace(item=lambda: 0.0)


class FakeTorch:
    npu = SimpleNamespace(synchronize=lambda: None)
    bfloat16 = "bfloat16"
    float32 = "float32"
    __version__ = "cpu-fixture"

    def __init__(self):
        self.npu = SimpleNamespace(
            synchronize=lambda: None,
            set_device=lambda rank: setattr(self, "rank", rank),
            current_device=lambda: self.rank,
        )

    no_grad = nullcontext

    @staticmethod
    def manual_seed(seed):
        pass

    @staticmethod
    def randn(*dims, device, dtype):
        return Tensor(dims, dtype)

    @staticmethod
    def equal(a, b):
        return a._version == b._version

    @staticmethod
    def is_tensor(t):
        return isinstance(t, Tensor)

    @staticmethod
    def isfinite(t):
        return SimpleNamespace(all=lambda: SimpleNamespace(item=lambda: True))


class Clock:
    __version__ = "cpu-fixture"

    def __init__(self):
        self.time = 0
        self.trial_calls = 0

    def perf_counter_ns(self):
        return self.time

    def npu_add_rms_norm(self, x, residual, gamma, *, epsilon):
        self.time += 100000
        return x.clone(), Tensor((x.shape[0], 1), "float32"), residual.clone()

    def trial(self, inputs):
        self.trial_calls += 1
        self.time += 50000
        x = inputs["x"]
        return x.clone(), Tensor((x.shape[0], 1), "float32"), inputs["residual"].clone()


class RmsNormContractTests(unittest.TestCase):
    def test_split_candidate_adds_before_separate_rms_and_preserves_tuple(self):
        from examples.operator_lab.rmsnorm_split import run

        x = MagicMock(spec=["__add__"])
        residual, gamma = object(), object()
        residual_sum = x.__add__.return_value
        y, rstd = object(), object()
        rms = Mock(return_value=(y, rstd))
        case = {"op": "rmsnorm", "kernel": "AddRmsNormBias"}
        inputs = {"x": x, "residual": residual, "gamma": gamma}
        with patch.dict(sys.modules, torch_npu=SimpleNamespace(npu_rms_norm=rms)):
            result = run(case, inputs)
            with self.assertRaises(ValueError):
                run(dict(case, kernel="RmsNorm"), inputs)
        x.__add__.assert_called_once_with(residual)
        rms.assert_called_once_with(residual_sum, gamma, epsilon=1e-6)
        self.assertEqual(result, (y, rstd, residual_sum))
        self.assertIs(inputs["residual"], residual)

    def test_wrong_tuple_alias_layout_and_mutated_inputs_are_rejected(self):
        data = {
            "x": Tensor((4, 2048), "bf"),
            "residual": Tensor((4, 2048), "bf"),
            "gamma": Tensor((2048,), "bf"),
        }
        clock = Clock()

        def call(fn):
            return rmsnorm_worker.checked_call(FakeTorch(), fn, {"rows": 4}, data)

        def mutate(case, inputs):
            inputs["residual"]._version += 1
            return clock.trial(inputs)

        def stride(case, inputs):
            y, rstd, residual = clock.trial(inputs)
            y._stride = (4096, 1)
            return y, rstd, residual

        def alias(case, inputs):
            y, rstd, residual = clock.trial(inputs)
            residual._ptr = y._ptr
            return y, rstd, residual

        outputs, _ = call(lambda case, inputs: clock.trial(inputs))
        self.assertEqual(len(outputs), 3)
        for bad in (
            lambda case, inputs: outputs[:2],
            lambda case, inputs: list(outputs),
            lambda case, inputs: (outputs[0], outputs[1], inputs["residual"]),
            lambda case, inputs: (outputs[0], Tensor((4, 1), "bf"), outputs[2]),
            mutate,
            stride,
            alias,
        ):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                call(bad)
        self.assertEqual(data["residual"]._version, 0)
