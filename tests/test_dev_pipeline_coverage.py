"""Exercise real plan/screen routing with local TP2 archives and CPU workers."""

import csv
import shutil
import unittest
from pathlib import Path
from unittest.mock import patch

import lab
import node
import profile_reuse
from evidence import digest, evidence_files
from tests import test_dev_pipeline as dev
from tests.test_operator_lab_gdn import _bind
from tests.test_operator_lab_gdn_graph import _graph_profile
from tests.test_operator_lab_s2 import _FAKE_WORKER_SRC, _make_profile, _write_csv
from tools import pipeline, profile_matrix, quick_graphs
from tools.operator_lab import artifacts, replay_inputs, runner, service

GRAPH = dict(
    cudagraph_mode="FULL_AND_PIECEWISE",
    cudagraph_capture_sizes=quick_graphs.DEFAULT,
    max_cudagraph_capture_size=512,
)


def _capture(
    root: Path, name: str, source: dict, batch: int, prompt: int, rows: int, *, mm_only=False
) -> Path:
    """Expand the one-step operator fixture to the actual fixed 32-step Decode window."""
    path = _make_profile(root, name, batch=batch, op_rows=rows)
    plan = dict(source, batch=batch, input_len=prompt, profile_rounds=1)
    artifacts.save_json(path / "plan.json", plan)
    artifacts.save_json(path / "profile.graph.json", GRAPH)
    aligned = lab.read(path / "alignment.json")
    pair = aligned["pairs"][0]
    pairs = []
    for i in range(32):
        step = f"step-{i + 1}"
        ranks = {}
        for rank, record in pair["ranks"].items():
            anchor = dict(
                record["anchor"],
                logical_step=step,
                kv_lengths=[prompt + i] * batch,
                prompt_lengths=[prompt] * batch,
            )
            ranks[rank] = dict(step=str(i + 1), anchor=anchor)
        pairs.append(dict(pair, ranks=ranks, logical_step=step))
    artifacts.save_json(path / "alignment.json", dict(aligned, matched_steps=32, pairs=pairs))
    for csv_path in path.rglob("kernel_details.csv"):
        with csv_path.open(encoding="utf-8-sig", newline="") as stream:
            kernels = [
                r
                for r in csv.DictReader(stream)
                if (r["Type"] in ("MatMulV2", "hcom_allReduce_")) == mm_only
            ]
        _write_csv(
            csv_path, [dict(row, **{"Step Id": str(i + 1)}) for i in range(32) for row in kernels]
        )
    files = evidence_files(path)
    files.pop("inputs.json")
    artifacts.save_json(path / "inputs.json", files)
    return path


class PipelineCoverage(unittest.TestCase):
    def setUp(self):
        self.enterContext(patch.object(dev, "GRAPH", GRAPH))
        self.dev = dev.Pipeline()
        self.addCleanup(self.dev.doCleanups)
        self.dev.setUp()
        self.root = self.dev.root
        self.dev.snapshot = self._snapshot
        self.enterContext(patch.object(lab, "snapshot", self._snapshot))
        self.run = self.dev.create(
            "source",
            target="gdn",
            flag="qwen35_gdn_decode_preprocess",
            batch=32,
            node=dict(node_id="node", hardware_tag="Ascend910B2"),
            profile_runtime=profile_reuse.runtime_settings(self.dev.cfg),
        )
        self.plan = lab.read(self.run / "plan.json")
        self.archive = self.root / ".operator-lab" / "observations"

    def _snapshot(self, plan, engine=None, host=None):
        snapshot = dev.Pipeline.snapshot(self.dev, plan, engine, host)
        runtime = dict(
            node=dict(node_id="node", hardware_tag="Ascend910B2"),
            logical_to_physical={"0": "5", "1": "6"},
            versions={"torch": "x"},
            extensions={"native": "sha"},
            pin={},
        )
        return dict(
            snapshot,
            runtime=runtime,
            registry="reg",
            model_files={"config": "sha"},
            weights_stat={"weights": [20, 11]},
            runner="worker",
            launcher="sh",
            code={"step_worker.py": "step", "worker.py": "worker", "alignment.py": "align"},
        )

    def _trial_environment(self):
        runtime = self.plan["environment"]["runtime"]
        return dict(
            **runtime["node"],
            devices=["5", "6"],
            versions=runtime["versions"],
            extensions=runtime["extensions"],
            runtime=self.plan["profile_runtime"],
            f_sha256="a" * 64,
        )

    def _run(self, *, stage="discovery", environment=None):
        with patch.object(
            runner,
            "_bind_environment",
            return_value={"trial_environment": environment or self._trial_environment()},
        ):
            runner.run_batch(
                self.archive,
                stage=stage,
                execute=True,
                worker_override=self.root / "fake.py",
                env_override={},
                acquire_lock=False,
                use_env_wrapper=False,
            )
        service.fit_experiment(self.archive)

    def _build(self, *, environment=None):
        # D2 has 8 requests but 16 measured rows. D3 is a measured counterexample.
        profiles = []
        for key, rows in (("D1", 1), ("D2", 16), ("D3", 24), ("D4", 32), ("D5", 128), ("D6", 200)):
            batch, prompt = profile_matrix.FIXED[key]
            profiles.append(_capture(self.root, f"capture-{rows}", self.plan, batch, prompt, rows))
        profiles.append(_capture(self.root, "off-grid", self.plan, 31, 1024, 64))
        service.build_experiment(
            op="gdn_decode_preprocess",
            profiles=[*profiles, profiles[1]],
            out_root=self.archive,
            allow_derived_layout=True,
        )
        worker = self.root / "fake.py"
        worker.write_text(
            _FAKE_WORKER_SRC.replace(
                'for arm, val in (("baseline", 20.0), ("candidate", 12.0)):',
                """ref = {1: 5, 16: 10, 24: 15, 32: 20, 128: 40, 200: 100}.get(wl["op_rows"], 10)
                gain = 1.5 if wl["op_rows"] == 24 else 0.6
                for arm, val in (("baseline", ref), ("candidate", ref * gain)):""",
            )
        )
        self._run(environment=environment)
        return {
            w["op_rows"]: w["case_id"]
            for w in artifacts.load_jsonl(self.archive / "workloads.jsonl")
        }

    def _cli(self, stage, *args):
        with patch.object(lab, "_print_json") as output:
            lab._main(["pipeline", stage, "source", *map(str, args)])
        return output.call_args.args[0]

    def _preview(self, *args):
        before = evidence_files(self.root)
        with patch.object(
            node, "acquire_devices", side_effect=AssertionError("preview acquired devices")
        ):
            result = self._cli("plan", *args)
        self.assertEqual(evidence_files(self.root), before)
        self.assertEqual(result["budget"]["quick_starts"], 2)
        return result["candidates"][0]

    def test_without_archive_d4_keeps_keyword_controls(self):
        entry = self._preview()
        self.assertEqual([w["case"] for w in entry["workloads"]], ["source", "D1", "D2"])
        self.assertEqual(entry["selection_source"], "keyword_fallback")
        self.assertEqual(entry["follow_up"], ["M1", "M2"])
        self.assertFalse(self.dev.calls)

    def test_default_cli_d4_selects_measured_guard_boundary_and_regression(self):
        ids = self._build()
        entry = self._preview()
        self.assertEqual([w["case"] for w in entry["workloads"]], ["source", "D5", "D3"])
        self.assertEqual(entry["selection_source"], "evidence")
        self.assertEqual(entry["covered_cases"], sorted([ids[32], ids[128], ids[24]]))
        self.assertEqual(entry["uncovered_cases"], sorted([ids[1], ids[16], ids[64], ids[200]]))
        self.assertEqual(entry["covered_baseline_us"], 2400)
        self.assertIn("guard_boundary", entry["workloads"][1]["priority_tags"])
        self.assertIn("counterexample", entry["workloads"][2]["priority_tags"])
        self.assertEqual(entry["workloads"][2]["new_cases"], [ids[24]])
        self.assertIn("D6", entry["skipped"])
        self.assertFalse(self.dev.calls)

    def test_named_evidence_dedup_explicit_order_limits_and_invalid_cases(self):
        ids = self._build()
        duplicate = self.root / "duplicate"
        shutil.copytree(self.archive, duplicate)
        args = ("--evidence-root", self.archive, "--evidence-root", duplicate)
        entry = self._preview(*args, "--cases", "D2", "D4", "D1")
        self.assertEqual([w["case"] for w in entry["workloads"]], ["source", "D2", "D1"])
        self.assertEqual(entry["selection_source"], "explicit")
        self.assertEqual(entry["covered_baseline_us"], 1120)
        self.assertEqual(entry["workloads"][1]["new_cases"], [ids[16]])
        self.assertEqual(len(entry["evidence_summary"]["sources"]), 1)
        self.assertEqual(
            entry["covered_cases"], self._preview("--cases", "D1", "D2")["covered_cases"]
        )
        limited = self._preview(*args, "--limit", 1)
        self.assertEqual(limited["covered_cases"], [ids[32]])
        self.assertEqual(limited["covered_baseline_us"], 640)
        for cases in (("D3", "D3"), ("P1",), ("M1",), ("M2",)):
            with self.subTest(cases=cases), self.assertRaises(ValueError):
                self._cli("plan", *args, "--cases", *cases)

    def test_pinned_screen_matches_preview_late_discovery_and_archive_only_replay(self):
        args = ("--skip-replay", "--limit", "2")
        old = self._cli("plan", *args)
        self._build()
        with self.assertRaisesRegex(ValueError, "选点"):
            self._cli("screen", *args, "--expect-selection-sha256", old["selection_sha256"])
        self.assertFalse(self.dev.calls)
        self.assertFalse((self.root / ".pipeline").exists())
        plan = self._cli("plan", *args)
        result = self._cli("screen", *args, "--expect-selection-sha256", plan["selection_sha256"])
        self.assertEqual(result["selection_sha256"], plan["selection_sha256"])
        self.assertEqual(result["workloads"], plan["workloads"])
        self.assertEqual(
            result["candidates"][0]["evidence_summary"], plan["candidates"][0]["evidence_summary"]
        )
        self.assertEqual(
            [r["selected_as"] for r in result["candidates"][0]["cases"]], ["source", "D5"]
        )
        self.assertEqual([arm for arm, *_ in self.dev.calls], ["R0", pipeline.B1])
        shutil.rmtree(self.archive)
        shutil.rmtree(self.root / "capture-128")
        trial = self.root / ".pipeline" / result["trial"]
        self.assertEqual(pipeline.recompute(trial), result)
        report = self._cli("report", "--trial", result["trial"])
        self.assertEqual(report["selection_sha256"], result["selection_sha256"])
        batch = lab.read(trial / "pipeline.json")
        stripped = dict(batch)
        for key in ("selection_sha256", "selection_scripts"):
            del stripped[key]
        artifacts.save_json(trial / "pipeline.json", stripped)
        with self.assertRaisesRegex(ValueError, "选点"):
            pipeline.recompute(trial)
        batch["candidates"][0]["covered_cases"].pop()
        artifacts.save_json(trial / "pipeline.json", batch)
        with self.assertRaisesRegex(ValueError, "选点"):
            pipeline.recompute(trial)

    def test_tampered_named_archive_or_raw_input_rejected_even_with_explicit_cases(self):
        self._build()
        args = ("--evidence-root", self.archive, "--cases", "D1")
        (batch,) = (self.archive / "batches").iterdir()
        csv_file = next((self.root / "capture-128").rglob("kernel_details.csv"))
        for path in (
            self.archive / "selection.json",
            self.archive / "workloads.jsonl",
            batch / "samples/rank-0.jsonl",
            csv_file,
        ):
            data = path.read_bytes()
            path.write_bytes(b"{}\n")
            with self.subTest(path=path.name), self.assertRaises(ValueError):
                self._cli("screen", *args)
            with self.subTest(automatic=path.name), self.assertRaisesRegex(ValueError, "算子证据"):
                self._cli("plan")
            path.write_bytes(data)
        self.assertFalse(self.dev.calls)
        self.assertFalse((self.root / ".pipeline").exists())
        self.assertEqual(self._preview(*args)["selection_source"], "explicit")

    def test_named_identity_conflicts_and_compact_overrides_fail_before_screen(self):
        self._build()
        args = ("--evidence-root", f"source={self.archive}")
        plan = self._cli("plan", *args, "--fast-start", "--compact-graphs")
        self.assertIn("compact_graphs", plan)
        with self.assertRaisesRegex(ValueError, "选点"):
            self._cli("screen", *args, "--expect-selection-sha256", plan["selection_sha256"])
        source = self.run / "plan.json"
        manifest = lab.read(self.run / "inputs.json")
        for changed in (
            dict(self.plan, devices="1,0"),
            dict(self.plan, phase="prefill"),
            dict(self.plan, environment=dict(self.plan["environment"], commit="other")),
            dict(self.plan, profile_runtime={"runtime_env_sha256": "other"}),
            dict(self.plan, compact_graphs=[1, 512]),
        ):
            artifacts.save_json(source, changed)
            artifacts.save_json(self.run / "inputs.json", {**manifest, "plan.json": digest(source)})
            with self.subTest(keys=changed.keys()), self.assertRaisesRegex(ValueError, "算子证据"):
                self._cli("screen", *args)
        self.assertFalse(self.dev.calls)
        self.assertFalse((self.root / ".pipeline").exists())

    def test_discovery_during_replay_only_influences_next_plan_and_legacy_report_is_stable(self):
        self._build()
        pending = self.root / "pending"
        self.archive.rename(pending)
        batch = pipeline.plan_batch(["source"])
        self.assertEqual(batch["candidates"][0]["selection_source"], "keyword_fallback")

        def publish(*_args):
            pending.rename(self.archive)
            return {"status": "skipped", "reason": "fixture"}

        with patch.object(pipeline, "run_replay", side_effect=publish):
            folder = pipeline.screen(batch)
        result = pipeline.report("source", folder.name)
        self.assertEqual(result["selection_sha256"], batch["selection_sha256"])
        self.assertEqual(result["candidates"][0]["selection_source"], "keyword_fallback")
        self.assertEqual(self._preview()["selection_source"], "evidence")
        # Simulate a pre-coverage trial. Do not synthesize new fields on read.
        frozen = lab.read(folder / "pipeline.json")
        for key in ("selection_sha256", "selection_scripts"):
            del frozen[key]
        for key in ("selection_reason", "skipped_evidence"):
            del frozen["candidates"][0][key]
        artifacts.save_json(folder / "pipeline.json", frozen)
        old = pipeline.recompute(folder)
        self.assertNotIn("selection_sha256", old)
        self.assertNotIn("selection_source", old["candidates"][0])
        self.assertEqual(old["workloads"], result["workloads"])

    def test_completed_heldout_policy_requires_audited_evidence_and_keeps_unknown_graph(self):
        self._build()
        self._run(stage="heldout")
        summary = self._preview("--evidence-root", self.archive)["evidence_summary"]
        self.assertTrue(summary["sources"][0]["policy_sha256"])
        self.assertTrue(summary["gaps"])
        for entries in summary["scenarios"].values():
            self.assertNotIn("shared_graph_conflict", entries[0]["priority_tags"])
        selection = self.archive / "selection.json"
        content = selection.read_bytes()
        selection.unlink()
        with self.assertRaisesRegex(ValueError, "算子证据"):
            self._cli("plan")
        selection.write_bytes(content)
        (self.archive / "policy.json").write_text("{}")
        with self.assertRaisesRegex(ValueError, "算子证据"):
            self._cli("plan", "--evidence-root", self.archive)

    def test_auto_capacity_skip_keeps_uncovered_case_and_explicit_rejects(self):
        self.plan["engine"]["max_num_seqs"] = 128
        artifacts.save_json(self.run / "plan.json", self.plan)
        manifest = lab.read(self.run / "inputs.json")
        manifest["plan.json"] = digest(self.run / "plan.json")
        artifacts.save_json(self.run / "inputs.json", manifest)
        ids = self._build()
        preview = self._preview("--limit", 7)
        self.assertIn("D6", preview["skipped"])
        self.assertIn(ids[200], preview["uncovered_cases"])
        with self.assertRaisesRegex(ValueError, "超出"):
            self._cli("plan", "--cases", "D6")

    def test_automatic_other_environment_skipped_while_named_source_rejected(self):
        self._build()
        source = self.run / "plan.json"
        artifacts.save_json(source, dict(self.plan, devices="1,0"))
        manifest = lab.read(self.run / "inputs.json")
        artifacts.save_json(self.run / "inputs.json", {**manifest, "plan.json": digest(source)})
        fallback = self._preview()
        self.assertEqual(fallback["selection_source"], "keyword_fallback")
        self.assertTrue(fallback["skipped_evidence"])
        with self.assertRaisesRegex(ValueError, "算子证据"):
            self._cli("plan", "--evidence-root", self.archive)

    def test_legacy_demo_without_worker_plan_is_skipped(self):
        service.create_demo(self.archive)
        service.fit_experiment(self.archive)
        preview = self._preview()
        self.assertEqual(preview["selection_source"], "keyword_fallback")
        self.assertIn("夹具", str(preview["skipped_evidence"]))

    def test_auto_rejects_drift_in_frozen_identity_before_testing_compatibility(self):
        self._build()
        path = self.archive / "plan.json"
        original = lab.read(path)
        changes = dict(devices="1,0", context_id="broken", operator_id="other", fixture_only=True)
        for field, value in changes.items():
            artifacts.save_json(path, {**original, field: value})
            with self.subTest(field=field), self.assertRaisesRegex(ValueError, "算子证据"):
                self._cli("plan")
        artifacts.save_json(path, original)
        self.assertEqual(self._preview()["selection_source"], "evidence")

    def test_mm_cpu_cost_without_device_binding_cannot_change_quick_selection(self):
        artifacts.save_json(
            self.run / "diagnosis.json",
            dict(target="vllm_ascend/ops/linear.py", method="mm-allreduce"),
        )
        artifacts.save_json(
            self.run / "change.json", dict(flag="qwen35_mm_allreduce_fused", action="new")
        )
        before = self._preview()
        profile = _capture(
            self.root, "mm", self.plan, *profile_matrix.FIXED["D4"], 32, mm_only=True
        )
        patch_file = self.root / "mm.patch"
        patch_file.write_text("diff --git a/x b/x\n")
        service.build_experiment(
            op="mm_allreduce",
            profiles=[profile],
            out_root=self.archive,
            allow_derived_layout=True,
            patch_path=patch_file,
        )
        worker = self.root / "fake.py"
        worker.write_text(_FAKE_WORKER_SRC)
        runner.run_batch(
            self.archive,
            stage="discovery",
            execute=True,
            worker_override=worker,
            env_override={},
            acquire_lock=False,
            use_env_wrapper=False,
        )
        service.fit_experiment(self.archive)
        (batch,) = (self.archive / "batches").iterdir()
        self.assertNotIn("trial_environment", lab.read(batch / "cost.json"))
        after = self._preview()
        with self.subTest(automatic=True):
            self.assertEqual(after["selection_source"], "keyword_fallback")
            self.assertEqual(after["workloads"], before["workloads"])
            self.assertIsNone(after["evidence_summary"])
            self.assertEqual(after.get("covered_baseline_us", 0), 0)
            self.assertIn("双卡环境绑定", str(after["skipped_evidence"]))
        with self.subTest(named=True), self.assertRaisesRegex(ValueError, "双卡环境绑定"):
            self._cli("plan", "--evidence-root", self.archive)

    def test_explicit_cpu_worker_is_not_a_device_observation(self):
        self._build(environment={"backend": "cpu_test_worker"})
        with self.assertRaisesRegex(ValueError, "算子证据"):
            self._cli("plan", "--evidence-root", self.archive)

    def test_probe_child_cannot_be_used_as_a_parent(self):
        self._build()
        child = self.archive / "probes" / "round-0001"
        child.mkdir(parents=True)
        artifacts.save_json(child / "plan.json", {"probe": {"parent_sha256": "bad"}})
        with self.assertRaisesRegex(ValueError, "算子证据"):
            self._cli("plan", "--evidence-root", self.archive)

    def test_graph_v2_observed_parent_receipt_and_off_grid_gap(self):
        # A valid but non-matrix measured shape remains a visible gap in keyword fallback.
        path = _graph_profile(self.root, "v2", 3)
        plan = lab.read(path / "plan.json")
        runtime = self.plan["environment"]["runtime"] | plan["environment"]["runtime"]
        environment = self.plan["environment"] | plan["environment"] | {"runtime": runtime}
        engine = self.plan["engine"] | plan["engine"]
        plan.update(
            environment=environment,
            engine=engine,
            node=self.plan["node"],
            profile_runtime=self.plan["profile_runtime"],
        )
        _bind(path, "plan.json", plan)
        self.plan.update(environment=environment, engine=engine, baseline=plan["baseline"])
        _bind(self.run, "plan.json", self.plan)
        preview = self.root / "preview"
        for filename in ("diagnosis.json", "change.json"):
            shutil.copyfile(self.run / filename, path / filename)
        candidate = (plan, {}, b"", {"inputs.json": digest(path / "inputs.json")})
        with (
            patch.object(lab, "checked_candidate", return_value=candidate),
            patch.object(lab, "_print_json"),
        ):
            lab._main(["pipeline", "replay", path.name, "--out", str(preview)])
        bound, _ = replay_inputs.load_batch_inputs(preview)
        self.assertEqual(bound["pipeline_binding"]["run"], path.name)
        service.build_experiment(op="gdn_decode_preprocess", profiles=[path], out_root=self.archive)
        self.assertEqual(lab.read(self.archive / "plan.json")["source_kind"], "observed")
        (self.root / "fake.py").write_text(_FAKE_WORKER_SRC)
        self._run()
        result = self._preview("--evidence-root", self.archive)
        self.assertEqual(result["selection_source"], "keyword_fallback")
        self.assertEqual(len(result["uncovered_cases"]), 1)
        (self.archive / "build_report.json").write_text("{}")
        with self.assertRaisesRegex(ValueError, "算子证据"):
            self._cli("plan")
