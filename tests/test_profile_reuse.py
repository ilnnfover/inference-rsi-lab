"""Local fixed-profile reuse with synthetic TP2 captures and no engine."""

import copy
import hashlib
import io
import json
import os
import shutil
import tempfile
import unittest
from contextlib import nullcontext, redirect_stdout
from pathlib import Path
from unittest.mock import patch

import lab
import worker
from rsi_lab.core import node
from tests.hub_fixture import private_profile_parent
from tools.matrix import matrix_report, profile_matrix
from tools.quick import quick_graphs


def graph():
    return {
        "cudagraph_mode": "FULL_AND_PIECEWISE",
        "cudagraph_capture_sizes": quick_graphs.DEFAULT,
        "max_cudagraph_capture_size": 512,
    }


class Reuse(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.enterContext(patch.object(lab, "RUNS", self.root))
        self.enterContext(patch.dict(lab.NODE_CFG, locks_dir=self.root / ".locks", node_id="n"))
        self.enterContext(patch.object(lab.catalog, "audit", return_value=[]))
        self.enterContext(patch.object(lab, "git", return_value=b""))
        self.env = {
            "source": "/clean",
            "commit": "head",
            "host_commit": "host",
            "launcher": "sh",
            "runner": "worker",
            "code": {"step_worker.py": "step", "alignment.py": "align", "worker.py": "worker"},
            "weights_stat": {"weight": [20, 11]},
            "model_files": {"config": "c"},
            "registry": "reg",
            "runtime": {
                "node": node.identity(lab.NODE_CFG),
                "logical_to_physical": {"0": "5", "1": "6"},
                "versions": {"torch": "x"},
                "pin": {},
                "extensions": {"native": "sha"},
            },
        }
        self.enterContext(patch.object(lab, "snapshot", side_effect=lambda p: copy.deepcopy(self.env)))
        self.launch = self.enterContext(patch.object(lab, "execute", side_effect=self.execute))
        self.enterContext(redirect_stdout(io.StringIO()))

    def execute(self, folder, arm, plan, **kwargs):
        self.assertEqual(set(node.inspect_locks(self.root / ".locks")), {"0", "1"})
        self.assertIn(arm, ("profile", "R0"))
        lab.save(folder / f"{arm}.graph.json", graph())
        lab.save(folder / f"{arm}.settings.json", plan["baseline"])
        lab.save(
            folder / f"{arm}.command.json",
            {
                "cmd": ["bash", "launch.sh", str(folder), arm],
                "start": "2026-12-10T00:00:00+00:00",
                "source": self.env["source"],
                "commit": self.env["commit"],
                "devices": plan["devices"],
                "source_kind": "clean",
                "exit_code": 0,
            },
        )
        name = "profile-rounds" if arm == "profile" else arm
        with (folder / f"{name}.jsonl").open("x") as out:
            for i in range(plan["profile_rounds" if arm == "profile" else "rounds"]):
                length = plan["output_len"]
                sha = hashlib.sha256(json.dumps(worker.prompts(plan, i)).encode()).hexdigest()
                row = {
                    "batch": 1,
                    "round": i,
                    "prompt_sha256": sha,
                    "elapsed_s": 1,
                    "input_tokens_per_s": plan["input_len"],
                    "output_tokens_per_s": length,
                    "requests": [{"tokens": [5] * length, "ttft_s": 0.1, "e2e_s": 0.8}],
                }
                print(json.dumps(row), file=out)
        if arm != "profile":
            return
        raw = folder / "raw"
        n = plan["input_len"]
        anchors = {}
        for i in range(plan.get("decode_steps", plan["profile_rounds"])):
            anchor = {
                "batch": 1,
                "logical_step": str(i),
                "request_hash": str(i),
                "graph": graph()["cudagraph_mode"],
                "phase": plan["phase"],
                "spec_tokens": 0,
                "prompt_lengths": [n],
            }
            if plan["phase"] == "prefill":
                anchor.update(kv_lengths=[0], prefill_chunks=[[str(i), n]], tokens=n)
            else:
                anchor.update(kv_lengths=[n + i], tokens=1, cohort_hash="fixed")
            anchors[str(i + 1)] = anchor
        for rank in ("0", "1"):
            path = raw / f"rank{rank}"
            path.mkdir(parents=True)
            shutil.copy(lab.EXAMPLE / path.name / "op_statistic.csv", path)
            lab.save(raw / f"anchors-{rank}.json", anchors)
            (path / "step_trace_time.csv").write_text(
                "Step,Stage,Computing,Communication(Not Overlapped),Free\n"
                + "".join(f"{step},10,6,2,2\n" for step in anchors)
            )

    def profile(self, name, *args):
        return lab._main(["profile", name, "--csv", "--batch", "1", *args])

    def test_r11_parent_is_part_of_capture_key(self):
        self.profile("original")
        plan = lab.read(self.root / "original/plan.json")
        key = lab.profile_reuse._capture_key
        current = dict(plan, parent={"r11": {"plugins": ["a", "b"], "enabled": True}})
        self.assertNotEqual(key(plan), key(current))
        self.assertEqual(key(copy.deepcopy(current)), key(current))
        for change in ({"enabled": False}, {"plugins": ["b", "a"]}, {"wheel_sha256": "changed"}):
            other = dict(current, parent={"r11": {**current["parent"]["r11"], **change}})
            self.assertNotEqual(key(other), key(current))

    def test_default_bound_before_profile_and_reuse(self):
        parent = private_profile_parent(self)
        self.profile("original")
        lab._main(["workspace", "select", "v1"])
        args = ["--preview", "--reuse-profile", "auto"]
        self.assertIsNone(self.profile("new", *args)[0]["profile_source"])
        self.profile("v1run")
        preview, = self.profile("new", *args)
        self.assertEqual(preview["profile_source"]["run"], "v1run")
        self.assertEqual(preview["parent"], lab.read(self.root / "v1run/plan.json")["parent"])
        self.assertEqual(lab.read(self.root / "v1run/scope.json")["local_parent"], "v1")
        node.workspace_engine("base", lab.NODE_CFG).joinpath(".git").mkdir(parents=True)
        original, = self.profile("new", *args, "--workspace", "base")
        self.assertEqual(original["profile_source"]["run"], "original")
        self.assertEqual(self.profile("new", *args)[0], preview)
        with lab.local_parent("v1"), patch.object(lab.profile_reuse, "select") as select:
            with self.assertRaisesRegex(ValueError, "其他父"):
                self.profile("bad", "--task", "same-id", "--workspace", "base", *args)
            select.assert_not_called()
        parent.parent.rename(self.root / "gone")
        with patch.object(lab.profile_reuse, "select") as select:
            for options in ([], args, ["--reuse-profile", "v1run"]):
                with self.assertRaisesRegex(ValueError, "工作区"):
                    self.profile("bad", *options)
            select.assert_not_called()
        self.assertFalse((self.root / "bad").exists())

    def test_discovery_uses_only_current_parent_and_its_hub(self):
        engine = private_profile_parent(self)
        node.workspace_engine("base", lab.NODE_CFG).joinpath(".git").mkdir(parents=True)
        self.profile("control")
        original_hub = lab.hub.HUB
        legacy = self.root / "legacy"
        legacy.mkdir()
        with patch.object(lab.analyst, "discover", return_value={}) as discover:
            lab._main(["opp", "discover", "legacy", "--no-publish"])
            discover.assert_called_once()
            discover.reset_mock()
            lab._main(["workspace", "select", "v1"])
            for command in (["opp", "discover", "legacy"], ["opp", "discover", "control"],
                            ["opp", "discover", "control", "--workspace", "base"],
                            ["analyze", "foreign", "--raw", str(lab.EXAMPLE), "--discover"],
                            ["profile", "other", "--discover", "--workspace", "base", "--reuse-profile", "auto"]):
                with self.subTest(command=command), self.assertRaisesRegex(ValueError, "父版本"):
                    lab._main(command)
            discover.assert_not_called()
            self.assertFalse((self.root / "foreign").exists())
            self.assertFalse((self.root / "other").exists())

            def check_hub(run, selected, **kwargs):
                self.assertEqual(selected, engine)
                self.assertEqual(lab.hub.HUB.parent, self.root / ".local-hubs/v1")
                return {}

            discover.side_effect = check_hub
            with patch.dict(self.env, local_parent="v1"):
                self.profile("bound")
            lab._main(["opp", "discover", "bound"])
            self.assertEqual(lab.hub.HUB, original_hub)
            (self.root / "bound/profile.json").write_text("{}")
            with self.assertRaisesRegex(ValueError, "变化"):
                lab._main(["opp", "discover", "bound"])
            discover.assert_called_once()

    def test_gdn_meta_requires_bound_pair_and_rejects_legacy_or_modified_raw(self):
        args = ["--phase", "decode", "--input-len", "8", "--decode-steps", "1"]
        self.profile("old", *args)
        args.append("--gdn-meta")
        preview = ["--preview", "--reuse-profile", "auto"]
        (info,) = self.profile("new", *args, *preview)
        self.assertEqual(info["planned_engine_starts"], 1)

        def capture(folder, arm, plan):
            self.execute(folder, arm, plan)
            self.assertIs(plan["gdn_meta"], True)
            for rank in (0, 1):
                lab.save(folder / f"raw/gdn-meta-{rank}.json", {
                    "schema_version": 1, "rank": rank, "valid_tokens": {"0": 1},
                    "replay_descriptor": "unknown", "records": [{
                        "op_rows": 1, "logical_step": None, "runtime_mode": "FULL", "uniform": True,
                        "branch": "unfused",
                        **{key: {"shape": [1, width], "stride": [width, 1], "dtype": "bfloat16"}
                           for key, width in (("mixed_qkv_non_spec", 4096), ("a", 16), ("b", 16))},
                    }],
                })

        self.launch.side_effect = capture
        self.profile("new", *args, "--reuse-profile", "auto")
        manifest = lab.read(self.root / "new/inputs.json")
        name = "raw/gdn-meta-1.json"
        self.assertEqual(manifest[name], lab.digest(self.root / "new" / name))
        (hit,) = self.profile("again", *args, *preview)
        self.assertEqual(hit["profile_source"]["run"], "new")
        (self.root / "new" / name).write_text("{}")
        (miss,) = self.profile("again", *args, *preview)
        self.assertEqual(miss["planned_engine_starts"], 1)
        self.assertEqual(self.launch.call_count, 2)

    def test_named_reuse_rebuilds_handoff_without_copying_results_or_claiming_devices(self):
        self.profile("first", "--agent", "alice")
        source = self.root / "first"
        for name in ("result.json", "manifest.json", "review.json", "R0.jsonl"):
            lab.save(source / name, {"old": True})
        (source / "diagnosis.json").write_text('{"target": "old"}')
        (source / "change.json").write_text('{"flag": "old"}')
        before = lab.evidence_files(source)
        self.env["source"] = "/other-clean-workspace"
        args = ["--agent", "bob", "--blocks", "3", "--reuse-profile", "first"]
        with patch.object(node, "acquire_devices") as lease:
            (row,) = self.profile("new", *args, "--preview")
            self.assertEqual(row["planned_engine_starts"], 0)
            self.assertFalse((self.root / "new").exists())
            self.profile("new", *args)
            lease.assert_not_called()
        self.assertEqual(self.launch.call_count, 1)
        new = self.root / "new"
        self.assertEqual(lab.evidence_files(source), before)
        self.assertEqual(lab.read(new / "profile.json")["raw"], str(source / "raw"))
        plan = lab.read(new / "plan.json")
        self.assertEqual(plan["profile_source"]["inputs_sha256"], before["inputs.json"])
        self.assertEqual(lab.report_mod.extract_profile_context(new)["profile_source"], plan["profile_source"])
        self.assertEqual(plan["node"]["agent_id"], "bob")
        self.assertEqual(plan["blocks"], 3)
        for file in ("profile.command.json", "R0.jsonl", "review.json", "manifest.json", "raw", "result.json"):
            self.assertFalse((new / file).exists())
        self.assertEqual(lab.read(new / "diagnosis.json")["target"], "")
        self.assertEqual(lab.read(new / "change.json")["flag"], "")
        with patch.object(lab.catalog, "review", return_value={}):
            lab.preflight(new)
        (source / "raw/extra").write_text("new")
        with self.assertRaisesRegex(ValueError, "证据已变化"):
            lab.proposal(new)

    def test_all_decode_hits_skip_sweep_lock_and_misses_launch_only_once(self):
        args = ["--phase", "decode", "--decode-steps", "3", "--kv-lens", "32", "128"]
        self.profile("first", *args)
        self.launch.reset_mock()
        with patch.object(node, "acquire_devices") as lease:
            self.profile("hits", *args, "--reuse-profile", "auto")
            lease.assert_not_called()
        self.launch.assert_not_called()
        mixed = [*args, "256", "--reuse-profile", "auto"]
        self.assertEqual(
            [r["planned_engine_starts"] for r in self.profile("mixed", *mixed, "--preview")], [0, 0, 1]
        )
        self.profile("mixed", *mixed)
        self.assertEqual(self.launch.call_count, 1)
        self.assertEqual(self.launch.call_args.args[0].name, "mixed-kv256")
        self.assertEqual(node.inspect_locks(self.root / ".locks"), {})
        with self.assertRaises(ValueError):
            self.profile(
                "longer",
                "--phase",
                "decode",
                "--decode-steps",
                "4",
                "--kv-lens",
                "32",
                "--reuse-profile",
                "first-kv32",
            )

    def test_private_capture_requires_matching_parent_and_switches(self):
        enabled = lab.catalog.switches("VLLM_HUST_GDN_DECODE_PREPROCESS", True)
        with patch.dict(self.env, local_parent="v1"), patch.object(lab.catalog, "switches", return_value=enabled):
            self.profile("v1-source")
            hit, = self.profile("new", "--preview", "--reuse-profile", "auto")
            self.assertEqual(hit["profile_source"]["run"], "v1-source")
        # Hold commit and registry fixed. Vary only parent selection or effective switches.
        for key, context in (("local_parent", patch.object(lab.catalog, "switches", return_value=enabled)),
                             ("baseline", patch.dict(self.env, local_parent="v1"))):
            with self.subTest(key=key), context:
                miss, = self.profile("new", "--preview", "--reuse-profile", "auto")
                self.assertIsNone(miss["profile_source"])
                self.assertIn(key, miss["skipped"]["v1-source"])
                with self.assertRaisesRegex(ValueError, key):
                    self.profile("new", "--reuse-profile", "v1-source")
        self.assertEqual(self.launch.call_count, 1)
        self.assertFalse((self.root / "new").exists())

    def test_named_reuse_fails_closed_and_default_is_fresh(self):
        self.profile("source")
        for field, value in (
            ("commit", "different"),
            ("host_commit", "new"),
            ("weights_stat", {}),
            ("runner", "new"),
            ("local_parent", "rolled"),
            ("model_files", {}),
        ):
            with self.subTest(field=field), patch.dict(self.env, {field: value}), self.assertRaises(ValueError):
                self.profile("bad", "--reuse-profile", "source")
        with (
            patch.dict(self.env["runtime"], logical_to_physical={"0": "6", "1": "5"}),
            self.assertRaises(ValueError),
        ):
            self.profile("bad", "--reuse-profile", "source")
        for extra in (["--input-len", "128"], ["--devices", "1,0"], ["--profile-rounds", "3"]):
            with self.assertRaises(ValueError):
                self.profile("bad", "--reuse-profile", "source", *extra)
        with self.assertRaises(ValueError):
            self.profile("bad", "--reuse-profile", "../source")
        self.assertFalse((self.root / "bad").exists())
        self.assertEqual(self.launch.call_count, 1)
        self.profile("independent")
        self.assertEqual(self.launch.call_count, 2)

    def test_inherited_switches_are_bound_but_overridden_paths_do_not_matter(self):
        with patch.dict(os.environ, VLLM_USE_AOT_COMPILE="1", HCCL_OP_EXPANSION_MODE="AIV"):
            self.profile("orig")
            args = ["--reuse-profile", "auto", "--preview"]
            runtime = lab.read(self.root / "orig/plan.json")["profile_runtime"]
            self.assertNotIn("AIV", json.dumps(runtime))
            with patch.dict(os.environ, ASCEND_QWEN_SOURCE="/other", VLLM_CACHE_ROOT="/other",
                            VLLM_HUST_TEST="unused"):
                row, = self.profile("new", *args)
                self.assertEqual(row["profile_source"]["run"], "orig")
            self.profile("bound", "--reuse-profile", "orig")
            for flags in ({"VLLM_USE_AOT_COMPILE": "0"}, {"HCCL_OP_EXPANSION_MODE": "CCU_SCHED"}):
                with self.subTest(flags=flags), patch.dict(os.environ, flags):
                    row, = self.profile("new", *args)
                    self.assertIsNone(row["profile_source"])
                    self.assertEqual(row["planned_engine_starts"], 1)
                    with self.assertRaisesRegex(ValueError, "profile_runtime"):
                        self.profile("new", "--reuse-profile", "orig")
                    with self.assertRaisesRegex(ValueError, "运行环境"):
                        lab.proposal(self.root / "bound")
        self.assertEqual(self.launch.call_count, 1)

    def test_invalid_evidence_and_resealed_wrong_context(self):
        self.profile("orig")
        source = self.root / "orig"
        for name, fields in (
            ("plan.json", {"capture_for": "v"}),
            ("plan.json", {"quick": True}),
            ("plan.json", {"mode": "replay"}),
            ("plan.json", {"verification_of": "v"}),
            ("profile.command.json", {"source_kind": "candidate"}),
            ("profile.graph.json", {"cudagraph_capture_sizes": [2]}),
            ("profile.settings.json", {"env": {"other": "1"}}),
            ("raw/anchors-0.json", {}),
        ):
            path = source / name
            old = path.read_bytes()
            path.write_text(json.dumps(dict(json.loads(old), **fields) if fields else {}))
            manifest = lab.read(source / "inputs.json")
            manifest[name] = lab.digest(path)
            (source / "inputs.json").write_text(json.dumps(manifest))
            with self.subTest(name=name, fields=fields), self.assertRaises(ValueError):
                self.profile("bad", "--reuse-profile", "orig")
            path.write_bytes(old)
            manifest[name] = lab.digest(path)
            (source / "inputs.json").write_text(json.dumps(manifest))
        (source / "raw/rank0/op_statistic.csv").write_bytes(b"changed")
        with self.assertRaises(ValueError):
            self.profile("bad", "--reuse-profile", "orig")
        (preview,) = self.profile("fallback", "--reuse-profile", "auto", "--preview")
        self.assertIn("orig", preview["skipped"])
        self.assertEqual(preview["planned_engine_starts"], 1)
        self.assertEqual(self.launch.call_count, 1)

    def test_interrupted_development_reuses_capture_but_not_partial_measurements(self):
        self.profile("old")
        lab.save(self.root / "old/arms.json", {})
        lab.save(self.root / "old/R0.jsonl", {"incomplete": True})
        row, = lab.progress.next_runs(self.root, "old", self.root / ".locks", [])
        self.assertEqual(row["stage"], "interrupted")
        self.assertFalse(row["needs_npu"])
        self.assertIn("--reuse-profile old", row["command"])
        self.profile("new", "--reuse-profile", "old")
        self.assertEqual(self.launch.call_count, 1)
        self.assertFalse((self.root / "new/R0.jsonl").exists())
        with patch.dict(lab.NODE_CFG, vllm_plugins="other"), self.assertRaisesRegex(ValueError, "profile_runtime"):
            self.profile("unsafe", "--reuse-profile", "old")

    def test_handoff_failure_preserves_source_and_has_no_launch_on_retry(self):
        self.profile("orig")
        with (
            patch.object(lab, "handoff", side_effect=ValueError("offline analysis")),
            self.assertRaises(ValueError),
        ):
            self.profile("retry", "--reuse-profile", "orig")
        (row,) = lab.progress.next_runs(self.root, "retry", self.root / ".locks", [])
        self.assertFalse(row["needs_npu"])
        self.assertIn("--reuse-profile orig", row["command"])
        self.assertEqual(self.launch.call_count, 1)

    def test_source_manifest_change_or_lost_claim_blocks_reuse(self):
        self.profile("original")
        with (
            patch.object(lab.hub, "get_task", return_value={}),
            patch.object(lab.hub, "check_baseline"),
            patch.object(lab.hub, "check_task_owner", side_effect=ValueError("lost claim")),
            self.assertRaisesRegex(ValueError, "lost claim"),
        ):
            self.profile("second", "--reuse-profile", "original", "--task", "t")
        self.assertFalse((self.root / "second").exists())
        lab._main(["profile", "again", "--batch", "1", "--reuse-profile", "original"], capture_only=True)
        src = self.root / "original/inputs.json"
        src.write_text(src.read_text() + " ")
        with self.assertRaisesRegex(ValueError, "inputs.json"):
            lab.complete_profile(self.root / "again", True)
        self.assertEqual(self.launch.call_count, 1)

    def test_matrix_resume_rejects_runtime_drift_before_r0(self):
        self.profile("orig")
        for shared in (False, True):
            prefix = f"trial-{shared}"
            args = [prefix, "--cases", "P1", "--csv", "--devices", "0,1", "--reuse-profile", "--execute"]
            if shared:
                args.append("--reuse-r0")
            with (self.subTest(shared=shared),
                  patch.object(lab, "reference_source", side_effect=lambda _: nullcontext(self.root / "clean")),
                  patch.object(lab, "execute", side_effect=InterruptedError("R0 stopped")) as start):
                with self.assertRaises(InterruptedError):
                    profile_matrix.main(args)
                self.assertEqual(start.call_args.args[1], "R0")
                plan = lab.read(self.root / f"{prefix}-P1/plan.json")
                self.assertEqual(plan["profile_source"]["run"], "orig")
                self.assertEqual(start.call_args.args[2]["profile_runtime"], plan["profile_runtime"])
                start.reset_mock()
                with patch.dict(lab.NODE_CFG, vllm_plugins="changed"), patch.object(node, "acquire_devices") as lease:
                    for extra in ([], ["--execute"]):
                        with self.assertRaisesRegex(ValueError, "运行环境"):
                            profile_matrix.main([prefix, "--resume", *extra])
                    lease.assert_not_called()
                start.assert_not_called()
                self.assertFalse((self.root / ".matrix" / prefix / "P1.json").exists())

    def test_interrupted_matrix_capture_previews_without_archiving_or_launching(self):
        for case in ("P1", "D1"):
            prefix = f"retry-{case}"
            args = [prefix, "--cases", case, "--csv", "--devices", "0,1", "--reuse-profile", "--execute"]
            with self.subTest(case=case), patch.object(lab, "execute", side_effect=InterruptedError("stopped")):
                with self.assertRaises(InterruptedError):
                    profile_matrix.main(args)
            run = self.root / f"{prefix}-{case}"
            self.assertTrue((run / "scope.json").is_file())
            before = lab.evidence_files(self.root)
            self.launch.reset_mock()
            with redirect_stdout(io.StringIO()) as out, patch.object(node, "acquire_devices") as lease:
                profile_matrix.main([prefix, "--resume"])
                lease.assert_not_called()
            self.assertEqual(lab.evidence_files(self.root), before)
            self.launch.assert_not_called()
            with patch.object(lab, "reference_source", side_effect=lambda _: nullcontext(self.root / "clean")):
                profile_matrix.main([prefix, "--resume", "--execute"])
            self.assertEqual([c.args[1] for c in self.launch.call_args_list], ["profile", "R0"])
            self.assertEqual(json.loads(out.getvalue())["planned_engine_starts"], self.launch.call_count)

    def test_matrix_reuses_only_fixed_capture_and_preserves_r0_and_resume(self):
        self.profile("orig")
        self.launch.reset_mock()
        args = ["again", "--cases", "P1", "--csv", "--devices", "0,1", "--reuse-profile"]
        with redirect_stdout(io.StringIO()) as out:
            profile_matrix.main(args)
        self.assertEqual(json.loads(out.getvalue())["planned_engine_starts"], 1)
        with redirect_stdout(io.StringIO()) as out:
            profile_matrix.main(["other", "--cases", "P1", "D1", "M1", "--reuse-profile", "--reuse-r0"])
        rows = [json.loads(row) for row in out.getvalue().splitlines()]
        self.assertEqual([r["planned_engine_starts"] for r in rows], [3] * 3)
        self.assertEqual(rows[0]["profile_source"]["run"], "orig")
        self.assertIsNone(rows[1]["profile_source"])
        self.launch.assert_not_called()
        with patch.object(lab, "reference_source", side_effect=lambda _: nullcontext(self.root / "clean")):
            profile_matrix.main([*args, "--execute"])
            profile_matrix.main(["again", "--resume", "--execute"])
        self.assertEqual([call.args[1] for call in self.launch.call_args_list], ["R0"])
        report = matrix_report.build("again")
        self.assertEqual(report["cases"]["P1"]["profile_source"]["run"], "orig")
        self.assertIn("P1 ← orig", matrix_report.markdown(report))
