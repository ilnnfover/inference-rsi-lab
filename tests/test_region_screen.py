import hashlib
import io
import json
import shutil
import tempfile
import unittest
from contextlib import nullcontext, redirect_stdout
from datetime import UTC, datetime, timedelta
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import lab
from rsi_lab import hub
from rsi_lab.core import catalog, node
from tests.hub_fixture import private_profile_parent
from tools.quick import quick_graphs, region_report, region_screen
from tools.quick import quick_submissions as quick


class RegionTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.env = self.root / "env"
        self.env.touch()
        self.calls = []
        self.times = {}
        self.bad_tokens = None
        self.bad_arm = "candidate-00"
        self.bad_graph = False
        self.clean = self.root / "clean"
        self.engines = []
        cfg = dict(lab.NODE_CFG, runtime_env=str(self.env), locks_dir=self.root / "locks",
                   workspaces_dir=self.root / "workspaces")
        self.enterContext(patch.multiple(
            lab, RUNS=self.root, NODE_CFG=cfg, snapshot=self.snapshot, execute=self.execute,
            reference_source=lambda *a, **kw: nullcontext(self.clean), git=lambda *a: b""))
        self.enterContext(patch.object(node, "temporary_workspace", side_effect=self.workspace))
        self.enterContext(patch.object(hub, "HUB", self.root / "hub"))

    def workspace(self, *args, **kwargs):
        engine = self.root / f"ws-{len(self.engines)}"
        engine.mkdir()
        self.engines.append(engine)
        return nullcontext(SimpleNamespace(engine=engine))

    def snapshot(self, plan, *, engine):
        pin = catalog.read("baseline")
        return {**({"local_parent": lab.NODE_CFG["local_parent"]} if lab.NODE_CFG.get("local_parent") else {}),
                "commit": pin["development"], "host_commit": pin["host"], "source": str(engine),
                "registry": catalog.fingerprint(), "registry_files": catalog.registry_snapshot()}

    def execute(self, folder, arm, plan, *, source, engine):
        self.assertTrue(node._HELD_LOCKS)
        self.calls.append((arm, source or engine))
        self.assertEqual(source, None if arm.endswith("B1") else self.clean)
        settings = plan["baseline"] if source else lab.read(folder / "arms.json")["B1"]
        lab.save(folder / f"{arm}.settings.json", settings)
        start = datetime(2026, 1, 1, tzinfo=UTC) + timedelta(seconds=len(self.calls))
        lab.save(folder / f"{arm}.command.json", {
            "exit_code": 0, "devices": plan["devices"], "process_s": .0001, "cmd": [arm],
            "start": start.isoformat(), "end": (start + timedelta(milliseconds=1)).isoformat(),
            "source_kind": "clean" if source else "candidate", "source": str(source or engine),
            "commit": plan["environment"]["commit"],
        })
        lab.save(folder / f"{arm}.timing.json", {"engine_init_s": .00001, "warmup_s": .00001, "measurement_s": .00001})
        mode = "NONE" if self.bad_graph and not source else "FULL_AND_PIECEWISE"
        sizes = plan["engine"]["compilation_config"].get("cudagraph_capture_sizes", quick_graphs.DEFAULT)
        if "compact_graphs" in plan:
            self.assertNotIn("reuse_model_info", plan)
            self.assertIs(plan["quick_compile_cache"], False)
            (folder / f"{arm}.log").write_text("Quick AOT compile enabled, compile cache enabled False\n")
        lab.save(folder / f"{arm}.graph.json", {"cudagraph_mode": mode, "cudagraph_capture_sizes": sizes,
                                                "max_cudagraph_capture_size": quick_graphs.DEFAULT[-1]})
        for i, wl in enumerate(plan["screen_workloads"]):
            first, step = self.times.get((arm, wl["case"]), (1, 1) if source else (.96, .96))
            end = first + (wl["output_len"] - 1) * step
            mismatch = self.bad_tokens == wl["case"] and (folder.name == self.bad_arm or arm == self.bad_arm)
            req = {"ttft_s": first, "e2e_s": end, "tokens": [int(mismatch)] * wl["output_len"]}
            with (folder / str(i) / f"{arm}.jsonl").open("x") as out:
                for n in range(1 if mismatch else wl["rounds"]):
                    print(json.dumps({"batch": wl["batch"], "round": n, "requests": [req] * wl["batch"],
                                      "prompt_sha256": str(n), "elapsed_s": end,
                                      "output_tokens_per_s": wl["batch"] * wl["output_len"] / end}), file=out)

    def trial(self, switches=("gdn-unpack",), cases=("P1", "D1"), **options):
        result = region_screen.screen([], switches, cases, "0,1", execute=True, **options)
        self.assertFalse(node._HELD_LOCKS)
        return Path(result["trial"])

    def cli(self, *options):
        args = ["region_screen", "--devices", "0,1", "--cases", "D1", "--switch", "gdn-unpack", *options]
        with patch("sys.argv", args), redirect_stdout(io.StringIO()) as out:
            region_screen.main()
        return json.loads(out.getvalue()[out.getvalue().index("{"):])

    def test_default_parent_is_scoped_and_replacement_fails_before_launch(self):
        parent = private_profile_parent(self)
        self.assertEqual(self.cli()["parent"]["source"], "initial")
        lab._main(["workspace", "select", "v1"])
        (parent.parent / "notes.txt").touch()
        plan = self.cli()
        self.assertEqual(plan["parent"]["source"], "default")
        self.assertEqual(plan["parent"]["workspace"], "v1")
        result = self.cli("--execute")
        self.assertEqual(lab.read(Path(result["trial"]) / "batch.json"), plan)
        node.workspace_engine("base", lab.NODE_CFG).joinpath(".git").mkdir(parents=True)
        self.assertEqual(self.cli("--workspace", "base")["parent"]["enabled"], [])
        self.assertEqual(self.cli(), plan)
        overlay = parent / ".git/registry"
        overlay.rename(parent / ".git/missing")
        with self.assertRaisesRegex(ValueError, "工作区"):
            self.cli("--execute")
        (parent / ".git/missing").rename(overlay)
        previous = parent.parent.rename(self.root / "previous")
        shutil.copytree(previous, parent.parent)
        with self.assertRaisesRegex(ValueError, "变化"):
            self.cli("--execute")
        lab._main(["workspace", "select", "base"])
        self.assertEqual(self.cli()["parent"]["enabled"], [])

    def test_cli_workspace_inherits_controls_and_candidate(self):
        parent = private_profile_parent(self)
        previous = lab.ENGINE, lab.NODE_CFG, catalog.REGISTRY, hub.HUB
        options = ["--workspace", "v1", "--compact-text"]
        preview = self.cli(*options)
        self.assertEqual(preview["parent"]["workspace"], "v1")
        self.assertEqual(preview["parent"]["enabled"], ["gdn-decode-preprocess"])
        self.assertFalse((self.root / ".local-hubs").exists())
        self.assertFalse((self.root / "locks").exists())
        self.assertFalse(self.engines)
        result = self.cli(*options, "--execute")
        root = Path(result["trial"])
        self.assertEqual(node.temporary_workspace.call_args.kwargs["seed_repo"], parent)
        self.assertEqual(lab.read(root / "batch.json"), preview)
        self.assertEqual(region_report.report(root)["parent"], preview["parent"])
        a = "VLLM_HUST_GDN_DECODE_PREPROCESS"
        b = "VLLM_HUST_GDN_UNPACK_FUSED"
        for arm in ("R0", "R1"):
            control = lab.read(root / f"baseline/{arm}.settings.json")
            self.assertEqual(control, preview["baseline"])
            self.assertEqual((control["env"][a], control["env"][b]), ("1", "0"))
        candidate = lab.read(root / "candidate-00/00-0-B1.settings.json")
        self.assertEqual(candidate, dict(control, env={**control["env"], b: "1"}))
        self.assertEqual((lab.ENGINE, lab.NODE_CFG, catalog.REGISTRY, hub.HUB), previous)
        legacy = self.cli()
        self.assertEqual(legacy["parent"]["enabled"], [])
        self.assertNotEqual(legacy["parent"]["switches_sha256"], preview["parent"]["switches_sha256"])
        node.workspace_engine("base", lab.NODE_CFG).joinpath(".git").mkdir(parents=True)
        self.assertEqual(self.cli("--workspace", "base")["baseline"], legacy["baseline"])

    def test_invalid_workspace_or_submission_never_launches(self):
        parent = private_profile_parent(self)
        previous = lab.ENGINE, lab.NODE_CFG, catalog.REGISTRY, hub.HUB
        for ws in ("absent", ""):
            with self.assertRaises(ValueError):
                self.cli("--workspace", ws, "--execute")
        with self.assertRaisesRegex(ValueError, "开关"):
            self.cli("--workspace", "v1", "--switch", "gdn-decode-preprocess", "--execute")
        stale = dict(schema_version=3, task_id="task", base_commit="old")
        pin = catalog.read("baseline")
        task = dict(baseline_commit=pin["development"], host_commit=pin["host"])
        with (patch.object(hub, "load_submission", return_value=(stale, None)),
              patch.object(hub, "get_task", return_value=task),
              self.assertRaisesRegex(ValueError, "基线")):
            self.cli("--workspace", "v1", "--submission", "old", "--execute")
        overlay = parent / ".git/registry"
        (overlay / "baseline.json").write_text(json.dumps(catalog.read("baseline")))
        with self.assertRaisesRegex(ValueError, "开关"):
            self.cli("--workspace", "v1", "--execute")
        overlay.rename(parent / ".git/missing")
        with self.assertRaisesRegex(ValueError, "工作区"):
            self.cli("--workspace", "v1", "--execute")
        self.assertEqual((lab.ENGINE, lab.NODE_CFG, catalog.REGISTRY, hub.HUB), previous)
        self.assertFalse(self.engines)
        self.assertFalse(self.calls)

    def test_measurement_failure_restores_parent_and_releases_devices(self):
        engine = private_profile_parent(self)
        before = lab.evidence_files(engine.parent)
        previous = lab.ENGINE, lab.NODE_CFG, catalog.REGISTRY, hub.HUB
        with patch.object(lab, "execute", side_effect=RuntimeError("stop")), self.assertRaisesRegex(RuntimeError, "stop"):
            self.cli("--workspace", "v1", "--execute")
        self.assertEqual(lab.evidence_files(engine.parent), before)
        self.assertEqual((lab.ENGINE, lab.NODE_CFG, catalog.REGISTRY, hub.HUB), previous)
        self.assertFalse(node._HELD_LOCKS)
        self.assertFalse(list((self.root / ".regions").glob("*/manifest.json")))

    def test_report_rejects_crossed_parent_and_reads_legacy_archive(self):
        root = self.trial()
        parent = self.cli()["parent"]
        for name in ("baseline/plan.json", "candidate-00/plan.json", "batch.json", "summary.json"):
            path = root / name
            data = lab.read(path)
            data.pop("parent")
            path.write_text(json.dumps(data))
        manifest = root / "manifest.json"
        manifest.unlink()
        lab.save(manifest, lab.evidence_files(root))
        self.assertIsNone(region_report.report(root)["parent"])
        private_profile_parent(self)
        other = self.cli("--workspace", "v1")["parent"]
        self.assertEqual(parent["engine_commit"], other["engine_commit"])
        for name in ("baseline/plan.json", "candidate-00/plan.json", "batch.json", "summary.json"):
            path = root / name
            path.write_text(json.dumps(dict(lab.read(path), parent=other)))
        manifest.unlink()
        lab.save(manifest, lab.evidence_files(root))
        with self.assertRaisesRegex(ValueError, "父版本"):
            region_report.report(root)

    def test_preview_checks_before_workspaces(self):
        batch = region_screen.screen([], ["gdn-decode-preprocess"], ["P2", "D4"], "0,1")
        self.assertEqual(batch["candidates"][0]["flag"], "VLLM_HUST_GDN_DECODE_PREPROCESS")
        self.assertNotIn("compact_graphs", batch)
        self.assertNotIn("quick_compile_cache", batch)
        self.assertNotIn("worker_cls", batch["engine"])
        self.assertEqual([w["primary"] for w in batch["workloads"]], ["ttft_s", "tpot_s"])
        self.assertEqual(batch["engine_starts"], 3)
        for flags, cases in [([], ["P2"]), (["gdn-unpack"] * 2, ["P1"]), (["conv-update"], ["D1"]),
                             (["gmm-route-trace"], ["P1"]), (["gdn-unpack"], ["P1", "P1"]),
                             (["gdn-unpack"], ["M1"])]:
            with self.subTest(flags=flags, cases=cases), self.assertRaises(ValueError):
                region_screen.screen([], flags, cases, "0,1", execute=True)
        self.assertEqual(self.engines, [])
        self.assertEqual(self.calls, [])

    def test_promoted_must_revalidate_and_active_is_skipped(self):
        sub = {"submission_id": "s", "flag": "qwen35_trial", "patch_sha256": hashlib.sha256(b"p").hexdigest(),
               "task_id": "t", "change": {"numerical_passed": True}, "binding_sha256": "bound"}
        groups = [([sub], self.root / "p")]
        self.enterContext(patch.object(quick, "load_groups", return_value=(groups, catalog.read("baseline"))))
        self.enterContext(patch.object(hub, "get_task", return_value={"promoted_submission": "s"}))
        self.enterContext(patch.object(catalog, "promotions", return_value={"s": {}}))
        with patch.object(lab, "_combination", side_effect=ValueError("stale")) as check:
            with self.assertRaisesRegex(ValueError, "stale"):
                region_screen.screen(["s"], [], ["P1"], "0,1", execute=True)
            check.assert_called_once_with(["s"], hub.HUB)
        with patch.object(hub, "active_verifications", return_value={"s": {}}), self.assertRaisesRegex(ValueError, "复验"):
            region_screen.screen(["s"], [], ["P1"], "0,1", execute=True)
        self.assertEqual(self.engines, [])

    def test_two_isolated_candidates_shared_controls_and_offline_replay(self):
        self.times["00-0-B1", "D1"] = (1, 1.03)
        root = self.trial(("gdn-unpack", "gdn-output-norm"))
        self.assertEqual(self.calls, [("R0", self.clean), ("00-0-B1", self.engines[0]),
                                      ("00-0-B1", self.engines[1]), ("R1", self.clean)])
        with patch.object(hub, "load_submission", side_effect=AssertionError), patch.object(catalog, "REGISTRY", self.root):
            result = region_report.report(root)
        self.assertIsNone(result["acceptance_passed"])
        self.assertFalse(result["default_on"])
        self.assertEqual(result["billing"]["starts"], 4)
        self.assertEqual(result["comparisons"], 4)
        for row in result["candidates"]:
            self.assertEqual(row["priority_cases"], ["P1"])
            self.assertEqual(row["cases"][1]["signal"], "regression")

    def test_compact_text_preview_and_replay(self):
        cases = ("P2", "D1", "D4")
        switches = ("gdn-unpack", "moe-epilogue")
        preview = region_screen.screen([], switches, cases, "0,1", compact_text=True)
        self.assertEqual(self.engines, [])
        # D4's mixed final prompt step needs the 80-token bucket, too.
        self.assertEqual(preview["compact_graphs"], [1, 2, 4, 8, 16, 24, 32, 80, 512])
        self.assertTrue(preview["engine"]["language_model_only"])
        self.assertEqual(preview["engine"]["safetensors_load_strategy"], "lazy")
        root = self.trial(switches, cases, compact_text=True)
        self.assertEqual(lab.read(root / "batch.json"), preview)
        result = region_report.report(root)
        self.assertTrue(result["compact_text"])
        self.assertEqual(result["billing"]["starts"], 4)
        self.assertEqual(result["graph"]["cudagraph_capture_sizes"], preview["compact_graphs"])
        self.assertIsNone(result["acceptance_passed"])
        self.assertFalse(result["default_on"])
        for item in result["candidates"]:
            self.assertEqual(item["priority_cases"], list(cases))

    def test_compact_rejects_loader_overrides_and_graph_drift(self):
        for key in ("safetensors_load_strategy", "model_loader_extra_config"):
            config = {**lab.engine_config(), key: "custom"}
            with patch.object(lab, "engine_config", return_value=config), self.assertRaisesRegex(ValueError, "Safetensors"):
                self.trial(compact_text=True)
        self.assertEqual(self.engines, [])
        self.bad_graph = True
        with self.assertRaisesRegex(ValueError, "图档位"):
            self.trial(compact_text=True)
        self.assertEqual(len(self.calls), 2)

    def test_compact_offline_requires_startup_evidence(self):
        root = self.trial(compact_text=True)
        batch = lab.read(root / "batch.json")
        plan = lab.read(root / "baseline/plan.json")
        for override in ({"quick_compile_cache": True}, {"reuse_model_info": True}, {"compact_graphs": {}}):
            with self.assertRaisesRegex(ValueError, "启动配置"):
                region_report.check_startup(batch, dict(plan, **override))
        (root / "baseline/R1.log").write_text("Quick JIT compile enabled, compile cache enabled False\n")
        manifest = root / "manifest.json"
        manifest.unlink()
        lab.save(manifest, lab.evidence_files(root))
        with self.assertRaisesRegex(ValueError, "AOT"):
            region_report.report(root)

    def test_both_endpoints_and_secondary_metrics(self):
        self.times["R1", "P1"] = (.993, .993)
        self.times["00-0-B1", "P1"] = (.988, .988)
        self.times["00-0-B1", "D1"] = (1.1, .95)
        item = region_report.report(self.trial())["candidates"][0]
        self.assertEqual([r["signal"] for r in item["cases"]], ["inconclusive", "tradeoff"])
        self.assertGreater(item["cases"][0]["gain_vs_R0"], .01)
        self.assertLess(item["cases"][0]["gain_vs_R1"], .01)
        self.assertEqual(item["priority_cases"], [])

    def test_unstable_reference_graph_and_token_stop(self):
        self.times["R1", "P1"] = (1.02, 1)
        self.bad_graph = True
        rows = region_report.report(self.trial())["candidates"][0]["cases"]
        self.assertEqual([r["signal"] for r in rows], ["unstable_reference", "incomparable_graph"])
        self.assertTrue(all(r["gain_vs_R1"] is None for r in rows))
        self.bad_graph = False
        self.times.clear()
        self.bad_tokens = "D1"
        item = region_report.report(self.trial())["candidates"][0]
        self.assertTrue(item["inspect_tokens"])
        self.assertEqual(item["cases"][0]["signal"], "blocked_tokens")
        self.assertIsNone(item["cases"][0]["gain_vs_R0"])
        self.assertEqual(item["cases"][1]["candidate_difference"]["token_offset"], 0)
        self.assertEqual(item["cases"][1]["signal"], "inspect_tokens")
        self.assertEqual(item["priority_cases"], [])
        self.bad_tokens = "P1"
        item = region_report.report(self.trial())["candidates"][0]
        self.assertEqual(item["cases"][1]["signal"], "incomparable_order")

    def test_mismatch_late_in_sequence_reports_first_token_offset(self):
        paths = [self.root / name for name in ("reference", "trial")]
        for path, tokens in zip(paths, ([10, 11, 12, 13], [10, 11, 14, 15]), strict=True):
            path.write_text(json.dumps({"prompt_sha256": "same", "requests": [{"tokens": tokens}]}))
        difference = region_report.first_difference(*paths, [[0, 0]])
        self.assertEqual(difference["token_offset"], 2)
        self.assertEqual(difference["prompt_sha256"], "same")

    def test_token_failure_is_scoped_to_the_candidate_or_shared_reference(self):
        self.bad_tokens = "D1"
        switches = ("gdn-unpack", "gdn-output-norm")
        bad, good = region_report.report(self.trial(switches))["candidates"]
        self.assertTrue(bad["inspect_tokens"])
        self.assertEqual(good["priority_cases"], ["P1", "D1"])
        self.bad_arm = "R1"
        for row in region_report.report(self.trial(switches))["candidates"]:
            self.assertTrue(row["inspect_tokens"])
            self.assertEqual(row["cases"][1]["reference_difference"]["token_offset"], 0)
            self.assertEqual(row["priority_cases"], [])
            self.assertTrue(all(case["gain_vs_R0"] is None for case in row["cases"]))

    def test_pending_scopes_empty_switch_and_local_disposition(self):
        self.bad_tokens = "D1"
        root = self.trial(("gdn-unpack", "gdn-output-norm"))
        result = region_report.report(root)
        a, b = result["candidates"]
        sub = {"submission_id": "target", "base_commit": result["engine_commit"], "host_commit": result["host_commit"],
                   "flag": a["flag"], "patch_sha256": a["patch_sha256"]}
        subs = [sub, dict(sub, submission_id="other", flag=b["flag"])]
        before = lab.evidence_files(root)
        alerts = region_report.pending(self.root, subs)
        self.assertEqual(hub._region_alerts(self.root, subs), alerts)
        self.assertEqual(list(alerts), ["target"])
        alert, = alerts["target"]
        self.assertEqual(alert["manifest_sha256"], result["manifest_sha256"])
        self.assertEqual([(c["case"], c["token_offset"]) for c in alert["cases"]], [("D1", 0)])
        with self.assertRaises(ValueError):
            region_report.resolve(root, a["flag"], " ")
        with self.assertRaises(ValueError):
            region_report.resolve(root, b["flag"], "no difference")
        region_report.resolve(root, a["flag"], "same prompt diverged in the B0 control")
        self.assertEqual(region_report.pending(self.root, subs), {})
        self.assertEqual(hub._region_alerts(self.root, subs), {})
        self.assertEqual(lab.evidence_files(root), before)
        review = region_report._review_path(root, alert)
        original = review.read_text()
        review.write_text(json.dumps(dict(json.loads(original), reason=42)))
        damaged = region_report.pending(self.root, subs)
        self.assertEqual(list(damaged), ["target"])
        self.assertIn("integrity_error", damaged["target"][0])
        review.write_text(original)
        self.trial(("gdn-unpack",))
        self.assertEqual(len(region_report.pending(self.root, subs)["target"]), 1)

    def test_damaged_headers_keep_matching_token_alerts_blocked(self):
        self.bad_tokens = "D1"
        root = self.trial()
        report = region_report.report(root)
        entry, = report["candidates"]
        sub = dict(submission_id="target", base_commit=report["engine_commit"], host_commit=report["host_commit"],
                   flag=entry["flag"], patch_sha256=entry["patch_sha256"])
        subs = [sub, dict(sub, submission_id="unrelated", flag="other"),
                dict(sub, submission_id="other_host", host_commit="other")]
        self.assertEqual(region_report.pending(self.root, subs)["target"][0]["cases"][0]["case"], "D1")
        batch = root / "batch.json"
        changed = lab.read(batch)
        changed["candidates"][0]["flag"] = "other"
        for name, contents in (("batch.json", b"{"), ("batch.json", json.dumps(changed).encode()),
                               ("baseline/plan.json", b"{"), ("summary.json", b"{"), ("manifest.json", b"{")):
            path = root / name
            saved = path.read_bytes()
            path.write_bytes(contents)
            with self.subTest(file=name, contents=contents[:8]):
                alerts = region_report.pending(self.root, subs)
                self.assertEqual(list(alerts), ["target"])
                self.assertIn("integrity_error", alerts["target"][0])
            path.write_bytes(saved)
        batch.unlink()
        (root / "candidate-00/plan.json").unlink()
        self.assertIn("integrity_error", region_report.pending(self.root, subs)["target"][0])

    def test_only_candidate_difference_can_hold_a_patch_across_tasks(self):
        self.bad_tokens = "D1"
        self.bad_arm = "R1"
        root = self.trial()
        baseline = region_report.report(root)
        item = baseline["candidates"][0]
        sub = {"submission_id": "first", "base_commit": baseline["engine_commit"], "host_commit": baseline["host_commit"],
                   "flag": item["flag"], "patch_sha256": item["patch_sha256"]}
        self.assertEqual(region_report.pending(self.root, [sub]), {})
        self.bad_arm = "candidate-00"
        patch_file = self.root / "candidate.patch"
        patch_file.write_bytes(b"patch")
        sub["patch_sha256"] = lab.digest(patch_file)
        entry = {k: sub[k] for k in ("flag", "patch_sha256", "submission_id")}
        with (patch.object(region_screen, "candidates", return_value=([(entry, patch_file)], catalog.read("baseline"))),
              patch.object(lab, "_apply_patch", return_value=b"patch"),
              patch.object(catalog, "require_default_off_env_switch"),
              patch.object(lab, "git", side_effect=lambda repo, *args: b"" if repo == self.clean else b"patch")):
            trial = self.trial()
        subs = [sub, dict(sub, submission_id="second", flag="other")]
        for key in ("base_commit", "host_commit", "patch_sha256"):
            subs.append(dict(sub, submission_id=key, **{key: "changed"}))
        self.assertEqual(sorted(region_report.pending(self.root, subs)), ["first", "second"])
        (trial / "candidate-00/1/00-0-B1.jsonl").write_text("tampered")
        damaged = region_report.pending(self.root, subs)
        self.assertEqual(sorted(damaged), ["first", "second"])
        self.assertIn("证据已变化", damaged["first"][0]["integrity_error"])

    def test_digest_and_recomputed_summary(self):
        root = self.trial()
        path = root / "summary.json"
        summary = lab.read(path)
        summary["rows"][0]["gain_vs_R0"] = .7
        path.write_text(json.dumps(summary))
        with self.assertRaisesRegex(ValueError, "证据已变化"):
            region_report.report(root)
        manifest = root / "manifest.json"
        manifest.unlink()
        lab.save(manifest, lab.evidence_files(root))
        with self.assertRaisesRegex(ValueError, "复算"):
            region_report.report(root)

    def test_out_of_order_launches(self):
        root = self.trial()
        path = root / "baseline/R1.command.json"
        command = lab.read(path)
        command["start"] = lab.read(root / "baseline/R0.command.json")["start"]
        path.write_text(json.dumps(command))
        manifest = root / "manifest.json"
        manifest.unlink()
        lab.save(manifest, lab.evidence_files(root))
        with self.assertRaisesRegex(ValueError, "进程顺序"):
            region_report.report(root)
