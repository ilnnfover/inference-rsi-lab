import json
from pathlib import Path
from unittest.mock import patch

from rsi_lab import hub
import lab
from rsi_lab.core import node
from rsi_lab.core.evidence import candidate, digest, save
from tests.hub_fixture import write_arm
from tests.multiagent_fixture import GRAPH, MultiAgentFixture
from tools.quick import quick_submissions
from tools.probes import startup


def _write_quick_arm(run, arm, plan, *, drift=False):
    graph = dict(plan["engine"]["compilation_config"], max_cudagraph_capture_size=512)
    save(run / f"{arm}.graph.json", GRAPH if drift else graph)
    write_arm(run / "0" / f"{arm}.jsonl")
    save(run / f"{arm}.command.json", {"exit_code": 0, "devices": "0,1", "process_s": .001, "run": run.name})
    save(run / f"{arm}.timing.json", {"engine_init_s": .0005, "warmup_s": .0001, "measurement_s": .0001})
    settings = lab.read(run / "arms.json")["B1"] if candidate(arm) else plan["baseline"]
    save(run / f"{arm}.settings.json", settings)


class QuickScreening(MultiAgentFixture):
    def test_screen_submissions_isolated_and_bound(self):
        self._use_local_lab()
        decode = self._candidate("gdn")
        self._candidate("moe")
        with self.assertRaisesRegex(ValueError, "相同基线"):
            quick_submissions.screen(["gdn", "moe"], "0,1")
        with self.assertRaisesRegex(ValueError, "不重复"):
            quick_submissions.screen(["gdn", "gdn"], "0,1")
        hub.create_task("prefill", title="prefill", phase="prefill")
        hub.claim_task("prefill", author=node.identity(self.node_cfg))
        flag = decode["flag"]
        self._make_dev_run("prefill", self.seed_engine, flag, "ops/gdn.py", "prefill-fuse", f"# {flag}\n",
                           workload={"phase": "prefill", "primary": "ttft_s", "output_len": 1, "decode_steps": None})
        lab.submit_run("prefill", task_id="prefill", submission_id="prefill", pre_verify=True)
        Path(self.node_cfg["runtime_env"]).touch()
        groups = quick_submissions.pending_groups()
        self.assertEqual(sorted(len(g["submissions"]) for g in groups), [1, 2])
        before = lab.evidence_files(self.hub_root)
        calls = []

        def execute(run, arm, plan, *, engine, source=None):
            calls.append(arm)
            self.assertEqual(source is not None, arm == "R0")
            with node.acquire_devices(["0", "1"], {"run": run.name}, self.locks):
                self.assertEqual(len(node._HELD_LOCKS), 2)
                write_arm(run / "0" / f"{arm}.jsonl", tokens=(1,), ttft=0.9 if candidate(arm) else 1.0)
                write_arm(run / "1" / f"{arm}.jsonl", tokens=(1, 3) if candidate(arm) else (1, 2))

        with patch.object(lab, "doctor", return_value={"extensions": {}}), patch.object(lab, "execute", execute):
            folder = quick_submissions.screen(["prefill", "gdn"], "0,1")
        self.assertEqual(calls, ["R0", "00-0-B1"])
        summary = lab.read(folder / "quick.json")
        self.assertEqual(summary["separate_quick_starts"], 4)
        prefill, decode = summary["workloads"]
        self.assertAlmostEqual(prefill["gain_vs_R0"], 0.1)
        self.assertIsNone(decode["gain_vs_R0"])
        self.assertEqual(decode["next"], "inspect_tokens")
        self.assertFalse((folder / "manifest.json").exists() or (folder / "result.json").exists())
        self.assertEqual(lab.evidence_files(self.hub_root), before)
        self.assertFalse(list(self.workspaces.glob("screen-*")))
        self.assertEqual(node.inspect_locks(self.locks), {})

        def drift(run, arm, plan, **kwargs):
            execute(run, arm, plan, **kwargs)
            Path(self.node_cfg["runtime_env"]).write_text("changed")

        calls.clear()
        with (
            patch.object(lab, "doctor", return_value={"extensions": {}}),
            patch.object(lab, "execute", drift),
            self.assertRaisesRegex(ValueError, "环境或补丁"),
        ):
            quick_submissions.screen(["prefill", "gdn"], "0,1")
        self.assertEqual(calls, ["R0"])
        self.assertEqual(len(list(folder.parent.glob("*/failures.jsonl"))), 1)
        self.assertEqual(node.inspect_locks(self.locks), {})

    def test_quick_checks_inline_submission_evidence(self):
        self._use_local_lab()
        self._candidate("gdn")
        path = self.hub_root / "submissions/gdn/submission.json"
        original = lab.read(path)
        legacy = lab.read(path)
        del legacy["evidence_digests"]["inline_sha256"]
        legacy["binding_sha256"] = hub.submission_binding_sha256(legacy)
        for sub in (original, legacy):
            path.write_text(json.dumps(sub))
            quick_submissions.load_groups(["gdn"], False)
            for field, key in (("change", "test"), ("diagnosis", "method"), ("review", "target")):
                with self.subTest(legacy=sub is legacy, field=field):
                    altered = {**sub, field: {**sub[field], key: ""}}
                    path.write_text(json.dumps(altered))
                    with self.assertRaisesRegex(ValueError, "提交.*校验失败"):
                        quick_submissions.load_groups(["gdn"], False)
        unbound = dict(original, schema_version=2)
        del unbound["binding_sha256"]
        path.write_text(json.dumps(unbound))
        with self.assertRaisesRegex(ValueError, "绑定"):
            quick_submissions.load_groups(["gdn"], False)

    def test_legacy_submission_accepts_compact_json_only_with_original_hash(self):
        self._use_local_lab()
        self._candidate("gdn")
        path = self.hub_root / "submissions/gdn/submission.json"
        legacy = lab.read(path)
        del legacy["evidence_digests"]["inline_sha256"]
        legacy["change"]["test"] = "数值测试通过"
        for raw in (
            json.dumps(legacy["change"], ensure_ascii=False, separators=(",", ":")) + "\n",
            json.dumps(legacy["change"]),
            json.dumps(legacy["change"], indent=4) + "\n",
        ):
            with self.subTest(raw=raw):
                change = self.runs / "gdn/change.json"
                change.write_text(raw)
                legacy["change_sha256"] = digest(change)
                legacy["evidence_digests"]["files"]["change.json"] = digest(change)
                legacy["binding_sha256"] = hub.submission_binding_sha256(legacy)
                path.write_text(json.dumps(legacy))
                quick_submissions.load_groups(["gdn"], False)
                lab._preflight_verification("gdn")
                altered = dict(legacy, change=dict(legacy["change"], test="替换测试说明"))
                path.write_text(json.dumps(altered))
                with self.assertRaisesRegex(ValueError, "change 内容校验失败"):
                    hub.load_submission("gdn")

    def test_shared_quick_references_and_text_control(self):
        self._use_local_lab()
        Path(self.node_cfg["runtime_env"]).touch()
        self._candidate("gdn")
        self._candidate("moe")
        # The same patch also targets another phase. Its two workloads
        # share one B1 and the Decode reference is measured only once.
        hub.create_task("prefill", title="prefill", phase="prefill")
        hub.claim_task("prefill", author=node.identity(self.node_cfg))
        self._make_dev_run("prefill", self.seed_engine, "qwen35_gdn", "ops/gdn.py", "prefill", "# qwen35_gdn\n",
                           workload={"phase": "prefill", "primary": "ttft_s", "output_len": 1, "decode_steps": None})
        lab.submit_run("prefill", task_id="prefill", submission_id="prefill", pre_verify=True)
        before = lab.evidence_files(self.hub_root)
        launches = []
        engines = {}

        def execute(run, arm, plan, *, source, engine):
            name = run.name
            workspaces = list(self.workspaces.glob("screen-*"))
            self.assertEqual(len(workspaces), 2)
            for pending in workspaces:
                with self.assertRaises(node.WorkspaceBusy):
                    node.remove_workspace(pending.name, self.node_cfg, force=True)
            save(run / f"{arm}.graph.json", GRAPH)
            self.assertEqual(source is not None, arm in ("R0", "R1"))
            self.assertEqual(plan["engine"].get("language_model_only", False), name != "default")
            self.assertEqual(plan["engine"]["safetensors_load_strategy"], "lazy")
            self.assertFalse(plan["engine"]["enable_prefix_caching"])
            owner = {"run": name, "sweep": plan["sweep"]}
            with node.acquire_devices(["0", "1"], owner, self.locks):
                self.assertEqual(len(node._HELD_LOCKS), 2)
                launches.append((name, arm, len(plan["screen_workloads"])))
                engines[name] = source or engine
                for i, wl in enumerate(plan["screen_workloads"]):
                    tokens = (1,) if wl["phase"] == "prefill" else (1, 2)
                    if arm == "R1" and wl["phase"] == "prefill":
                        tokens = (2,)
                    if name == "candidate-01":
                        self.assertEqual(lab.digest(run / str(i) / "R0.jsonl"),
                                         lab.digest(run.parent / "baseline/1/R0.jsonl"))
                    write_arm(run / str(i) / f"{arm}.jsonl", tokens=tokens, tpot=0.9 if candidate(arm) else 1)
                save(run / f"{arm}.command.json", {"process_s": 200})
                save(run / f"{arm}.timing.json", {"engine_init_s": 150})

        with patch.object(lab, "doctor", return_value={"extensions": {}}), patch.object(lab, "execute", execute):
            folder = quick_submissions.screen(["prefill", "moe", "gdn"], "0,1", shared=True,
                                             check_text=True, lazy_weights=True)
        self.assertEqual(lab.read(folder / "quick.json")["safetensors_load_strategy"], "lazy")
        self.assertNotIn("safetensors_load_strategy", lab.engine_config())
        self.assertEqual(launches, [
            ("default", "R0", 2), ("baseline", "R0", 2), ("candidate-00", "00-0-B1", 2),
            ("candidate-01", "00-0-B1", 1), ("baseline", "R1", 2),
        ])
        self.assertEqual(engines["default"], engines["baseline"])
        self.assertEqual(len(set(engines.values())), 3)
        self.assertTrue(lab.read(folder / "text_check.json")["tokens_match"])
        summary = lab.read(folder / "quick.json")
        self.assertEqual(summary["engine_starts"], 5)
        self.assertEqual(len(summary["graph_sha256"]), 4)
        lab.validate_files(folder, summary["graph_sha256"])
        a, b, c = summary["workloads"]
        self.assertEqual(a["next"], "unstable_reference")
        self.assertIsNone(a["gain_vs_R0"])
        self.assertTrue(a["reference_mismatches"])
        self.assertEqual(b["reference_index"], c["reference_index"])
        self.assertAlmostEqual(b["gain_vs_R0"], 0.1)
        self.assertTrue(b["order_matched"])
        self.assertTrue(c["reference_stable"])
        self.assertFalse(c["order_matched"])
        self.assertEqual(c["next"], "incomparable_order")
        self.assertIsNone(c["gain_vs_R0"])
        self.assertFalse((folder / "manifest.json").exists() or (folder / "result.json").exists())
        self.assertEqual(lab.evidence_files(self.hub_root), before)
        self.assertEqual(node.inspect_locks(self.locks), {})
        self.assertFalse(any(w.exists() for w in engines.values()))

    def test_quick_model_info_uses_only_screen_r0_and_detects_changes(self):
        self._use_local_lab()
        Path(self.node_cfg["runtime_env"]).touch()
        self._candidate("gdn")
        self._candidate("moe")
        calls = []

        def execute(run, arm, plan, **kwargs):
            seed = run / "R0.modelinfo.json"
            save(run / f"{arm}.graph.json", GRAPH)
            calls.append((run.name, arm))
            self.assertEqual(plan["reuse_model_info"], run.name != "default")
            if arm == "R0":
                self.assertFalse(seed.exists())
                seed.write_text(run.name)
            else:
                self.assertEqual(seed.read_text(), "baseline")
                if run.name == "candidate-01":
                    seed.write_text("replaced")
            write_arm(run / "0" / f"{arm}.jsonl")
            save(run / f"{arm}.command.json", {"process_s": 200})
            save(run / f"{arm}.timing.json", {"engine_init_s": 150})

        with (
            patch.object(lab, "doctor", return_value={"extensions": {}}),
            patch.object(lab, "execute", execute),
            self.assertRaisesRegex(ValueError, "证据已变化.*R0.modelinfo.json"),
        ):
            quick_submissions.screen(["gdn", "moe"], "0,1", shared=True, check_text=True, reuse_model_info=True)
        self.assertEqual(calls, [
            ("default", "R0"), ("baseline", "R0"), ("candidate-00", "00-0-B1"), ("candidate-01", "00-0-B1"),
        ])
        self.assertEqual(node.inspect_locks(self.locks), {})

    def test_fast_start_keeps_both_arms_and_reports_wait_time(self):
        self._use_local_lab()
        Path(self.node_cfg["runtime_env"]).touch()
        self._candidate("gdn")
        calls = []

        def execute(run, arm, plan, **kwargs):
            calls.append(arm)
            self.assertTrue(plan["engine"]["language_model_only"])
            self.assertEqual(plan["engine"]["safetensors_load_strategy"], "lazy")
            self.assertIs(plan["quick_compile_cache"], False)
            self.assertIn("reuse_model_info", plan)
            write_arm(run / "0" / f"{arm}.jsonl", tokens=(1, 2))

        with patch.object(lab, "doctor", return_value={"extensions": {}}), patch.object(lab, "execute", execute):
            for extra in ({"check_text": True}, {"compile_cache": "check"}):
                with self.assertRaisesRegex(ValueError, "fast-start"):
                    quick_submissions.screen(["gdn"], "0,1", fast_start=True, **extra)
            folder = quick_submissions.screen(["gdn"], "0,1", fast_start=True)
        self.assertEqual(calls, ["R0", "00-0-B1"])
        summary = lab.read(folder / "quick.json")
        self.assertTrue(summary["fast_start"])
        self.assertGreaterEqual(summary["time_to_result_s"], summary["total_wall_s"])
        self.assertIsNone(summary["acceptance_passed"])
        self.assertEqual(summary["workloads"][0]["next"], "needs_full_verify")

    def test_compact_quick_binds_all_graphs_and_rejects_drift(self):
        from tools.quick import quick_value

        self._use_local_lab()
        Path(self.node_cfg["runtime_env"]).touch()
        for name in ("gdn", "moe"):
            self._candidate(name, workload={"input_len": 1024})
        calls = []
        drift = False

        def execute(run, arm, plan, **kwargs):
            calls.append(arm)
            cfg = plan["engine"]["compilation_config"]
            self.assertEqual(cfg["cudagraph_capture_sizes"], [1, 512])
            _write_quick_arm(run, arm, plan, drift=drift)

        self.enterContext(patch.object(lab, "doctor", return_value={"extensions": {}}))
        self.enterContext(patch.object(lab, "execute", execute))
        for shared in (False, True):
            calls.clear()
            ids = ["gdn", "moe"] if shared else ["gdn"]
            folder = quick_submissions.screen(ids, "0,1", shared=shared, fast_start=True, compact_graphs=True)
            self.assertEqual(calls, ["R0", "00-0-B1", "00-0-B1", "R1"] if shared else ["R0", "00-0-B1"])
            summary = lab.read(folder / "quick.json")
            self.assertEqual(summary["compact_graphs"], [1, 512])
            self.assertEqual(len(summary["graph_sha256"]), len(calls))
            self.assertIsNone(summary["acceptance_passed"])
            self.assertEqual(len(quick_value.load_batch(folder)["rows"]), len(ids))
            graph = folder / next(iter(summary["graph_sha256"]))
            graph.write_text("{}")
            with self.assertRaisesRegex(ValueError, "证据已变化"):
                quick_value.load_batch(folder)
            (folder / "quick.json").write_text(json.dumps(dict(summary, graph_sha256={})))
            with self.assertRaisesRegex(ValueError, "摘要不完整"):
                quick_value.load_batch(folder)
        calls.clear()
        drift = True
        with self.assertRaisesRegex(ValueError, "实测图档位"):
            quick_submissions.screen(["gdn"], "0,1", fast_start=True, compact_graphs=True)
        self.assertEqual(calls, ["R0"])
        self.assertEqual(node.inspect_locks(self.locks), {})

    def test_overlapping_inspection_requires_r0_hit_and_same_metadata_for_comparison(self):
        import worker
        from tools.quick import quick_value

        self._use_local_lab()
        Path(self.node_cfg["runtime_env"]).touch()
        self._candidate("gdn", workload={"input_len": 1024})
        self._candidate("moe", workload={"input_len": 1024})
        calls = []
        miss = False

        def execute(run, arm, plan, **kwargs):
            calls.append(arm)
            _write_quick_arm(run, arm, plan)
            if arm == "R0":
                seed = run / "R0.modelinfo.json"
                save(seed, {"hash": "abc", "modelinfo": {"architecture": worker.MODEL_CLASS}})
                hit = plan.get("overlap_model_info") and not miss
                (run / "R0.log").write_text(
                    ("Quick model info wait 0.2 s\n" if hit else "") +
                    f"Loaded model info for class vllm.model_executor.models.qwen3_5.{worker.MODEL_CLASS}" +
                    (" from cache" if hit else "") + f"\nQuick model info captured {digest(seed)}\n"
                )

        self.enterContext(patch.object(lab, "doctor", return_value={"extensions": {}}))
        self.enterContext(patch.object(lab, "execute", execute))
        serial, overlap = [quick_submissions.screen(["gdn"], "0,1", fast_start=True, compact_graphs=True,
                                                    overlap_model_info=enable) for enable in (False, True)]
        self.assertEqual(calls, ["R0", "00-0-B1"] * 2)
        self.assertIsNone(quick_value.compare_iterations(serial, overlap)["acceptance_passed"])
        seed = overlap / "R0.modelinfo.json"
        old_digest = digest(seed)
        seed.write_text(json.dumps(dict(lab.read(seed), hash="other")))
        with self.assertRaisesRegex(ValueError, "启动记录不符"):
            quick_value.load_batch(overlap)
        log = overlap / "R0.log"
        log.write_text(log.read_text().replace(old_digest, digest(seed)))
        with self.assertRaisesRegex(ValueError, "模型描述不同"):
            quick_value.compare_iterations(serial, overlap)
        calls.clear()
        shared = quick_submissions.screen(["gdn", "moe"], "0,1", shared=True, fast_start=True,
                                          compact_graphs=True, overlap_model_info=True)
        self.assertEqual(calls, ["R0", "00-0-B1", "00-0-B1", "R1"])
        self.assertEqual(len(quick_value.load_batch(shared)["rows"]), 2)
        miss = True
        calls.clear()
        with self.assertRaisesRegex(ValueError, "命中记录"):
            quick_submissions.screen(["gdn"], "0,1", fast_start=True, overlap_model_info=True)
        self.assertEqual(calls, ["R0"])
        self.assertEqual(node.inspect_locks(self.locks), {})

    def test_quick_compile_cache_control_and_mismatch(self):
        self._use_local_lab()
        Path(self.node_cfg["runtime_env"]).touch()
        self._candidate("gdn")
        calls = []

        def execute(run, arm, plan, **kwargs):
            self.assertTrue(plan["engine"]["language_model_only"])
            save(run / f"{arm}.graph.json", GRAPH)
            calls.append((run.name, arm, plan["quick_compile_cache"]))
            write_arm(run / "0" / f"{arm}.jsonl", tokens=(2, 1) if mismatch and run.name == "default" else (1, 2))
            save(run / f"{arm}.command.json", {"exit_code": 0, "process_s": 210})
            save(run / f"{arm}.timing.json", {
                "engine_init_s": 160 if plan["quick_compile_cache"] else 150,
                "measurement_s": 25, "warmup_s": 4, "rounds": plan["rounds"],
            })

        with patch.object(lab, "doctor", return_value={"extensions": {}}), patch.object(lab, "execute", execute):
            mismatch = True
            with self.assertRaisesRegex(ValueError, "关闭编译缓存后的基线"):
                quick_submissions.screen(["gdn"], "0,1", text_only=True, compile_cache="check")
            self.assertEqual([arm for _, arm, _ in calls], ["R0", "R0"])
            failed = next((self.runs / ".quick/submissions").iterdir())
            self.assertFalse(lab.read(failed / "compile_cache_check.json")["tokens_match"])
            self.assertFalse((failed / "quick.json").exists())
            self.assertEqual(node.inspect_locks(self.locks), {})
            calls.clear()
            mismatch = False
            folder = quick_submissions.screen(["gdn"], "0,1", shared=True, text_only=True, compile_cache="check")
            self.assertEqual(calls, [
                ("default", "R0", True), ("baseline", "R0", False),
                ("candidate-00", "00-0-B1", False), ("baseline", "R1", False),
            ])
            self.assertEqual(lab.read(folder / "quick.json")["engine_starts"], 4)
            summary = startup.report(folder)
            self.assertEqual(summary["shared_screen"]["extra_control_starts"], 1)
            self.assertEqual(summary["observed_process_card_min"], 28)
            self.assertIsNone(summary["text_check"])
            self.assertTrue(summary["compile_cache_check"]["tokens_match"])
            self.assertEqual(summary["compile_cache_check"]["costs"]["no_compile_cache"]["engine_init_s"], 150)
            calls.clear()
            quick_submissions.screen(["gdn"], "0,1", text_only=True, compile_cache="off")
            self.assertEqual([(arm, enabled) for _, arm, enabled in calls], [("R0", False), ("00-0-B1", False)])

    def test_text_only_mismatch_stops_before_patch(self):
        self._use_local_lab()
        Path(self.node_cfg["runtime_env"]).touch()
        self._candidate("gdn")
        calls = []

        def execute(run, arm, plan, **kwargs):
            calls.append(arm)
            save(run / f"{arm}.graph.json", GRAPH)
            write_arm(run / "0" / f"{arm}.jsonl", tokens=(1, 3) if run.name == "default" else (1, 2))
            save(run / f"{arm}.command.json", {"process_s": 200})
            save(run / f"{arm}.timing.json", {"engine_init_s": 150})

        with (
            patch.object(lab, "doctor", return_value={"extensions": {}}),
            patch.object(lab, "execute", execute),
            self.assertRaisesRegex(ValueError, "纯文本基线"),
        ):
            quick_submissions.screen(["gdn"], "0,1", shared=True, check_text=True)
        self.assertEqual(calls, ["R0", "R0"])
        folder = next((self.runs / ".quick/shared").iterdir())
        self.assertFalse(lab.read(folder / "text_check.json")["tokens_match"])
        self.assertTrue((folder / "failures.jsonl").is_file())
        self.assertFalse((folder / "quick.json").exists())
        self.assertEqual(node.inspect_locks(self.locks), {})

    def test_quick_requires_same_completed_prefix_for_gain(self):
        for name in ("R0", "R1", "00-0-B1"):
            save(self.runs / f"{name}.graph.json", GRAPH)
        wl = {"phase": "decode", "primary": "tpot_s", "batch": 1, "input_len": 32, "output_len": 2,
              "decode_steps": 1, "rounds": 3, "noise_floor": 0.01, "blocks": 2, "submission_id": "m"}
        workloads = [dict(wl, input_len=n) for n in (32, 64, 96)]
        refs = {}
        for i, workload in enumerate(workloads):
            folder = self.runs / str(i)
            folder.mkdir()
            refs[hub.workload_sha256(workload)] = folder
            for arm in ("R0", "R1", "00-0-B1"):
                write_arm(folder / f"{arm}.jsonl", tpot=0.9 if candidate(arm) else 1)

        # The last position matches even when the first two workloads are reversed.
        a, b, c = workloads
        for order in ([b, a, c], [a, a, c]):
            rows = quick_submissions.results(self.runs, {"screen_workloads": order}, refs)
            self.assertIsNone(rows[2]["gain_vs_R0"])
            self.assertEqual(rows[2]["next"], "incomparable_order")
        plan = {"screen_workloads": workloads}
        for arm in ("00-0-B1", "R1"):
            path = self.runs / "0" / f"{arm}.jsonl"
            write_arm(path, tokens=(1, 3), n=1)
            rows = quick_submissions.results(self.runs, plan, refs)
            self.assertTrue(rows[0]["mismatches" if candidate(arm) else "reference_mismatches"])
            self.assertEqual([r["gain_vs_R0"] for r in rows], [None] * 3)
            if candidate(arm):
                self.assertIsNone(quick_submissions.results(self.runs, plan)[1]["gain_vs_R0"])
            write_arm(path)

    def test_shared_quick_suppresses_drift_and_rejects_different_inputs(self):
        for name in ("R0", "R1", "00-0-B1"):
            save(self.runs / f"{name}.graph.json", GRAPH)
        wl = {"phase": "decode", "primary": "tpot_s", "batch": 1, "input_len": 32, "output_len": 2,
              "decode_steps": 1, "rounds": 3, "noise_floor": 0.01, "blocks": 2, "submission_id": "m"}
        plan = {"screen_workloads": [wl]}
        folder = self.runs / "0"
        folder.mkdir()
        refs = {hub.workload_sha256(wl): folder}
        write_arm(folder / "R0.jsonl")
        write_arm(folder / "00-0-B1.jsonl", tpot=0.9)
        for time, expected in [(1.01, True), (1.02, False), (0.98, False)]:
            write_arm(folder / "R1.jsonl", tpot=time)
            row = quick_submissions.results(self.runs, plan, refs)[0]
            self.assertEqual(row["reference_stable"], expected)
            self.assertEqual(row["gain_vs_R0"] is not None, expected)
        write_arm(folder / "R1.jsonl", prompt="wrong")
        with self.assertRaisesRegex(ValueError, "输入不一致"):
            quick_submissions.results(self.runs, plan, refs)
