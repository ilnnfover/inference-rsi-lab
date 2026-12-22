"""Run the development pipeline offline, including the real JSONL and verdict readers."""

import json
import os
from contextlib import nullcontext
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import lab
import hub
import node
import worker
from evidence import candidate, digest, evidence_files, save
from tools import operator_replay as replay, pipeline


GRAPH = dict(cudagraph_mode="FULL_AND_PIECEWISE", cudagraph_capture_sizes=[1, 2, 4],
             max_cudagraph_capture_size=4)


class Pipeline(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        env = self.root / "env.sh"
        env.touch()
        self.cfg = dict(lab.NODE_CFG, runtime_env=str(env), locks_dir=self.root / "locks",
                        workspaces_dir=self.root / "ws", local_parent=None)
        self.clean = self.root / "clean"
        self.calls = []
        self.patches = {self.clean: b""}
        self.speed, self.drift, self.mismatch = 0.9, 1, False
        self.inspection_hit = True
        self.control_speed, self.graph = None, GRAPH
        self.enterContext(patch.multiple(
            lab, RUNS=self.root, NODE_CFG=self.cfg, snapshot=self.snapshot, execute=self.execute,
            git=self.git, reference_source=lambda *a, **kw: nullcontext(self.clean)))
        self.enterContext(patch.object(lab.catalog, "review", side_effect=self.review))
        self.enterContext(patch.object(hub, "HUB", self.root / "hub"))
        self.enterContext(patch.object(lab, "ENGINE", lab.ENGINE))

    def snapshot(self, plan, engine=None, host=None):
        pin = lab.catalog.read("baseline")
        return dict(commit=pin["development"], host_commit=pin["host"], source=str(engine or lab.ENGINE))

    def git(self, engine, *args):
        if args == ("ls-files", "--others", "--exclude-standard"):
            return b""
        if "--name-only" in args:
            return b"vllm_ascend/ops/a.py\0"
        self.assertEqual(args, ("diff", "--binary", "HEAD"))
        return self.patches[engine]

    def review(self, engine, diag, change, phase, **kwargs):
        return dict(flag=change["flag"], target=diag["target"].removeprefix("vllm_ascend/"),
                    method=diag["method"].casefold())

    def create(self, name="one", target="norm", phase="decode", flag=None, **overrides):
        run = self.root / name
        run.mkdir()
        engine = node.workspace_engine(name, self.cfg)
        flag = flag or f"qwen35_{name}"
        config = engine / "vllm_ascend/ascend_config.py"
        config.parent.mkdir(parents=True)
        config.write_text(f"{flag}: bool = False\n")
        self.patches[engine] = f"patch-{name}".encode()
        prefill = phase == "prefill"
        plan = dict(mode="live", phase=phase, workspace=name, devices="0,1", engine=lab.engine_config(),
                    environment=self.snapshot(None, engine), node=dict(node_id="node", agent_id="test"),
                    baseline=lab.catalog.switches(), order=lab.schedule(1), batch=1, input_len=1024,
                    output_len=1 if prefill else 128, decode_steps=None if prefill else 32,
                    rounds=3, blocks=1, noise_floor=.01, primary="ttft_s" if prefill else "tpot_s")
        plan.update(overrides)
        save(run / "plan.json", plan)
        save(run / "profile.graph.json", GRAPH)
        save(run / "alignment.json", dict(status="anchored", groups=[dict(context=[phase])]))
        save(run / "inputs.json", evidence_files(run))
        save(run / "diagnosis.json", dict(target=f"vllm_ascend/ops/{target}.py", method="Fuse"))
        save(run / "change.json", dict(change="implemented", test="unit", action="new",
                                       numerical_passed=True, flag=flag))
        with pipeline.workspace(name):
            save(run / "review.json", lab.proposal(run))
        return run

    def execute(self, folder, arm, plan, *, source=None, engine=None):
        self.assertTrue(node._HELD_LOCKS)
        self.calls.append((arm, source or engine or lab.ENGINE, plan))
        if arm in ("R0", "R1"):
            self.assertEqual(source, self.clean)
            settings = plan["baseline"]
        else:
            settings = lab.read(folder / "arms.json")["B1" if candidate(arm) else "B0"]
        save(folder / f"{arm}.settings.json", settings)
        if "compact_graphs" in plan:
            config = SimpleNamespace(**plan["engine"]["compilation_config"], max_cudagraph_capture_size=512)
            worker.record_graph_config(folder, arm, config)
        else:
            save(folder / f"{arm}.graph.json", self.graph if candidate(arm) else GRAPH)
        save(folder / f"{arm}.command.json", {"exit_code": 0, "devices": plan["devices"], "process_s": .00005})
        save(folder / f"{arm}.timing.json", {"before_engine_s": .00002, "engine_init_s": .00001, "warmup_s": .00001,
                                            "measurement_s": .00001, "rounds": plan["rounds"]})
        if arm == "R0" and plan.get("overlap_model_info"):
            seed = folder / "R0.modelinfo.json"
            save(seed, {"hash": "module", "modelinfo": {"architecture": worker.MODEL_CLASS}})
            hit = " from cache" if self.inspection_hit else ""
            (folder / "R0.log").write_text(
                "Quick model info wait 0.000012 s\n"
                f"Loaded model info for class vllm.model_executor.models.qwen3_5.{worker.MODEL_CLASS}{hit}\n"
                f"Quick model info captured {digest(seed)}\n")
        for i, wl in enumerate(plan.get("screen_workloads", [plan])):
            dest = folder / str(i) if plan.get("quick") else folder
            length = wl["output_len"]
            speed = self.speed if candidate(arm) else self.drift if arm == "R1" else 1
            if i and candidate(arm) and self.control_speed:
                speed = self.control_speed
            token = int(self.mismatch and candidate(arm))
            req = dict(tokens=[token] * length, ttft_s=speed, e2e_s=length * speed)
            elapsed = req["e2e_s"] + .01 * speed
            with (dest / f"{arm}.jsonl").open("x") as f:
                for n in range(wl["rounds"]):
                    print(json.dumps(dict(round=n, batch=wl["batch"], requests=[req] * wl["batch"],
                                          elapsed_s=elapsed, output_tokens_per_s=wl["batch"] * length / elapsed,
                                          input_tokens_per_s=wl["batch"] * wl["input_len"] / elapsed,
                                          prompt_sha256="input")), file=f)

    def test_matrix_and_cli(self):
        self.create()
        self.create("attn", "attention")
        self.create("linear", "linear", flag=replay.FLAG, batch=32, output_len=64)
        self.create("prefill", "gdn", phase="prefill", input_len=4096)
        with patch.object(lab, "_print_json") as output:
            lab._main(["pipeline", "plan", "one", "attn", "linear"])
        plan = output.call_args.args[0]
        one, attn, linear = plan["candidates"]
        self.assertEqual([w["case"] for w in one["workloads"]], ["source", "D2", "D4"])
        self.assertEqual([w["case"] for w in attn["workloads"]], ["source", "D3", "D7"])
        self.assertEqual([w["case"] for w in linear["workloads"]], ["source", "D5", "D6"])
        self.assertTrue(linear["replay_supported"])
        self.assertEqual(linear["workloads"][0]["output_len"], 64)
        self.assertEqual(len(plan["workloads"]), 8)
        self.assertEqual(plan["quick_starts"], 5)
        pre = pipeline.plan_batch(["prefill"])["candidates"][0]
        self.assertEqual([w["case"] for w in pre["workloads"]], ["source", "P2", "P3"])
        self.assertFalse(self.calls)
        self.assertFalse((self.root / ".pipeline").exists())

    def test_budget_charges_shared_screen_once_and_respects_separate_formal_blocks(self):
        self.create()
        run = self.create("two", task_id="task")
        hub.create_task("task", title="quick", phase="decode", workload=lab.read(run / "plan.json"),
                        lock_workload=True, confirm_settings={"blocks": 5})
        with patch.object(lab, "_print_json") as output:
            lab._main(["pipeline", "plan", "one", "two"])
        budget = output.call_args.args[0]["budget"]
        self.assertEqual(budget["formal_starts_by_run"], {"one": 10, "two": 22})
        self.assertEqual(budget["quick_starts"], 4)
        self.assertEqual(budget["total_starts_if_all_advance"], 36)
        self.assertEqual(budget["break_even_fraction_of_formal_starts"], 4 / 32)
        self.assertEqual((budget["handoff_starts"], budget["optional_development_starts"]), (0, 16))
        self.assertFalse(self.calls)
        self.assertFalse((self.root / ".pipeline").exists())
        frozen = pipeline.plan_batch(["two"])
        self.assertNotIn("budget", frozen)
        (run / "plan.json").write_text("{}")
        with self.assertRaisesRegex(ValueError, "变化"):
            pipeline.preview_budget(frozen)

    def test_reject_incompatible_or_dynamic(self):
        self.create()
        self.create("other", devices="2,3")
        self.create("pre", phase="prefill")
        for args in (["one", "other"], ["pre", "one"], ["one", "one"], ["../one"]):
            with self.assertRaises(ValueError):
                pipeline.plan_batch(args)
        for opts in (dict(limit=0), dict(cases=["M1"]), dict(cases=["P1"]), dict(cases=["D7", "D7"])):
            with self.assertRaises(ValueError):
                pipeline.plan_batch(["one"], **opts)
        self.create("small", "linear", engine=dict(lab.engine_config(), max_num_seqs=32))
        entry = pipeline.plan_batch(["small"])["candidates"][0]
        self.assertEqual(set(entry["skipped"]), {"D5", "D6"})
        with self.assertRaises(ValueError):
            pipeline.plan_batch(["small"], cases=["D6"])

    def _light_step(self, name="one"):
        before = evidence_files(self.root)
        with patch.object(node, "acquire_devices", side_effect=AssertionError("next must be read-only")):
            row, = lab.progress.next_runs(self.root, name, self.cfg["locks_dir"], [])
        self.assertEqual(before, evidence_files(self.root))
        return row

    def _screen_cli(self, *args):
        with patch.object(lab, "_print_json") as output:
            lab._main(["pipeline", "screen", "one", "--limit", "1", "--min-e2e-gain", *args])
        return output.call_args.args[0]["candidates"][0]

    def test_legacy_quick_keeps_diagnostics_out_of_pipeline_attempts(self):
        run = self.create()
        before = evidence_files(run)
        args = ["verify", "one", "--workspace", "one", "--quick"]
        lab._main(args)
        (trial,) = (self.root / ".quick" / "one").glob("trial-*")
        self.assertEqual([arm for arm, _, _ in self.calls], ["R0", "00-0-B1"])
        summary = lab.read(trial / "quick.json")
        self.assertEqual(summary["order"], ["R0", "00-0-B1"])
        self.assertEqual(summary["next"], "needs_full_verify")
        self.assertIsNone(summary["acceptance_passed"])
        (note,) = (self.root / ".experience").glob("*.json")
        self.assertEqual(lab.read(note)["evidence_sha256"], digest(trial / "quick.json"))
        with (
            patch.object(lab, "execute", side_effect=RuntimeError("stopped")),
            self.assertRaisesRegex(RuntimeError, "stopped"),
        ):
            lab._main(args)
        (failed,) = trial.parent.glob("trial-*/failures.jsonl")
        self.assertNotEqual(failed.parent, trial)
        self.assertFalse((failed.parent / "quick.json").exists())
        with self.assertRaisesRegex(ValueError, "未找到.*预筛登记"):
            pipeline.handoff("one")
        self.assertFalse((self.root / ".pipeline").exists())
        self.assertEqual(evidence_files(run), before)

    def test_quick_gate_and_read_only_next_skip_developer_measurements(self):
        self.create(task_id="test")
        hub.create_task("test", title="quick", phase="decode")
        hub.claim_task("test", author=node.identity(self.cfg))
        self.assertEqual(self._light_step()["command"], "python lab.py pipeline screen one")
        row = self._screen_cli("0.03")
        self.assertAlmostEqual(row["mean_e2e"]["gain"], .10)
        self.assertEqual(row["next_step"], "submit --from-quick")
        self.assertEqual((row["handoff_starts"], row["optional_development_starts"]), (0, 8))
        step = self._light_step()
        self.assertEqual(step["command"], "python lab.py submit one --task test --from-quick")
        self.assertFalse(step["needs_npu"])
        with patch.object(lab, "_print_json"):
            lab._main(["submit", "one", "--task", "test", "--from-quick", "--id", "light"])
        sub, path = hub.load_submission("light")
        summary = sub["evidence_digests"]["quick_screening"]
        self.assertEqual(summary["mean_e2e"], row["mean_e2e"])
        self.assertIsNone(sub["dev_result"])
        self.assertIn("平均整请求耗时", (path.parent / "REPORT.md").read_text())
        self.assertEqual(self._light_step()["stage"], "submitted")
        self.assertEqual([arm for arm, *_ in self.calls], ["R0", pipeline.B1])
        for invalid in ({"min_gain": .10}, {"gain": .30}, {"b1_s": 0}, {"r0_s": True}):
            changed = dict(summary, mean_e2e=dict(summary["mean_e2e"], **invalid))
            with self.assertRaisesRegex(ValueError, "整请求"):
                hub._validate_quick_screening(changed, sub["workload"], sub["evidence_digests"]["files"],
                                              sub["patch_sha256"])

    def test_released_or_submitted_work_is_not_recommended_again(self):
        self.create(task_id="test")
        hub.create_task("test", title="quick", phase="decode")
        owner = node.identity(self.cfg)
        claim = hub.claim_task("test", author=owner)
        self._screen_cli("0.03")
        hub.update_claim("test", claim["claim_id"], status="released", author=owner, note="service gate")
        row = self._light_step()
        self.assertEqual(row["stage"], "inspect")
        self.assertEqual(row["command"], "python lab.py board")
        hub.claim_task("test", author=owner)
        pipeline.verify("one")
        with pipeline.workspace("one"):
            lab.submit_run("one", task_id="test", submission_id="audited")
        self.assertEqual(self._light_step()["stage"], "submitted")
        self.assertEqual(len(self.calls), 10)

    def test_e2e_gate_uses_arithmetic_mean_and_rejects_equality(self):
        self.create(task_id="test")
        for value in ("nan", "inf", "-0.1", "1", "3"):
            with self.assertRaisesRegex(ValueError, "门槛"):
                self._screen_cli(value)
        self.assertFalse(self.calls)
        self.assertFalse((self.root / ".pipeline").exists())
        self.speed = .97
        self.assertEqual(self._screen_cli("0.03")["recommendation"], "defer")
        self.speed = .96
        # Two of three requests improve by 4%, the third regresses by 1%.
        def outlier(folder, arm, plan, **kwargs):
            self.execute(folder, arm, plan, **kwargs)
            if arm == pipeline.B1:
                path = folder / "0" / f"{arm}.jsonl"
                rows = [json.loads(line) for line in path.read_text().splitlines()]
                last = rows[-1]
                last["requests"][0].update(ttft_s=1.01, e2e_s=128 * 1.01)
                last["elapsed_s"] = 130
                last.update(output_tokens_per_s=128 / 130, input_tokens_per_s=1024 / 130)
                path.write_text("".join(json.dumps(row) + "\n" for row in rows))

        with patch.object(lab, "execute", outlier):
            row = self._screen_cli("0.03")
        self.assertAlmostEqual(row["cases"][0]["gain_vs_R0"], .04)
        self.assertAlmostEqual(row["mean_e2e"]["gain"], .07 / 3)
        self.assertEqual(row["recommendation"], "defer")
        self.assertEqual(self._light_step()["stage"], "defer")
        with self.assertRaisesRegex(ValueError, "defer"):
            pipeline.handoff("one")
        self.assertEqual(len(self.calls), 4)

    def test_latest_incomplete_or_incomparable_never_suggests_a_new_measurement(self):
        self.create(task_id="test")
        self._screen_cli("0.03")
        self.mismatch = True
        row = self._screen_cli("0.03")
        self.assertEqual(row["recommendation"], "blocked")
        self.assertNotIn("mean_e2e", row)
        self.assertEqual(self._light_step()["stage"], "inspect")
        trial, _ = pipeline._register_attempt(self.root / ".pipeline", ["one"])
        with node.acquire_devices(["0", "1"], dict(run=trial.name, stage="pipeline-quick"), self.cfg["locks_dir"]):
            self.assertEqual(self._light_step()["stage"], "running")
        self.assertEqual(self._light_step()["stage"], "inspect")
        self.assertIsNone(self._light_step()["command"])

    def test_older_reports_replay_with_original_budget(self):
        self.create()
        batch = pipeline.plan_batch(["one"], limit=1)
        entry, = batch["candidates"]
        entry["formal_order"] = entry.pop("optional_development_order")
        del entry["handoff_starts"]
        folder = pipeline.screen(batch)
        row, = pipeline.report("one", folder.name)["candidates"]
        self.assertEqual(row["formal_starts"], 8)
        self.assertNotIn("mean_e2e", row)
        self.assertNotIn("next_step", row)

    def test_single_then_fresh_formal(self):
        run = self.create()
        before = evidence_files(run)
        trial = pipeline.screen(pipeline.plan_batch(["one"], fast_start=True))
        self.assertEqual(before, evidence_files(run))
        self.assertEqual([a for a, *_ in self.calls], ["R0", pipeline.B1])
        self.assertFalse(self.calls[1][2]["quick_compile_cache"])
        result = pipeline.report("one", trial.name)
        self.assertNotIn("overlap_model_info", result)
        self.assertAlmostEqual(result["r0_startup"]["frontend_to_ready_s"], .00003)
        self.assertIsNone(result["r0_startup"]["model_info_wait_s"])
        self.assertNotIn("r0_startup", lab.read(trial / "report.json"))
        self.assertEqual(result["quick"]["starts"], 2)
        self.assertIsNone(result["acceptance_passed"])
        self.assertEqual(result["candidates"][0]["recommendation"], "verify")
        self.assertEqual(result["candidates"][0]["replay"]["reason"], "unsupported")
        verdict = pipeline.verify("one")
        self.assertEqual(verdict["verdict"], "review_signal")
        self.assertEqual([a for a, *_ in self.calls[2:]], lab.schedule(1))
        self.assertFalse(any("quick" in p or "quick_compile_cache" in p or "language_model_only" in p["engine"]
                             for _, _, p in self.calls[2:]))
        sub = dict(submission_id="real", dev_result=dict(manifest_sha256=digest(run / "manifest.json")))
        sub["patch_sha256"] = digest(run / "candidate.patch")
        record = dict(submission_id="real", independent=True, verdict="review_signal",
                      patch_sha256=sub["patch_sha256"], attribution_verdict="verified_faster")
        with (patch.object(lab.hub, "list_submissions", return_value=[sub]),
              patch.object(lab.hub, "load_submission", return_value=(sub, None)),
              patch.object(lab.hub, "list_verifications", return_value=[record])):
            formal = pipeline.report("one")["formal"]
            self.assertEqual(formal["submissions"], ["real"])
            self.assertEqual(formal["confirmations"][0]["attribution_verdict"], "verified_faster")

    def test_overlap_cli_retains_profile_grid_and_checks_actual_r0_record(self):
        run = self.create()
        before = evidence_files(run)
        args = ["one", "--limit", "1", "--overlap-model-info"]
        for command in ("plan", "screen"):
            with self.assertRaisesRegex(ValueError, "--fast-start"):
                lab._main(["pipeline", command, *args])
        self.assertFalse((self.root / ".pipeline").exists())
        with patch.object(lab, "_print_json") as output:
            lab._main(["pipeline", "plan", *args, "--fast-start"])
            self.assertTrue(output.call_args.args[0]["overlap_model_info"])
            self.assertFalse(self.calls)
            lab._main(["pipeline", "screen", *args, "--fast-start"])
        self.assertEqual([arm for arm, *_ in self.calls], ["R0", pipeline.B1])
        self.assertEqual(evidence_files(run), before)
        result = pipeline.report("one")
        self.assertTrue(result["overlap_model_info"])
        self.assertEqual(result["r0_startup"]["model_info_wait_s"], .000012)
        self.assertAlmostEqual(result["r0_startup"]["frontend_to_ready_s"], .00003)
        self.assertEqual(result["quick"]["starts"], 2)
        trial = self.root / ".pipeline" / result["trial"]
        dest = trial / "candidate-0"
        self.assertEqual(lab.read(dest / "plan.json")["engine"],
                         dict(lab.engine_config(), language_model_only=True, safetensors_load_strategy="lazy"))
        self.assertEqual(lab.read(dest / "R0.graph.json"), lab.read(run / "profile.graph.json"))
        self.assertEqual(pipeline.verify("one")["verdict"], "review_signal")
        self.assertTrue(all("overlap_model_info" not in p for _, _, p in self.calls[2:]))
        seed = dest / "R0.modelinfo.json"
        seed.write_text(json.dumps(dict(lab.read(seed), hash="other")))
        with self.assertRaisesRegex(ValueError, "模型描述与启动记录不符"):
            pipeline.recompute(trial)

    def test_overlap_rejects_custom_graph_plans_and_changed_inspection_flags(self):
        for name, override in (("custom", {"worker_cls": "custom"}),
                               ("grid", {"compilation_config": {"cudagraph_capture_sizes": [1]}})):
            self.create(name, engine=lab.engine_config() | override)
            with self.assertRaisesRegex(ValueError, "默认图配置"):
                pipeline.plan_batch([name], fast_start=True, overlap_model_info=True)
        self.assertFalse(self.calls)
        self.create()
        trial = pipeline.screen(pipeline.plan_batch(["one"], limit=1, fast_start=True, overlap_model_info=True))
        for name in ("quick.json", "pipeline.json", "candidate-0/plan.json"):
            path = trial / name
            old = path.read_bytes()
            payload = lab.read(path)
            del payload["overlap_model_info"]
            path.write_text(json.dumps(payload))
            with self.assertRaisesRegex(ValueError, "模型描述"):
                pipeline.recompute(trial)
            path.write_bytes(old)
        self.assertTrue(pipeline.report("one")["overlap_model_info"])

    def test_shared_overlap_only_seeds_eligible_candidates_and_clean_tail(self):
        self.create()
        self.create("two")
        for eligible in (True, False):
            with patch.object(pipeline.quick, "can_reuse_model_info", side_effect=[False, eligible]):
                batch = pipeline.plan_batch(["one", "two"], limit=1, fast_start=True, overlap_model_info=True)
                trial = pipeline.screen(batch)
            self.assertEqual([arm for arm, *_ in self.calls], ["R0", pipeline.B1, pipeline.B1, "R1"])
            self.assertTrue(self.calls[-1][2]["reuse_model_info"])
            result = pipeline.report("two")
            self.assertEqual(result["quick"]["starts"], 4)
            self.assertEqual(result["r0_startup"]["model_info_wait_s"], .000012)
            self.assertFalse((trial / "candidate-0/R0.modelinfo.json").exists())
            seed = trial / "candidate-1/R0.modelinfo.json"
            self.assertEqual(seed.exists(), eligible)
            if eligible:
                self.assertEqual(digest(seed), digest(trial / "baseline/R0.modelinfo.json"))
                seed.write_text("{}")
                with self.assertRaisesRegex(ValueError, "证据已变化"):
                    pipeline.recompute(trial)
            self.calls.clear()

    def test_failed_inspection_stops_before_candidate_and_prevents_handoff(self):
        self.create()
        self.inspection_hit = False
        with self.assertRaisesRegex(ValueError, "命中记录"):
            pipeline.screen(pipeline.plan_batch(["one"], fast_start=True, overlap_model_info=True))
        self.assertEqual([arm for arm, *_ in self.calls], ["R0"])
        self.assertEqual(node.inspect_locks(self.cfg["locks_dir"]), {})
        with self.assertRaisesRegex(ValueError, "未完成"):
            pipeline.handoff("one")

    def test_report_preserves_older_screen_without_frontend_timing(self):
        self.create()

        def old_worker(folder, arm, plan, **kwargs):
            self.execute(folder, arm, plan, **kwargs)
            path = folder / f"{arm}.timing.json"
            timing = lab.read(path)
            del timing["before_engine_s"]
            path.write_text(json.dumps(timing))

        with patch.object(lab, "execute", old_worker):
            trial = pipeline.screen(pipeline.plan_batch(["one"], limit=1, fast_start=True))
        frozen = evidence_files(trial)
        self.assertEqual(pipeline.report("one"), lab.read(trial / "report.json"))
        self.assertEqual(evidence_files(trial), frozen)

    def test_shared_reference_and_drift(self):
        self.create()
        self.create("two", batch=8)
        self.drift = 1.05
        batch = pipeline.plan_batch(["one", "two"])
        self.assertEqual(len(batch["workloads"]), 3)
        pipeline.screen(batch)
        self.assertEqual([a for a, *_ in self.calls], ["R0", pipeline.B1, pipeline.B1, "R1"])
        self.assertEqual([p for _, p, _ in self.calls[1:3]], [node.workspace_engine(w, self.cfg)
                                                              for w in ("one", "two")])
        result = pipeline.report("two")
        self.assertEqual(result["quick"]["starts"], 4)
        self.assertEqual(result["total_card_minutes"], result["quick"]["card_minutes"])
        for row in result["candidates"]:
            self.assertEqual(row["recommendation"], "blocked")
            self.assertEqual(row["cases"][0]["next"], "unstable_reference")
        with self.assertRaisesRegex(ValueError, "不可比"):
            pipeline.verify("one", audit=True)

    def test_quick_handoff_skips_developer_arms_and_preserves_confirmation(self):
        self.create()
        run = self.create("two", batch=8)
        task = hub.create_task("test", title="quick", phase="decode", workload=lab.read(run / "plan.json"),
                               lock_workload=True, confirm_settings={"blocks": 3})
        hub.claim_task("test", author=node.identity(self.cfg))
        folder = pipeline.screen(pipeline.plan_batch(["one", "two"], limit=1))
        before = evidence_files(run)
        with patch.object(lab, "_print_json"):
            lab._main(["submit", "two", "--task", "test", "--id", "sample", "--from-quick"])
        self.assertEqual([a for a, *_ in self.calls], ["R0", pipeline.B1, pipeline.B1, "R1"])
        self.assertEqual(evidence_files(run), before)
        sub, path = hub.load_submission("sample")
        self.assertIsNone(sub["dev_result"])
        self.assertEqual(path.read_bytes(), b"patch-two")
        quick = sub["evidence_digests"]["quick_screening"]
        self.assertEqual(quick["manifest_sha256"], digest(folder / "manifest.json"))
        self.assertAlmostEqual(quick["gain_vs_R0"], .10)
        self.assertIsNone(quick["acceptance_passed"])
        markdown = (path.parent / "REPORT.md").read_text()
        self.assertIn("Quick 预筛", markdown)
        self.assertIn("Dev Verdict | `quick_screen", markdown)
        self.assertNotIn("未本地计时", markdown)
        lab.report_mod.verify_report("sample")
        listed, = lab.report_mod.list_reports(verdict="quick_screen")
        self.assertEqual(listed["submission_id"], "sample")
        self.assertEqual(hub.compare_task("test")["leaderboard"][0]["dev_verdict"], "quick_screen")
        self.assertEqual(pipeline.report("two")["handoff"]["submissions"], ["sample"])
        self.assertNotIn("handoff", pipeline.report("one"))
        self.assertEqual(hub.evaluate_submission(sub, [], task)["stage"], "verify")
        pending, = hub.board()["mode_c_verification_queue"]
        self.assertEqual(pending["screening"]["verdict"], "quick_screen")
        self.assertEqual(pending["dev_verdict"], "quick_screen")
        preflight = lab._preflight_verification("sample", agent="other")
        self.assertEqual(preflight[4]["blocks"], 3)
        quick["gain_vs_R0"] = 1
        (path.parent / "submission.json").write_text(json.dumps(sub))
        with self.assertRaisesRegex(ValueError, "绑定"):
            hub.load_submission("sample")

    def test_board_quarantines_invalid_screens_before_first_verification(self):
        self.create()
        hub.create_task("test", title="quick", phase="decode")
        hub.claim_task("test", author=node.identity(self.cfg))
        pipeline.screen(pipeline.plan_batch(["one"], limit=1))
        with pipeline.workspace("one"):
            lab.submit_run("one", task_id="test", submission_id="one", from_quick=True)
        sub, patch_path = hub.load_submission("one")
        path = patch_path.parent / "submission.json"
        data = sub["evidence_digests"]
        quick = data["quick_screening"]
        incomplete = {k: v for k, v in quick.items() if k != "gain_vs_R0"}
        for broken, rebind in ((dict(quick, gain_vs_R0=.99), False), (incomplete, False),
                               (dict(quick, overlap_model_info=True), True),
                               (dict(quick, fast_start=True, overlap_model_info=1), True),
                               (incomplete, True), (dict(quick, primary="ttft_s"), True),
                               (dict(quick, candidate_sha256="0" * 64), True)):
            with self.subTest(broken=broken, rebind=rebind):
                data["quick_screening"] = broken
                if rebind:
                    sub["binding_sha256"] = hub.submission_binding_sha256(sub)
                path.write_text(json.dumps(sub))
                with self.assertRaises(ValueError):
                    hub.load_submission("one")
                for leases in ({}, {"one": {"submission_id": "one"}}):
                    with patch.object(hub, "active_verifications", return_value=leases):
                        board = hub.board()
                    self.assertFalse(board["mode_c_verification_queue"])
                    action, = board["submission_actions"]
                    self.assertEqual(action["stage"], "inspect")
                    self.assertIsNone(action["screening"])
                    self.assertEqual(board["tasks"][0]["stage"], "inspect")

    def test_plain_patch_handoff_keeps_unmeasured_label(self):
        self.create()
        hub.create_task("test", title="code only", phase="decode")
        hub.claim_task("test", author=node.identity(self.cfg))
        with pipeline.workspace("one"):
            lab.submit_run("one", task_id="test", submission_id="one", pre_verify=True)
        _, path = hub.load_submission("one")
        self.assertIn("pre_verify (未本地计时)", (path.parent / "REPORT.md").read_text())
        self.assertEqual(lab.report_mod.list_reports()[0]["dev_verdict"], "pre_verify")
        self.assertIsNone(hub.board()["mode_c_verification_queue"][0]["screening"])

    def test_newer_token_mismatch_blocks_handoff_even_if_old_files_are_newer(self):
        self.create()
        self.create("two", batch=8)
        first = pipeline.screen(pipeline.plan_batch(["one", "two"], limit=1))
        self.mismatch = True
        second = pipeline.screen(pipeline.plan_batch(["one"], limit=1))
        # Restoring or copying the older evidence can change mtime without changing any digest.
        stamp = (second / "runs.json").stat().st_mtime_ns + 10_000_000_000
        os.utime(first / "runs.json", ns=(stamp, stamp))
        self.assertEqual(pipeline.report("one")["trial"], second.name)
        self.assertEqual(pipeline.report("one", first.name)["trial"], first.name)
        with pipeline.workspace("one"), self.assertRaisesRegex(ValueError, "不可比"):
            pipeline.handoff("one")
        with pipeline.workspace("two"):
            _, quick = pipeline.handoff("two")
            self.assertEqual(quick["trial"], first.name)
        (second / "runs.json").unlink()
        with self.assertRaisesRegex(ValueError, "证据已变化"):
            pipeline.handoff("one")

    def test_missing_attempt_order_requires_explicit_history_or_a_new_screen(self):
        self.create()
        trial = pipeline.screen(pipeline.plan_batch(["one"], limit=1))
        index = trial.parent / "attempts.json"
        registry = lab.read(index)
        registry["attempts"].pop()
        index.write_text(json.dumps(registry))
        with self.assertRaisesRegex(ValueError, "预筛登记校验失败"):
            pipeline.handoff("one")
        index.unlink()
        with self.assertRaisesRegex(ValueError, "预筛登记"):
            pipeline.handoff("one")
        self.assertEqual(pipeline.report("one", trial.name)["trial"], trial.name)

    def test_submission_rechecks_latest_attempt_after_replay(self):
        self.create()
        hub.create_task("test", title="quick", phase="decode")
        hub.claim_task("test", author=node.identity(self.cfg))
        pipeline.screen(pipeline.plan_batch(["one"], limit=1))
        original = pipeline.handoff

        def start_new_screen(name):
            ready = original(name)
            pipeline._register_attempt(self.root / ".pipeline", [name])
            return ready

        with (pipeline.workspace("one"), patch.object(pipeline, "handoff", side_effect=start_new_screen),
              self.assertRaisesRegex(ValueError, "最新预筛已变化")):
            lab.submit_run("one", task_id="test", submission_id="stale", from_quick=True)
        self.assertFalse((hub.HUB / "submissions/stale").exists())

    def test_defer_and_formal_feedback_keep_original_evidence_separate(self):
        run = self.create()
        self.speed = .999
        original = evidence_files(run)
        pipeline.screen(pipeline.plan_batch(["one"], limit=1))
        quick, = (self.root / ".experience").glob("*.json")
        row = lab.read(quick)
        self.assertEqual((row["stage"], row["recommendation"]), ("quick", "defer"))
        self.assertEqual(evidence_files(run), original)
        self.speed = .9
        pipeline.screen(pipeline.plan_batch(["one"], limit=1))
        pipeline.verify("one")
        rows = [lab.read(p) for p in (self.root / ".experience").glob("*.json")]
        self.assertEqual(sorted(r["stage"] for r in rows), ["measurement", "quick", "quick"])
        measurement, = [r for r in rows if r["stage"] == "measurement"]
        self.assertEqual(measurement["evidence_sha256"], digest(run / "manifest.json"))
        self.assertEqual(measurement["verdict"], "review_signal")
        self.assertIsNone(measurement["acceptance_passed"])

    def test_two_quick_starts_then_twelve_fresh_independent_arms(self):
        self.create()
        task = hub.create_task("test", title="quick", phase="decode")
        hub.claim_task("test", author=node.identity(self.cfg))
        pipeline.screen(pipeline.plan_batch(["one"], limit=1, fast_start=True, overlap_model_info=True))
        with pipeline.workspace("one"):
            lab.submit_run("one", task_id="test", submission_id="one", from_quick=True)

        def apply(engine, path, sha):
            self.assertEqual(digest(path), sha)
            config = engine / "vllm_ascend/ascend_config.py"
            config.parent.mkdir(parents=True)
            config.write_text("qwen35_one: bool = False\n")
            self.patches[engine] = path.read_bytes()
            return self.patches[engine]

        with (patch.object(node, "_prepare_workspace"),
              patch.object(lab.catalog, "audit", return_value=[]),
              patch.object(lab, "_apply_patch", side_effect=apply)):
            record = lab.verify_submission("one", run_name="confirmed", agent="other", devices="0,1")
        self.assertEqual([a for a, *_ in self.calls], ["R0", pipeline.B1, *lab.schedule(2, "patch")])
        self.assertTrue(all("quick" not in p and "overlap_model_info" not in p and "language_model_only" not in p["engine"]
                            for _, _, p in self.calls[2:]))
        self.assertTrue(record["independent"])
        sub, _ = hub.load_submission("one")
        self.assertTrue(sub["evidence_digests"]["quick_screening"]["overlap_model_info"])
        self.assertEqual(hub.evaluate_submission(sub, [record], task)["stage"], "attest")
        confirmation, = pipeline.report("one")["handoff"]["confirmations"]
        self.assertEqual(confirmation["verdict"], "review_signal")
        self.assertIsNone(confirmation["attribution_verdict"])

    def test_handoff_requires_latest_positive_screen_and_unchanged_patch(self):
        self.create()
        with pipeline.workspace("one"):
            for speed, control, mismatch, reason in (
                (.995, 1, False, "defer"), (.9, 1.05, False, "review_tradeoff"), (.9, 1, True, "不可比")
            ):
                self.speed, self.control_speed, self.mismatch = speed, control, mismatch
                pipeline.screen(pipeline.plan_batch(["one"], cases=["D2"]))
                with self.assertRaisesRegex(ValueError, reason):
                    pipeline.handoff("one")
            self.mismatch = False
            folder = pipeline.screen(pipeline.plan_batch(["one"], limit=1))
            self.patches[lab.ENGINE] = b"modified"
            with self.assertRaisesRegex(ValueError, "候选已变化"):
                pipeline.handoff("one")
            (folder / "candidate-0/0/R0.jsonl").write_text("")
            with self.assertRaisesRegex(ValueError, "证据已变化"):
                pipeline.handoff("one")

    def test_mismatch_blocks_even_audit(self):
        self.create()
        self.mismatch = True
        pipeline.screen(pipeline.plan_batch(["one"], limit=1))
        case = pipeline.report("one")["candidates"][0]["cases"][0]
        self.assertIsNone(case["gain_vs_R0"])
        self.assertEqual(case["next"], "inspect_tokens")
        with self.assertRaisesRegex(ValueError, "不可比"):
            pipeline.verify("one", audit=True)

    def test_weak_signal_can_be_audited(self):
        self.create()
        self.speed = .995
        pipeline.screen(pipeline.plan_batch(["one"], limit=1))
        with self.assertRaisesRegex(ValueError, "defer"):
            pipeline.verify("one")
        self.assertEqual(pipeline.verify("one", audit=True)["verdict"], "within_noise")

    def test_guard_regression_does_not_disappear_into_an_average(self):
        self.create()
        self.control_speed = 1.03
        pipeline.screen(pipeline.plan_batch(["one"], cases=["D2"]))
        row = pipeline.report("one")["candidates"][0]
        self.assertEqual(row["recommendation"], "review_tradeoff")
        self.assertGreater(row["cases"][0]["gain_vs_R0"], 0)
        self.assertLess(row["cases"][1]["gain_vs_R0"], 0)
        with self.assertRaisesRegex(ValueError, "review_tradeoff"):
            pipeline.verify("one")

    def full_grid(self):
        self.enterContext(patch.dict(GRAPH, cudagraph_capture_sizes=pipeline.quick_graphs.DEFAULT,
                                     max_cudagraph_capture_size=512))

    def test_compact_cli_retains_source_and_fresh_formal_default(self):
        self.full_grid()
        run = self.create(batch=32, output_len=64)
        before = evidence_files(run)
        args = ["one", "--fast-start", "--compact-graphs"]
        expected = [1, 2, 4, 8, 16, 24, 32, 80, 512]
        with patch.object(lab, "_print_json") as output:
            lab._main(["pipeline", "plan", *args])
            self.assertEqual(output.call_args.args[0]["compact_graphs"], expected)
            self.assertFalse(self.calls)
            lab._main(["pipeline", "screen", *args])
        result = pipeline.report("one")
        self.assertEqual(result["compact_graphs"], expected)
        self.assertEqual(result["quick"]["starts"], 2)
        self.assertEqual(result["candidates"][0]["recommendation"], "verify")
        self.assertEqual(before, evidence_files(run))
        dest = self.root / ".pipeline" / result["trial"] / "candidate-0"
        self.assertEqual(digest(dest / "source-profile.json"), digest(run / "profile.graph.json"))
        for arm, _, plan in self.calls:
            self.assertEqual(plan["engine"]["worker_cls"], pipeline.quick_graphs.WORKER)
            self.assertEqual(lab.read(dest / f"{arm}.graph.json")["cudagraph_capture_sizes"], expected)
            self.assertEqual(set(plan["compact_graphs"]), {"quick_graphs.py", "quick_graph_worker.py"})
        self.assertEqual(pipeline.verify("one")["verdict"], "review_signal")
        self.assertEqual([arm for arm, *_ in self.calls[2:]], lab.schedule(1))
        for _, _, plan in self.calls[2:]:
            self.assertNotIn("compact_graphs", plan)
            self.assertEqual(plan["engine"], lab.engine_config())

    def test_compact_shared_includes_all_tails_and_checks_r1(self):
        self.full_grid()
        self.create(batch=32, output_len=64)
        self.create("two", batch=32, input_len=2048)
        batch = pipeline.plan_batch(["one", "two"], limit=1, fast_start=True, compact_graphs=True)
        expected = [1, 2, 4, 8, 16, 24, 32, 80, 144, 512]
        self.assertEqual(batch["compact_graphs"], expected)
        trial = pipeline.screen(batch)
        self.assertEqual([arm for arm, *_ in self.calls], ["R0", pipeline.B1, pipeline.B1, "R1"])
        for _, _, plan in self.calls:
            self.assertEqual(plan["engine"]["compilation_config"]["cudagraph_capture_sizes"], expected)
        with pipeline.workspace("two"):
            _, handoff = pipeline.handoff("two")
        self.assertEqual(handoff["compact_graphs"], expected)
        self.assertIsNone(handoff["acceptance_passed"])
        # The 144 bucket covers a mixed step from the second source. A
        # portable record may add controls but cannot silently omit that step.
        entry = lab.read(trial / "pipeline.json")["candidates"][1]
        inputs = entry["binding"]
        source = entry["workloads"][0]
        hub._validate_quick_screening(handoff, source, inputs, inputs["patch_sha256"])
        without_tail = dict(handoff, compact_graphs=[n for n in expected if n != 144])
        with self.assertRaisesRegex(ValueError, "精简图档位"):
            hub._validate_quick_screening(without_tail, source, inputs, inputs["patch_sha256"])
        path = trial / "baseline/R1.graph.json"
        path.write_text(json.dumps(GRAPH))
        summary = lab.read(trial / "quick.json")
        summary["graph_sha256"]["baseline/R1.graph.json"] = digest(path)
        (trial / "quick.json").write_text(json.dumps(summary))
        with self.assertRaisesRegex(ValueError, "实测图档位"):
            pipeline.recompute(trial)
        with self.assertRaisesRegex(ValueError, "证据已变化"):
            pipeline.verify("two", audit=True)

    def test_compact_rejects_incompatible_input_before_devices(self):
        self.create()
        self.create("short", input_len=128)
        self.create("custom", engine=dict(lab.engine_config(), worker_cls="custom"))
        for name, fast in (("one", False), ("short", True), ("custom", True)):
            with self.subTest(name=name), self.assertRaises(ValueError):
                pipeline.plan_batch([name], fast_start=fast, compact_graphs=True)
        with patch.object(node, "acquire_devices") as devices:
            # A well-formed but non-default profile must not pass as a full source.
            with self.assertRaisesRegex(ValueError, "实测图档位"):
                pipeline.screen(pipeline.plan_batch(["one"], fast_start=True, compact_graphs=True))
            devices.assert_not_called()
        self.assertFalse(self.calls)

    def test_compact_mismatch_stops_before_candidate_and_invalidates_latest_attempt(self):
        self.full_grid()
        self.create(batch=8)
        batch = pipeline.plan_batch(["one"], fast_start=True, compact_graphs=True)
        original = worker.record_graph_config

        def unexpected_grid(folder, arm, config):
            original(folder, arm, SimpleNamespace(**GRAPH))

        with (patch.object(worker, "record_graph_config", side_effect=unexpected_grid),
              self.assertRaisesRegex(ValueError, "实测图档位")):
            pipeline.screen(batch)
        self.assertEqual([arm for arm, *_ in self.calls], ["R0"])
        with self.assertRaisesRegex(ValueError, "未完成"):
            pipeline.verify("one", audit=True)

    def test_compact_and_overlap_handoff_binds_grid_without_developer_abba(self):
        self.full_grid()
        run = self.create(batch=32, phase="prefill")
        hub.create_task("compact", title="compact", phase="prefill")
        hub.claim_task("compact", author=node.identity(self.cfg))
        with patch.object(lab, "_print_json"):
            lab._main(["pipeline", "screen", "one", "--fast-start", "--compact-graphs",
                       "--overlap-model-info", "--min-e2e-gain", "0.03"])
        before = evidence_files(run)
        with pipeline.workspace("one"):
            lab.submit_run("one", task_id="compact", submission_id="compact", from_quick=True)
        self.assertEqual([arm for arm, *_ in self.calls], ["R0", pipeline.B1])
        self.assertEqual(before, evidence_files(run))
        sub, path = hub.load_submission("compact")
        quick = sub["evidence_digests"]["quick_screening"]
        self.assertTrue(quick["overlap_model_info"])
        self.assertEqual(quick["compact_graphs"], [1, 2, 4, 8, 16, 24, 32, 512])
        self.assertEqual(quick["mean_e2e"]["min_gain"], .03)
        self.assertAlmostEqual(quick["mean_e2e"]["gain"], .10)
        self.assertIn("共 8 档", (path.parent / "REPORT.md").read_text())
        self.assertEqual(lab._preflight_verification("compact", agent="independent")[4]["blocks"], 2)
        for bad in ([], [1, 512], [1, 2, 4, 8, 16, 24, 32, 32, 512], pipeline.quick_graphs.DEFAULT):
            quick["compact_graphs"] = bad
            sub["binding_sha256"] = hub.submission_binding_sha256(sub)
            (path.parent / "submission.json").write_text(json.dumps(sub))
            with self.assertRaisesRegex(ValueError, "精简图档位"):
                hub.load_submission("compact")

    def test_compact_recompute_rejects_missing_evidence_and_changed_workload(self):
        self.full_grid()
        self.create(batch=32)
        trial = pipeline.screen(pipeline.plan_batch(["one"], fast_start=True, compact_graphs=True, limit=1))
        summary = lab.read(trial / "quick.json")
        files = summary["graph_sha256"]
        self.assertEqual(set(files), {"candidate-0/R0.graph.json", f"candidate-0/{pipeline.B1}.graph.json"})
        del files["candidate-0/R0.graph.json"]
        (trial / "quick.json").write_text(json.dumps(summary))
        with self.assertRaisesRegex(ValueError, "图配置摘要不完整"):
            pipeline.recompute(trial)
        files["candidate-0/R0.graph.json"] = digest(trial / "candidate-0/R0.graph.json")
        (trial / "quick.json").write_text(json.dumps(summary))
        for name, field in (("pipeline.json", "workloads"), ("candidate-0/plan.json", "screen_workloads")):
            path = trial / name
            plan = lab.read(path)
            plan[field][0]["input_len"] = 2048
            path.write_text(json.dumps(plan))
        with self.assertRaisesRegex(ValueError, "精简图档位"):
            pipeline.recompute(trial)

    def test_resolved_graph_shift_invalidates_screen(self):
        run = self.create()
        self.graph = dict(GRAPH, cudagraph_capture_sizes=[1, 4])
        with self.assertRaisesRegex(ValueError, "图配置"):
            pipeline.screen(pipeline.plan_batch(["one"], limit=1))
        self.assertFalse(lab.progress.measurement_started(run))
        with self.assertRaisesRegex(ValueError, "未完成"):
            pipeline.verify("one", audit=True)

    def test_changed_candidate_or_raw_results(self):
        run = self.create()
        folder = pipeline.screen(pipeline.plan_batch(["one"], limit=1))
        self.patches[node.workspace_engine("one", self.cfg)] = b"other"
        with self.assertRaisesRegex(ValueError, "已变化"):
            pipeline.verify("one")
        self.assertFalse(lab.progress.measurement_started(run))
        (folder / "candidate-0/0/R0.jsonl").write_text("")
        with self.assertRaisesRegex(ValueError, "证据已变化"):
            pipeline.report("one")

    def test_latest_failed_screen_never_reuses_success(self):
        run = self.create()
        folder = pipeline.screen(pipeline.plan_batch(["one"], limit=1))
        change = run / "change.json"
        change.write_text(json.dumps(dict(lab.read(change), numerical_passed=False)))
        with self.assertRaisesRegex(ValueError, "数值"):
            pipeline.screen(pipeline.plan_batch(["one"]))
        with self.assertRaisesRegex(ValueError, "未完成"):
            pipeline.report("one")
        with self.assertRaisesRegex(ValueError, "未完成"):
            pipeline.handoff("one")
        self.assertEqual(pipeline.report("one", folder.name)["trial"], folder.name)
        with self.assertRaisesRegex(ValueError, "数值"):
            pipeline.verify("one", folder.name)
        self.assertEqual(len(self.calls), 2)

    def test_replay_absent_then_measured(self):
        self.create(target="linear", flag=replay.FLAG)
        pipeline.screen(pipeline.plan_batch(["one"], limit=1))
        self.assertIn("kernel_details", pipeline.report("one")["candidates"][0]["replay"]["reason"])

        def launch(folder, trial):
            sample = dict(rows=4, hit=True, fallback=True, graph_replayed=True, max_abs_error=0,
                          x_stride=[2048, 1], weight_stride=[2048, 1],
                          samples_us=dict(baseline=[10] * 8, candidate=[11] * 8))
            for rank in (0, 1):
                save(folder / f"rank-{rank}.json", dict(rank=rank, results=[sample]))

        with (patch.object(replay, "extract", return_value={"steps": [{"rows": 4}]}),
              patch.object(replay, "launch", launch)):
            pipeline.screen(pipeline.plan_batch(["one"], limit=1))
        result = pipeline.report("one")
        row = result["candidates"][0]
        self.assertLess(row["replay"]["gain_by_rows"]["4"], 0)
        cached = [lab.read(p) for p in (self.root / ".experience").glob("*.json")]
        self.assertIn(row["replay"]["gain_by_rows"], [r.get("operator_replay_gain_by_rows") for r in cached])
        self.assertEqual(row["recommendation"], "verify")
        self.assertGreater(result["total_card_minutes"], result["quick"]["card_minutes"])

    def test_started_replay_failure_stops_quick_and_preserves_evidence(self):
        run = self.create(target="linear", flag=replay.FLAG)
        with (patch.object(replay, "extract", return_value={"steps": [{"rows": 4}]}),
              patch.object(replay, "launch", side_effect=RuntimeError("failed")),
              self.assertRaisesRegex(RuntimeError, "failed")):
            pipeline.screen(pipeline.plan_batch(["one"], limit=1))
        self.assertFalse(self.calls)
        self.assertFalse(lab.progress.measurement_started(run))
        trial, = (self.root / ".pipeline").glob("trial-*")
        self.assertTrue((trial / "candidate-0/replay/cost.json").is_file())
        self.assertTrue((trial / "failures.jsonl").is_file())
        cached, = (self.root / ".experience").glob("*.json")
        self.assertEqual(lab.read(cached)["stage"], "failure")
        self.assertNotIn("gains", lab.read(cached))

    def test_confirm_requires_submission_and_reuses_existing_dispatch(self):
        self.create()
        hub.create_task("test", title="quick", phase="decode")
        hub.claim_task("test", author=node.identity(self.cfg))
        with pipeline.workspace("one"):
            lab.submit_run("one", task_id="test", submission_id="sub", pre_verify=True)
        with patch.object(lab, "_dispatch_hub") as dispatch:
            args = ["sub", "--local-only", "--devices", "2,3", "--keep-workspace"]
            lab._main(["pipeline", "confirm", *args])
            dispatch.assert_called_once_with(["verify-submission", *args])
            with patch.dict(self.cfg, local_parent="private"), self.assertRaisesRegex(ValueError, "local-only"):
                lab._main(["pipeline", "confirm", "sub", "--claim"])
