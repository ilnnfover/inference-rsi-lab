import json
import shutil
from pathlib import Path
from unittest.mock import patch

import lab
from rsi_lab import hub
from rsi_lab.core import node
from rsi_lab.core.evidence import candidate, digest, save
from tests.hub_fixture import write_arm
from tests.multiagent_fixture import GRAPH, MultiAgentFixture


class ProfileCapture(MultiAgentFixture):
    @staticmethod
    def _write_profile(path, plan):
        save(path / "profile.command.json", {
            "cmd": ["bash", str(lab.ROOT / "launch.sh"), str(path), "profile"],
            "exit_code": 0,
            "devices": plan["devices"],
            "source": plan["environment"]["source"],
            "source_kind": "candidate",
            "commit": plan["environment"]["commit"],
        })
        save(path / "profile.settings.json", plan["baseline"])
        save(path / "profile.graph.json", GRAPH)
        write_arm(path / "profile-rounds.jsonl", n=1)
        (path / "raw").mkdir()
        for i in range(2):
            save(path / "raw" / f"anchors-{i}.json", {"1": {}})

    def test_post_measurement_profiles_bound_to_formal_run(self):
        from tools.matrix import l4_capture

        self._use_local_lab()
        self._candidate("gdn")
        self.enterContext(patch.object(lab, "doctor", lambda **kw: {"node": node.identity(lab.NODE_CFG), "extensions": {}}))
        with patch.object(lab, "execute", self._simulate):
            lab._dispatch_hub(["verify-submission", "gdn", "--run", "review", "--agent", "other"])
        run = self.runs / "review"
        v = lab.read(self.hub_root / "verifications/gdn__review.json")
        recorded = lab.read(run / "plan.json")
        self.assertEqual(recorded["environment"]["runtime"]["node"], recorded["node"])
        with self.assertRaisesRegex(ValueError, "原独立复验者"):
            l4_capture.capture(run)
        self.enterContext(patch.dict(lab.NODE_CFG, agent_id="other"))
        plan, rec, result = l4_capture.bound_result(run)
        self.assertEqual(rec, v)
        with (patch.object(hub, "_region_alerts", return_value={"gdn": [{"trial": "test"}]}),
              patch.object(node, "acquire_devices") as devices):
            with self.assertRaisesRegex(ValueError, "inspect_tokens"):
                l4_capture.capture(run)
            devices.assert_not_called()
            row, = lab.progress.next_runs(self.runs, "review", self.locks, [rec], cfg=lab.NODE_CFG)
            self.assertEqual((row["stage"], row["command"]), ("inspect_tokens", None))
        engine = node.workspace_engine(plan["workspace"], lab.NODE_CFG)
        config = engine / "vllm_ascend/ascend_config.py"
        original = config.read_bytes()
        config.write_bytes(original + b"# changed\n")
        with self.assertRaisesRegex(ValueError, "补丁"):
            l4_capture.capture(run)
        config.write_bytes(original)
        arms = lab.read(run / "arms.json")
        calls = []

        def profile(path, arm, q, *, engine):
            self.assertEqual(arm, "profile")
            self.assertEqual(q["profile_rounds"], 1)
            self.assertEqual(q["original_manifest_sha256"], v["manifest_sha256"])
            self.assertEqual(str(engine), plan["environment"]["source"])
            self.assertEqual(q["baseline"], arms[path.name])
            calls.append(q["activation_arm"])
            self._write_profile(path, q)

        def export(path, raw, csv_only, source):
            self.assertEqual(source, engine)
            self.assertEqual(len(calls), 2)
            lab.save(path / "alignment.json", {"excluded": [], "unmatched": {}})

        with (patch.object(lab, "execute", profile), patch.object(lab, "align_profile", export),
              patch.object(l4_capture.alignment, "validate_capture")):
            l4_capture.capture(run)
            with self.assertRaises(FileExistsError):
                l4_capture.capture(run)
        self.assertEqual(calls, ["B0", "B1"])
        root = self.runs / ".l4/review"
        self.assertEqual(lab.read(root / "captured.json"), {k: lab.digest(root / k / "inputs.json") for k in calls})
        self.assertEqual(l4_capture.bound_result(run), (plan, rec, result))
        self.assertFalse((run / "attribution.json").exists())

    def test_l4_graph_must_match_manifest_bound_reference(self):
        from tools.matrix import l4_capture

        ref = self.runs / "R0.graph.json"
        save(ref, GRAPH)
        save(self.runs / "manifest.json", {ref.name: digest(ref)})
        for arm in ("B0", "B1"):
            path = self.runs / arm
            path.mkdir()
            with self.assertRaisesRegex(ValueError, "图配置"):
                l4_capture.check_graph(self.runs, path)
            graph = path / "profile.graph.json"
            save(graph, dict(GRAPH, cudagraph_capture_sizes=[1, 2, 8, 16]))
            with self.assertRaisesRegex(ValueError, "图配置"):
                l4_capture.check_graph(self.runs, path)
            shutil.copyfile(ref, graph)
            l4_capture.check_graph(self.runs, path)
        ref.write_text(json.dumps(GRAPH))
        with self.assertRaisesRegex(ValueError, "图配置"):
            l4_capture.check_graph(self.runs, path)

    def test_profile_round_and_gdn_recipe_fail_closed(self):
        from tools.matrix import gdn_prefill_l4 as gdn
        from tools.matrix import l4_capture

        row = dict(prompt_sha256="abc", round=0, batch=1, requests=[{"tokens": [1, 2]}])
        plan = dict(batch=1, output_len=2)
        for change in (dict(prompt_sha256="bad"), dict(requests=[]), dict(requests=[{"tokens": [1, 3]}])):
            with self.assertRaises(ValueError):
                l4_capture.check_round(row, dict(row, **change), plan)
        rows = [{"Type": op, "line": i} for i, op in enumerate(gdn.FIRST)]
        rows[gdn.FIRST.index(gdn.WRITE)]["Type"] = "IndexPutV2"
        with self.assertRaisesRegex(ValueError, "incomplete kernel chain"):
            gdn.classify(rows, gdn.FIRST.index(gdn.CORE))
        with self.assertRaises(ValueError):
            gdn.tokens(dict(row, batch=32, requests=[{"tokens": [1, 2]}] * 32), 0)

    def _single_combination(self):
        self._use_local_lab()
        sub = self._candidate("gdn", workload={"blocks": 1})
        self._verification(sub, "formal", hit="verified_faster")
        hub.promote_submission("gdn")
        self.enterContext(patch.object(lab, "doctor", return_value={"extensions": {}}))

        def measure(run, arm, plan, *, engine, source=None):
            self._simulate(run, arm, plan)
            key = "reference" if source else "B1" if candidate(arm) else "B0"
            save(run / f"{arm}.settings.json", lab.read(run / "arms.json")[key])
            save(run / f"{arm}.command.json", {
                "cmd": ["bash", str(lab.ROOT / "launch.sh"), str(run), arm],
                "exit_code": 0, "devices": plan["devices"], "commit": plan["environment"]["commit"],
                "source_kind": "clean" if source else "candidate", "source": str(source or engine),
            })

        with patch.object(lab, "execute", measure):
            lab.combine(["gdn"], "combo", remeasure=True)
        return self.runs / "combo"

    def test_combination_rebuilds_isolated_source_for_two_untimed_profiles(self):
        from tools.matrix import l4_capture

        run = self._single_combination()
        original, binding, _ = l4_capture.bound_measurement(run)
        self.assertFalse(Path(original["environment"]["source"]).exists())
        self.assertEqual(binding["scope"], "combination")
        self.assertNotIn("verification_of", original)
        before = lab.evidence_files(run)
        calls = []

        def profile(path, arm, q, *, engine):
            self.assertEqual(arm, "profile")
            self.assertEqual(node.inspect_locks(self.locks)["0"]["scope"], "experiment")
            self.assertEqual(q["original_manifest_sha256"], lab.digest(run / "manifest.json"))
            self.assertEqual(q["environment"], dict(original["environment"], source=str(engine)))
            self.assertEqual(q["baseline"], lab.read(run / "arms.json")[path.name])
            self.assertEqual(lab.git(engine, "diff", "--binary", "HEAD"), (run / "candidate.patch").read_bytes())
            calls.append((q["activation_arm"], engine))
            self._write_profile(path, q)

        def export(path, raw, csv_only, source):
            self.assertTrue(source.exists())
            save(path / "alignment.json", {"excluded": [], "unmatched": {}})

        with (patch.object(lab, "execute", profile), patch.object(lab, "align_profile", export),
              patch.object(l4_capture.alignment, "validate_capture")):
            l4_capture.capture(run)
        engine = calls[0][1]
        self.assertEqual(calls, [("B0", engine), ("B1", engine)])
        self.assertFalse(engine.exists())
        self.assertEqual(lab.evidence_files(run), before)
        self.assertEqual(l4_capture.bound_measurement(run)[:2], (original, binding))
        self.assertTrue((self.runs / ".l4/combo/captured.json").is_file())
        self.assertFalse((run / "attribution.json").exists())
        self.assertEqual(len(hub.list_verifications("gdn")), 1)
        with patch.object(node, "temporary_workspace") as temporary, self.assertRaises(FileExistsError):
            l4_capture.capture(run)
        temporary.assert_not_called()

    def test_combination_capture_requires_bound_graphs_and_actual_settings(self):
        from tools.matrix import l4_capture

        run = self._single_combination()
        manifest = lab.read(run / "manifest.json")
        for name, bad in (("AA0.graph.json", dict(GRAPH, cudagraph_capture_sizes=[8])),
                          ("00-0-B1.settings.json", lab.read(run / "arms.json")["B0"]),
                          ("R1.command.json", dict(lab.read(run / "R1.command.json"), source="other")),
                          ("AA0.command.json", dict(lab.read(run / "AA0.command.json"), cmd=["R0"])),
                          ("R0.command.json", dict(lab.read(run / "R0.command.json"), devices="2,3"))):
            path = run / name
            data = path.read_bytes()
            path.write_text(json.dumps(bad))
            (run / "manifest.json").write_text(json.dumps(dict(manifest, **{name: lab.digest(path)})))
            with self.subTest(name=name), self.assertRaisesRegex(ValueError, "实测配置"):
                l4_capture.bound_measurement(run)
            path.write_bytes(data)
        del manifest["01-1-B1.graph.json"]
        (run / "manifest.json").write_text(json.dumps(manifest))
        with self.assertRaisesRegex(ValueError, "逐臂证据"):
            l4_capture.bound_measurement(run)

    def test_measurement_rejects_another_command_even_with_a_matching_label(self):
        from tools.matrix import l4_capture

        run = self._single_combination()
        l4_capture.bound_measurement(run)
        name = "01-1-B0.command.json"
        receipt = lab.read(run / name)
        manifest = lab.read(run / "manifest.json")
        shell, script, folder, arm = receipt["cmd"]
        for cmd in (
            [arm],
            ["sh", script, folder, arm],
            [shell, "/other/launch.sh", folder, arm],
            [shell, script, "/other/combo", arm],
            [shell, script, folder, "--extra", arm],
        ):
            with self.subTest(cmd=cmd), self.assertRaisesRegex(ValueError, "实测配置"):
                hub._write_atomic(run / name, dict(receipt, cmd=cmd))
                manifest[name] = digest(run / name)
                hub._write_atomic(run / "manifest.json", manifest)
                l4_capture.bound_measurement(run)

    def test_profile_from_another_arm_stops_before_export(self):
        from tools.matrix import l4_capture

        run = self._single_combination()

        def misplaced(path, arm, plan, *, engine):
            self._write_profile(path, plan)
            receipt = path / "profile.command.json"
            bad = lab.read(receipt)
            bad["cmd"][2] = str(path.parent / "B1")
            hub._write_atomic(receipt, bad)

        with (
            patch.object(lab, "execute", misplaced),
            patch.object(l4_capture.alignment, "validate_capture"),
            patch.object(lab, "align_profile", side_effect=AssertionError("wrong receipt reached export")) as export,
            self.assertRaisesRegex(ValueError, "实测配置"),
        ):
            l4_capture.capture(run)
        export.assert_not_called()
        self.assertFalse((self.runs / ".l4/combo/captured.json").exists())
        self.assertFalse(node.inspect_locks(self.locks))

    def test_combination_capture_rejects_stale_environment_or_different_patch(self):
        from tools.matrix import l4_capture

        run = self._single_combination()
        with patch.object(lab, "doctor", return_value={"extensions": {}, "different": True}), \
                patch.object(lab, "execute") as execute, self.assertRaisesRegex(ValueError, "环境不一致"):
            l4_capture.capture(run)
        execute.assert_not_called()
        (run / "candidate.patch").write_bytes(b"other")
        with self.assertRaisesRegex(ValueError, "组合的补丁"):
            l4_capture.bound_measurement(run)
        with self.assertRaisesRegex(ValueError, "原工作区"):
            l4_capture.relocated({"verification_of": "s"}, "other")

    def test_only_actual_single_combinations_can_be_rebuilt(self):
        from tools.matrix import l4_capture

        run = self._single_combination()
        plan = lab.read(run / "plan.json")
        for change in ({"combination": []}, {"combination": plan["combination"] * 2},
                       {"verification_of": "gdn"}, {"quick": True},
                       {"environment": dict(plan["environment"], local_parent="private")}):
            with self.subTest(change=list(change)):
                hub._write_atomic(run / "plan.json", dict(plan, **change))
                with self.assertRaisesRegex(ValueError, "单开关"):
                    l4_capture.bound_measurement(run)
        hub._write_atomic(run / "plan.json", plan)
        with patch.dict(lab.NODE_CFG, agent_id="other"), patch.object(lab, "execute") as execute:
            with self.assertRaisesRegex(ValueError, "原组合实验者"):
                l4_capture.capture(run)
            execute.assert_not_called()

    def test_gdn_switch_requires_current_parent_and_bound_empty_patch(self):
        from tools.matrix import gdn_prefill_l4 as gdn

        run = self.runs / "switch"
        run.mkdir()
        (run / "candidate.patch").write_bytes(b"")
        save(run / "change.json", {"action": "reuse"})
        plan = dict(protocol="switch", devices="0,2",
                    engine=dict(dtype="bfloat16", tensor_parallel_size=2, enable_prefix_caching=False,
                                max_num_batched_tokens=8192, model=str(run)),
                    environment=dict(commit="parent", runtime={"logical_to_physical": {"0": "0", "2": "3"}}))
        record = dict(flag=gdn.F, patch_sha256=gdn.sha(b""), base_commit="parent")
        with patch.object(gdn.catalog, "read", return_value={"development": "parent"}):
            for change in [dict(base_commit="other"), dict(flag="other"), dict(patch_sha256="bad")]:
                with self.subTest(change=change), patch.object(
                        gdn, "_formal_inputs", return_value=(plan, {}, record | change, {}, True)
                ), self.assertRaisesRegex(ValueError, "空补丁"):
                    gdn.original(run)

    def test_gdn_combo_requires_exact_norm_shapes_and_dtypes(self):
        from tools.matrix import gdn_prefill_l4 as gdn

        fields = {
            "Input Shapes": "8192,16,128;8192,6144;128",
            "Output Shapes": "8192,2048",
            "Input Data Types": "DT_BF16;DT_BF16;DT_BF16",
            "Output Data Types": "DT_BF16",
        }
        legacy = dict.fromkeys(fields, "N/A")
        gdn.check_output_norm(fields, combination=True)
        gdn.check_output_norm(legacy, combination=False)
        for row in [legacy, *(fields | {k: "N/A"} for k in fields),
                    fields | {"Input Shapes": "8192,16,128;8192,4096;128"},
                    fields | {"Output Data Types": "FLOAT"}]:
            with self.subTest(row=row), self.assertRaises(ValueError):
                gdn.check_output_norm(row, combination=True)
        with self.assertRaises(ValueError):
            gdn.check_output_norm(fields, combination=False)
