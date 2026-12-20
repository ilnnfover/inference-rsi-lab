import json
import shutil
from unittest.mock import patch

import hub
import lab
import node
from evidence import digest, save
from tests.hub_fixture import write_arm
from tests.multiagent_fixture import GRAPH, MultiAgentFixture


class ProfileCapture(MultiAgentFixture):
    def test_post_measurement_profiles_bound_to_formal_run(self):
        from tools import l4_capture

        self._use_local_lab()
        self._candidate("gdn")
        self.enterContext(patch.object(lab, "doctor", lambda **kw: {"node": node.identity(lab.NODE_CFG), "extensions": {}}))
        with patch.object(lab, "execute", self._simulate):
            lab._dispatch_hub(["verify-submission", "gdn", "--run", "review", "--agent", "other", "--local-only"])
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
            lab.save(path / "profile.settings.json", q["baseline"])
            lab.save(path / "profile.graph.json", GRAPH)
            write_arm(path / "profile-rounds.jsonl", n=1)
            (path / "raw").mkdir()
            for i in range(2):
                lab.save(path / "raw" / f"anchors-{i}.json", {"1": {}})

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
        from tools import l4_capture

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
        from tools import gdn_prefill_l4 as gdn
        from tools import l4_capture

        row = dict(prompt_sha256="abc", round=0, batch=1, requests=[{"tokens": [1, 2]}])
        plan = dict(batch=1, output_len=2)
        for change in (dict(prompt_sha256="bad"), dict(requests=[]), dict(requests=[{"tokens": [1, 3]}])):
            with self.assertRaises(ValueError):
                l4_capture.check_round(row, dict(row, **change), plan)
        rows = [{"Type": op, "line": i} for i, op in enumerate(gdn.FIRST)]
        rows[gdn.FIRST.index(gdn.WRITE)]["Type"] = "IndexPutV2"
        with self.assertRaisesRegex(AssertionError, "incomplete kernel chain"):
            gdn.classify(rows, gdn.FIRST.index(gdn.CORE))
        with self.assertRaises(AssertionError):
            gdn.tokens(dict(row, batch=32, requests=[{"tokens": [1, 2]}] * 32), 0)
