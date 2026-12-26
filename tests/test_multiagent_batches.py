import json
from pathlib import Path
from unittest.mock import patch

from rsi_lab.core import catalog
from rsi_lab import hub
import lab
from rsi_lab.core import node
from rsi_lab.core.evidence import candidate, save
from tests.hub_fixture import write_arm
from tests.multiagent_fixture import GRAPH, MultiAgentFixture
from tools import pipeline
from tools.quick import quick_submissions


class QuickBatches(MultiAgentFixture):
    def _planned_quick_fixture(self):
        self._use_local_lab()
        Path(self.node_cfg["runtime_env"]).touch()
        prefill = {"phase": "prefill", "primary": "ttft_s", "output_len": 1, "decode_steps": None}
        targets = [("prefill", "a", prefill), ("b", "b", {}), ("c", "c", {"noise_floor": .02}),
                   ("d", "d", {}), ("decode", "a", {})]
        for name, flag, changes in targets:
            hub.create_task(name, title=name, phase=changes.get("phase", "decode"))
            hub.claim_task(name, author=node.identity(self.node_cfg))
            ws = node.prepare_workspace(name, catalog.read("baseline"), cfg=self.node_cfg, seed_repo=self.seed_engine)
            self._make_dev_run(name, ws, f"VLLM_HUST_{flag.upper()}", "ops/gdn.py", name, f"# {flag}\n", workload=changes)
            lab.submit_run(name, task_id=name, submission_id=name, engine=ws, pre_verify=True)
        launches = []
        before = lab.evidence_files(self.hub_root)

        def execute(run, arm, plan, **kwargs):
            self.assertEqual(len(node._HELD_LOCKS), 2)
            launches.append((arm, [w["phase"] for w in plan["screen_workloads"]]))
            save(run / f"{arm}.graph.json", GRAPH)
            save(run / f"{arm}.command.json", {"exit_code": 0, "devices": "0,1", "process_s": .001})
            save(run / f"{arm}.timing.json", {"engine_init_s": .0005, "warmup_s": .0001, "measurement_s": .0001})
            settings = lab.read(run / "arms.json")["B1"] if candidate(arm) else plan["baseline"]
            save(run / f"{arm}.settings.json", settings)
            for i, workload in enumerate(plan["screen_workloads"]):
                tokens = (1,) if workload["phase"] == "prefill" else (1, 2)
                write_arm(run / str(i) / f"{arm}.jsonl", tokens=tokens)

        self.enterContext(patch.object(lab, "doctor", return_value={"extensions": {}}))
        return [name for name, _, _ in targets], execute, launches, before

    def test_planned_quick_graph_count_matches_confirmation_on_single_batches(self):
        from tools.quick import quick_batches

        self._confirmation_candidate()
        folder = self._confirmation_screen(tpot=.9, compact=False)
        path = folder / "00-0-B1.graph.json"
        for graph in (GRAPH, dict(GRAPH, cudagraph_capture_sizes=[1, 2, 4, 8, 16]), None):
            with self.subTest(graph=graph):
                if graph is None:
                    path.unlink()
                else:
                    path.write_text(json.dumps(graph))
                with patch.object(quick_submissions, "screen", return_value=folder):
                    result = quick_batches.run(["gdn"], "0,1")
                preview = pipeline.confirmation_plan("gdn", [folder], "0,1")
                row, = result["batches"][0]["rows"]
                self.assertEqual(row["next"], preview["observations"][0]["next"])
                self.assertEqual(result["comparable"], int(graph == GRAPH))
                self.assertGreater(result["card_minutes"], 0)
                if graph != GRAPH:
                    self.assertEqual(row["next"], "incomparable_graph")
                    self.assertIsNone(row["gain"])
                    self.assertIsNone(result["card_minutes_per_comparable"])
                    self.assertEqual(preview["planned_starts"], 0)

    def test_planned_quick_uses_only_requested_workloads_and_replays_both_batches(self):
        from tools.quick import quick_batches

        ids, execute, launches, before = self._planned_quick_fixture()
        with patch.object(lab, "execute", execute):
            report = quick_batches.run(ids, "0,1", fast_start=True)
        self.assertNotIn("this_invocation", report)
        self.assertEqual([arm for arm, _ in launches], ["R0", "00-0-B1", "00-0-B1", "00-0-B1", "R1", "R0", "00-0-B1"])
        self.assertEqual([len(cases) for _, cases in launches], [2, 2, 1, 1, 2, 1, 1])
        self.assertEqual(launches[0][1], ["decode", "prefill"])
        self.assertEqual(report["comparable"], 5)
        self.assertEqual(report["engine_starts"], 7)
        self.assertEqual(lab.evidence_files(self.hub_root), before)
        self.assertEqual(node.inspect_locks(self.locks), {})

    def test_named_quick_retry_reuses_only_whole_replayed_batches(self):
        from tools.quick import quick_batches

        ids, execute, launches, before = self._planned_quick_fixture()
        root = self.runs / ".quick"
        options = {"fast_start": True, "request_id": "lost-reply"}

        def interrupt(run, arm, plan, **kwargs):
            if len(launches) == 6:
                raise RuntimeError("incomplete second batch")
            execute(run, arm, plan, **kwargs)

        with patch.object(lab, "execute", interrupt), self.assertRaisesRegex(RuntimeError, "incomplete"):
            quick_batches.run(ids, "0,1", **options)
        self.assertEqual(len(launches), 6)
        self.assertEqual(len(lab.read(root / "requests/lost-reply/state.json")["completed"]), 1)
        shared = lab.evidence_files(root / "shared")
        launches.clear()
        with patch.object(lab, "execute", execute):
            report = quick_batches.run(ids, "0,1", **options)
        self.assertEqual([label for label, _ in launches], ["R0", "00-0-B1"])
        self.assertEqual([batch["reused"] for batch in report["batches"]], [True, False])
        self.assertEqual(report["engine_starts"], 7)
        self.assertEqual(report["this_invocation"], {"engine_starts": 2, "reused_batches": 1,
                                                      "card_minutes": report["batches"][1]["card_minutes"]})
        self.assertEqual(lab.evidence_files(root / "shared"), shared)
        self.assertEqual(len(list((root / "submissions").glob("trial-*"))), 2)

        receipts = lab.evidence_files(root)
        with (patch.object(lab, "execute") as launch, patch.object(node, "acquire_devices") as lock,
              patch.object(node, "temporary_workspace") as workspace):
            retry = quick_batches.run(ids, "0,1", **options)
            launch.assert_not_called()
            lock.assert_not_called()
            workspace.assert_not_called()
        self.assertEqual(retry["this_invocation"], {"engine_starts": 0, "reused_batches": 2, "card_minutes": 0})
        self.assertEqual(retry["card_minutes"], report["card_minutes"])
        self.assertEqual(retry["comparable"], report["comparable"])
        for previous, current in zip(report["batches"], retry["batches"], strict=True):
            self.assertEqual(previous["batch_id"], current["batch_id"])
            self.assertEqual(previous["rows"], current["rows"])
        self.assertEqual(lab.evidence_files(root), receipts)
        self.assertEqual(lab.evidence_files(self.hub_root), before)
        self.assertEqual(node.inspect_locks(self.locks), {})

    def test_named_quick_retry_is_not_a_second_confirmation_observation(self):
        from tools.quick import quick_batches

        self._confirmation_candidate()
        weak = self._confirmation_screen(tpot=1.2)
        strong = self._confirmation_screen(tpot=.98)
        options = {"fast_start": True, "compact_graphs": True}
        with patch.object(quick_submissions, "screen", side_effect=[weak, strong]) as screen:
            results = [quick_batches.run(["gdn"], "0,1", request_id=name, **options)
                       for name in ("first", "first", "second")]
        self.assertEqual(screen.call_count, 2)
        self.assertEqual([row["this_invocation"]["engine_starts"] for row in results], [2, 0, 2])
        original, replay, fresh = [Path(row["batches"][0]["path"]) for row in results]
        self.assertEqual(pipeline.confirmation_plan("gdn", [replay], "0,1")["recommendation"], "defer")
        with self.assertRaisesRegex(ValueError, "不重复"):
            pipeline.confirmation_plan("gdn", [original, replay], "0,1")
        self.assertEqual(pipeline.confirmation_plan("gdn", [replay, fresh], "0,1")["recommendation"], "confirm")

    def test_named_quick_does_not_record_a_batch_that_changed_during_replay(self):
        from tools.quick import quick_batches, quick_value

        ids, execute, launches, _ = self._planned_quick_fixture()
        replay = quick_value.load_batch

        def change_after_read(folder):
            result = replay(folder)
            (folder / "baseline/0/R0.jsonl").write_bytes(b"")
            return result

        with (patch.object(lab, "execute", execute), patch.object(quick_value, "load_batch", change_after_read),
              self.assertRaisesRegex(ValueError, "证据已变化")):
            quick_batches.run(ids, "0,1", request_id="race", fast_start=True)
        self.assertEqual(len(launches), 5)
        self.assertEqual(lab.read(self.runs / ".quick/requests/race/state.json")["completed"], [])

    def test_named_quick_rejects_drift_or_damaged_state_before_another_launch(self):
        from tools.quick import quick_batches

        ids, execute, launches, _ = self._planned_quick_fixture()
        options = {"fast_start": True, "request_id": "same"}
        with patch.object(lab, "execute", execute):
            first = quick_batches.run(ids, "0,1", **options)
        self.assertEqual(first["this_invocation"]["engine_starts"], len(launches))
        launch = self.enterContext(patch.object(lab, "execute"))
        with self.assertRaisesRegex(ValueError, "新请求编号"):
            quick_batches.run(ids[::-1], "0,1", **options)
        with self.assertRaisesRegex(ValueError, "新请求编号"):
            quick_batches.run(ids, "1,0", **options)
        with self.assertRaisesRegex(ValueError, "新请求编号"):
            quick_batches.run(ids, "0,1", request_id="same")
        with patch.object(lab, "doctor", return_value={"extensions": {"other": "digest"}}), \
                self.assertRaisesRegex(ValueError, "新请求编号"):
            quick_batches.run(ids, "0,1", **options)
        runtime = Path(self.node_cfg["runtime_env"])
        runtime.write_text("changed")
        with self.assertRaisesRegex(ValueError, "新请求编号"):
            quick_batches.run(ids, "0,1", **options)
        runtime.write_text("")
        path = Path(first["batches"][0]["path"]) / "baseline/0/R0.jsonl"
        original = path.read_bytes()
        path.write_bytes(original + b" ")
        with self.assertRaisesRegex(ValueError, "证据已变化"):
            quick_batches.run(ids, "0,1", **options)
        path.write_bytes(original)
        state = self.runs / ".quick/requests/same/state.json"
        state.write_text(json.dumps(dict(lab.read(state), completed=[])))
        with self.assertRaisesRegex(ValueError, "记录校验失败"):
            quick_batches.run(ids, "0,1", **options)
        launch.assert_not_called()
