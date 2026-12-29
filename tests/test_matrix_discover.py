import contextlib
import io
import json
import subprocess
from pathlib import Path
from unittest.mock import Mock, patch

import lab
from rsi_lab import hub
from rsi_lab.agent import analyst
from tests.hub_fixture import private_profile_parent
from tests.test_matrix_report import MatrixFixture
from tools.matrix import matrix_discover as discovery
from tools.matrix import matrix_report as report


class MatrixDiscovery(MatrixFixture):
    def setUp(self):
        super().setUp()
        engine = self.runs / "engine"
        target = engine / "vllm_ascend/ops/test.py"
        target.parent.mkdir(parents=True)
        target.touch()
        self.enterContext(patch.object(lab, "ENGINE", engine))
        lab.git(engine, "init", "-q")
        lab.git(engine, "add", "vllm_ascend")
        self.commit_engine()
        self.commit = lab.git(engine, "rev-parse", "HEAD").decode().strip()
        self.collect(0, 1, commit=self.commit)
        self.collect(1, 2, commit=self.commit)
        self.enterContext(patch.object(analyst, "binary", return_value="msagent"))
        self.enterContext(patch.object(hub, "HUB", self.runs / "hub"))
        self.publish = self.enterContext(patch.object(hub, "publish_opportunities_batch"))
        self.cli = Mock(side_effect=self.fake_cli)
        self.enterContext(patch.object(analyst, "subprocess", Mock(
            run=self.cli, DEVNULL=subprocess.DEVNULL, STDOUT=subprocess.STDOUT)))
        self.replies = []
        self.item = dict(opportunity_id="opp", phase="prefill", title="first", target="ops/test.py",
                         method="pack", observation="row 1", hypothesis="reduce copies", priority="medium",
                         expected_impact="TTFT", risk="rounding", falsifier="duration unchanged")

    def commit_engine(self):
        lab.git(lab.ENGINE, "-c", "user.name=Test", "-c", "user.email=test@example.invalid",
                "commit", "-qm", "fixture", "--allow-empty")

    def fake_cli(self, args, **kwargs):
        self.assertEqual(args[args.index("--execute-approval-mode")+1], "manual")
        self.assertEqual(kwargs["stdin"], subprocess.DEVNULL)
        trace = Path(args[args.index("--trace-jsonl")+1])
        reply = self.replies.pop(0)
        if reply is None:
            kwargs["stdout"].write("Error handling interrupt")
            events = [{"type": "error"}]
        else:
            events = [{"type": "assistant_message", "content": json.dumps(reply)}]
        events.append({"type": "session_finished", "exit_code": 0})
        trace.write_text("\n".join(map(json.dumps, events)))
        return subprocess.CompletedProcess(args, 0)

    def discover(self, **kwargs):
        data = report.build("sample")
        self.folder = report.write(data)
        return discovery.discover(data, self.folder, **kwargs)

    def test_selected_default_blocks_unbound_matrix_before_discovery(self):
        private_profile_parent(self)
        lab._main(["workspace", "select", "v1"])
        with patch.object(hub, "list_opportunities") as lookup:
            for flags in ([], ["--execute"]):
                with self.assertRaisesRegex(ValueError, "父版本"):
                    discovery.main(["sample", *flags])
            lookup.assert_not_called()
        self.cli.assert_not_called()
        self.assertEqual(len(report.build("sample")["cases"]), 2)

    def test_local_two_pass_dedup_rank_and_retain_provenance(self):
        second = dict(self.item, opportunity_id="other", method="fusion", hypothesis="reduce launches")
        self.replies = [
            {"opportunities": [self.item, second], "missing": "timeline"},
            {"opportunities": [dict(self.item, hypothesis="Reduce   copies", observation="row 2")]},
            {"groups": [dict(members=["C2"], priority="low", reason="unclear"),
                        dict(members=["C1"], priority="high", reason="two batches")]},
        ]
        existing = dict(self.item, target="vllm_ascend/ops/test.py", status="claimed", opportunity_id="old")
        with patch.object(hub, "list_opportunities", return_value=[existing]):
            result = self.discover(maximum=1)
        self.assertEqual(self.cli.call_count, 3)
        self.assertIn("input_tokens_per_s", self.cli.call_args_list[0].args[0][1])
        self.assertIn("right_over_left", self.cli.call_args_list[-1].args[0][1])
        self.assertEqual(result["missing_cases"], ["D3"])
        self.assertEqual(result["missing"], {"P1": "timeline"})
        self.assertEqual(len(result["deferred"]), 1)
        best, = result["opportunities"]
        self.assertEqual(best["cases"], ["P1", "P2"])
        self.assertEqual(best["related_hub"], [{"id": "old", "status": "claimed"}])
        self.assertEqual([s["observation"] for s in best["sources"]], ["row 1", "row 2"])
        self.assertEqual(lab.read(self.folder / "opportunities.json"), result)
        self.assertFalse((self.runs / "sample-P1/opportunities.json").exists())
        self.publish.assert_not_called()

    def test_preview_and_empty_findings_skip_agent_or_synthesis(self):
        with contextlib.redirect_stdout(io.StringIO()):
            discovery.main(["sample"])
        self.cli.assert_not_called()
        self.assertFalse(list(self.root.glob("report-*")))
        self.replies = [{"opportunities": [], "missing": "insufficient evidence"}] * 2
        result = self.discover()
        self.assertEqual(len(result["missing"]), 2)
        self.assertEqual(self.cli.call_count, 2)
        self.assertEqual(result["opportunities"], [])

    def test_last_case_cannot_introduce_new_source(self):
        def add_file(*args, **kwargs):
            if self.cli.call_count == 2:
                (lab.ENGINE / "vllm_ascend/ops/new.py").touch()
            return self.fake_cli(*args, **kwargs)

        self.cli.side_effect = add_file
        self.replies = [{"opportunities": [], "missing": "timeline"},
                        {"opportunities": [dict(self.item, target="ops/new.py")]},
                        {"groups": [dict(members=["C1"], priority="high", reason="new")]}]
        with self.assertRaisesRegex(ValueError, "干净引擎提交"):
            self.discover()
        self.assertEqual(self.cli.call_count, 2)
        self.assertFalse((self.folder / "opportunities.json").exists())

    def test_ignored_file_is_not_part_of_captured_source(self):
        (lab.ENGINE / ".git/info/exclude").write_text("ignored.py\n")
        (lab.ENGINE / "vllm_ascend/ops/ignored.py").touch()
        self.replies = [{"opportunities": [dict(self.item, target="ops/ignored.py")]},
                        {"opportunities": [], "missing": "timeline"},
                        {"groups": [dict(members=["C1"], priority="high", reason="ignored")]}]
        with self.assertRaisesRegex(ValueError, "采集提交"):
            self.discover()
        self.assertFalse((self.folder / "opportunities.json").exists())

    def test_commit_change_during_synthesis_blocks_ranking(self):
        def switch_commit(*args, **kwargs):
            if self.cli.call_count == 3:
                self.commit_engine()
            return self.fake_cli(*args, **kwargs)

        self.cli.side_effect = switch_commit
        self.replies = [{"opportunities": [self.item]}] * 2 + [
            {"groups": [dict(members=["C1"], priority="high", reason="shared")]}]
        with self.assertRaisesRegex(ValueError, "干净引擎提交"):
            self.discover()
        self.assertFalse((self.folder / "opportunities.json").exists())

    def test_fail_closed_on_approval_invalid_source_or_cross_case_invention(self):
        good = {"opportunities": [self.item]}
        for invalid in [None, {"opportunities": [dict(self.item, phase="decode")]},
                        {"opportunities": [dict(self.item, target="../escape.py")]},
                        {"opportunities": [dict(self.item, risk=" ")]}]:
            self.replies = [invalid]
            with self.assertRaises(ValueError):
                self.discover()
            self.assertFalse((self.folder / "opportunities.json").exists())
        for ids in [["C2"], ["C1", "C1"], []]:
            self.replies = [good, good, {"groups": [dict(members=ids, reason="x", priority="high")]}]
            with self.assertRaises(ValueError):
                self.discover()
            self.assertFalse((self.folder / "opportunities.json").exists())
        self.publish.assert_not_called()

    def test_all_twelve_cases_from_collection_to_local_ranking(self):
        import shutil

        from tools.matrix import profile_matrix

        def execute(run, arm, plan, **kwargs):
            lab.save(run / f"{arm}.graph.json", dict(cudagraph_mode="FULL_AND_PIECEWISE",
                     cudagraph_capture_sizes=[1, 2, 4], max_cudagraph_capture_size=4))
            if plan.get("mode") == "matrix_r0":
                stats = []
                for i, workload in enumerate(plan["matrix_workloads"]):
                    execute(run / str(i), "R0", workload)
                    stats.append(dict(case=workload["case"], rounds=workload.get("rounds", 1)))
                lab.save(run / "R0.timing.json", dict(workloads=stats))
                lab.save(run / "R0.settings.json", plan["baseline"])
                lab.save(run / "R0.command.json", dict(source_kind="clean", devices=plan["devices"],
                         exit_code=0, commit=self.commit))
                return
            n = plan["batch"]
            phase = plan["phase"]
            if phase == "dynamic":
                rows = [dict(req, start_s=i // n, end_s=i // n + 1, output_len=1, ttft_s=1, e2e_s=1,
                             output_sha256="same", finish_reason="stop", tpot_s=None)
                        for i, req in enumerate(plan["requests"])]
                lab.save(run / f"{arm}.requests.json", rows)
            else:
                rounds = plan["profile_rounds"] if arm == "profile" else plan["rounds"]
                length = plan["output_len"]
                req = dict(tokens=[1]*length, ttft_s=.2, e2e_s=1)
                with (run / ("profile-rounds.jsonl" if arm == "profile" else "R0.jsonl")).open("x") as log:
                    for i in range(rounds):
                        print(json.dumps(dict(batch=n, round=i, requests=[req]*n, prompt_sha256=str(i),
                                              input_tokens_per_s=n*plan["input_len"],
                                              output_tokens_per_s=n*length)), file=log)
            if arm == "R0":
                return
            prompt = plan.get("input_len", 1)
            steps = plan.get("decode_steps", plan.get("profile_rounds", 1))
            anchors = {}
            for step in range(1, steps+1):
                anchors[str(step)] = dict(
                    phase="mixed" if phase == "dynamic" else phase, batch=n,
                    tokens=n * (prompt if phase == "prefill" else 1), logical_step=str(step),
                    request_hash=str(step), cohort_hash="fixed", graph="FULL_AND_PIECEWISE",
                    prompt_lengths=[prompt]*n, spec_tokens=0,
                    kv_lengths=[0 if phase == "prefill" else prompt+step-1]*n,
                    prefill_chunks=[[f"{step}-{j}", prompt] for j in range(n)],
                )
            for rank in ("0", "1"):
                dst = run / "raw" / f"rank{rank}"
                dst.mkdir(parents=True)
                shutil.copy(lab.EXAMPLE / dst.name / "op_statistic.csv", dst)
                (dst / "step_trace_time.csv").write_text(
                    "Step,Stage,Computing,Communication(Not Overlapped),Free\n"
                    + "".join(f"{step},10,6,2,2\n" for step in anchors))
                lab.save(run / "raw" / f"anchors-{rank}.json", anchors)

        with (
            patch.object(lab, "execute", side_effect=execute) as launch,
            patch.object(lab, "snapshot", return_value={"commit": self.commit}),
            patch.object(lab.catalog, "audit", return_value=[]),
            patch.object(lab, "reference_source", side_effect=lambda _: contextlib.nullcontext(self.runs / "clean")),
            patch.dict(lab.NODE_CFG, locks_dir=self.runs / ".locks"),
            contextlib.redirect_stdout(io.StringIO()),
        ):
            profile_matrix.main(["all12", "--execute", "--csv", "--devices", "0,1"])
            self.assertEqual([c.args[1] for c in launch.call_args_list], ["profile", "R0"] * 12)
            launch.reset_mock()
            profile_matrix.main(["shared", "--execute", "--csv", "--devices", "0,1", "--reuse-r0"])
            self.assertEqual([c.args[1] for c in launch.call_args_list], ["profile"] * 12 + ["R0"])
            self.assertEqual(len(report.build("shared")["cases"]), 12)
            profile_matrix.main(["shared", "--resume", "--execute"])
            self.assertEqual(launch.call_count, 13)
            with self.assertRaises(ValueError):
                profile_matrix.main(["shared", "--resume", "--devices", "2,3", "--execute"])
            (self.runs / ".matrix/shared/baseline/shared/0/R0.jsonl").write_text("[]")
            with self.assertRaises(ValueError):
                profile_matrix.main(["shared", "--resume", "--execute"])
            with self.assertRaises(ValueError):
                report.build("shared")
            self.assertEqual(launch.call_count, 13)
        data = report.build("all12")
        self.assertEqual(len(data["comparisons"]), 9)
        self.assertEqual(data["cases"]["D7"]["phases"]["decode"]["kv_range"], [4096, 4127])
        self.assertEqual(data["cases"]["M2"]["baseline"]["peak_in_flight"], 32)
        for _case, row in data["cases"].items():
            self.replies.append({"opportunities": [dict(self.item, phase=row["workload"]["phase"])]})
        self.replies.append({"groups": [dict(members=["C1"], reason="common", priority="medium")]})
        result = discovery.discover(data, report.write(data))
        self.assertEqual(self.cli.call_count, 13)
        self.assertEqual(len(result["opportunities"][0]["cases"]), 12)
        self.publish.assert_not_called()
