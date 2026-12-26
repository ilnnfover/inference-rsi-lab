"""Offline contracts for the single-row MoE scope report."""

import hashlib
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import lab
import worker
from rsi_lab import hub
from rsi_lab.core import catalog, graphs
from rsi_lab.core.dynamic_workload import requests_for
from tests import test_region_screen, test_serving_smoke
from tests.hub_fixture import write_arm
from tests.multiagent_fixture import MultiAgentFixture


class ScopeTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))

    def test_empty_archive_keeps_disabled_without_writes(self):
        run = subprocess.run(
            [sys.executable, "-m", "rsi_lab.pipeline.moe_scope", str(self.root)],
            text=True, capture_output=True, timeout=30,
        )
        self.assertEqual(run.returncode, 0, run.stderr)
        result = json.loads(run.stdout)
        self.assertEqual(result["decision"], "keep_disabled")
        self.assertIsNone(result["acceptance_passed"])
        self.assertIn("tail", result["missing"])
        self.assertEqual(list(self.root.iterdir()), [])


class RouteTests(unittest.TestCase):
    def setUp(self):
        from rsi_lab.pipeline import moe_scope
        self.scope = moe_scope
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        pin = catalog.read("baseline")
        self.off = catalog.switches()
        self.on = catalog.switches(moe_scope.FLAG, True)
        self.normal = lab.read(lab.ROOT / "qwen35.json")
        self.graph = dict(cudagraph_mode="FULL_AND_PIECEWISE", cudagraph_capture_sizes=graphs.DEFAULT,
                          max_cudagraph_capture_size=512)
        self.common = dict(devices="0,1", baseline=self.off, flag=moe_scope.FLAG, engine=self.normal,
                           environment=dict(commit=pin["development"], host_commit=pin["host"],
                                            model_files={"config.json": "qwen"}),
                           patch_sha256=hashlib.sha256(b"").hexdigest())
        self.probe = self.root / "probe.py"
        self.probe.write_text("synthetic")
        self.enterContext(patch.object(moe_scope, "PROBE", self.probe))
        self.work = []
        self.steps = []
        for case, batch in (("D1", 1), ("D2", 8)):
            self.workload(case, batch, 1024, 128)
            self.step([1024] * batch, "NONE")
            for _ in range(127):
                self.step([1] * batch)
        self.workload("single", 1, 1, 1)
        self.step([1], "PIECEWISE")
        self.workload("tail", 1, 5, 1)
        self.step([4], "PIECEWISE")
        self.step([1])
        self.workload("mixed", 2, 3, 2)
        self.step([3, 2], "PIECEWISE")
        self.step([1, 1])
        self.step([0, 1])
        self.workload("padded", 1, 1, 1)
        self.step([1], rows=2)
        self.workload("layout", 1, 1, 1)
        self.step([1], "NONE")
        self.plan = dict(self.common, mode="route", screen_workloads=self.work, probe_sha256=lab.digest(self.probe),
                         engine=dict(self.normal, worker_cls="tools.probes.moe_route.RouteWorker"))
        self.archive()

    def workload(self, case, batch, length, output):
        self.work.append(dict(case=case, batch=batch, input_len=length, output_len=output, rounds=1))
        self.kv = [0] * batch

    def step(self, scheduled, mode="FULL", rows=None):
        i = len(self.work) - 1
        reqs = [j for j, n in enumerate(scheduled) if n]
        prompt = self.work[i]["input_len"]
        kv = [self.kv[j] for j in reqs]
        kinds = {"decode" if k >= prompt else "prefill" for k in kv}
        self.steps.append(dict(
            mode=mode, request_ids=[f"{i}:0-{j}" for j in reqs], step=len(self.steps) + 1,
            scheduled=[scheduled[j] for j in reqs], tokens=sum(scheduled), rows=rows or sum(scheduled),
            phase="mixed" if len(kinds) > 1 else kinds.pop(), prompt_lengths=[prompt] * len(reqs),
            batch=len(reqs), replayed=mode != "NONE", kv_lengths=kv, expected=40, unknown=0,
        ))
        for j in reqs:
            self.kv[j] += scheduled[j]

    @staticmethod
    def bind(path):
        files = lab.evidence_files(path)
        files.pop("manifest.json", None)
        (path / "manifest.json").write_text(json.dumps(files))

    def archive(self):
        for i, arm in enumerate(("B0", "B1", "rollback")):
            folder = self.root / arm
            folder.mkdir(exist_ok=True)
            on = arm == "B1"
            (folder / "plan.json").write_text(json.dumps(self.plan))
            (folder / "R0.graph.json").write_text(json.dumps(self.graph))
            (folder / "R0.settings.json").write_text(json.dumps(self.on if on else self.off))
            for j, w in enumerate(self.work):
                (folder / str(j)).mkdir(exist_ok=True)
                tokens = [{"tokens": [3] * w["output_len"]} for _ in range(w["batch"])]
                prompt = hashlib.sha256(json.dumps(worker.prompts(w, 0)).encode()).hexdigest()
                row = dict(prompt_sha256=prompt, requests=tokens, round=0, batch=w["batch"])
                (folder / str(j) / "R0.jsonl").write_text(json.dumps(row))
            for rank in (0, 1):
                with (folder / f"rank{rank}.jsonl").open("w") as log:
                    for step in self.steps:
                        index = int(step["request_ids"][0].split(":")[0])
                        case = self.work[index]["case"]
                        reason = "multi" if step["rows"] > 1 else "layout" if case == "layout" else None
                        if not on:
                            reason = "disabled"
                        row = dict(step, rank=rank, pid=100 + i * 2 + rank, enabled=on,
                                   hit=0 if reason else 40, fallback={reason: 40} if reason else {})
                        print(json.dumps(row), file=log)
            self.bind(folder)

    def test_routes_match_but_without_measurements_stay_disabled(self):
        result = self.scope.report(self.root)
        self.assertEqual(result["decision"], "keep_disabled")
        self.assertEqual(result["missing"], [], result["gaps"])
        self.assertIn("timed", result["gaps"])
        self.assertEqual(result["counts"]["B1"][1]["D1/decode/FULL/hit"], 127 * 40)
        self.assertEqual(result["counts"]["B1"][1]["single/prefill/PIECEWISE/expected_hit"], 40)
        self.assertEqual(result["counts"]["B1"][1]["tail/prefill/FULL/hit"], 40)
        self.assertTrue(result["rollback_verified"])
        self.assertEqual(result["counts"]["rollback"][0]["D1/decode/FULL/disabled"], 127 * 40)

    def test_repeated_step_on_both_cards_fails_even_when_totals_match(self):
        self.steps[2]["kv_lengths"] = self.steps[1]["kv_lengths"]
        self.archive()
        self.assertIn("KV", str(self.scope.report(self.root)["gaps"]))

    def test_missing_shared_graph_tail_preserves_D1_observations(self):
        self.work[3]["case"] = "short"
        self.archive()
        result = self.scope.report(self.root)
        self.assertIn("tail", result["missing"])
        self.assertIn("D1/decode/FULL/hit", result["counts"]["B1"][0])

    def attach(self):
        """Use the real regional, ABBA, L4 and smoke readers. Stub only the Hub queue."""
        fixture = test_region_screen.RegionTests()
        fixture.setUp()
        self.addCleanup(fixture.doCleanups)
        self.enterContext(patch.object(lab, "engine_config", return_value=self.normal))
        snapshot = fixture.snapshot
        self.enterContext(patch.object(
            lab, "snapshot", side_effect=lambda *a, **kw: dict(snapshot(*a, **kw), model_files={"config.json": "qwen"})
        ))
        region = fixture.trial(("moe-decode-dispatch",), ("D1", "D2"))
        trial, smoke, timed = [self.root / key for key in ("trial", "smoke-1", "timed")]
        trial.mkdir()
        smoke.mkdir()
        plan = dict(self.common, mode="live", phase="decode", batch=1, input_len=1024, output_len=128,
                    primary="tpot_s", blocks=2, rounds=3, noise_floor=.01, protocol="switch",
                    order=lab.schedule(2, "switch"), verification_of="sub", submission_patch_sha256=self.scope.EMPTY)
        launcher = lab.ROOT / "launch.sh"
        plan["environment"] = dict(plan["environment"], launcher=lab.digest(launcher), source="test-engine")
        lab.save(trial / "plan.json", plan)
        lab.save(trial / "change.json", {"flag": self.scope.FLAG, "action": "reuse"})
        lab.save(trial / "arms.json", {"reference": self.off, "B0": self.off, "B1": self.on})
        (trial / "candidate.patch").touch()
        for arm in plan["order"]:
            lab.save(trial / f"{arm}.settings.json", self.on if lab.candidate(arm) else self.off)
            lab.save(trial / f"{arm}.graph.json", self.graph)
            lab.save(trial / f"{arm}.command.json", dict(
                cmd=["bash", str(launcher), str(trial), arm], devices="0,1", exit_code=0,
                commit=plan["environment"]["commit"], source_kind="clean" if arm == "R0" else "candidate",
                source="reference" if arm == "R0" else "test-engine",
            ))
            write_arm(trial / f"{arm}.jsonl", tpot=114 if lab.candidate(arm) else 127, tokens=[3] * 128)
        lab.save(trial / "result.json", lab.evaluate(trial, plan))
        self.bind(trial)
        proof, = MultiAgentFixture._proofs(trial, [self.scope.FLAG])
        lab.save(trial / "attribution.json", {"verdict": "verified_faster", "evidence": lab.read(proof)})
        lab.save(smoke / "plan.json", dict(self.common, mode="serving_smoke", requests=requests_for("SMOKE")))
        for arm in ("B0", "B1"):
            lab.save(smoke / f"smoke-{arm}.requests.json", test_serving_smoke._make_rows())
            lab.save(smoke / f"smoke-{arm}.settings.json", self.on if arm == "B1" else self.off)
            lab.save(smoke / f"smoke-{arm}.graph.json", self.graph)
        self.bind(smoke)
        self.record = dict(independent=True, manifest_sha256=lab.digest(trial / "manifest.json"),
                           attribution_sha256=lab.digest(trial / "attribution.json"),
                           serving_smoke=dict(status="pass", manifest_sha256=lab.digest(smoke / "manifest.json")))
        self.enterContext(patch.object(hub, "promotion_evidence", return_value=(self.common, {}, [self.record], None)))
        matrix = [dict(w, rounds=7) for w in self.work[2:]]
        for name, arms in [("baseline", ["R0", "R1"]), ("candidate-00", ["00-0-B1"])]:
            path = timed / name
            path.mkdir(parents=True)
            lab.save(path / "plan.json", dict(self.common, mode="live", screen_workloads=matrix))
            if name != "baseline":
                (path / "candidate.patch").touch()
            for arm in arms:
                lab.save(path / f"{arm}.settings.json", self.off if name == "baseline" else self.on)
                lab.save(path / f"{arm}.graph.json", self.graph)
                for i, w in enumerate(matrix):
                    (path / str(i)).mkdir(exist_ok=True)
                    req = dict(tokens=[3] * w["output_len"], ttft_s=1., e2e_s=2.)
                    with (path / str(i) / f"{arm}.jsonl").open("w") as log:
                        for n in range(7):
                            row = dict(batch=w["batch"], round=n, requests=[req] * w["batch"],
                                       prompt_sha256=hashlib.sha256(json.dumps(worker.prompts(w, n)).encode()).hexdigest(),
                                       output_tokens_per_s=.1)
                            print(json.dumps(row), file=log)
        self.bind(timed)
        self.paths = dict(region=region, timed=timed, verify=trial, smoke=smoke)

    def test_complete_evidence_is_read_only_and_non_authoritative(self):
        self.attach()
        before = lab.evidence_files(self.root)
        with patch("subprocess.Popen", side_effect=AssertionError), patch.object(lab, "save", side_effect=AssertionError):
            result = self.scope.report(self.root, **self.paths)
        self.assertEqual(result["decision"], "ready_to_enable_within_scope", result)
        self.assertIsNone(result["acceptance_passed"])
        self.assertEqual(lab.evidence_files(self.root), before)
        self.assertAlmostEqual(result["D1_gain"], 1 - 114 / 127)
        self.record["independent"] = False
        self.assertEqual(self.scope.report(self.root, **self.paths)["decision"], "keep_disabled")

    def test_no_timed_or_reused_timed_probe_blocks(self):
        self.attach()
        for path in (None, self.root / "B1", self.root / "missing"):
            self.paths["timed"] = path
            self.assertEqual(self.scope.report(self.root, **self.paths)["decision"], "keep_disabled")

    def test_invalid_rollback_or_routes_block_whole_scope(self):
        self.attach()
        for arm, step, problem in [
            ("B1", 1, {"unknown": 1}), ("B0", 1, {"hit": 40, "fallback": {}}),
            ("B1", 1, {"hit": 0, "fallback": {"layout": 40}}),
            ("B1", 129, {"hit": 40, "fallback": {}}), ("rollback", 1, {"replayed": False}),
            ("B1", 1, None),
        ]:
            with self.subTest(arm=arm, problem=problem):
                self.archive()
                path = self.root / arm / "rank1.jsonl"
                rows = path.read_text().splitlines()
                if problem is None:
                    del rows[step]
                else:
                    rows[step] = json.dumps(dict(json.loads(rows[step]), **problem))
                path.write_text("\n".join(rows))
                self.bind(path.parent)
                result = self.scope.report(self.root, **self.paths)
                self.assertEqual(result["decision"], "keep_disabled")
                self.assertIn(arm, str(result["gaps"]))

    def test_stale_source_wrong_probe_and_bad_tokens(self):
        self.attach()
        for key, value in (("mode", "live"), ("flag", "stale"), ("patch_sha256", "x"),
                           ("probe_sha256", "x"), ("environment", dict(commit="stale", host_commit="stale"))):
            with self.subTest(key=key), patch.dict(self.plan, {key: value}):
                self.archive()
                self.assertEqual(self.scope.report(self.root, **self.paths)["decision"], "keep_disabled")
        self.archive()
        for arm in ("rollback", "B1", "B0"):
            path = self.root / arm / "0/R0.jsonl"
            row = lab.read(path)
            row["requests"][0]["tokens"][0] = False
            path.write_text(json.dumps(row))
            self.bind(path.parent.parent)
            self.assertEqual(self.scope.report(self.root, **self.paths)["decision"], "keep_disabled")

    def test_moved_chunk_wrong_prompt_or_timing_identity_blocks(self):
        self.attach()
        path = self.root / "B1/rank1.jsonl"
        rows = [json.loads(line) for line in path.read_text().splitlines()]
        rows[256], rows[257] = rows[257], rows[256]
        for i, row in enumerate(rows, 1):
            row["step"] = i
        path.write_text("\n".join(map(json.dumps, rows)))
        self.bind(path.parent)
        self.assertEqual(self.scope.report(self.root, **self.paths)["decision"], "keep_disabled")
        self.archive()
        for arm in ("B0", "B1", "rollback"):
            path = self.root / arm / "0/R0.jsonl"
            path.write_text(json.dumps(dict(lab.read(path), prompt_sha256="f" * 64)))
            self.bind(path.parent.parent)
        self.assertEqual(self.scope.report(self.root, **self.paths)["decision"], "keep_disabled")
        self.archive()
        path = self.paths["timed"] / "candidate-00/plan.json"
        path.write_text(json.dumps(dict(lab.read(path), flag="other", patch_sha256="d" * 64)))
        self.bind(self.paths["timed"])
        self.assertEqual(self.scope.report(self.root, **self.paths)["decision"], "keep_disabled")

    def test_unexpected_warmup_hit_must_not_disappear(self):
        self.attach()
        folder = self.root / "B0"
        path = folder / "rank0.jsonl"
        row = json.loads(path.read_text().splitlines()[1])
        row.update(step=len(self.steps) + 1, request_ids=["0:-1-0"], hit=40, fallback={})
        with path.open("a") as stream:
            print(json.dumps(row), file=stream)
        self.bind(folder)
        self.assertEqual(self.scope.report(self.root, **self.paths)["decision"], "keep_disabled")

    def test_reject_different_timed_model_even_with_same_host_and_device_numbers(self):
        self.attach()
        timed = self.paths["timed"]
        path = timed / "candidate-00/plan.json"
        plan = lab.read(path)
        plan["environment"]["model_files"] = {"config.json": "other"}
        path.write_text(json.dumps(plan))
        self.bind(timed)
        self.assertEqual(self.scope.report(self.root, **self.paths)["decision"], "keep_disabled")

    def test_unbound_launch_settings_cannot_prove_a_single_switch(self):
        self.attach()
        trial = self.paths["verify"]
        name = "00-0-B1.settings.json"
        (trial / name).write_text(json.dumps(self.off))
        manifest = lab.read(trial / "manifest.json")
        manifest.pop(name)
        (trial / "manifest.json").write_text(json.dumps(manifest))
        self.record["manifest_sha256"] = lab.digest(trial / "manifest.json")
        proof = lab.read(trial / "attribution.json")
        proof["evidence"]["manifest_sha256"] = self.record["manifest_sha256"]
        (trial / "attribution.json").write_text(json.dumps(proof))
        self.record["attribution_sha256"] = lab.digest(trial / "attribution.json")
        self.assertEqual(self.scope.report(self.root, **self.paths)["decision"], "keep_disabled")

    def test_bad_region_cannot_hide_a_valid_independent_D1_result(self):
        self.attach()
        self.paths["region"] = self.root / "incomplete"
        result = self.scope.report(self.root, **self.paths)
        self.assertEqual(result["decision"], "keep_disabled")
        self.assertAlmostEqual(result["D1_gain"], 1 - 114 / 127)

    def test_copying_off_logs_does_not_prove_restart(self):
        self.attach()
        folder = self.root / "rollback"
        for rank in ("rank0.jsonl", "rank1.jsonl"):
            (folder / rank).write_bytes((self.root / "B0" / rank).read_bytes())
        self.bind(folder)
        result = self.scope.report(self.root, **self.paths)
        self.assertFalse(result["rollback_verified"])
        self.assertEqual(result["decision"], "keep_disabled")

    def test_one_regressing_endpoint_cannot_be_hidden_by_inconclusive_signal(self):
        self.attach()
        replay = self.scope.region_report.report(self.paths["region"])
        row = replay["candidates"][0]["cases"][1]
        row.update(signal="inconclusive", gain_vs_R0=-.014, gain_vs_R1=-.008)
        with patch.object(self.scope.region_report, "report", return_value=replay):
            result = self.scope.report(self.root, **self.paths)
        self.assertEqual(result["decision"], "keep_disabled")
