import json
import os
import shutil
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from rsi_lab import hub
from rsi_lab.agent import coding
from rsi_lab.agent import opportunity as value
from rsi_lab.core.evidence import digest, save
from tests.scope_fixture import plan_for
from tools.matrix.fit_moe_rates import fit


class ValueTest(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.run = self.root / "run"
        self.run.mkdir()
        self.ref = self.root / "reference"
        self.ref.mkdir()
        self.plan = plan_for()
        self.case = dict(target="ops/m.py", method="native", ops=["GMM"], mechanism="parts", flag="f",
                         retry_when="lower overhead", changed="", shape="x", bottleneck="write",
                         predicted_pct=7, covered_intervals=2)
        self.write_ref()
        save(self.run / "plan.json", self.plan)
        self.enterContext(patch.dict(os.environ, RSI_HISTORY_HUBS=""))
        self.enterContext(patch.object(hub, "HUB", self.root / "hub"))

    def write_ref(self):
        for path in self.ref.iterdir():
            path.unlink()
        save(self.ref / "plan.json", self.plan)
        save(self.ref / "result.json", dict(mode="live", verdict="noise", mismatches=[],
                                             baseline_check=dict(verdict="within_noise")))
        requests = [dict(tokens=[1] * self.plan["output_len"], ttft_s=t, e2e_s=t + .16) for t in (.1, .2)]
        rows = [dict(requests=requests, prompt_sha256="p", batch=2, round=i, output_tokens_per_s=5)
                for i in range(3)]
        (self.ref / "R0.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
        save(self.ref / "manifest.json", {p.name: digest(p) for p in self.ref.iterdir() if p.name != "manifest.json"})

    def assess(self, **kwargs):
        return value.assess(self.run, self.plan, dict(self.case, **kwargs))

    def test_cross_device_matrix_filters_before_recency(self):
        newer = self.root / "newer"
        shutil.copytree(self.ref, newer)
        changed = plan_for(("0", "5"))
        hub._write_atomic(newer / "plan.json", changed)
        rows = (newer / "R0.jsonl").read_text().replace('"prompt_sha256": "p"', '"prompt_sha256": "other"')
        (newer / "R0.jsonl").write_text(rows)
        hub._write_atomic(newer / "manifest.json",
                          {p.name: digest(p) for p in newer.iterdir() if p.name != "manifest.json"})
        os.utime(self.ref / "R0.jsonl", (1, 1))
        for plan, good, bad in ((self.plan, self.ref, newer), (changed, newer, self.ref)):
            with self.subTest(expected=good.name):
                ref = value.reference(good, plan)
                self.assertEqual(value.baseline(self.run, plan, None), ref)
                self.assertEqual(ref["sha256"], digest(good / "R0.jsonl"))
                with self.assertRaisesRegex(ValueError, "physical"):
                    value.reference(bad, plan)
        self.plan = plan_for(("4", "3"))
        self.assertEqual(self.assess()["reason"], "missing_matched_r0")
        self.plan["environment"]["runtime"].pop("logical_to_physical")
        self.write_ref()
        d = self.assess()
        self.assertEqual(d["reason"], "missing_matched_r0")
        self.assertIsNone(d["required_ms_per_hit"])
        with self.assertRaisesRegex(ValueError, "physical"):
            value.reference(self.ref, self.plan)

    def test_trial_and_parent_cannot_bypass_scope(self):
        binding = self.assess()["binding"]
        trial = dict(binding, pairs_ms=[[10, 5]] * 15, exact=True, activated=True)
        self.assertEqual(self.assess(trial=trial)["decision"], "implement")
        self.plan = plan_for(("0", "5"))
        self.write_ref()
        with self.assertRaisesRegex(ValueError, "工况"):
            self.assess(trial=trial)
        self.plan["environment"]["local_parent"] = "new"
        self.assertEqual(self.assess()["reason"], "missing_matched_r0")
        self.write_ref()
        self.assertIsNotNone(self.assess()["baseline"])
        self.plan["baseline"]["env"]["VLLM_HUST_SWITCH"] = "0"
        self.assertEqual(self.assess()["reason"], "missing_matched_r0")

    def test_private_parent_boundary_precedes_loading_evidence(self):
        save(self.ref / "scope.json", {"local_parent": "private"})
        with patch.object(value, "read", side_effect=AssertionError("unexpected private read")):
            self.assertIsNone(value.baseline(self.run, self.plan, None))
            with self.assertRaisesRegex(ValueError, "parent"):
                value.baseline(self.run, self.plan, self.ref)

    def test_coverage_and_per_rank_operator_totals_are_soft(self):
        save(self.run / "profile.json", dict(alignment=dict(status="anchored", matched_steps=2),
             ranks={k: dict(top=[dict(op_type="GroupedMatmul", total_time=v)]) for k, v in [("0", 2000), ("1", 3000)]}))
        d = self.assess()
        self.assertAlmostEqual(d["baseline"]["ms"], 40)
        self.assertAlmostEqual(d["required_ms_per_hit"], 4)
        self.assertEqual(d["rank_operator_ms"], {"0": 1, "1": 1.5})
        self.assertAlmostEqual(d["required_local_pct"]["0"], 400)
        self.assertEqual(d["decision"], "probe")
        self.assertIsNone(d["acceptance_passed"])
        folder = self.run / "raw/rank0/ASCEND_PROFILER_OUTPUT"
        folder.mkdir(parents=True)
        csv = folder / "op_statistic.csv"
        csv.write_text("OP Type,Total Time(us)\nCast,6000\n")
        profile = value.read(self.run / "profile.json")
        profile["ranks"]["0"]["sha256"] = digest(csv)
        hub._write_atomic(self.run / "profile.json", profile)
        self.assertEqual(self.assess(ops=["Cast"])["rank_operator_ms"], {"0": 3})
        csv.write_text("tampered")
        self.assertFalse(self.assess(ops=["Cast"])["rank_operator_ms"])
        self.plan["profile_rounds"] = 2
        self.assertFalse(self.assess()["rank_operator_ms"])

    def test_ttft_uses_whole_request(self):
        self.plan.update(phase="prefill", primary="ttft_s", output_len=1)
        self.write_ref()
        self.assertAlmostEqual(self.assess(covered_intervals=1)["required_ms_per_hit"], 7.5)
        with self.assertRaises(ValueError):
            self.assess()

    def test_corruption_and_mismatched_host(self):
        self.plan["environment"]["host_commit"] = "other"
        self.assertIsNone(self.assess()["baseline"])
        with self.assertRaises(ValueError):
            value.assess(self.run, self.plan, self.case, self.ref)
        self.write_ref()
        (self.ref / "R0.jsonl").write_text("bad")
        self.assertIsNone(self.assess()["required_ms_per_hit"])
        with self.assertRaises(ValueError):
            value.assess(self.run, self.plan, self.case, self.ref)

    def test_runtime_mismatch_blocks_auto_and_explicit_r0_and_forecast_reuse(self):
        env = self.plan["environment"]
        for diff in (
            dict(profile_runtime=None),
            dict(profile_runtime=dict(self.plan["profile_runtime"], inherited_sha256="other")),
            dict(profile_runtime=dict(self.plan["profile_runtime"], vllm_plugins="other")),
            dict(profile_runtime=dict(self.plan["profile_runtime"], runtime_env_sha256="other")),
            dict(environment=dict(env, runtime=dict(env["runtime"], versions={"torch": "v2"}))),
            dict(environment=dict(env, runtime=dict(env["runtime"], extensions={"kernel.so": "other"}))),
            dict(environment=dict(env, model_files=dict(env["model_files"], tokenizer="other"))),
            dict(environment=dict(env, weights_stat={"model.safetensors": [100, 456]})),
            dict(baseline={"env": {"SWITCH": "1"}}),
        ):
            with self.subTest(diff=diff):
                other = dict(self.plan, **diff)
                self.assertIsNone(value.baseline(self.run, other, None))
                with self.assertRaises(ValueError):
                    value.baseline(self.run, other, self.ref)
        self.plan.pop("profile_runtime")
        self.write_ref()
        self.assertIsNone(self.assess()["baseline"])

    def test_stale_trial_or_proof_cannot_decide_a_different_implementation(self):
        binding = self.assess()["binding"]
        trial = dict(binding, pairs_ms=[[10, 5]] * 15, exact=True, activated=True)
        proof = dict(binding, reviewed=True, basis="GMM only", upper_ms=1)
        for stale in (dict(trial=trial), dict(proof=proof)):
            for diff in (dict(ops=["FIA"]), dict(changed="different kernel"), dict(extra_us=25),
                         dict(bottleneck="communication"), dict(retry_when="different layout")):
                with self.subTest(diff=diff), self.assertRaises(ValueError):
                    self.assess(**diff, **stale)
        self.plan["profile_runtime"]["inherited_sha256"] = "other"
        with self.assertRaises(ValueError):
            self.assess(trial=trial)
        with self.assertRaises(ValueError):
            self.assess(proof=proof)

    def test_proof_and_trials(self):
        d = self.assess()
        proof = dict(d["binding"], reviewed=True, basis="review", upper_ms=d["required_ms_per_hit"])
        self.assertEqual(self.assess(proof=proof)["decision"], "reject")
        proof.pop("upper_ms")
        proof.update(unchanged_duplicate=True)
        self.assertEqual(self.assess(proof=proof)["decision"], "reject")
        revised = self.assess(changed="other")["binding"]
        self.assertEqual(self.assess(proof=dict(proof, **revised), changed="other")["decision"], "probe")
        with self.assertRaises(ValueError):
            self.assess(proof=dict(proof, method="other"))
        trial = dict(d["binding"], pairs_ms=[[10, 5]] * 15, exact=True, activated=True)
        self.assertEqual(self.assess(trial=trial)["decision"], "implement")
        self.assertEqual(self.assess(trial=trial, proof=proof)["reason"], "conflicting_evidence")
        for extra in (dict(exact=False), dict(activated=False), dict(pairs_ms=[[10, 9]] * 15)):
            self.assertEqual(self.assess(trial=dict(trial, **extra))["decision"], "probe")
        for extra in (dict(shape="y"), dict(pairs_ms=[[10, 5]] * 14), dict(covered_intervals=3)):
            with self.assertRaises(ValueError):
                self.assess(trial=dict(trial, **extra))

    def test_model_cannot_supply_proof_or_nan(self):
        coding._check(dict(answer="a", decisions=[], proposals=[self.case]), [], design=True)
        for extra in (dict(proof={}), dict(trial={}), dict(predicted_pct=float("nan")), dict(covered_intervals=True)):
            with self.assertRaises(ValueError):
                coding._check(dict(answer="a", decisions=[], proposals=[dict(self.case, **extra)]), [], design=True)

    def test_cli_prevents_duplicate_dispatch_and_reuses_calibration(self):
        def invoke(*args):
            return coding.command(["run", *args], self.root, {}, {})
        folder = self.root / ".coding/run/design"
        folder.mkdir(parents=True)
        reply = dict(answer="ok", decisions=[], proposals=[self.case])
        save(folder / "reply.json", reply)
        save(folder / "history_refs.json", [])
        (folder / "prompt.md").write_text("[]")
        (folder / "answer.txt").write_text("ok")
        record = dict(schema_version=1, stage="design", run="run", plan_sha256=digest(self.run / "plan.json"),
                      completed_at="2026-10-01T01:00:00+00:00", files={n: digest(folder / n) for n in coding.FILES})
        save(folder / "record.json", dict(record, binding_sha256=hub.canonical_sha256(record)))
        save(self.run / "change.json", dict(flag="other"))
        with self.assertRaisesRegex(ValueError, "冲突"):
            invoke("assess", "--choice", "primary")
        hub._write_atomic(self.run / "change.json", dict(flag="f"))
        d = invoke("assess")
        proof = dict(d["binding"], reviewed=True, basis="review", upper_ms=2)
        side = self.root / "case"
        hub._write_atomic(side, dict(proof=proof))
        with patch.object(coding.history, "for_run", return_value=([], [])), patch.object(coding, "_invoke") as call:
            self.assertFalse(invoke("code", "--case", str(side), "--prompt", str(side))["dispatched"])
            self.assertFalse(call.called)
            hub._write_atomic(side, dict(trial=dict(d["binding"], pairs_ms=[[10, 5]] * 15, exact=True, activated=True)))
            def fake(folder, *args):
                reply = dict(answer="ok", decisions=[])
                save(folder / "reply.json", reply)
                return reply
            call.side_effect = fake
            with patch.object(coding.node, "identity", return_value={}):
                result = invoke("code", "--case", str(side), "--prompt", str(side))
            self.assertEqual(result["assessment"]["decision"], "implement")
        (self.run / "candidate.patch").write_text("+++ b/vllm_ascend/ops/m.py\n")
        manifest = {k: digest(self.run / k) for k in ("change.json", "candidate.patch")}
        save(self.run / "manifest.json", manifest)
        save(self.run / "attribution.json", {})
        obs = dict(source="run", stage="measurement", baseline="within_noise", mismatches=0, attribution="noise",
                   primary_gain=-.02, patch_sha256=manifest["candidate.patch"], evidence_sha256=digest(self.run/"manifest.json"))
        peer = self.root / "next"
        peer.mkdir()
        save(peer / "plan.json", self.plan)
        hub._write_atomic(side, self.case)
        def next_case():
            return coding.command(["next", "assess", "--case", str(side)], self.root, {}, {})
        with patch.object(coding, "_observations", return_value=[obs]):
            self.assertEqual(invoke("report")["stages"][-1]["forecast"]["error_pp"], -9)
            self.assertEqual(next_case()["adjusted_pct"], -2)
            receipt = self.root / ".coding/run/code/record.json"
            original = value.read(receipt)
            legacy = value.read(receipt)
            legacy.pop("binding_sha256")
            legacy["assessment"]["binding"]["runtime_sha256"] = "a" * 64
            hub._write_atomic(receipt, dict(legacy, binding_sha256=hub.canonical_sha256(legacy)))
            self.assertEqual(invoke("report")["stages"][-1]["forecast"]["error_pp"], -9)
            self.assertEqual(next_case()["prior_count"], 0)
            hub._write_atomic(receipt, original)
            hub._write_atomic(peer / "plan.json", plan_for(("0", "5")))
            self.assertEqual(next_case()["prior_count"], 0)
            hub._write_atomic(peer / "plan.json", dict(self.plan, baseline={"different": True}))
            self.assertEqual(next_case()["prior_count"], 0)
            hub._write_atomic(peer / "plan.json", self.plan)
            obs.update(mismatches=1)
            self.assertEqual(next_case()["prior_count"], 0)
            obs.update(mismatches=0, attribution="not_activated")
            self.assertEqual(next_case()["prior_count"], 0)
            obs.update(attribution="noise")
            (self.run / "candidate.patch").write_text("changed")
            self.assertEqual(next_case()["prior_count"], 0)

    def test_hardware_identity_and_source_matching(self):
        row = value.read(value.PRIORS / "hardware.json")[0]
        key = {k: row[k] for k in value.context(self.plan)}
        ops = value._operators(["GMM"])
        fixture_hub = Path(__file__).resolve().parent / "fixtures" / "hub"
        with patch.object(hub, "HUB", fixture_hub):
            self.assertEqual(len(list(value.failures(key, ops, "custom-bf16-gmm", "new"))), 2)
        case = dict(self.case, shape=row["shape"])
        r = value.roofline(key, ops, case, 2)
        self.assertTrue(0 < r["estimated_saving_ms"] < 2)
        self.assertIsNone(value.roofline(dict(key, hardware="other"), ops, case, 2))
        self.assertIsNone(value.roofline(key, ops, self.case, 2))
        with patch.object(hub, "HUB", self.root / "hub"):
            self.assertFalse(list(value.failures(key, ops, "custom-bf16-gmm", "new")))
        csv = self.root / "native.csv"
        csv.write_text("index,active_experts,us1,us2,us3,median_us\n" +
                       "".join(f"{i},4000,100,200,300,200\n" for i in range(481)))
        self.assertEqual(fit(csv, key)["mean_us"], 200)
        csv.write_text(csv.read_text().replace("100,", "nan,", 1))
        with self.assertRaises(ValueError):
            fit(csv, key)
