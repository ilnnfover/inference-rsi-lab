import argparse
import json
import tempfile
import unittest
from contextlib import nullcontext
from pathlib import Path
from unittest.mock import patch

import lab
from rsi_lab.core.evidence import analyze, candidate, compare, digest, evaluate, save, schedule
from worker import prompts


class Loop(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.run = Path(temp.name)
        self.plan = {"mode": "live", "batch": 1, "rounds": 3, "input_len": 32, "output_len": 2}
        self.a = self.run / "B0.jsonl"
        self.b = self.run / "B1.jsonl"

    def arm(self, path, rate=0.5, ttft=1, tpot=1, tokens=(1, 2), n=3, prompt="abc"):
        with path.open("w") as f:
            for i in range(n):
                req = {"tokens": tokens, "ttft_s": ttft, "e2e_s": ttft + tpot}
                row = {
                    "round": i,
                    "batch": 1,
                    "prompt_sha256": prompt,
                    "output_tokens_per_s": rate,
                    "requests": [req],
                }
                print(json.dumps(row), file=f)

    def test_demo_and_skill(self):
        lab.start(self.run, argparse.Namespace(cmd="demo", csv=True, rounds=7, batch=32))
        result = lab.read(self.run / "result.json")
        self.assertEqual(result["verdict"], "reject_tokens")
        self.assertEqual(result["mismatches"], [[1, 0]])
        self.assertEqual(result["requests"], 6)
        self.assertNotIn("median", result)
        rank = lab.read(self.run / "profile.json")["ranks"]["0"]
        self.assertEqual(rank["typical_step"]["step"], "10")
        self.assertEqual(rank["top"][0]["op_type"], "GroupedMatmul")
        with patch.object(lab, "SKILL", self.run):
            (self.run / "references").mkdir()
            lab.learn(self.run, "check tokens")
            with self.assertRaises(FileExistsError):
                lab.learn(self.run, "overwrite")
            self.b.write_text("")
            with self.assertRaises(ValueError):
                lab.learn(self.run, "tampered")

    def campaign(self, rate=0.58, ttft=1, tpot=0.85, noise=0):
        self.plan.update(primary="tpot_s", blocks=2, noise_floor=0.01)
        for label in schedule(2):
            if candidate(label):
                self.arm(self.run / f"{label}.jsonl", rate, ttft, tpot)
            else:
                self.arm(self.run / f"{label}.jsonl", tpot=1 + noise if label in ("R1", "AA1") else 1)
        return evaluate(self.run, self.plan)

    def test_verified_only_with_evidence(self):
        self.plan.update(primary="tpot_s", blocks=5, noise_floor=0.01, phase="decode")
        save(self.run / "plan.json", self.plan)
        save(self.run / "change.json", {"flag": "qwen35_trial"})
        for label in schedule(5):
            self.arm(self.run / f"{label}.jsonl", tpot=0.9 if candidate(label) else 1)
        lab.finish(self.run, self.plan)
        report = lab.validate_result(self.run)
        self.assertEqual(report["verdict"], "review_signal")
        self.assertEqual(report["sign_test_p"], 1 / 32)
        evidence = {
            "manifest_sha256": digest(self.run / "manifest.json"),
            "flag": "qwen35_trial",
            "numerical_passed": True,
            "ranks": {},
        }
        for r in ("0", "1"):
            path = self.run / f"rank{r}.csv"
            path.write_text("synthetic attribution")
            evidence["ranks"][r] = {
                "shape": [1, 128],
                "file": path.name,
                "sha256": digest(path),
                "expected": 3,
                "B0": 0,
                "B1": 3,
                "fallback": 0,
                "duration_us": 12,
            }
        (self.run / "alias").symlink_to("rank0.csv")
        (self.run / "hardlink").hardlink_to(self.run / "rank0.csv")
        for name in ("rank0.csv", "./rank0.csv", "alias", "hardlink", "../outside"):
            evidence["ranks"]["1"]["file"] = name
            bad = self.run / "invalid.json"
            bad.write_text(json.dumps(evidence))
            with self.assertRaisesRegex(ValueError, "逐卡文件"):
                lab.attest(self.run, bad)
            self.assertFalse((self.run / "attribution.json").exists())
        evidence["ranks"]["1"]["file"] = "rank1.csv"
        save(self.run / "l4.json", evidence)
        lab.attest(self.run, self.run / "l4.json")
        attr = lab.read(self.run / "attribution.json")
        self.assertEqual(attr["verdict"], "verified_faster")
        self.assertIsNone(attr["acceptance_passed"])
        self.assertEqual(lab.validate_result(self.run), report)

    def test_decode_independent_gates(self):
        self.assertEqual(self.campaign(tpot=1.1)["verdict"], "regression")
        result = self.campaign()
        self.assertEqual(result["verdict"], "review_signal")
        self.assertIsNone(result["acceptance_passed"])
        self.assertFalse(result["default_on"])
        self.assertEqual(len(result["pairs"]), 4)
        self.assertEqual(self.campaign(noise=0.2)["verdict"], "within_noise")
        self.assertEqual(self.campaign(ttft=1.2)["verdict"], "regression")
        self.assertEqual(self.campaign(rate=0.51, tpot=0.98)["verdict"], "review_signal")

    def test_two_blocks_reject_one_reversed_pair_despite_positive_median(self):
        self.campaign()
        self.arm(self.run / "01-1-B1.jsonl", tpot=1.02)
        result = evaluate(self.run, self.plan)
        self.assertGreater(result["gains"]["tpot_s"], result["noise"]["tpot_s"])
        self.assertEqual(result["verdict"], "needs_retest")

    def test_abba_order_and_instability(self):
        self.assertEqual(
            schedule(1), ["R0", "AA0", "AA1", "R1", "00-0-B0", "00-0-B1", "00-1-B1", "00-1-B0"]
        )
        self.campaign()
        self.arm(self.run / "00-0-B1.jsonl", tokens=[1, 3], n=1)
        self.assertEqual(evaluate(self.run, self.plan)["verdict"], "reject_tokens")
        self.arm(self.run / "AA1.jsonl", tokens=[1, 3], n=1)
        self.assertEqual(evaluate(self.run, self.plan)["verdict"], "unstable_baseline")

    def test_off_regression_is_not_an_optimization(self):
        self.campaign(tpot=0.95)
        for label in ("AA0", "AA1", "00-0-B0", "00-1-B0"):
            self.arm(self.run / f"{label}.jsonl", tpot=1.10)
        result = evaluate(self.run, self.plan)
        self.assertEqual(result["verdict"], "patch_regression")
        self.assertAlmostEqual(result["baseline_check"]["gains"]["tpot_s"], -0.10)
        self.assertNotIn("sign_test_p", result)
        self.arm(self.run / "AA1.jsonl", tpot=0.90)
        self.assertEqual(evaluate(self.run, self.plan)["verdict"], "patch_inconclusive")
        for label in ("AA0", "AA1"):
            self.arm(self.run / f"{label}.jsonl", tpot=0.9)
        self.assertEqual(evaluate(self.run, self.plan)["verdict"], "patch_shift")
        self.arm(self.run / "R1.jsonl", tokens=[4, 5], n=1)
        self.assertEqual(evaluate(self.run, self.plan)["verdict"], "unstable_reference")
        self.arm(self.run / "AA0.jsonl", tokens=[4, 5], n=1)
        self.assertEqual(evaluate(self.run, self.plan)["verdict"], "patch_tokens")

    def test_nested_evidence(self):
        files = ["raw/rank0/trace_view.json", "raw/rank1/trace_view.json", "msagent-test/trace.jsonl"]
        for name in files:
            path = self.run / name
            path.parent.mkdir(parents=True)
            path.write_text(name)
        lab.start(self.run, argparse.Namespace(cmd="demo", csv=True, rounds=7, batch=2))
        manifest = lab.read(self.run / "manifest.json")
        for name in files:
            path = self.run / name
            self.assertEqual(manifest[name], digest(path))
            path.write_text("tampered")
            with self.assertRaises(ValueError):
                lab.validate_result(self.run)
            path.write_text(name)
        lab.validate_result(self.run)
        (self.run / "raw/extra.csv").touch()
        with self.assertRaises(ValueError):
            lab.validate_result(self.run)

    def test_missing_and_invalid(self):
        self.arm(self.a)
        for args in [
            {"n": 1},
            {"n": 4},
            {"prompt": "different"},
            {"rate": float("nan")},
            {"tokens": [1]},
            {"tokens": [1, -1]},
            {"tpot": 0},
        ]:
            self.arm(self.b, **args)
            with self.subTest(args=args), self.assertRaises(ValueError):
                compare(self.a, self.b, self.plan)

    def test_round_throughput_uses_batch_wall_time(self):
        self.arm(self.a)
        rows = [dict(json.loads(line), elapsed_s=4, input_tokens_per_s=8)
                for line in self.a.read_text().splitlines()]

        def write(path, **change):
            path.write_text("".join(json.dumps(dict(r, **change) if i == 1 else r) + "\n"
                                    for i, r in enumerate(rows)))

        write(self.a)
        write(self.b)
        self.assertEqual(compare(self.a, self.b, self.plan)["median"]["output_tokens_per_s"], 1)
        for change in (dict(output_tokens_per_s=10), dict(input_tokens_per_s=16),
                       dict(elapsed_s=0), dict(elapsed_s=float("nan")),
                       dict(elapsed_s=1, output_tokens_per_s=2, input_tokens_per_s=32)):
            write(self.b, **change)
            with self.subTest(change=change), self.assertRaises(ValueError):
                compare(self.a, self.b, self.plan)
        self.arm(self.b)
        with self.assertRaises(ValueError):
            compare(self.a, self.b, self.plan)

    def test_legacy_throughput_cannot_imply_a_batch_shorter_than_one_request(self):
        self.arm(self.a, rate=1)
        self.arm(self.b, rate=10)
        with self.assertRaisesRegex(ValueError, "整批耗时"):
            compare(self.a, self.b, self.plan)

    def test_stop_on_first_divergence(self):
        self.arm(self.a)
        self.arm(self.b, n=1, tokens=[2, 3])
        result = compare(self.a, self.b, self.plan)
        self.assertEqual(result["mismatches"], [[0, 0]])
        self.assertEqual(result["planned"], 3)
        self.assertEqual(result["requests"], 1)

    def test_rank_and_prompt(self):
        with self.assertRaises(ValueError):
            analyze(lab.EXAMPLE / "rank0", self.run, None)
        self.assertEqual(prompts(self.plan, 1), prompts(self.plan, 1))
        self.assertNotEqual(prompts(self.plan, 1), prompts(self.plan, 2))

    def test_single_flag_handoff(self):
        self.run = self.run / "trial"
        self.run.mkdir()
        src = self.run / "src"
        pkg = src / "vllm_ascend"
        pkg.mkdir(parents=True)
        (pkg / "envs.py").write_text(
            'import os\nenv_variables = {\n    "VLLM_HUST_TRIAL": lambda: os.getenv("VLLM_HUST_TRIAL", "0") == "1",\n}\n'
        )
        (pkg / "candidate.py").touch()

        def fake_execute(run, arm, plan, *, source=None):
            self.assertEqual(source is not None, arm in ("R0", "R1"))
            if arm == "profile":
                return
            with lab.node.acquire_devices(
                plan["devices"].split(","), {"run": run.name}, lab.NODE_CFG["locks_dir"]
            ):
                self.arm(run / (arm + ".jsonl"), tokens=[1])

        def fake_handoff(run, raw, csv_only):
            raw.mkdir()
            (raw / "step_trace_time.csv").write_text("original")
            analyze(lab.EXAMPLE, run, None)
            (run / "alignment.json").write_text(
                json.dumps({"status": "anchored", "groups": [{"context": ["prefill"]}]})
            )

        with (
            patch.object(lab, "ENGINE", src),
            tempfile.TemporaryDirectory() as locks,
            patch.dict(lab.NODE_CFG, locks_dir=locks),
            patch.object(lab, "reference_source", return_value=nullcontext(self.run / "clean")),
            patch.object(lab, "snapshot", return_value={}),
            patch.object(lab, "git", side_effect=lambda _, cmd, *args: b"diff" if cmd == "diff" else b""),
            patch.object(lab.catalog, "audit", return_value=[]),
            patch("rsi_lab.core.catalog.subprocess.check_output", return_value=""),
            patch.object(lab, "execute", fake_execute),
            patch.object(lab, "handoff", fake_handoff),
        ):
            lab.start(
                self.run,
                argparse.Namespace(
                    cmd="profile",
                    phase="prefill",
                    batch=1,
                    rounds=3,
                    csv=True,
                    blocks=1,
                    profile_rounds=5,
                    primary=None,
                    noise_floor=0.01,
                ),
            )
            (self.run / "diagnosis.json").write_text(
                json.dumps(
                    dict(
                        lab.read(lab.EXAMPLE / "diagnosis.json"),
                        target="vllm_ascend/candidate.py",
                        method="trial",
                    )
                )
            )
            for flag in ["VLLM_HUST_other", "qwen35_trial", "VLLM_HUST_UNKNOWN", "VLLM_HUST_TRIAL"]:
                (self.run / "change.json").write_text(
                    json.dumps({"flag": flag, "action": "new", "change": "test", "test": "ok"})
                )
                if flag != "VLLM_HUST_TRIAL":
                    with self.assertRaises(ValueError):
                        lab.verify(self.run)
            raw = self.run / "raw/step_trace_time.csv"
            raw.write_text("tampered")
            with self.assertRaisesRegex(ValueError, "采集输入"):
                lab.preflight(self.run)
            raw.write_text("original")
            lab.preflight(self.run)
            lab.preflight(self.run)
            with self.assertRaisesRegex(ValueError, "数值测试"):
                lab.verify(self.run)
            change = lab.read(self.run / "change.json")
            (self.run / "change.json").write_text(json.dumps(dict(change, numerical_passed=True)))
            with (
                lab.node.acquire_devices(["0", "1"], {"run": "busy"}, lab.NODE_CFG["locks_dir"]),
                self.assertRaisesRegex(RuntimeError, "占用"),
                lab.record_failure(self.run, "verify"),
            ):
                lab.verify(self.run)
            for filename in ("candidate.patch", "arms.json", "R0.jsonl"):
                self.assertFalse((self.run / filename).exists())
            self.assertTrue((self.run / "failures.jsonl").exists())
            before = lab.evidence_files(self.run)
            with patch.object(lab, "RUNS", self.run.parent), patch.object(
                lab, "execute", wraps=fake_execute
            ) as launch:
                lab._main(["verify", "trial", "--quick"])
                screen = next((self.run.parent / ".quick" / "trial").iterdir())
                self.assertEqual([c.args[1] for c in launch.call_args_list], ["R0", "00-0-B1"])
            summary = lab.read(screen / "quick.json")
            self.assertEqual(summary["gain_vs_R0"], 0)
            self.assertEqual(summary["next"], "needs_full_verify")
            self.assertFalse((screen / "manifest.json").exists())
            self.assertFalse((screen / "result.json").exists())

            def diverge(folder, arm, plan, *, source=None):
                if arm == "R0":
                    return fake_execute(folder, arm, plan, source=source)
                self.arm(folder / (arm + ".jsonl"), tokens=[2], n=1)

            with patch.object(lab, "execute", diverge):
                mismatch = lab.read(lab.quick_screen(self.run) / "quick.json")
                self.assertIsNone(mismatch["gain_vs_R0"])
                self.assertEqual(mismatch["mismatches"], [[0, 0]])
            with patch.object(lab, "execute", side_effect=RuntimeError("crash")), self.assertRaises(RuntimeError):
                lab.quick_screen(self.run)
            self.assertEqual(len(list(screen.parent.glob("*/failures.jsonl"))), 1)
            self.assertEqual(lab.evidence_files(self.run), before)
            lab.verify(self.run)
            with self.assertRaisesRegex(ValueError, "未执行"):
                lab.verify(self.run)
            arms = lab.read(self.run / "arms.json")
            self.assertEqual(arms["B0"]["env"]["VLLM_HUST_TRIAL"], "0")
            self.assertEqual(arms["B1"]["env"]["VLLM_HUST_TRIAL"], "1")
            self.assertEqual(arms["B0"]["additional_config"], arms["B1"]["additional_config"])
            self.assertEqual(lab.read(self.run / "result.json")["verdict"], "within_noise")
