"""Synthetic, frozen live runs exercise the standalone, CPU-only Decode diagnostic."""

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import lab

FLAG = "VLLM_HUST_TRIAL"
BASE = (.1, .8, .1)


class DecodeNoise(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.run = Path(temp.name)

    def freeze(self, stages, *, protocol="patch", rounds=7, floor=.01):
        off = {"env": {FLAG: "0", "/private/key": "1"}, "additional_config": {"enable_base": True}}
        arms = dict(reference=off, B0=off, B1=dict(off, env={FLAG: "1"}))
        lab.save(self.run / "arms.json", arms)
        switch = protocol == "switch"
        lab.save(self.run / "change.json", dict(action="reuse" if switch else "new", flag=FLAG))
        patch = self.run / "candidate.patch"
        patch.write_text("" if switch else "synthetic")
        worker = "977becc22472400f44966f1a0bc9dd4149984f498fdf9d30198f1030595acec8"
        env = dict(commit="a" * 40, host_commit="b" * 40, runner=worker, code={"worker.py": worker},
                   runtime=dict(logical_to_physical={"0": "3", "1": "4"}))
        plan = dict(mode="live", phase="decode", batch=2, input_len=32, output_len=3, devices="0,1",
                    primary="tpot_s", noise_floor=floor, rounds=rounds, blocks=2, baseline=off,
                    engine=dict(dtype="bfloat16", tensor_parallel_size=2, model="/private/model"),
                    confirmation_decision=dict(independent=False), environment=env,
                    verification_of="trial", order=lab.schedule(2, protocol),
                    submission_patch_sha256=lab.digest(patch))
        if protocol != "legacy":
            plan["protocol"] = protocol
        lab.save(self.run / "plan.json", plan)
        for arm in plan["order"]:
            key = "reference" if arm in ("R0", "R1") else arm[-2:] if "-" in arm else "B0"
            lab.save(self.run / f"{arm}.settings.json", arms[key])
            lab.save(self.run / f"{arm}.command.json", dict(
                cmd=["bash", "/private/launch.sh", str(self.run), arm], devices="0,1",
                exit_code=0, commit=env["commit"]))
            log = "".join(f"[scheduler.py:1] setting pause state to {state}\n"
                          for state in ("PAUSED_ALL", "UNPAUSED"))
            (self.run / f"{arm}.log").write_text(log * (rounds + 1))
            with (self.run / f"{arm}.jsonl").open("w") as out:
                for i in range(rounds):
                    skew, mid, tail = stages.get((arm, i + 1), BASE)
                    reqs = [dict(ttft_s=f, e2e_s=e, tokens=[1234567, 2, 3])
                            for f, e in [(1 - 2 * skew, 1 + mid), (1, 1 + mid + 2 * tail)]]
                    print(json.dumps(dict(round=i, batch=2, requests=reqs, prompt_sha256="private",
                                          elapsed_s=3, output_tokens_per_s=2)), file=out)
        lab.save(self.run / "result.json", lab.evaluate(self.run, plan))
        lab.save(self.run / "manifest.json", lab.evidence_files(self.run))

    def inspect(self, *, success=True):
        before = lab.evidence_files(self.run)
        proc = subprocess.run([sys.executable, "-m", "rsi_lab.pipeline.decode_noise", self.run],
                              capture_output=True, text=True, timeout=15)
        self.assertEqual(before, lab.evidence_files(self.run))
        self.assertEqual(proc.returncode == 0, success, proc.stderr)
        self.assertNotRegex(proc.stdout + proc.stderr, f"{self.run}|private|1234567")
        if not success:
            self.assertEqual(proc.stdout, "")
            return proc.stderr
        self.assertTrue(proc.stdout.splitlines()[-1].startswith("排查"))
        return proc.stdout

    def test_reference_p95_and_mid_interval_warning_keep_verdict(self):
        self.freeze({("R1", 2): (.1320415, .8, .1), ("R1", 7): (.1105792, .8, .1),
                     **{("00-0-B0", i): (.1, .790496, .109504) for i in range(1, 8)}})
        self.assertEqual(lab.validate_result(self.run)["verdict"], "within_noise")
        out = self.inspect()
        for expected in ("within_noise", "R0/R1", "2.56028%", "第2轮 +3.20415% × 70%",
                         "第7轮 +1.05792% × 30%", "自验", "0→3", "1→4", "a" * 40,
                         FLAG, "enable_base", "命中缺证", "调度步数缺证", "混合调度",
                         "中段参考一致性警告", "+1.18800%", "首 token 错开 +2.56028"):
            self.assertIn(expected, out)

    def test_off_p95_signed_contributions(self):
        # Scale each of two opposite signed changes so their weighted sum is the target.
        target = (.01749196, .02238452, .00135279)
        stages = {key: tuple(x + d * y / sum(target) for x, y in zip(BASE, target, strict=True))
                  for key, d in [(("00-1-B0", 3), .0336287), (("01-1-B0", 5), -.0553446)]}
        self.freeze(stages)
        out = self.inspect()
        for expected in ("OFF/OFF", "4.12293%", "00-0-B0/00-1-B0 第3轮 +3.36287% × 65%",
                         "01-0-B0/01-1-B0 第5轮 -5.53446% × 35%", "+1.74920", "+2.23845",
                         "+0.13528", "逐卡", "中段估算"):
            self.assertIn(expected, out)

    def test_switch_uses_first_off_once_and_floor_has_no_contribution(self):
        self.freeze({("00-1-B0", 3): (.1, .81, .1)}, protocol="switch")
        out = self.inspect()
        self.assertIn("R0/00-1-B0", out)
        self.assertNotIn("R0/R1", out)
        self.assertNotIn("百分点", out)
        self.assertIn("未越过下限", out)

    def test_legacy_exact_index_and_floor_tie(self):
        self.freeze({("AA1", i): (.1, .8 + .002 * i, .1) for i in range(1, 22)},
                    protocol="legacy", rounds=21, floor=.04)
        out = self.inspect()
        self.assertIn("AA0/AA1 第20轮 +4.00000% × 100%", out)
        self.assertNotIn("第21轮", out)
        self.assertIn("采用 下限、OFF/OFF", out)
        self.assertNotIn("百分点", out)

    def test_equal_observed_sources_are_explained_separately(self):
        self.freeze({(arm, i): (.1, .82, .1) for i in range(1, 8)
                     for arm in ("R1", "00-1-B0", "01-1-B0")})
        out = self.inspect()
        self.assertIn("采用 R0/R1、OFF/OFF（并列，不相加）", out)
        self.assertEqual(out.count("全员活跃 +2.00000"), 2)
        self.assertIn("排查 · R0/R1 核对匹配窗口的逐卡跟踪 · OFF/OFF 核对匹配窗口的逐卡跟踪", out)

    def test_long_series_does_not_select_maximum(self):
        self.freeze({("R1", i): (.1, .8 + .002 * i, .1) for i in range(1, 26)}, rounds=25)
        out = self.inspect()
        self.assertIn("第23轮 +4.60000% × 20%", out)
        self.assertIn("第24轮 +4.80000% × 80%", out)
        self.assertNotIn("第25轮", out)

    def rewrite(self, name, change, *, rebind=True):
        path = self.run / name
        path.write_text(change(path.read_text()))
        if rebind:
            manifest = lab.read(self.run / "manifest.json")
            manifest[name] = lab.digest(path)
            (self.run / "manifest.json").write_text(json.dumps(manifest))

    def test_unbound_log_unknown_worker_or_wrong_pause_order_only_show_total(self):
        self.freeze({("R1", 3): (.15, .8, .1)})
        for name, change in [
            ("R0.log", lambda s: s.replace("PAUSED_ALL", "UNPAUSED", 1)),
            ("plan.json", lambda s: s.replace("977becc22472400f44966f1a0bc9dd4149984f498fdf9d30198f1030595acec8", "f" * 64)),
            ("manifest.json", lambda s: json.dumps({k: v for k, v in json.loads(s).items()
                                                   if k not in ("R0.log", "R0.settings.json")})),
        ]:
            with self.subTest(name=name):
                original = (self.run / name).read_text()
                self.rewrite(name, change, rebind=name != "manifest.json")
                out = self.inspect()
                self.assertIn("3.50000%", out)
                self.assertIn("缺证", out)
                self.assertNotIn("百分点", out)
                self.assertNotIn("中段估算", out)
                if name == "manifest.json":
                    self.assertNotIn(FLAG, out)
                self.rewrite(name, lambda _, old=original: old, rebind=name != "manifest.json")

    def test_non_overlapping_requests_have_no_stage_estimate(self):
        self.freeze({("R1", 2): (.3, -.1, .8)})
        out = self.inspect()
        self.assertIn("无共同活跃区间", out)
        self.assertNotIn("中段估算", out)

    def test_tokens_stop_analysis_and_tampering_or_length_change_block_output(self):
        self.freeze({})
        def mismatch(s):
            return s.replace("1234567", "9", 1)
        self.rewrite("00-0-B1.jsonl", mismatch, rebind=False)
        self.inspect(success=False)
        self.rewrite("00-0-B1.jsonl", str)
        self.rewrite("result.json", lambda _: json.dumps(
            lab.evaluate(self.run, lab.read(self.run / "plan.json"))))
        self.assertIn("reject_tokens", self.inspect(success=False))
        self.rewrite("00-0-B1.jsonl", lambda s: s.replace("9, 2, 3", "9, 2"))
        self.inspect(success=False)
