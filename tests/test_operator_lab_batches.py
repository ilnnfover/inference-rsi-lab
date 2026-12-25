"""CPU regressions for immutable TP2 experiments, including concurrent publication."""

import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Barrier
from unittest.mock import patch

import lab
from rsi_lab.core.evidence import digest
from tests.test_operator_lab_s2 import _FAKE_WORKER_SRC, _make_profile
from tools.operator_lab import artifacts, runner, service


class BatchTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.profile = _make_profile(self.root, "p")
        self.exp = self.root / "experiment"
        service.build_experiment(op="gdn_decode_preprocess", profiles=[self.profile], out_root=self.exp)
        self.worker = self.root / "cpu.py"
        self.worker.write_text(_FAKE_WORKER_SRC)

    def execute(self, stage="discovery", **kwargs):
        return runner.run_batch(
            self.exp,
            stage=stage,
            execute=True,
            worker_override=self.worker,
            env_override={},
            acquire_lock=False,
            use_env_wrapper=False,
            **kwargs,
        )

    def test_source_and_host_must_match_even_without_patch_and_with_override(self):
        engine = self.root / "engine"
        host = self.root / "host"
        for repo in (engine, host):
            lab.git(self.root, "init", "-q", str(repo))
            (repo / "version").write_text("initial")
            lab.git(repo, "add", "version")
            lab.git(
                repo,
                "-c",
                "user.name=test",
                "-c",
                "user.email=test@example.invalid",
                "commit",
                "-qm",
                repo.name,
            )
        plan = artifacts.load_json(self.exp / "plan.json")
        ctx = plan["context"]
        ctx.update(
            engine_commit=lab.git(engine, "rev-parse", "HEAD").decode().strip(),
            host_commit=lab.git(host, "rev-parse", "HEAD").decode().strip(),
        )
        with patch.object(lab, "HOST", host), patch.object(lab, "ENGINE", engine):
            with runner._prepare_patched_checkout(self.exp, plan) as actual:
                self.assertEqual(actual, engine)
            for name in ("engine_commit", "host_commit"):
                with self.subTest(name=name), self.assertRaisesRegex(ValueError, "提交"):
                    with runner._prepare_patched_checkout(
                        self.exp, dict(plan, context=dict(ctx, **{name: "wrong"}))
                    ):
                        self.fail("unverified source")
            (host / "extra.py").touch()
            with self.assertRaisesRegex(ValueError, "宿主"):
                with runner._prepare_patched_checkout(self.exp, plan):
                    self.fail("untracked host file")
            (host / "extra.py").unlink()
            (engine / "version").write_text("changed")
            for override in (None, engine):
                with self.assertRaisesRegex(ValueError, "无补丁"):
                    with runner._prepare_patched_checkout(self.exp, plan, engine_override=override):
                        self.fail("dirty engine")

            patch_file = self.exp / "candidate.patch"
            patch_file.write_bytes(lab.git(engine, "diff", "--binary", "HEAD"))
            plan["candidate_patch"] = {"file": patch_file.name, "sha256": digest(patch_file)}
            with self.assertRaisesRegex(ValueError, "补丁摘要"):
                with runner._prepare_patched_checkout(self.exp, plan, engine_override=engine):
                    self.fail("stale empty-patch variant")
            plan["variants"][1]["patch_sha256"] = digest(patch_file)
            with runner._prepare_patched_checkout(self.exp, plan, engine_override=engine) as actual:
                self.assertEqual(actual, engine)
            ctx["engine_commit"] = "wrong"
            with self.assertRaisesRegex(ValueError, "引擎提交"):
                with runner._prepare_patched_checkout(self.exp, plan, engine_override=engine):
                    self.fail("same diff on wrong base")

    def test_heldout_rejects_changed_root_plan_or_workload(self):
        self.execute()
        service.fit_experiment(self.exp)
        path = self.exp / "workloads.jsonl"
        wls = artifacts.load_jsonl(path)
        artifacts.save_jsonl(path, [dict(wls[0], op_rows=16)])
        with self.assertRaisesRegex(ValueError, "workloads"):
            self.execute("heldout")
        artifacts.save_jsonl(path, wls)
        path = self.exp / "plan.json"
        plan = artifacts.load_json(path)
        artifacts.save_json(path, dict(plan, seed=1234))
        with self.assertRaisesRegex(ValueError, "plan_sha256"):
            self.execute("heldout")
        artifacts.save_json(path, plan)
        self.assertEqual(self.execute("heldout")["status"], "completed")

    def test_fit_and_audit_reject_changed_batch_workload_even_with_fresh_manifests(self):
        self.execute()
        service.fit_experiment(self.exp)
        batch = Path(self.execute("heldout")["batch_dir"])
        service.fit_experiment(self.exp)
        bp = artifacts.load_json(batch / "batch_plan.json")
        bp["workloads"][0]["op_rows"] = 16
        artifacts.save_json(batch / "batch_plan.json", bp)
        for folder in (batch, self.exp):
            manifest = artifacts.load_json(folder / "manifest.json")
            manifest["files"] = artifacts.collect_digests(folder, list(manifest["files"]))
            artifacts.save_json(folder / "manifest.json", manifest)
        for check in (service.fit_experiment, service.audit_experiment):
            with self.subTest(check=check), self.assertRaisesRegex(ValueError, "workloads"):
                check(self.exp)

    def test_partial_discovery_and_heldout_reject_and_retry(self):
        for stage, cut in (("discovery", "rows[:1]"), ("heldout", "rows[:-1]")):
            self.worker.write_text(
                _FAKE_WORKER_SRC.replace('(folder / "samples"', f'rows = {cut}\n(folder / "samples"')
            )
            with self.assertRaisesRegex(ValueError, "缺少"):
                self.execute(stage)
            self.worker.write_text(_FAKE_WORKER_SRC)
            self.assertEqual(self.execute(stage)["status"], "completed")
            service.fit_experiment(self.exp)

    def test_empty_workloads_and_invalid_counts_do_not_start_workers(self):
        plan = artifacts.load_json(self.exp / "plan.json")
        with patch.object(runner, "launch_dual_rank") as launch:
            for field, value in (("min_rounds", 0), ("min_rounds", -1), ("repeats", 0)):
                changed = dict(plan, thresholds=dict(plan["thresholds"], **{field: value}))
                artifacts.save_json(self.exp / "plan.json", changed)
                with self.assertRaisesRegex(ValueError, "正整数"):
                    self.execute()
            artifacts.save_json(self.exp / "plan.json", plan)
            artifacts.save_jsonl(self.exp / "workloads.jsonl", [])
            with self.assertRaisesRegex(ValueError, "工作负载"):
                self.execute()
            launch.assert_not_called()
        self.assertFalse((self.exp / "batches").exists())

    def test_batch_without_original_plan_digest_requires_rebuild(self):
        batch = Path(self.execute()["batch_dir"])
        bp = artifacts.load_json(batch / "batch_plan.json")
        bp.pop("plan_sha256")
        artifacts.save_json(batch / "batch_plan.json", bp)
        manifest = artifacts.load_json(batch / "manifest.json")
        manifest["files"]["batch_plan.json"] = digest(batch / "batch_plan.json")
        artifacts.save_json(batch / "manifest.json", manifest)
        with self.assertRaisesRegex(ValueError, "plan_sha256.*重新构建"):
            service.fit_experiment(self.exp)

    def test_concurrent_discovery_publishes_once(self):
        ready = Barrier(2, timeout=20)
        launch = runner.launch_dual_rank

        def synchronized_launch(*args, **kwargs):
            ready.wait()
            return launch(*args, **kwargs)

        with (
            patch.object(runner, "launch_dual_rank", synchronized_launch),
            ThreadPoolExecutor(max_workers=2) as pool,
        ):
            attempts = [pool.submit(self.execute) for _ in range(2)]
            failures = [f.exception() for f in attempts if f.exception() is not None]
        self.assertEqual(len(failures), 1)
        self.assertRegex(str(failures[0]), "重复写入")
        self.assertEqual(len(list((self.exp / "batches").iterdir())), 1)
        self.assertEqual(service.fit_experiment(self.exp)["status"], "awaiting_heldout")

    def test_gdn_rejects_short_rows_and_distinguishes_absent_from_asymmetric_windows(self):
        short = _make_profile(self.root, "short", batch=32, op_rows=16)
        with self.assertRaisesRegex(ValueError, "执行行数"):
            service.build_experiment(op="gdn_decode_preprocess", profiles=[short], out_root=self.root / "bad")
        inputs = artifacts.load_json(self.profile / "inputs.json")
        for path, message in zip(
            self.profile.rglob("kernel_details.csv"), ("不一致", "双卡均缺少"), strict=True
        ):
            path.write_bytes(path.read_bytes().replace(b"CausalConv1d", b"other"))
            inputs[str(path.relative_to(self.profile))] = digest(path)
            artifacts.save_json(self.profile / "inputs.json", inputs)
            with self.assertRaisesRegex(ValueError, message):
                service.build_experiment(
                    op="gdn_decode_preprocess", profiles=[self.profile], out_root=self.root / "bad"
                )
