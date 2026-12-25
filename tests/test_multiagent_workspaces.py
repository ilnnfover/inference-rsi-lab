import json
import os
import subprocess
import sys
from contextlib import ExitStack
from unittest.mock import patch

from rsi_lab.core import catalog
from rsi_lab import hub
import lab
from rsi_lab.core import node
from tests.multiagent_fixture import MultiAgentFixture


class WorkspaceIsolation(MultiAgentFixture):
    def test_workspace_guard_across_cli_processes(self):
        self._use_local_lab()
        pin = catalog.read("baseline")
        engine = node.prepare_workspace("active", pin, cfg=self.node_cfg, seed_repo=self.seed_engine)
        marker = engine / "edit"
        marker.touch()
        env = dict(os.environ, RSI_WORKSPACES_DIR=str(self.workspaces),
                   RSI_LOCKS_DIR=str(self.root / "other-locks"), GIT_ALLOW_PROTOCOL="file")
        with node.workspace_guard(engine, self.node_cfg):
            with node.workspace_guard(engine, self.node_cfg):
                self.assertEqual(node.prepare_workspace("active", pin, cfg=self.node_cfg), engine)
                other = node.prepare_workspace("idle", pin, cfg=self.node_cfg, seed_repo=self.seed_engine)
                node.remove_workspace("idle", self.node_cfg)
                self.assertFalse(other.exists())
            for action, flag in (("remove", "--force"), ("create", "--replace")):
                child = subprocess.run(
                    [sys.executable, "lab.py", "workspace", action, "active", flag],
                    cwd=lab.ROOT, env=env, capture_output=True, text=True, timeout=10, check=False,
                )
                self.assertNotEqual(child.returncode, 0)
                self.assertIn("工作区 active 正在使用", child.stderr)
                self.assertTrue(marker.is_file())
        with self.assertRaisesRegex(ValueError, "未提交改动"):
            node.remove_workspace("active", self.node_cfg)
        node.prepare_workspace("active", pin, cfg=self.node_cfg, seed_repo=self.seed_engine, replace=True)
        self.assertFalse(marker.exists())
        node.remove_workspace("active", self.node_cfg, force=True)
        self.assertFalse(engine.parent.exists())

    def test_temporary_workspace_defers_cleanup_for_another_reader(self):
        self._use_local_lab()
        pin = catalog.read("baseline")
        with ExitStack() as reader:
            with (
                self.assertRaisesRegex(ValueError, "original failure"),
                node.temporary_workspace("screen-", pin, cfg=self.node_cfg, seed_repo=self.seed_engine) as ws,
            ):
                reader.enter_context(node.workspace_guard(ws.engine, self.node_cfg))
                raise ValueError("original failure")
            self.assertTrue((ws.engine / ".git").is_dir())
        node.remove_workspace(ws.engine.parent.name, self.node_cfg)

    def test_temporary_cleanup_never_removes_recreated_directory(self):
        self._use_local_lab()
        pin = catalog.read("baseline")
        with node.temporary_workspace("verify-", pin, cfg=self.node_cfg, seed_repo=self.seed_engine) as ws:
            directory = ws.engine.parent
            directory.rename(self.workspaces / "old")
            directory.mkdir()
            marker = directory / "important"
            marker.touch()
        self.assertTrue(marker.exists())
        with self.assertRaisesRegex(ValueError, "必须为空"), node.new_checkout(
            directory, pin, cfg=self.node_cfg, seed_repo=self.seed_engine
        ):
            self.fail("not an empty directory")
        self.assertTrue(marker.exists())

    def test_workspace_guard_detects_recreated_directory(self):
        engine = node.workspace_engine("active", self.node_cfg)
        engine.mkdir(parents=True)
        flock = node.fcntl.flock

        def swap(fd, mode):
            engine.parent.rename(self.workspaces / "previous")
            engine.mkdir(parents=True)
            flock(fd, mode)

        with patch.object(node.fcntl, "flock", side_effect=swap), self.assertRaises(node.WorkspaceBusy):
            node.remove_workspace("active", self.node_cfg, force=True)
        self.assertTrue(engine.exists())

    def test_workspace_guard_writer_and_crash_recovery(self):
        engine = node.workspace_engine("active", self.node_cfg)
        engine.mkdir(parents=True)
        with (
            node._workspace_lock(engine.parent, exclusive=True),
            self.assertRaises(node.WorkspaceBusy),
            node.workspace_guard(engine, self.node_cfg),
        ):
            self.fail("measurement started during replacement")
        env = dict(os.environ, RSI_WORKSPACES_DIR=str(self.workspaces))
        script = (
            "import os\nfrom rsi_lab.core import node\n"
            "cfg = node.load_config()\n"
            "with node.workspace_guard(node.workspace_engine('active', cfg), cfg): os._exit(23)"
        )
        child = subprocess.run(
            [sys.executable, "-c", script], cwd=lab.ROOT, env=env, timeout=10, check=False,
        )
        self.assertEqual(child.returncode, 23)
        node.remove_workspace("active", self.node_cfg, force=True)

    def test_experiment_level_reentrant_npu_lock(self):
        loaded = node.load_config(self.root / "node.local.json")
        self.assertEqual(loaded["node_id"], "srv-a")
        self.assertEqual(loaded["npu_slots"], ["0,1", "2,3"])

        # Outer experiment lock allows same-run re-entry (across arms) while blocking other runs & other processes
        with node.acquire_devices(
            ["0", "1"], {"node_id": "srv-a", "agent_id": "a1", "run": "exp1", "scope": "experiment"}, self.locks
        ):
            # Inner arm re-enters cleanly without releasing OS lock
            with node.acquire_devices(
                ["0", "1"], {"node_id": "srv-a", "agent_id": "a1", "run": "exp1", "arm": "R0"}, self.locks
            ):
                active = node.inspect_locks(self.locks)
                self.assertEqual(active["0"]["arm"], "R0")
                self.assertEqual(active["0"]["depth"], 2)
            # Between arms, lock is STILL held by exp1!
            between = node.inspect_locks(self.locks)
            self.assertEqual(between["0"]["run"], "exp1")
            self.assertEqual(between["0"]["depth"], 1)
            # Another run in the same process is blocked
            with (
                self.assertRaisesRegex(RuntimeError, "已被本机其他任务占用"),
                node.acquire_devices(["1", "2"], {"node_id": "srv-a", "agent_id": "a2", "run": "exp2"}, self.locks),
            ):
                pass
            # Another OS process trying to grab device 0 between arms is ALSO blocked by flock!
            probe = subprocess.run(
                [
                    sys.executable,
                    "-c",
                    (
                        f"import sys\nsys.path.insert(0, {str(lab.ROOT)!r})\nfrom rsi_lab.core import node\n"
                        f"with node.acquire_devices(['0', '1'], {{'run': 'other'}}, {str(self.locks)!r}):\n    pass\n"
                    ),
                ],
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                check=False,
            )
            self.assertNotEqual(probe.returncode, 0)
            self.assertIn("已被本机其他任务占用", probe.stdout)
            # Disjoint slot on same multi-NPU server succeeds concurrently
            with node.acquire_devices(["2", "3"], {"node_id": "srv-a", "agent_id": "a3", "run": "exp3"}, self.locks):
                self.assertEqual(set(node.inspect_locks(self.locks).keys()), {"0", "1", "2", "3"})
        self.assertEqual(node.inspect_locks(self.locks), {})

    def test_full_workload_plumbing_prefill_and_decode(self):
        with (
            patch.object(catalog, "REGISTRY", self.registry),
            patch.object(lab, "NODE_CFG", self.node_cfg),
            patch.object(lab, "RUNS", self.runs),
            patch.object(lab, "HOST", self.host_repo),
            patch.object(lab, "ENGINE", self.seed_engine),
            patch.object(hub, "HUB", self.hub_root),
            patch.object(lab, "execute"),
            patch.object(lab, "handoff"),
            patch.object(lab, "snapshot", return_value={}),
            patch.object(lab.catalog, "audit", return_value=[]),
            patch.object(lab, "git", return_value=b""),
        ):
            # 1. Prefill competitive task with custom input_len=2048, output_len=1, batch=16
            t_pre = hub.create_task(
                "t-prefill-2k",
                title="Prefill 2K",
                mode="competitive",
                phase="prefill",
                workload={
                    "phase": "prefill",
                    "batch": 16,
                    "input_len": 2048,
                    "output_len": 1,
                    "primary": "input_tokens_per_s",
                    "rounds": 5,
                    "blocks": 3,
                    "noise_floor": 0.02,
                },
                hub_root=self.hub_root,
            )
            with patch("sys.argv", ["lab.py", "profile", "p2k", "--task", "t-prefill-2k", "--use-task-workload", "--csv"]):
                lab.main()
            plan_pre = lab.read(self.runs / "p2k/plan.json")
            self.assertEqual(plan_pre["input_len"], 2048)
            self.assertEqual(plan_pre["output_len"], 1)
            self.assertEqual(plan_pre["batch"], 16)
            self.assertEqual(plan_pre["primary"], "input_tokens_per_s")
            self.assertEqual(hub.workload_sha256(plan_pre), t_pre["workload_sha256"])

            # 2. Decode competitive task with custom output_len=128 and decode_steps=64 (beyond old hardcoded 63!)
            t_dec = hub.create_task(
                "t-decode-128",
                title="Decode out128",
                mode="competitive",
                phase="decode",
                workload={
                    "phase": "decode",
                    "batch": 8,
                    "input_len": 2048,
                    "output_len": 128,
                    "decode_steps": 64,
                    "primary": "tpot_s",
                    "rounds": 4,
                    "blocks": 2,
                    "noise_floor": 0.01,
                },
                hub_root=self.hub_root,
            )
            with patch("sys.argv", ["lab.py", "profile", "d128", "--task", "t-decode-128", "--use-task-workload", "--csv"]):
                lab.main()
            plan_dec = lab.read(self.runs / "d128/plan.json")
            self.assertEqual(plan_dec["input_len"], 2048)
            self.assertEqual(plan_dec["output_len"], 128)
            self.assertEqual(plan_dec["decode_steps"], 64)
            self.assertEqual(plan_dec["batch"], 8)
            self.assertEqual(hub.workload_sha256(plan_dec), t_dec["workload_sha256"])

    def test_solo_owner_before_devices_and_submission(self):
        with (
            patch.object(catalog, "REGISTRY", self.registry),
            patch.object(hub, "HUB", self.hub_root),
            patch.object(lab, "NODE_CFG", self.node_cfg),
            patch.object(lab, "RUNS", self.runs),
        ):
            a = node.identity(self.node_cfg)
            b = node.identity(self.node_cfg, agent="other")
            task = hub.create_task("solo", title="Solo", phase="decode")
            hub.claim_task("solo", author=a, claim_id="lease")
            lock = hub.get_task_lock("solo")
            argv = ["lab.py", "profile", "busy", "--task", "solo", "--use-task-workload", "--agent", "other"]
            with patch("sys.argv", argv), patch.object(node, "acquire_devices") as acquire:
                with self.assertRaisesRegex(ValueError, "认领"):
                    lab.main()
                acquire.assert_not_called()
                self.assertFalse((self.runs / "busy").exists())

            self._make_dev_run("r", self.seed_engine, "qwen35_x", "ops/gdn.py", "fuse", "x = 1")

            def submit(agent, cid):
                lab.submit_run(
                    "r", task_id="solo", pre_verify=True, engine=self.seed_engine,
                    agent=agent, claim_id=cid,
                )

            for agent, cid in [("other", None), ("other", "lease"), (a["agent_id"], "wrong")]:
                with self.assertRaises(ValueError):
                    submit(agent, cid)
            with self.assertRaises(ValueError):
                hub.update_claim("solo", "lease", status="released", author=b)
            self.assertEqual(hub.get_task_lock("solo"), lock)
            with self.assertRaises(ValueError):
                hub.check_task_owner(task, dict(a, node_id="srv-b"))
            plan_path = self.runs / "r/plan.json"
            original = plan_path.read_text()
            plan_path.write_text(json.dumps(dict(lab.read(plan_path), task_id="different")))
            with self.assertRaisesRegex(ValueError, "已绑定任务"):
                submit(a["agent_id"], "lease")
            plan_path.write_text(original)

            hub.transfer_claim("solo", from_claim_id="lease", to_owner=b, note="handoff")
            with self.assertRaisesRegex(ValueError, "认领"):
                submit(a["agent_id"], None)
            hub.check_task_owner(task, b)
            path = self.hub_root / "locks/solo.json"
            path.write_text(json.dumps(dict(hub.get_task_lock("solo"), expires_at="2000-01-01T00:00:00+00:00")))
            with self.assertRaisesRegex(ValueError, "排他锁"):
                submit("other", None)
            self.assertFalse(list((self.hub_root / "submissions").iterdir()))
