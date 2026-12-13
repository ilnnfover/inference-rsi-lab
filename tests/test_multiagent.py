import datetime as dt
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import catalog
import hub
import lab
import node
from evidence import candidate, digest, save, schedule


def _init_git_repo(path, files):
    path.mkdir(parents=True, exist_ok=True)
    subprocess.run(["git", "init", "-q", "-b", "main", str(path)], check=True)
    for rel, content in files.items():
        target = path / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content)
    subprocess.run(["git", "-C", path, "add", "."], check=True)
    subprocess.run(
        ["git", "-C", path, "-c", "user.name=Test", "-c", "user.email=test@example.org", "commit", "-qm", "init"],
        check=True,
    )
    return subprocess.check_output(["git", "-C", path, "rev-parse", "HEAD"], text=True).strip()


def _write_arm(path, rate=100, ttft=1.0, tpot=1.0, tokens=(1, 2), n=3, prompt="abc"):
    with path.open("w") as f:
        for i in range(n):
            row = {
                "round": i,
                "batch": 1,
                "prompt_sha256": prompt,
                "output_tokens_per_s": rate,
                "requests": [{"tokens": list(tokens), "ttft_s": ttft, "e2e_s": ttft + tpot}],
            }
            print(json.dumps(row), file=f)


class MultiAgentSystem(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.hub_root = self.root / "hub"
        self.registry = self.root / "registry"
        self.registry.mkdir()
        self.runs = self.root / "runs"
        self.runs.mkdir()
        self.workspaces = self.root / "workspaces"
        self.locks = self.root / "locks"

        self.host_repo = self.root / "host-vllm"
        self.host_commit = _init_git_repo(self.host_repo, {"vllm/__init__.py": "# host\n"})

        self.seed_engine = self.root / "seed-engine"
        self.base_commit = _init_git_repo(
            self.seed_engine,
            {
                ".gitignore": "*.so\n_version.py\n",
                "vllm_ascend/__init__.py": "",
                "vllm_ascend/ascend_config.py": "class AscendConfig:\n    base_opt: bool = False\n",
                "vllm_ascend/ops/gdn.py": "def gdn_step():\n    return 1\n",
                "vllm_ascend/ops/moe.py": "def moe_step():\n    return 1\n",
            },
        )
        self.va_base = self.root / "va-base"
        pkg = self.va_base / "vllm_ascend"
        pkg.mkdir(parents=True)
        (pkg / "_version.py").write_text("__version__ = '0.1'\n")
        (pkg / "libvllm_ascend_kernels.so").write_bytes(b"ELF-kernel")
        (pkg / "vllm_ascend_C.cpython-312-aarch64-linux-gnu.so").write_bytes(b"ELF-ext")
        node.copy_native_extensions(self.va_base, self.seed_engine)

        self.model_dir = self.root / "model"
        self.model_dir.mkdir()
        for name in ("config.json", "tokenizer.json", "chat_template.jinja"):
            (self.model_dir / name).write_text("{}")
        (self.model_dir / "model-00001.safetensors").write_bytes(b"weights")

        save(
            self.registry / "baseline.json",
            {
                "repository": str(self.seed_engine),
                "branch": "based/test",
                "reference": self.base_commit,
                "development": self.base_commit,
                "host": self.host_commit,
                "triton-ascend": "3.2.2",
                "enabled": [],
            },
        )
        save(self.registry / "upstream.json", [])
        save(self.registry / "local.json", [])
        save(self.registry / "rejected.json", [])

        self.node_cfg = node.save_config(
            {
                "node_id": "srv-a",
                "agent_id": "agent-1",
                "host_vllm": str(self.host_repo),
                "va_base": str(self.va_base),
                "runtime_python": "/usr/bin/python3",
                "runtime_env": str(self.root / "env.sh"),
                "model_path": str(self.model_dir),
                "runs_dir": str(self.runs),
                "workspaces_dir": str(self.workspaces),
                "locks_dir": str(self.locks),
                "hardware_tag": "Ascend910B2",
                "npu_slots": ["0,1", "2,3"],
            },
            config_path=self.root / "node.local.json",
        )

    def _make_dev_run(
        self,
        run_name,
        ws_engine,
        flag,
        target_rel,
        method,
        new_body,
        *,
        extra_file=None,
        workload=None,
        with_verified_result=False,
        tpot_b1=0.88,
    ):
        run = self.runs / run_name
        run.mkdir(parents=True)
        wl = {
            "phase": "decode",
            "batch": 1,
            "rounds": 3,
            "input_len": 32,
            "output_len": 2,
            "decode_steps": 1,
            "primary": "tpot_s",
            "blocks": 5,
            "noise_floor": 0.01,
        }
        if workload:
            wl.update(workload)
        plan = dict(
            wl,
            mode="live",
            profile_rounds=1,
            devices="0,1",
            environment={"commit": self.base_commit, "host_commit": self.host_commit},
        )
        diag = {
            "author": "msAgent/Profiler",
            "observation": "step bottleneck",
            "hypothesis": "fusion cuts launch overhead",
            "falsifier": "tpot does not drop",
            "target": "vllm_ascend/" + target_rel,
            "method": method,
            "missing": "",
        }
        change = {
            "flag": flag,
            "action": "new",
            "review": "",
            "change": f"add {flag}",
            "test": "pytest ok, max_err=1e-4",
            "numerical_passed": True,
        }
        review = catalog.review(ws_engine, diag, change, wl["phase"])
        save(run / "plan.json", plan)
        save(run / "diagnosis.json", diag)
        save(run / "change.json", change)
        save(run / "review.json", review)
        cfg_file = ws_engine / "vllm_ascend/ascend_config.py"
        cfg_file.write_text(cfg_file.read_text() + f"    {flag}: bool = False\n")
        (ws_engine / "vllm_ascend" / target_rel).write_text(new_body)
        if extra_file:
            rel, content = extra_file
            fp = ws_engine / rel
            fp.parent.mkdir(parents=True, exist_ok=True)
            fp.write_text(content)
            subprocess.run(["git", "-C", ws_engine, "add", "-N", rel], check=True)
        if with_verified_result:
            patch_bytes = subprocess.check_output(["git", "-C", ws_engine, "diff", "--binary", "HEAD"])
            (run / "candidate.patch").write_bytes(patch_bytes)
            for label in schedule(wl["blocks"]):
                _write_arm(
                    run / f"{label}.jsonl",
                    tpot=tpot_b1 if candidate(label) else 1.0,
                    n=wl["rounds"],
                )
            lab.finish(run, plan)
        return run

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
                        f"import sys\nsys.path.insert(0, {str(lab.ROOT)!r})\nimport node\n"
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

    def test_cross_server_atomic_claim_race_and_conflict_detection(self):
        # Create bare remote + two server clones to test real Git push CAS race
        remote = self.root / "remote.git"
        subprocess.run(["git", "init", "-q", "--bare", "-b", "main", str(remote)], check=True)
        srv_a = self.root / "clone-a"
        srv_b = self.root / "clone-b"
        _init_git_repo(srv_a, {"README.md": "init\n"})
        with patch.object(catalog, "REGISTRY", self.registry):
            hub.create_task(
                "task-race",
                title="Race target",
                mode="solo",
                phase="decode",
                target="ops/gdn.py",
                hub_root=srv_a / "hub",
            )
        subprocess.run(["git", "-C", srv_a, "add", "."], check=True)
        subprocess.run(
            ["git", "-C", srv_a, "-c", "user.name=A", "-c", "user.email=a@x", "commit", "-qm", "add task"],
            check=True,
        )
        subprocess.run(["git", "-C", srv_a, "remote", "add", "origin", str(remote)], check=True)
        subprocess.run(["git", "-C", srv_a, "push", "-q", "-u", "origin", "main"], check=True)
        subprocess.run(["git", "clone", "-q", str(remote), str(srv_b)], check=True)
        for repo, name in ((srv_a, "SrvA"), (srv_b, "SrvB")):
            subprocess.run(["git", "-C", repo, "config", "user.name", name], check=True)
            subprocess.run(["git", "-C", repo, "config", "user.email", f"{name}@x"], check=True)

        # Server A wins atomic claim and pushes hub/locks/task-race.json
        res_a = hub.atomic_claim_git(
            srv_a,
            "task-race",
            author={"node_id": "srv-a", "agent_id": "a1"},
            hub_root=srv_a / "hub",
        )
        self.assertTrue(res_a["atomic_pushed"])
        self.assertTrue((srv_a / "hub/locks/task-race.json").is_file())

        # Server B tries atomic claim before pulling -> rejected because behind origin/main
        with self.assertRaisesRegex(RuntimeError, "本地分支落后"):
            hub.atomic_claim_git(
                srv_b,
                "task-race",
                author={"node_id": "srv-b", "agent_id": "b1"},
                hub_root=srv_b / "hub",
            )

        # Simulate true TOCTOU push race: B's remote tracking ref was still equal to HEAD when it fetched,
        # then A's commit landed on remote right before B's push -> push fails and auto-rolls back cleanly!
        orig_head_b = subprocess.check_output(["git", "-C", srv_b, "rev-parse", "HEAD"], text=True).strip()
        subprocess.run(["git", "-C", srv_b, "update-ref", "refs/remotes/origin/main", orig_head_b], check=True)
        real_run = subprocess.run

        def race_run(cmd, *args, **kwargs):
            # Make fetch a no-op so B doesn't see A's push until git push fails!
            if cmd[:3] == ["git", "-C", srv_b] and len(cmd) > 3 and cmd[3] == "fetch":
                return subprocess.CompletedProcess(cmd, 0)
            return real_run(cmd, *args, **kwargs)

        with (
            patch("hub.subprocess.run", side_effect=race_run),
            self.assertRaisesRegex(RuntimeError, "跨服务器认领竞争失败.*已自动回滚"),
        ):
            hub.atomic_claim_git(
                srv_b,
                "task-race",
                author={"node_id": "srv-b", "agent_id": "b1"},
                hub_root=srv_b / "hub",
            )
        # Verify Server B was cleanly rolled back with zero stray lock/claim files
        self.assertEqual(
            subprocess.check_output(["git", "-C", srv_b, "rev-parse", "HEAD"], text=True).strip(),
            orig_head_b,
        )
        self.assertEqual(
            subprocess.check_output(["git", "-C", srv_b, "status", "--porcelain"], text=True).strip(),
            "",
        )

        # Post-merge dual active claims detection & deterministic loser blocking
        with patch.object(catalog, "REGISTRY", self.registry):
            hub.create_task("task-merge", title="Dual merge", mode="solo", phase="decode", hub_root=self.hub_root)
            c1 = hub.claim_task(
                "task-merge",
                claim_id="c-early",
                author={"node_id": "srv-a", "agent_id": "a1"},
                hub_root=self.hub_root,
            )
            # Simulate offline merge adding a second active claim file
            c2 = dict(
                c1,
                claim_id="c-late",
                owner={"node_id": "srv-b", "agent_id": "b1"},
                claimed_at=(dt.datetime.now(dt.timezone.utc) + dt.timedelta(seconds=5)).isoformat(),
            )
            save(self.hub_root / "claims/task-merge__c-late.json", c2)
            conflicts = hub.detect_claim_conflicts(self.hub_root)
            self.assertEqual(len(conflicts), 1)
            self.assertEqual(conflicts[0]["winner"], "c-early")
            self.assertEqual(conflicts[0]["losers"], ["c-late"])
            # Winner may proceed, loser is blocked!
            hub.ensure_no_claim_conflict("task-merge", {"node_id": "srv-a", "agent_id": "a1"}, self.hub_root)
            with self.assertRaisesRegex(ValueError, "跨服务器认领冲突"):
                hub.ensure_no_claim_conflict("task-merge", {"node_id": "srv-b", "agent_id": "b1"}, self.hub_root)
            # Lease renewal works and expired lock allows takeover
            renewed = hub.renew_claim("task-merge", "c-early", lease_hours=48, hub_root=self.hub_root)
            self.assertEqual(hub.get_task_lock("task-merge", self.hub_root)["expires_at"], renewed["expires_at"])

    def test_patch_result_binding_and_tamper_rejection(self):
        with (
            patch.object(catalog, "REGISTRY", self.registry),
            patch.object(lab, "NODE_CFG", self.node_cfg),
            patch.object(lab, "RUNS", self.runs),
            patch.object(lab, "HOST", self.host_repo),
            patch.object(lab, "ENGINE", self.seed_engine),
            patch.object(hub, "HUB", self.hub_root),
        ):
            pin = catalog.read("baseline")
            hub.create_task("task-bind", title="Bind test", mode="solo", phase="decode", hub_root=self.hub_root)
            ws = node.prepare_workspace("bind-ws", pin, cfg=self.node_cfg, seed_repo=self.seed_engine)

            # 1. Submitting without verify AND without --pre-verify must FAIL
            self._make_dev_run("r-unver", ws, "qwen35_bind_a", "ops/gdn.py", "bind-a", "def gdn_step():\n    return 2\n")
            with self.assertRaisesRegex(ValueError, "必须绑定已完成的 verify 实验结果"):
                lab.submit_run("r-unver", task_id="task-bind", engine=ws, hub_root=self.hub_root)

            # 2. Submitting verified run binds candidate.patch <-> manifest.json <-> result.json
            ws2 = node.prepare_workspace("bind-ws2", pin, cfg=self.node_cfg, seed_repo=self.seed_engine)
            vrun = self._make_dev_run(
                "r-ver",
                ws2,
                "qwen35_bind_b",
                "ops/gdn.py",
                "bind-b",
                "def gdn_step():\n    return 3\n",
                with_verified_result=True,
            )
            # Passing --pre-verify on an already-verified run must FAIL
            with self.assertRaisesRegex(ValueError, "请去掉 --pre-verify"):
                lab.submit_run("r-ver", task_id="task-bind", engine=ws2, pre_verify=True, hub_root=self.hub_root)

            # Tampering candidate.patch after verify must FAIL submission
            orig_patch = (vrun / "candidate.patch").read_bytes()
            (vrun / "candidate.patch").write_bytes(orig_patch + b"# stealth\n")
            with self.assertRaisesRegex(ValueError, "变化"):
                lab.submit_run("r-ver", task_id="task-bind", engine=ws2, hub_root=self.hub_root)
            (vrun / "candidate.patch").write_bytes(orig_patch)

            # Clean verified submission succeeds with cryptographic binding
            sub = lab.submit_run(
                "r-ver", task_id="task-bind", submission_id="sub-bound", engine=ws2, hub_root=self.hub_root
            )
            self.assertEqual(sub["submission_kind"], "verified_run")
            self.assertEqual(sub["dev_result"]["patch_sha256"], sub["patch_sha256"])
            self.assertEqual(sub["binding_sha256"], hub.submission_binding_sha256(sub))

            # Post-hoc tampering of submission.json dev_result verdict is caught by load_submission()
            meta_path = self.hub_root / "submissions/sub-bound/submission.json"
            tampered = json.loads(meta_path.read_text())
            tampered["dev_result"]["verdict"] = "fake_faster"
            meta_path.write_text(json.dumps(tampered))
            with self.assertRaisesRegex(ValueError, "绑定签名校验失败"):
                hub.load_submission("sub-bound", self.hub_root)

    def test_mode_c_submit_independent_verify_and_l4_attest(self):
        with (
            patch.object(catalog, "REGISTRY", self.registry),
            patch.object(lab, "NODE_CFG", self.node_cfg),
            patch.object(lab, "RUNS", self.runs),
            patch.object(lab, "HOST", self.host_repo),
            patch.object(lab, "ENGINE", self.seed_engine),
            patch.object(hub, "HUB", self.hub_root),
        ):
            pin = catalog.read("baseline")
            hub.create_task(
                "task-modec",
                title="Mode C GDN Fusion",
                mode="solo",
                phase="decode",
                target="ops/gdn.py",
                hub_root=self.hub_root,
            )
            hub.claim_task("task-modec", author={"node_id": "srv-a", "agent_id": "coder-a"}, hub_root=self.hub_root)
            ws_dev = node.prepare_workspace("dev-a", pin, cfg=self.node_cfg, seed_repo=self.seed_engine)
            self._make_dev_run(
                "s1-gdn01",
                ws_dev,
                "qwen35_modec_fuse",
                "ops/gdn.py",
                "gdn-fuse-modec",
                "def gdn_step():\n    return 42\n",
                extra_file=("vllm_ascend/ops/gdn_helper.py", "def helper():\n    return 42\n"),
            )
            # Explicit pre-verify handoff for Mode C
            sub = lab.submit_run(
                "s1-gdn01",
                task_id="task-modec",
                submission_id="sub-modec-1",
                approach="fused-helper",
                agent="coder-a",
                engine=ws_dev,
                pre_verify=True,
                hub_root=self.hub_root,
            )
            self.assertEqual(sub["submission_kind"], "pre_verify_patch")
            self.assertIsNone(sub["dev_result"])
            # Solo lock removed once claim transitions to submitted
            self.assertIsNone(hub.get_task_lock("task-modec", self.hub_root))

            verifier_cfg = dict(self.node_cfg, node_id="srv-b", agent_id="verifier-b")

            def fake_doctor(engine=None, host=None, cfg=None):
                pkg = Path(engine) / "vllm_ascend"
                return {
                    "node": node.identity(verifier_cfg),
                    "pin": pin,
                    "versions": {
                        "vllm": "0.28",
                        "vllm-ascend": "0.25",
                        "torch": "2.13.0+cpu",
                        "torch-npu": "2.13.0rc1",
                        "triton-ascend": "3.2.2",
                    },
                    "registered": 0,
                    "extensions": {
                        p.name: digest(p)
                        for p in [
                            pkg / "_version.py",
                            pkg / "libvllm_ascend_kernels.so",
                            *pkg.glob("vllm_ascend_C*.so"),
                        ]
                    },
                    "logical_to_physical": {"0": "0", "1": "1"},
                }

            observed_locks = []

            def fake_execute(run, arm, plan, *, source=None, engine=None):
                # Experiment-level lock MUST already be held before execute() runs for EVERY arm!
                locks_now = node.inspect_locks(self.locks)
                observed_locks.append((arm, set(locks_now.keys()), locks_now["0"]["scope"]))
                if arm in ("R0", "R1"):
                    self.assertNotIn("qwen35_modec_fuse", (source / "vllm_ascend/ascend_config.py").read_text())
                else:
                    self.assertIn("qwen35_modec_fuse", (Path(engine) / "vllm_ascend/ascend_config.py").read_text())
                    self.assertTrue((Path(engine) / "vllm_ascend/ops/gdn_helper.py").is_file())
                _write_arm(run / f"{arm}.jsonl", tpot=0.88 if candidate(arm) else 1.0)

            with (
                patch.object(lab, "NODE_CFG", verifier_cfg),
                patch.object(lab, "doctor", side_effect=fake_doctor),
                patch.object(lab, "execute", side_effect=fake_execute),
            ):
                ver = lab.verify_submission(
                    "sub-modec-1",
                    run_name="s2-verify-modec",
                    devices="0,1",
                    agent="verifier-b",
                    hub_root=self.hub_root,
                )
            self.assertEqual(len(observed_locks), len(schedule(5)))
            self.assertTrue(all(devs == {"0", "1"} and scope == "experiment" for _, devs, scope in observed_locks))
            self.assertEqual(node.inspect_locks(self.locks), {})
            self.assertTrue(ver["independent"])
            self.assertEqual(ver["verdict"], "review_signal")
            self.assertEqual(ver["binding_sha256"], hub.verification_binding_sha256(ver))

            # L4 attestation propagates cleanly
            vrun = self.runs / "s2-verify-modec"
            l4 = {
                "manifest_sha256": digest(vrun / "manifest.json"),
                "flag": "qwen35_modec_fuse",
                "numerical_passed": True,
                "ranks": {},
            }
            for r in ("0", "1"):
                f = vrun / f"r{r}.csv"
                f.write_text("ok")
                l4["ranks"][r] = {
                    "shape": [32, 128],
                    "file": f.name,
                    "sha256": digest(f),
                    "expected": 4,
                    "B0": 0,
                    "B1": 4,
                    "fallback": 0,
                    "duration_us": 50,
                }
            save(vrun / "l4.json", l4)
            lab.attest(vrun, vrun / "l4.json", hub_root=self.hub_root)
            updated = hub.list_verifications(submission_id="sub-modec-1", hub_root=self.hub_root)
            self.assertEqual(updated[0]["attribution_verdict"], "verified_faster")

    def test_mode_b_frozen_workload_compare_promote_and_explore(self):
        with (
            patch.object(catalog, "REGISTRY", self.registry),
            patch.object(lab, "NODE_CFG", self.node_cfg),
            patch.object(lab, "RUNS", self.runs),
            patch.object(lab, "HOST", self.host_repo),
            patch.object(lab, "ENGINE", self.seed_engine),
            patch.object(hub, "HUB", self.hub_root),
        ):
            pin = catalog.read("baseline")
            # Competitive task MUST specify concrete phase (not 'both')
            with self.assertRaisesRegex(ValueError, "必须指定具体阶段"):
                hub.create_task("bad-race", title="Ambiguous", mode="competitive", phase="both", hub_root=self.hub_root)

            locked_wl = {
                "phase": "decode",
                "batch": 1,
                "input_len": 32,
                "output_len": 2,
                "decode_steps": 1,
                "primary": "tpot_s",
                "rounds": 3,
                "blocks": 5,
                "noise_floor": 0.01,
            }
            task = hub.create_task(
                "task-moe-race",
                title="Competitive MoE Epilogue",
                mode="competitive",
                phase="decode",
                target="ops/moe.py",
                workload=locked_wl,
                hub_root=self.hub_root,
            )
            self.assertTrue(task["workload_locked"])
            self.assertEqual(task["workload_sha256"], hub.workload_sha256(locked_wl))

            hub.claim_task(
                "task-moe-race",
                approach="triton-fuse",
                author={"node_id": "srv-a", "agent_id": "a1"},
                hub_root=self.hub_root,
            )
            hub.claim_task(
                "task-moe-race",
                approach="acl-pack",
                author={"node_id": "srv-b", "agent_id": "b1"},
                hub_root=self.hub_root,
            )

            # Submission with mismatched workload (e.g. different batch or blocks) MUST BE REJECTED!
            ws_bad = node.prepare_workspace("race-bad", pin, cfg=self.node_cfg, seed_repo=self.seed_engine)
            self._make_dev_run(
                "r-bad-wl",
                ws_bad,
                "qwen35_moe_bad",
                "ops/moe.py",
                "bad-wl",
                "def moe_step():\n    return 99\n",
                workload=dict(locked_wl, blocks=2),
                with_verified_result=True,
            )
            with self.assertRaisesRegex(ValueError, "已锁定 Workload.*blocks"):
                lab.submit_run("r-bad-wl", task_id="task-moe-race", approach="triton-fuse", engine=ws_bad, hub_root=self.hub_root)

            # Two valid competing submissions on the exact locked workload
            ws1 = node.prepare_workspace("race-1", pin, cfg=self.node_cfg, seed_repo=self.seed_engine)
            self._make_dev_run(
                "r1",
                ws1,
                "qwen35_moe_triton",
                "ops/moe.py",
                "triton-fuse",
                "def moe_step():\n    return 10\n",
                workload=locked_wl,
                with_verified_result=True,
                tpot_b1=0.95,
            )
            sub1 = lab.submit_run(
                "r1",
                task_id="task-moe-race",
                submission_id="sub-triton",
                approach="triton-fuse",
                agent="a1",
                engine=ws1,
                hub_root=self.hub_root,
            )
            ws2 = node.prepare_workspace("race-2", pin, cfg=self.node_cfg, seed_repo=self.seed_engine)
            self._make_dev_run(
                "r2",
                ws2,
                "qwen35_moe_acl",
                "ops/moe.py",
                "acl-pack",
                "def moe_step():\n    return 20\n",
                workload=locked_wl,
                with_verified_result=True,
                tpot_b1=0.88,
            )
            with patch.object(lab, "NODE_CFG", dict(self.node_cfg, node_id="srv-b", agent_id="b1")):
                sub2 = lab.submit_run(
                    "r2",
                    task_id="task-moe-race",
                    submission_id="sub-acl",
                    approach="acl-pack",
                    agent="b1",
                    engine=ws2,
                    hub_root=self.hub_root,
                )

            # Overriding --blocks during verify-submission on a competitive task MUST BE REJECTED!
            with self.assertRaisesRegex(ValueError, "禁止覆盖 --blocks"):
                lab.verify_submission("sub-triton", blocks=2, hub_root=self.hub_root)

            ver_plan = dict(locked_wl, devices="0,1", environment={"runtime": {"versions": {"triton-ascend": "3.2.2"}}})
            # Verification with mismatched workload MUST BE REJECTED!
            with self.assertRaisesRegex(ValueError, "已锁定 Workload.*rounds"):
                hub.record_verification(
                    sub1,
                    verify_id="bad-wl-ver",
                    run_id="vb",
                    verifier={"node_id": "srv-b", "agent_id": "v-b", "hardware_tag": "Ascend910B2"},
                    plan=dict(ver_plan, rounds=7),
                    result={"verdict": "review_signal", "primary": "tpot_s", "gains": {"tpot_s": 0.04}, "sign_test_p": 0.03125, "mismatches": []},
                    manifest_sha256="b" * 64,
                    result_sha256="d" * 64,
                    hub_root=self.hub_root,
                )

            # Valid independent verifications on locked workload
            hub.record_verification(
                sub1,
                verify_id="indep-1",
                run_id="v1",
                verifier={"node_id": "srv-b", "agent_id": "v-b", "hardware_tag": "Ascend910B2"},
                plan=ver_plan,
                result={"verdict": "review_signal", "primary": "tpot_s", "gains": {"tpot_s": 0.04}, "sign_test_p": 0.03125, "mismatches": []},
                manifest_sha256="b" * 64,
                result_sha256="1" * 64,
                hub_root=self.hub_root,
            )
            hub.record_verification(
                sub2,
                verify_id="indep-2",
                run_id="v2",
                verifier={"node_id": "srv-a", "agent_id": "v-a", "hardware_tag": "Ascend910B2"},
                plan=ver_plan,
                result={"verdict": "review_signal", "primary": "tpot_s", "gains": {"tpot_s": 0.11}, "sign_test_p": 0.03125, "mismatches": []},
                manifest_sha256="c" * 64,
                result_sha256="2" * 64,
                attribution_verdict="verified_faster",
                hub_root=self.hub_root,
            )
            cmp = hub.compare_task("task-moe-race", self.hub_root)
            self.assertEqual(cmp["leaderboard"][0]["submission_id"], "sub-acl")
            self.assertEqual(cmp["workload_sha256"], task["workload_sha256"])
            self.assertIsNotNone(cmp["cross_node_warning"])

            # Tampering a verification record's gains is caught by compare_task()
            vpath = self.hub_root / "verifications/sub-triton__indep-1.json"
            v_orig = vpath.read_text()
            v_bad = json.loads(v_orig)
            v_bad["gains"]["tpot_s"] = 0.99
            vpath.write_text(json.dumps(v_bad))
            with self.assertRaisesRegex(ValueError, "绑定校验失败"):
                hub.compare_task("task-moe-race", self.hub_root)
            vpath.write_text(v_orig)

            # Promote winner into registry/local.json (patch_only=True) and reject loser
            promo = hub.promote_submission(
                "sub-acl",
                registry_dir=self.registry,
                hub_root=self.hub_root,
                require_l4=True,
                reject_others=True,
            )
            self.assertTrue(promo["promoted"]["patch_only"])
            self.assertEqual(promo["rejected_others"], ["sub-triton"])
            rows = catalog.audit(self.seed_engine, self.host_repo)
            self.assertEqual(next(r for r in rows if r["id"] == "sub-acl")["implemented"], "patch_only")
            self.assertNotIn("qwen35_moe_acl", catalog.switches()["additional_config"])
