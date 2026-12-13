import json
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import catalog
import hub
import lab
import node
from evidence import candidate, digest, save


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
        # Put native extensions in seed engine and va_base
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

    def test_node_config_and_multi_npu_locking(self):
        loaded = node.load_config(self.root / "node.local.json")
        self.assertEqual(loaded["node_id"], "srv-a")
        self.assertEqual(loaded["npu_slots"], ["0,1", "2,3"])

        with node.acquire_devices(["0", "1"], {"node_id": "srv-a", "agent_id": "a1"}, self.locks):
            active = node.inspect_locks(self.locks)
            self.assertEqual(set(active.keys()), {"0", "1"})
            self.assertEqual(active["0"]["agent_id"], "a1")
            # Overlapping slot must fail immediately without blocking
            with (
                self.assertRaisesRegex(RuntimeError, "已被本机其他任务占用"),
                node.acquire_devices(["1", "2"], {"node_id": "srv-a", "agent_id": "a2"}, self.locks),
            ):
                pass
            # Disjoint slot on same multi-NPU server succeeds concurrently
            with node.acquire_devices(["2", "3"], {"node_id": "srv-a", "agent_id": "a3"}, self.locks):
                self.assertEqual(set(node.inspect_locks(self.locks).keys()), {"0", "1", "2", "3"})
            self.assertEqual(set(node.inspect_locks(self.locks).keys()), {"0", "1"})
        self.assertEqual(node.inspect_locks(self.locks), {})

    def test_isolated_agent_workspaces(self):
        with patch.object(catalog, "REGISTRY", self.registry):
            pin = catalog.read("baseline")
            ws_a = node.prepare_workspace("agent-a", pin, cfg=self.node_cfg, seed_repo=self.seed_engine)
            node.prepare_workspace("agent-b", pin, cfg=self.node_cfg, seed_repo=self.seed_engine)
            (ws_a / "vllm_ascend/ops/gdn.py").write_text("def gdn_step():\n    return 2\n")
            listed = {w["workspace"]: w for w in node.list_workspaces(self.node_cfg)}
            self.assertTrue(listed["agent-a"]["dirty"])
            self.assertFalse(listed["agent-b"]["dirty"])
            self.assertTrue((ws_a / "vllm_ascend/libvllm_ascend_kernels.so").is_file())
            with self.assertRaisesRegex(ValueError, "未提交改动"):
                node.remove_workspace("agent-a", self.node_cfg)
            node.remove_workspace("agent-a", self.node_cfg, force=True)
            self.assertEqual([w["workspace"] for w in node.list_workspaces(self.node_cfg)], ["agent-b"])

    def test_mode_a_exclusive_parallel_tasks(self):
        with patch.object(catalog, "REGISTRY", self.registry):
            t1 = hub.create_task(
                "task-gdn",
                title="Optimize GDN",
                mode="solo",
                phase="decode",
                target="ops/gdn.py",
                author={"node_id": "srv-a", "agent_id": "a1"},
                hub_root=self.hub_root,
            )
            t2 = hub.create_task(
                "task-moe",
                title="Optimize MoE",
                mode="solo",
                phase="decode",
                target="ops/moe.py",
                author={"node_id": "srv-b", "agent_id": "b1"},
                hub_root=self.hub_root,
            )
            self.assertEqual(t1["mode"], "solo")
            self.assertEqual(t2["mode"], "solo")
            c1 = hub.claim_task(
                "task-gdn",
                author={"node_id": "srv-a", "agent_id": "a1"},
                workspace="ws-a1",
                devices="0,1",
                hub_root=self.hub_root,
            )
            # Another agent can claim a different task in parallel
            hub.claim_task(
                "task-moe",
                author={"node_id": "srv-b", "agent_id": "b1"},
                workspace="ws-b1",
                devices="0,1",
                hub_root=self.hub_root,
            )
            # Another agent cannot collide on an active solo task
            with self.assertRaisesRegex(ValueError, "模式 A 任务 task-gdn 已被"):
                hub.claim_task(
                    "task-gdn",
                    author={"node_id": "srv-b", "agent_id": "b2"},
                    hub_root=self.hub_root,
                )
            # After releasing, another agent can take over
            hub.update_claim("task-gdn", c1["claim_id"], status="released", note="handoff", hub_root=self.hub_root)
            c2 = hub.claim_task(
                "task-gdn",
                author={"node_id": "srv-b", "agent_id": "b2"},
                hub_root=self.hub_root,
            )
            self.assertEqual(c2["owner"]["node_id"], "srv-b")

    def _make_dev_run(self, run_name, ws_engine, flag, target_rel, method, new_body, *, extra_file=None):
        run = self.runs / run_name
        run.mkdir(parents=True)
        plan = {
            "mode": "live",
            "phase": "decode",
            "batch": 1,
            "rounds": 3,
            "input_len": 32,
            "output_len": 2,
            "decode_steps": 1,
            "primary": "tpot_s",
            "blocks": 5,
            "noise_floor": 0.01,
            "profile_rounds": 1,
            "environment": {"commit": self.base_commit, "host_commit": self.host_commit},
        }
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
        review = catalog.review(ws_engine, diag, change, "decode")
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
        return run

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
            hub.claim_task(
                "task-modec",
                author={"node_id": "srv-a", "agent_id": "coder-a"},
                hub_root=self.hub_root,
            )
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
            # Pre-verify submission by Developer Agent on srv-a
            sub = lab.submit_run(
                "s1-gdn01",
                task_id="task-modec",
                submission_id="sub-modec-1",
                approach="fused-helper",
                agent="coder-a",
                engine=ws_dev,
                hub_root=self.hub_root,
            )
            self.assertIsNone(sub["dev_result"])
            # Claim automatically transitioned to submitted
            claims = hub.list_claims("task-modec", self.hub_root)
            self.assertEqual(claims[0]["status"], "submitted")
            # Appears in Mode C verification queue
            b0 = hub.board(self.hub_root)
            self.assertEqual(
                [x["submission_id"] for x in b0["mode_c_verification_queue"]],
                ["sub-modec-1"],
            )

            # Tamper check on candidate.patch
            patch_file = self.hub_root / "submissions/sub-modec-1/candidate.patch"
            orig_bytes = patch_file.read_bytes()
            patch_file.write_bytes(orig_bytes + b"# tampered\n")
            with self.assertRaisesRegex(ValueError, "SHA256 校验失败"):
                hub.load_submission("sub-modec-1", self.hub_root)
            patch_file.write_bytes(orig_bytes)

            # Independent Verifier Agent on srv-b runs verify-submission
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

            seen_sources = {}

            def fake_execute(run, arm, plan, *, source=None, engine=None):
                seen_sources[arm] = source
                if arm in ("R0", "R1"):
                    self.assertIsNotNone(source)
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
            self.assertTrue(ver["independent"])
            self.assertEqual(ver["verdict"], "review_signal")
            self.assertEqual(ver["sign_test_p"], 1 / 32)
            self.assertIsNone(ver["attribution_verdict"])

            # Mode C queue is now drained
            self.assertEqual(hub.board(self.hub_root)["mode_c_verification_queue"], [])

            # L4 attestation propagates to hub/verifications/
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

    def test_mode_b_competition_compare_promote_and_explore(self):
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
                "task-moe-race",
                title="Competitive MoE Epilogue",
                mode="competitive",
                phase="decode",
                target="ops/moe.py",
                hub_root=self.hub_root,
            )
            # Competitive requires --approach and rejects identical approach
            with self.assertRaisesRegex(ValueError, "必须填写 --approach"):
                hub.claim_task("task-moe-race", author={"node_id": "srv-a", "agent_id": "a1"}, hub_root=self.hub_root)
            hub.claim_task(
                "task-moe-race",
                approach="triton-fuse",
                author={"node_id": "srv-a", "agent_id": "a1"},
                hub_root=self.hub_root,
            )
            with self.assertRaisesRegex(ValueError, "已有相同思路"):
                hub.claim_task(
                    "task-moe-race",
                    approach="triton-fuse",
                    author={"node_id": "srv-b", "agent_id": "b1"},
                    hub_root=self.hub_root,
                )
            hub.claim_task(
                "task-moe-race",
                approach="acl-pack",
                author={"node_id": "srv-b", "agent_id": "b1"},
                hub_root=self.hub_root,
            )

            # Submit two competing approaches from two isolated workspaces
            ws1 = node.prepare_workspace("race-1", pin, cfg=self.node_cfg, seed_repo=self.seed_engine)
            self._make_dev_run("r1", ws1, "qwen35_moe_triton", "ops/moe.py", "triton-fuse", "def moe_step():\n    return 10\n")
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
            self._make_dev_run("r2", ws2, "qwen35_moe_acl", "ops/moe.py", "acl-pack", "def moe_step():\n    return 20\n")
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

            base_plan = {
                "phase": "decode",
                "batch": 32,
                "input_len": 1024,
                "output_len": 64,
                "primary": "tpot_s",
                "rounds": 7,
                "blocks": 5,
                "noise_floor": 0.01,
                "devices": "0,1",
                "environment": {"runtime": {"versions": {"triton-ascend": "3.2.2"}}},
            }
            # Self-verify only should NOT allow default promote
            hub.record_verification(
                sub1,
                verify_id="self-1",
                run_id="r1",
                verifier={"node_id": "srv-a", "agent_id": "a1", "hardware_tag": "Ascend910B2"},
                plan=base_plan,
                result={"verdict": "review_signal", "primary": "tpot_s", "gains": {"tpot_s": 0.05}, "sign_test_p": 0.03125, "mismatches": []},
                manifest_sha256="a" * 64,
                hub_root=self.hub_root,
            )
            with self.assertRaisesRegex(ValueError, "独立 review_signal"):
                hub.promote_submission("sub-triton", registry_dir=self.registry, hub_root=self.hub_root)

            # Independent verifications on different nodes -> compare ranks winner & warns cross-node
            hub.record_verification(
                sub1,
                verify_id="indep-1",
                run_id="v1",
                verifier={"node_id": "srv-b", "agent_id": "v-b", "hardware_tag": "Ascend910B2"},
                plan=base_plan,
                result={"verdict": "review_signal", "primary": "tpot_s", "gains": {"tpot_s": 0.04}, "sign_test_p": 0.03125, "mismatches": []},
                manifest_sha256="b" * 64,
                hub_root=self.hub_root,
            )
            hub.record_verification(
                sub2,
                verify_id="indep-2",
                run_id="v2",
                verifier={"node_id": "srv-a", "agent_id": "v-a", "hardware_tag": "Ascend910B2"},
                plan=base_plan,
                result={"verdict": "review_signal", "primary": "tpot_s", "gains": {"tpot_s": 0.11}, "sign_test_p": 0.03125, "mismatches": []},
                manifest_sha256="c" * 64,
                attribution_verdict="verified_faster",
                hub_root=self.hub_root,
            )
            cmp = hub.compare_task("task-moe-race", self.hub_root)
            self.assertEqual(cmp["leaderboard"][0]["submission_id"], "sub-acl")
            self.assertIsNotNone(cmp["cross_node_warning"])

            # Promote winner into registry/local.json with patch_only=True and reject loser
            promo = hub.promote_submission(
                "sub-acl",
                registry_dir=self.registry,
                hub_root=self.hub_root,
                require_l4=True,
                reject_others=True,
            )
            self.assertTrue(promo["promoted"]["patch_only"])
            self.assertEqual(promo["rejected_others"], ["sub-triton"])
            self.assertEqual(hub.get_task("task-moe-race", self.hub_root)["status"], "promoted")

            # Clean baseline audit & switches MUST NOT fail because promoted item is patch_only
            rows = catalog.audit(self.seed_engine, self.host_repo)
            self.assertEqual(next(r for r in rows if r["id"] == "sub-acl")["implemented"], "patch_only")
            self.assertNotIn("qwen35_moe_acl", catalog.switches()["additional_config"])
            # Yet catalog.review still blocks reinventing it or empty-patch reuse!
            dup_diag = {
                "author": "a",
                "observation": "o",
                "hypothesis": "h",
                "falsifier": "f",
                "target": "vllm_ascend/ops/moe.py",
                "method": "acl-pack",
                "missing": "",
            }
            with self.assertRaisesRegex(ValueError, "已有相同候选"):
                catalog.review(
                    self.seed_engine,
                    dup_diag,
                    {"flag": "qwen35_moe_acl_dup", "action": "new", "review": "x"},
                    "decode",
                )
            with self.assertRaisesRegex(ValueError, "尚未合入基线"):
                catalog.review(
                    self.seed_engine,
                    dup_diag,
                    {"flag": "qwen35_moe_acl", "action": "reuse", "review": "x"},
                    "decode",
                )

            # Shared experience notes & explore frontier
            hub.add_note(
                "dead-1",
                kind="dead_end",
                phase="decode",
                target="ops/moe.py",
                title="FP16 intermediate overflows",
                body="Keep accumulation in FP32.",
                author={"node_id": "srv-a", "agent_id": "a1"},
                hub_root=self.hub_root,
            )
            hub.add_note(
                "ins-1",
                kind="bottleneck",
                phase="decode",
                target="ops/gdn.py",
                title="AllReduce wait skew",
                body="Rank 1 waits 1.2ms on GDN unpack.",
                author={"node_id": "srv-b", "agent_id": "b1"},
                hub_root=self.hub_root,
            )
            front = hub.explore(hub_root=self.hub_root, skill_dir=self.root, phase="decode")
            self.assertEqual(len(front["dead_ends"]), 1)
            self.assertEqual(len(front["insights_and_bottlenecks"]), 1)
            self.assertEqual(len(front["registered"]["local"]), 1)
            self.assertEqual(len(front["registered"]["rejected"]), 1)
