import json
from pathlib import Path
from unittest.mock import patch

from rsi_lab.core import catalog
from rsi_lab import hub
import lab
from rsi_lab.core import node
from rsi_lab.core.evidence import candidate, digest, save, schedule
from tests.hub_fixture import write_arm
from tests.multiagent_fixture import MultiAgentFixture


class MultiAgentSystem(MultiAgentFixture):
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
            hub.claim_task("task-bind", author=node.identity(self.node_cfg))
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

            # Clean verified submission succeeds with full evidence_digests & cryptographic binding
            sub = lab.submit_run(
                "r-ver", task_id="task-bind", submission_id="sub-bound", engine=ws2, hub_root=self.hub_root
            )
            self.assertEqual(sub["submission_kind"], "verified_run")
            self.assertEqual(sub["dev_result"]["patch_sha256"], sub["patch_sha256"])
            self.assertIn("R0.jsonl", sub["evidence_digests"]["arm_jsonl"])
            self.assertEqual(sub["binding_sha256"], hub.submission_binding_sha256(sub))

            # Post-hoc tampering of submission.json dev_result verdict OR arm_jsonl digest is caught by load_submission()
            meta_path = self.hub_root / "submissions/sub-bound/submission.json"
            orig_meta = meta_path.read_text()
            tampered = json.loads(orig_meta)
            tampered["dev_result"]["verdict"] = "fake_faster"
            meta_path.write_text(json.dumps(tampered))
            with self.assertRaisesRegex(ValueError, "绑定签名校验失败"):
                hub.load_submission("sub-bound", self.hub_root)
            tampered2 = json.loads(orig_meta)
            tampered2["evidence_digests"]["arm_jsonl"]["R0.jsonl"] = "0" * 64
            meta_path.write_text(json.dumps(tampered2))
            with self.assertRaisesRegex(ValueError, "绑定签名校验失败"):
                hub.load_submission("sub-bound", self.hub_root)
            meta_path.write_text(orig_meta)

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
                write_arm(run / f"{arm}.jsonl", tpot=0.88 if candidate(arm) else 1.0)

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
            self.assertEqual(len(observed_locks), len(schedule(5, "patch")))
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
            self.assertEqual(
                updated[0]["attribution_binding_sha256"],
                hub.attribution_binding_sha256(updated[0]),
            )
            # Forging attribution_verdict on disk without matching binding MUST FAIL validation!
            vfile = next((self.hub_root / "verifications").glob("sub-modec-1__*.json"))
            v_orig = vfile.read_text()
            v_forged = json.loads(v_orig)
            v_forged["attribution_verdict"] = "not_activated"
            vfile.write_text(json.dumps(v_forged))
            with self.assertRaisesRegex(ValueError, "L4 归因绑定校验失败"):
                hub.compare_task("task-modec", self.hub_root)
            vfile.write_text(v_orig)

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

            def fake_ev(sub_obj, manifest_sha, result_sha):
                return {
                    "files": {
                        "candidate.patch": sub_obj["patch_sha256"],
                        "manifest.json": manifest_sha,
                        "result.json": result_sha,
                    },
                    "arm_jsonl": {"R0.jsonl": "f" * 64},
                }

            # Verification with mismatched workload MUST BE REJECTED!
            with self.assertRaisesRegex(ValueError, "已锁定 Workload.*rounds"):
                hub.record_verification(
                    sub1,
                    verify_id="bad-wl-ver",
                    run_id="vb",
                    verifier={"node_id": "srv-b", "agent_id": "v-b", "hardware_tag": "Ascend910B2"},
                    plan=dict(ver_plan, rounds=7),
                    result={"verdict": "review_signal", "primary": "tpot_s", "gains": {"tpot_s": 0.04},
                            "block_gains": [0.04] * 5, "sign_test_p": 0.03125, "mismatches": []},
                    manifest_sha256="b" * 64,
                    result_sha256="d" * 64,
                    evidence_digests=fake_ev(sub1, "b" * 64, "d" * 64),
                    hub_root=self.hub_root,
                )

            # Valid independent verifications on locked workload
            hub.record_verification(
                sub1,
                verify_id="indep-1",
                run_id="v1",
                verifier={"node_id": "srv-b", "agent_id": "v-b", "hardware_tag": "Ascend910B2"},
                plan=ver_plan,
                result={"verdict": "review_signal", "primary": "tpot_s", "gains": {"tpot_s": 0.04},
                        "block_gains": [0.04] * 5, "sign_test_p": 0.03125, "mismatches": []},
                manifest_sha256="b" * 64,
                result_sha256="1" * 64,
                evidence_digests=fake_ev(sub1, "b" * 64, "1" * 64),
                hub_root=self.hub_root,
            )
            hub.record_verification(
                sub2,
                verify_id="indep-2",
                run_id="v2",
                verifier={"node_id": "srv-a", "agent_id": "v-a", "hardware_tag": "Ascend910B2"},
                plan=ver_plan,
                result={"verdict": "review_signal", "primary": "tpot_s", "gains": {"tpot_s": 0.11},
                        "block_gains": [0.11] * 5, "sign_test_p": 0.03125, "mismatches": []},
                manifest_sha256="c" * 64,
                result_sha256="2" * 64,
                evidence_digests=fake_ev(sub2, "c" * 64, "2" * 64),
                attribution_verdict="verified_faster",
                attribution_sha256="e" * 64,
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
                reject_others=True,
            )
            self.assertTrue(promo["promoted"]["patch_only"])
            self.assertEqual(promo["rejected_others"], ["sub-triton"])
            rows = catalog.audit(self.seed_engine, self.host_repo)
            self.assertEqual(next(r for r in rows if r["id"] == "sub-acl")["implemented"], "patch_only")
            winner = next(r for r in rows if r["id"] == "sub-acl")
            self.assertTrue(winner["runtime_verified"] and winner["performance_verified"])
            legacy = dict(promo["promoted"])
            del legacy["runtime_verified"], legacy["performance_verified"]
            (self.registry / "local.json").write_text(json.dumps([legacy]))
            old = catalog.audit(self.seed_engine, self.host_repo)[0]
            self.assertIsNone(old["runtime_verified"])
            self.assertIsNone(old["performance_verified"])
            self.assertNotIn("qwen35_moe_acl", catalog.switches()["additional_config"])
