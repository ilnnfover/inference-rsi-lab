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
import report as report_mod
from evidence import candidate, save, schedule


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


class OpportunitiesAndReports(unittest.TestCase):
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
                "agent_id": "profiler-1",
                "host_vllm": str(self.host_repo),
                "va_base": str(self.va_base),
                "runtime_python": "/usr/bin/python3",
                "runtime_env": str(self.root / "env.sh"),
                "runs_dir": str(self.runs),
                "workspaces_dir": str(self.workspaces),
                "locks_dir": str(self.locks),
                "hardware_tag": "Ascend910B2",
                "npu_slots": ["0,1", "2,3"],
            },
            config_path=self.root / "node.local.json",
        )

        # Create a realistic local profiling run directory for evidence extraction
        self.prof_run = self.runs / "s1-kv1024"
        self.prof_run.mkdir()
        save(
            self.prof_run / "plan.json",
            {
                "mode": "live",
                "phase": "decode",
                "batch": 1,
                "input_len": 32,
                "output_len": 2,
                "decode_steps": 1,
                "primary": "tpot_s",
                "rounds": 3,
                "blocks": 5,
                "noise_floor": 0.01,
                "environment": {"commit": self.base_commit, "host_commit": self.host_commit},
            },
        )
        save(
            self.prof_run / "profile.json",
            {
                "backend": "msprof-mcp",
                "ranks": {
                    "0": {"top": [{"op_type": "GroupedMatmul", "count": 400, "total_time": 90000, "ratio": 29.1}]},
                    "1": {"top": [{"op_type": "GroupedMatmul", "count": 400, "total_time": 91000, "ratio": 29.4}]},
                },
            },
        )
        save(
            self.prof_run / "alignment.json",
            {
                "status": "anchored",
                "matched_steps": 32,
                "groups": [{"samples": 32, "kv_range": [1024, 1060], "p50_us": 26680.0, "p95_us": 27760.0, "worst_us": 29000.0}],
            },
        )

    def test_workload_phase_checked_before_claim(self):
        with patch.object(hub, "HUB", self.hub_root):
            for declared, actual in [("decode", "prefill"), ("prefill", "decode")]:
                with self.assertRaisesRegex(ValueError, f"{declared}.*{actual}"):
                    hub.create_task("bad", title="bad", phase=declared, workload={"phase": actual})
            meta = {
                "title": "op",
                "target": "ops/gdn.py",
                "observation": "a",
                "hypothesis": "b",
                "falsifier": "c",
            }
            with self.assertRaisesRegex(ValueError, "decode.*prefill"):
                hub.create_opportunity("bad", phase="both", run_dir=self.prof_run,
                                       workload={"phase": "prefill"}, **meta)
            opp = hub.create_opportunity("old", phase="both", run_dir=self.prof_run, **meta)
            self.assertEqual(opp["workload"]["phase"], "decode")
            path = self.hub_root / "opportunities/old.json"
            path.write_text(json.dumps(dict(opp, phase="prefill")))
            with self.assertRaisesRegex(ValueError, "prefill.*decode"):
                hub.claim_opportunity("old")
            for folder in ("tasks", "claims", "locks"):
                self.assertEqual(list((self.hub_root / folder).iterdir()), [])

    def test_pr1_opportunity_pool_batch_publish_filter_claim_and_dismiss(self):
        with patch.object(catalog, "REGISTRY", self.registry):
            # Batch publish multiple opportunities from one Profiling Agent analysis
            batch = [
                {
                    "opportunity_id": "opp-moe-epi",
                    "title": "Fuse MoE shared expert epilogue",
                    "phase": "decode",
                    "target": "ops/moe.py",
                    "method": "fuse-moe-epilogue",
                    "priority": "high",
                    "ops": ["GroupedMatmul", "Mul"],
                    "observation": "rank0/1 p50 step shows 3 unmerged epilogue launches",
                    "hypothesis": "Fusing gate+mul cuts launch latency",
                    "falsifier": "TPOT gain <= noise band",
                    "expected_impact": "2-4% TPOT drop",
                    "recommended_mode": "competitive",
                    "tags": ["moe", "decode"],
                },
                {
                    "opportunity_id": "opp-gdn-pack",
                    "title": "Vectorize GDN unpack",
                    "phase": "decode",
                    "target": "ops/gdn.py",
                    "method": "vec-gdn-unpack",
                    "priority": "medium",
                    "ops": ["Cast", "Transpose"],
                    "observation": "rank0/1 unpack issues small fragmented copies",
                    "hypothesis": "Single packed copy lowers free gaps",
                    "falsifier": "No TPOT reduction",
                    "recommended_mode": "solo",
                },
                {
                    "opportunity_id": "opp-false-pos",
                    "title": "Suspicious prefill cast",
                    "phase": "prefill",
                    "target": "ops/gdn.py",
                    "observation": "Small cast count in summary",
                    "hypothesis": "Eliminate cast",
                    "falsifier": "Not on critical path",
                    "priority": "low",
                },
            ]
            # The last entry must not silently inherit the shared Decode plan.
            with self.assertRaisesRegex(ValueError, "prefill.*decode"):
                hub.publish_opportunities_batch(batch, run_dir=self.prof_run, hub_root=self.hub_root)
            self.assertEqual(hub.list_opportunities(self.hub_root), [])
            prefill = self.runs / "prefill"
            prefill.mkdir()
            save(prefill / "plan.json", {"phase": "prefill", "batch": 8, "input_len": 2048})
            batch[-1]["run_dir"] = prefill
            created = hub.publish_opportunities_batch(
                batch,
                run_dir=self.prof_run,
                author={"node_id": "srv-a", "agent_id": "profiler-1"},
                hub_root=self.hub_root,
            )
            self.assertEqual(len(created), 3)
            # Evidence hashes and step summary were automatically extracted from prof_run
            self.assertEqual(created[0]["evidence"]["step_summary"]["kv_range"], [1024, 1060])
            self.assertIn("profile_sha256", created[0]["evidence"])

            # Invalid batch entry rolls back completely (no partial files left behind)
            with self.assertRaisesRegex(ValueError, "缺少必填字段"):
                hub.publish_opportunities_batch(
                    [
                        {
                            "opportunity_id": "opp-tmp-ok",
                            "title": "OK",
                            "phase": "decode",
                            "target": "ops/gdn.py",
                            "observation": "obs",
                            "hypothesis": "hyp",
                            "falsifier": "fal",
                        },
                        {
                            "opportunity_id": "opp-tmp-bad",
                            "title": "Missing falsifier",
                            "phase": "decode",
                            "target": "ops/gdn.py",
                            "observation": "obs",
                            "hypothesis": "hyp",
                            "falsifier": "",
                        },
                    ],
                    hub_root=self.hub_root,
                )
            self.assertFalse((self.hub_root / "opportunities/opp-tmp-ok.json").exists())

            # List & filter by priority / op / phase; board & explore surface pool
            all_open = hub.list_opportunities(self.hub_root, status="open")
            self.assertEqual([o["opportunity_id"] for o in all_open], ["opp-moe-epi", "opp-gdn-pack", "opp-false-pos"])
            gmm_only = hub.list_opportunities(self.hub_root, op="GroupedMatmul")
            self.assertEqual([o["opportunity_id"] for o in gmm_only], ["opp-moe-epi"])
            b = hub.board(self.hub_root)
            self.assertEqual(b["summary"]["opportunities_open"], 3)
            exp = hub.explore(self.hub_root, skill_dir=self.root, phase="decode")
            self.assertEqual(len(exp["opportunities"]), 2)
            self.assertIn("POOL", [a["mode"] for a in exp["suggested_next_actions"]])

            # Competitive opportunity: Agent 1 claims -> creates competitive task; Agent 2 joins same task!
            c1 = hub.claim_opportunity(
                "opp-moe-epi",
                approach="triton-fusion",
                author={"node_id": "srv-a", "agent_id": "coder-a"},
                hub_root=self.hub_root,
            )
            self.assertEqual(c1["task"]["mode"], "competitive")
            self.assertEqual(c1["task"]["opportunity_id"], "opp-moe-epi")
            self.assertEqual(c1["opportunity"]["status"], "claimed")
            c2 = hub.claim_opportunity(
                "opp-moe-epi",
                approach="acl-custom",
                author={"node_id": "srv-b", "agent_id": "coder-b"},
                hub_root=self.hub_root,
            )
            self.assertEqual(c2["task"]["task_id"], c1["task"]["task_id"])
            self.assertEqual(len(hub.list_claims(c1["task"]["task_id"], self.hub_root, active_only=True)), 2)

            # Solo opportunity: Agent 1 claims -> Agent 2 blocked!
            s1 = hub.claim_opportunity(
                "opp-gdn-pack",
                author={"node_id": "srv-a", "agent_id": "coder-a"},
                hub_root=self.hub_root,
            )
            self.assertTrue((self.hub_root / f"locks/{s1['task']['task_id']}.json").is_file())
            with self.assertRaisesRegex(ValueError, "锁已被"):
                hub.claim_opportunity(
                    "opp-gdn-pack",
                    author={"node_id": "srv-b", "agent_id": "coder-b"},
                    hub_root=self.hub_root,
                )

            # Dismiss opportunity with --dead-end records a shared dead_end note and blocks claim
            dis = hub.dismiss_opportunity(
                "opp-false-pos",
                reason="Not on critical path (0.04% of step time)",
                record_dead_end=True,
                hub_root=self.hub_root,
            )
            self.assertEqual(dis["opportunity"]["status"], "dismissed")
            self.assertEqual(dis["note"]["kind"], "dead_end")
            with self.assertRaisesRegex(ValueError, "已结束"):
                hub.claim_opportunity("opp-false-pos", author={"node_id": "srv-a", "agent_id": "a"}, hub_root=self.hub_root)

    def test_pr1_atomic_opportunity_claim_over_git_remote(self):
        remote = self.root / "opp-remote.git"
        subprocess.run(["git", "init", "-q", "--bare", "-b", "main", str(remote)], check=True)
        srv_a = self.root / "opp-a"
        srv_b = self.root / "opp-b"
        _init_git_repo(srv_a, {"README.md": "init\n"})
        with patch.object(catalog, "REGISTRY", self.registry):
            hub.create_opportunity(
                "opp-git-1",
                title="Atomic Opp",
                phase="decode",
                target="ops/gdn.py",
                observation="obs",
                hypothesis="hyp",
                falsifier="fal",
                hub_root=srv_a / "hub",
            )
        subprocess.run(["git", "-C", srv_a, "add", "."], check=True)
        subprocess.run(
            ["git", "-C", srv_a, "-c", "user.name=A", "-c", "user.email=a@x", "commit", "-qm", "add opp"],
            check=True,
        )
        subprocess.run(["git", "-C", srv_a, "remote", "add", "origin", str(remote)], check=True)
        subprocess.run(["git", "-C", srv_a, "push", "-q", "-u", "origin", "main"], check=True)
        subprocess.run(["git", "clone", "-q", str(remote), str(srv_b)], check=True)
        for repo, name in ((srv_a, "A"), (srv_b, "B")):
            subprocess.run(["git", "-C", repo, "config", "user.name", name], check=True)
            subprocess.run(["git", "-C", repo, "config", "user.email", f"{name}@x"], check=True)

        with patch.object(catalog, "REGISTRY", self.registry):
            res = hub.atomic_claim_opportunity_git(
                srv_a,
                "opp-git-1",
                author={"node_id": "srv-a", "agent_id": "coder-a"},
                hub_root=srv_a / "hub",
            )
            self.assertTrue(res["atomic_pushed"])
            with self.assertRaisesRegex(RuntimeError, "本地分支落后"):
                hub.atomic_claim_opportunity_git(
                    srv_b,
                    "opp-git-1",
                    author={"node_id": "srv-b", "agent_id": "coder-b"},
                    hub_root=srv_b / "hub",
                )

    def test_pr2_research_report_auto_generate_refresh_verify_and_tamper_detection(self):
        with (
            patch.object(catalog, "REGISTRY", self.registry),
            patch.object(lab, "NODE_CFG", self.node_cfg),
            patch.object(lab, "RUNS", self.runs),
            patch.object(lab, "HOST", self.host_repo),
            patch.object(lab, "ENGINE", self.seed_engine),
            patch.object(hub, "HUB", self.hub_root),
        ):
            pin = catalog.read("baseline")
            # Seed Opportunity -> Claim -> Task -> Dead-End Note -> Verified Run -> Submit
            hub.create_opportunity(
                "opp-rep-1",
                title="Fuse MoE Epilogue",
                phase="decode",
                target="ops/moe.py",
                method="fuse-moe-epi",
                priority="high",
                ops=["GroupedMatmul", "Mul"],
                observation="rank0/1 p50 step shows 3 epilogue kernels",
                hypothesis="Single fused kernel lowers TPOT",
                falsifier="No TPOT gain beyond noise",
                expected_impact="3% TPOT gain",
                run_dir=self.prof_run,
                hub_root=self.hub_root,
            )
            claimed = hub.claim_opportunity(
                "opp-rep-1",
                author={"node_id": "srv-a", "agent_id": "coder-1"},
                hub_root=self.hub_root,
            )
            tid = claimed["task"]["task_id"]
            hub.add_note(
                "dead-fp16-moe",
                kind="dead_end",
                phase="decode",
                target="ops/moe.py",
                task_id=tid,
                title="FP16 gate accumulation overflows",
                body="Keep accumulation in FP32 to avoid token divergence.",
                author={"node_id": "srv-b", "agent_id": "coder-2"},
                hub_root=self.hub_root,
            )

            ws = node.prepare_workspace("rep-ws", pin, cfg=self.node_cfg, seed_repo=self.seed_engine)
            run = self.runs / "s1-rep01"
            run.mkdir()
            plan = dict(
                claimed["task"]["workload"],
                mode="live",
                profile_rounds=1,
                devices="0,1",
                environment={"commit": self.base_commit, "host_commit": self.host_commit},
            )
            diag = {
                "author": "msAgent/Profiler",
                "observation": "rank0/1 p50 step shows 3 epilogue kernels",
                "hypothesis": "Single fused kernel lowers TPOT",
                "falsifier": "No TPOT gain beyond noise",
                "target": "vllm_ascend/ops/moe.py",
                "method": "fuse-moe-epi",
                "missing": "",
            }
            change = {
                "flag": "qwen35_moe_epi_rep",
                "action": "new",
                "review": "No overlapping upstream implementation for this fused path",
                "change": "Fuse gate+mul in FP32 with BF16 cast at output",
                "test": "pytest tests/test_moe.py PASS, max_abs_err=4e-4",
                "numerical_passed": True,
            }
            review = catalog.review(ws, diag, change, "decode")
            save(run / "plan.json", plan)
            save(run / "diagnosis.json", diag)
            save(run / "change.json", change)
            save(run / "review.json", review)
            # Copy profile & alignment into run so report embeds real profile context
            (run / "profile.json").write_text((self.prof_run / "profile.json").read_text())
            (run / "alignment.json").write_text((self.prof_run / "alignment.json").read_text())

            cfg_file = ws / "vllm_ascend/ascend_config.py"
            cfg_file.write_text(cfg_file.read_text() + "    qwen35_moe_epi_rep: bool = False\n")
            (ws / "vllm_ascend/ops/moe.py").write_text("def moe_step():\n    return 88\n")
            patch_bytes = subprocess.check_output(["git", "-C", ws, "diff", "--binary", "HEAD"])
            (run / "candidate.patch").write_bytes(patch_bytes)
            save(
                run / "arms.json",
                {
                    "reference": catalog.switches(),
                    "B0": catalog.switches("qwen35_moe_epi_rep", False),
                    "B1": catalog.switches("qwen35_moe_epi_rep", True),
                },
            )
            for label in schedule(plan["blocks"]):
                _write_arm(run / f"{label}.jsonl", tpot=0.90 if candidate(label) else 1.0, n=plan["rounds"])
            lab.finish(run, plan)

            # Submit with explicit failed attempts, design notes, takeaways, and limitations
            sub = lab.submit_run(
                "s1-rep01",
                task_id=tid,
                submission_id="sub-rep-1",
                approach="fp32-acc-fused",
                agent="coder-1",
                engine=ws,
                failed_attempts=[
                    "FP16 累加融合 -> 误差 1.5e-2 导致第 2 轮 token 分歧",
                    {"attempt": "跨层批量打包", "why_failed": "破坏 FULL_AND_PIECEWISE 图捕获", "evidence": "runs/s1-fail"},
                ],
                design_notes="Guard restricts fusion to BF16 TP2; falls back to eager path otherwise.",
                takeaways="Always keep epilogue reduction in FP32 on Ascend 910B2.",
                limitations="Only validated on batch=1..32 in-process decode.",
                hub_root=self.hub_root,
            )
            sub_dir = self.hub_root / "submissions/sub-rep-1"
            self.assertTrue((sub_dir / "report.json").is_file())
            self.assertTrue((sub_dir / "REPORT.md").is_file())

            # Self-contained Markdown covers all 4 pillars for other agents
            md = (sub_dir / "REPORT.md").read_text()
            self.assertIn("1. 为什么优化", md)
            self.assertIn("opp-rep-1", md)
            self.assertIn("GroupedMatmul", md)
            self.assertIn("2. 如何实现", md)
            self.assertIn("qwen35_moe_epi_rep", md)
            self.assertIn("vllm_ascend/ops/moe.py", md)
            self.assertIn("3. 失败过什么", md)
            self.assertIn("FP16 累加融合", md)
            self.assertIn("dead-fp16-moe", md)
            self.assertIn("4. 实验结果", md)
            self.assertIn("review_signal", md)
            self.assertIn("Always keep epilogue reduction in FP32", md)

            # Cryptographic audit passes
            v_ok = report_mod.verify_report("sub-rep-1", hub_root=self.hub_root)
            self.assertTrue(v_ok["valid"])
            self.assertEqual(v_ok["failed_attempts_recorded"], 2)

            # Independent verification + L4 attribution AUTOMATICALLY refresh report.json & REPORT.md!
            ev = {
                "files": {
                    "candidate.patch": sub["patch_sha256"],
                    "manifest.json": "a" * 64,
                    "result.json": "b" * 64,
                },
                "arm_jsonl": {"R0.jsonl": "c" * 64},
            }
            verification = hub.record_verification(
                sub,
                verify_id="indep-rep-1",
                run_id="s2-v-rep",
                verifier={"node_id": "srv-b", "agent_id": "verifier-2", "hardware_tag": "Ascend910B2"},
                plan=plan,
                result={"verdict": "review_signal", "primary": "tpot_s", "gains": {"tpot_s": 0.09},
                        "block_gains": [0.09] * 5, "sign_test_p": 0.03125, "mismatches": []},
                manifest_sha256="a" * 64,
                result_sha256="b" * 64,
                evidence_digests=ev,
                hub_root=self.hub_root,
            )
            def check_rejected():
                watched = [self.registry / "local.json", self.hub_root / f"tasks/{tid}.json",
                           self.hub_root / "opportunities/opp-rep-1.json"]
                before = [p.read_bytes() for p in watched]
                with self.assertRaisesRegex(ValueError, "晋升"):
                    hub.promote_submission("sub-rep-1", registry_dir=self.registry, hub_root=self.hub_root)
                self.assertEqual(before, [p.read_bytes() for p in watched])

            check_rejected()  # independent signal without L4
            for verdict in ("correctness_failed", "not_activated"):
                hub.attach_attribution("sub-rep-1", "s2-v-rep", verdict, "d" * 64,
                                       hub_root=self.hub_root, expected=verification)
                check_rejected()
                # Each negative case starts from the same unattested fixture.
                hub._write_atomic(self.hub_root / "verifications/sub-rep-1__indep-rep-1.json", verification)
            hub.attach_attribution("sub-rep-1", "s2-v-rep", "verified_faster", "d" * 64,
                                   hub_root=self.hub_root, expected=verification)
            md_after = (sub_dir / "REPORT.md").read_text()
            self.assertIn("indep-rep-1", md_after)
            self.assertIn("verified_faster", md_after)
            self.assertTrue(report_mod.verify_report("sub-rep-1", hub_root=self.hub_root)["valid"])

            # Tampering REPORT.md or report.json is immediately caught by verify_report()!
            (sub_dir / "REPORT.md").write_text(md_after + "\nFake +50% speedup!\n")
            with self.assertRaisesRegex(ValueError, "REPORT.md 与 report.json 不一致"):
                report_mod.verify_report("sub-rep-1", hub_root=self.hub_root)
            (sub_dir / "REPORT.md").write_text(md_after)

            r_orig = (sub_dir / "report.json").read_text()
            r_bad = json.loads(r_orig)
            r_bad["what_failed"]["author_attempts"] = []
            (sub_dir / "report.json").write_text(json.dumps(r_bad))
            with self.assertRaisesRegex(ValueError, "绑定签名校验失败"):
                report_mod.verify_report("sub-rep-1", hub_root=self.hub_root)
            (sub_dir / "report.json").write_text(r_orig)

            # An independent success cannot cancel a separate numerical failure.
            good = hub.list_verifications(submission_id="sub-rep-1", hub_root=self.hub_root)[0]
            bad = dict(good, verify_id="bad", attribution_verdict="correctness_failed")
            bad["binding_sha256"] = hub.verification_binding_sha256(bad)
            bad["attribution_binding_sha256"] = hub.attribution_binding_sha256(bad)
            with patch.object(hub, "list_verifications", return_value=[good, bad]):
                check_rejected()

            # Promoting the winning submission automatically marks linked opportunity completed!
            hub.promote_submission("sub-rep-1", registry_dir=self.registry, hub_root=self.hub_root, require_l4=True)
            self.assertEqual(hub.get_opportunity("opp-rep-1", self.hub_root)["status"], "completed")

            # Report list & explore index the report cleanly
            listed = report_mod.list_reports(self.hub_root, phase="decode", verdict="review_signal")
            self.assertEqual(len(listed), 1)
            self.assertEqual(listed[0]["opportunity_id"], "opp-rep-1")
            exp = hub.explore(self.hub_root, skill_dir=self.root, phase="decode")
            self.assertEqual(len(exp["research_reports"]), 1)
