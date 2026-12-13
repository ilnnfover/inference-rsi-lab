import json
import os
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import analyst
import catalog
import evidence_store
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


class CapabilitiesAndEvidence(unittest.TestCase):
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
                "agent_id": "coder-a",
                "model_provider": "openai",
                "model_name": "gpt-5.4",
                "agent_harness": "codex",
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

        # Build a realistic profiling run with rank0/rank1 CSVs, anchors, medium kernel_details.csv, and large trace_view.json
        self.prof_run = self.runs / "s1-prof01"
        raw = self.prof_run / "raw"
        anchor_step = {
            "1": {
                "logical_step": "step-hash-1",
                "phase": "decode",
                "batch": 1,
                "tokens": 1,
                "graph": "FULL_AND_PIECEWISE",
                "request_hash": "step-hash-1",
                "cohort_hash": "cohort-1",
                "kv_lengths": [32],
                "prompt_lengths": [32],
                "spec_tokens": 0,
            }
        }
        for r in (0, 1):
            rdir = raw / f"worker_rank{r}" / "ASCEND_PROFILER_OUTPUT"
            rdir.mkdir(parents=True)
            shutil.copy(lab.EXAMPLE / f"rank{r}/op_statistic.csv", rdir / "op_statistic.csv")
            (rdir / "step_trace_time.csv").write_text(
                "Step,Stage,Computing,Communication(Not Overlapped),Free\n1,26680,21000,3200,2480\n"
            )
            save(raw / f"anchors-{r}.json", anchor_step)
            # >64KB repetitive CSV -> will gzip compress nicely under 1MB!
            (rdir / "kernel_details.csv").write_text("Name,Duration(us)\n" + ("GroupedMatmul,120.5\n" * 4500))
            # Oversized incompressible trace -> exceeds max_inline_kb=128 even after gzip
            (rdir / "trace_view.json").write_bytes(os.urandom(200_000))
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
        lab.handoff(self.prof_run, raw, True)

    def test_cross_server_evidence_bundle_export_unpack_reanalyze_and_tamper(self):
        bundle = evidence_store.export_bundle(
            self.prof_run,
            evidence_id="ev-s1-prof01",
            max_inline_kb=128,
            artifact_base_url="https://artifacts.example.org/rsi/ev-s1-prof01",
            author=node.identity(self.node_cfg),
            hub_root=self.hub_root,
        )
        # Small tables stored raw, medium kernel_details.csv gzipped, oversized trace_view.json stored as SHA256 pointer
        self.assertIn("raw/rank0/op_statistic.csv", bundle["files"])
        self.assertIn("raw/rank1/op_statistic.csv", bundle["files"])
        self.assertTrue(bundle["files"]["raw/rank0/kernel_details.csv"]["compressed"])
        self.assertIn("raw/rank0/trace_view.json", bundle["large_artifacts"])
        self.assertEqual(
            bundle["large_artifacts"]["raw/rank0/trace_view.json"]["uri"],
            "https://artifacts.example.org/rsi/ev-s1-prof01/raw/rank0/trace_view.json",
        )

        # Verify & unpack on Server B, then directly re-run lab.handoff() on unpacked raw dir!
        unpacked_dir = self.root / "server-b-unpacked"
        info = evidence_store.unpack_bundle("ev-s1-prof01", unpacked_dir, hub_root=self.hub_root)
        self.assertIn("raw/rank0/kernel_details.csv", info["restored_files"])
        self.assertTrue((unpacked_dir / "raw/rank0/kernel_details.csv").read_text().startswith("Name,Duration(us)"))
        reanalysis = self.runs / "s2-reanalyze"
        reanalysis.mkdir()
        lab.handoff(reanalysis, unpacked_dir / "raw", True)
        self.assertEqual(lab.read(reanalysis / "profile.json")["ranks"]["0"]["top"][0]["op_type"], "GroupedMatmul")

        # External large trace verification works and rejects tampered bytes
        orig_trace = self.prof_run / "raw/worker_rank0/ASCEND_PROFILER_OUTPUT/trace_view.json"
        self.assertTrue(
            evidence_store.verify_external_artifact(
                "ev-s1-prof01", "raw/rank0/trace_view.json", orig_trace, hub_root=self.hub_root
            )["valid"]
        )
        bad_trace = self.root / "bad_trace.json"
        bad_trace.write_bytes(b"corrupted")
        with self.assertRaisesRegex(ValueError, "SHA256 不匹配"):
            evidence_store.verify_external_artifact(
                "ev-s1-prof01", "raw/rank0/trace_view.json", bad_trace, hub_root=self.hub_root
            )

        # Tampering an inlined .gz file inside hub/evidence/ is immediately caught
        gz_path = self.hub_root / "evidence/ev-s1-prof01/raw/rank0/kernel_details.csv.gz"
        orig_gz = gz_path.read_bytes()
        gz_path.write_bytes(orig_gz + b"x")
        with self.assertRaisesRegex(ValueError, "文件校验失败"):
            evidence_store.verify_bundle("ev-s1-prof01", hub_root=self.hub_root)
        gz_path.write_bytes(orig_gz)

    def test_msagent_multi_opportunity_discovery_to_pool_and_4stage_capability_profiles(self):
        with (
            patch.object(catalog, "REGISTRY", self.registry),
            patch.object(lab, "NODE_CFG", self.node_cfg),
            patch.object(lab, "RUNS", self.runs),
            patch.object(lab, "HOST", self.host_repo),
            patch.object(lab, "ENGINE", self.seed_engine),
            patch.object(hub, "HUB", self.hub_root),
        ):
            pin = catalog.read("baseline")
            # 1. Model 1 (deepseek-v4.1-flash via msagent) discovers 2 opportunities automatically
            ms_ident = node.identity(
                self.node_cfg,
                agent="msagent-profiler",
                model_provider="deepseek",
                model_name="deepseek-v4.1-flash",
                agent_harness="msagent",
            )
            ms_reply = {
                "author": "msAgent/Profiler",
                "summary": "Found 2 independent decode bottlenecks",
                "opportunities": [
                    {
                        "opportunity_id": "s1-prof01-moe",
                        "title": "Fuse MoE epilogue",
                        "priority": "high",
                        "phase": "decode",
                        "target": "vllm_ascend/ops/moe.py",
                        "method": "fuse-moe-epi",
                        "ops": ["GroupedMatmul", "Mul"],
                        "observation": "rank0/1 p50 step shows unmerged epilogue",
                        "hypothesis": "Fusing reduces launch overhead",
                        "falsifier": "TPOT gain <= noise",
                        "expected_impact": "3% TPOT drop",
                        "recommended_mode": "solo",
                        "tags": ["moe"],
                    },
                    {
                        "opportunity_id": "s1-prof01-gdn",
                        "title": "GDN unpack tweak",
                        "priority": "low",
                        "phase": "decode",
                        "target": "ops/gdn.py",
                        "method": "tweak-gdn",
                        "ops": ["Cast"],
                        "observation": "Minor cast overhead",
                        "hypothesis": "Avoid cast",
                        "falsifier": "Within noise",
                        "recommended_mode": "solo",
                    },
                ],
                "missing": "",
            }

            def fake_msagent(command, **kwargs):
                trace = Path(command[command.index("--trace-jsonl") + 1])
                events = [
                    {"type": "assistant_message", "content": json.dumps(ms_reply, ensure_ascii=False)},
                    {"type": "session_finished", "exit_code": 0},
                ]
                trace.write_text("".join(json.dumps(e, ensure_ascii=False) + "\n" for e in events))
                return SimpleNamespace(returncode=0)

            with (
                patch("analyst.binary", return_value="msagent"),
                patch("analyst.subprocess.run", side_effect=fake_msagent),
            ):
                disc = analyst.discover(
                    self.prof_run,
                    self.seed_engine,
                    max_opportunities=5,
                    publish=True,
                    hub_root=self.hub_root,
                    author=ms_ident,
                )
            self.assertEqual(disc["published"], ["s1-prof01-moe", "s1-prof01-gdn"])
            self.assertIsNotNone(disc.get("evidence_bundle"))
            opp_moe = hub.get_opportunity("s1-prof01-moe", self.hub_root)
            self.assertEqual(opp_moe["author"]["identity_key"], "deepseek/deepseek-v4.1-flash@msagent")
            self.assertEqual(opp_moe["evidence_bundle"]["evidence_id"], "s1-prof01")

            # Dismiss second opportunity -> counts as false positive for Model 1 discovery profile
            hub.dismiss_opportunity("s1-prof01-gdn", reason="Too small (<0.1%)", hub_root=self.hub_root)

            # 2. Model 2 (gemini-2.5-pro) designs solution & shares a dead_end note, then hands off to Model 3
            designer_ident = node.identity(
                self.node_cfg,
                agent="architect-1",
                model_provider="google",
                model_name="gemini-2.5-pro",
                agent_harness="antigravity",
            )
            claimed = hub.claim_opportunity("s1-prof01-moe", author=designer_ident, hub_root=self.hub_root)
            tid = claimed["task"]["task_id"]
            hub.add_note(
                "de-design-1",
                kind="dead_end",
                phase="decode",
                target="ops/moe.py",
                task_id=tid,
                title="FP16 accumulator fails",
                body="Use FP32 accumulator.",
                author=designer_ident,
                hub_root=self.hub_root,
            )

            # 3. Model 3 (gpt-5.4@codex) receives transferred claim and implements + verifies + submits
            coder_ident = node.identity(self.node_cfg)  # openai/gpt-5.4@codex
            hub.transfer_claim(
                tid,
                from_claim_id=claimed["claim"]["claim_id"],
                to_owner=coder_ident,
                note="Design ready, please implement",
                hub_root=self.hub_root,
            )
            ws = node.prepare_workspace("ws-cap", pin, cfg=self.node_cfg, seed_repo=self.seed_engine)
            run = self.runs / "s1-impl01"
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
                "observation": opp_moe["evidence"]["observation"],
                "hypothesis": opp_moe["hypothesis"],
                "falsifier": opp_moe["falsifier"],
                "target": "vllm_ascend/ops/moe.py",
                "method": "fuse-moe-epi",
                "missing": "",
            }
            change = {
                "flag": "qwen35_cap_moe",
                "action": "new",
                "review": "Checked upstream",
                "change": "Fuse epilogue with FP32 acc",
                "test": "pytest PASS",
                "numerical_passed": True,
            }
            save(run / "plan.json", plan)
            save(run / "diagnosis.json", diag)
            save(run / "change.json", change)
            save(run / "review.json", catalog.review(ws, diag, change, "decode"))
            cfg_file = ws / "vllm_ascend/ascend_config.py"
            cfg_file.write_text(cfg_file.read_text() + "    qwen35_cap_moe: bool = False\n")
            (ws / "vllm_ascend/ops/moe.py").write_text("def moe_step():\n    return 77\n")
            (run / "candidate.patch").write_bytes(subprocess.check_output(["git", "-C", ws, "diff", "--binary", "HEAD"]))
            save(
                run / "arms.json",
                {
                    "reference": catalog.switches(),
                    "B0": catalog.switches("qwen35_cap_moe", False),
                    "B1": catalog.switches("qwen35_cap_moe", True),
                },
            )
            for label in schedule(plan["blocks"]):
                _write_arm(run / f"{label}.jsonl", tpot=0.91 if candidate(label) else 1.0, n=plan["rounds"])
            lab.finish(run, plan)

            sub = lab.submit_run(
                "s1-impl01",
                task_id=tid,
                submission_id="sub-cap-1",
                approach="fp32-fused",
                engine=ws,
                failed_attempts=["FP16 accum -> token drift"],
                hub_root=self.hub_root,
            )
            # Contributors automatically separated across all 3 author stages!
            self.assertEqual(sub["contributors"]["opportunity_discovery"]["identity_key"], "deepseek/deepseek-v4.1-flash@msagent")
            self.assertEqual(sub["contributors"]["solution_design"]["identity_key"], "google/gemini-2.5-pro@antigravity")
            self.assertEqual(sub["contributors"]["code_implementation"]["identity_key"], "openai/gpt-5.4@codex")

            # 4. Model 4 (claude-opus-4@claude-code) performs independent Code Review + Independent Verification + L4 Attest
            reviewer_ident = node.identity(
                dict(self.node_cfg, node_id="srv-b"),
                agent="reviewer-b",
                model_provider="anthropic",
                model_name="claude-opus-4",
                agent_harness="claude-code",
            )
            hub.add_review(
                "sub-cap-1",
                review_id="rev-1",
                verdict="approve",
                summary="Guards cover BF16 TP2 and fallback path is intact",
                findings=["Consider adding non-contiguous shape unit test"],
                correctness_risk="low",
                guard_check="pass",
                reviewer=reviewer_ident,
                hub_root=self.hub_root,
            )
            ev = {
                "files": {"candidate.patch": sub["patch_sha256"], "manifest.json": "a" * 64, "result.json": "b" * 64},
                "arm_jsonl": {"R0.jsonl": "c" * 64},
            }
            hub.record_verification(
                sub,
                verify_id="ver-cap-1",
                run_id="s2-ver-cap",
                verifier=reviewer_ident,
                plan=plan,
                result={"verdict": "review_signal", "primary": "tpot_s", "gains": {"tpot_s": 0.09}, "sign_test_p": 0.03125, "mismatches": []},
                manifest_sha256="a" * 64,
                result_sha256="b" * 64,
                evidence_digests=ev,
                hub_root=self.hub_root,
            )
            hub.attach_attribution("sub-cap-1", "s2-ver-cap", "verified_faster", "d" * 64, hub_root=self.hub_root)
            hub.promote_submission("sub-cap-1", registry_dir=self.registry, hub_root=self.hub_root, require_l4=True)

            # 5. Report full-field cryptographic integrity catches ANY tampered field!
            self.assertTrue(report_mod.verify_report("sub-cap-1", hub_root=self.hub_root)["valid"])
            rpath = self.hub_root / "submissions/sub-cap-1/report.json"
            orig_report = rpath.read_text()
            for field, bad_val in (
                ("acceptance_passed", True),
                ("approach", "forged-approach"),
                ("mode", "competitive"),
                ("submission_kind", "pre_verify_patch"),
            ):
                mut = json.loads(orig_report)
                mut[field] = bad_val
                rpath.write_text(json.dumps(mut))
                with self.subTest(tampered_field=field), self.assertRaisesRegex(ValueError, "绑定签名校验失败"):
                    report_mod.verify_report("sub-cap-1", hub_root=self.hub_root)
            # Tampering contributors identity is also caught!
            mut_c = json.loads(orig_report)
            mut_c["contributors"]["code_implementation"]["model_name"] = "forged-model"
            rpath.write_text(json.dumps(mut_c))
            with self.assertRaisesRegex(ValueError, "绑定签名校验失败"):
                report_mod.verify_report("sub-cap-1", hub_root=self.hub_root)
            # Tampering live code_reviews section is caught by live_binding_sha256!
            mut_l = json.loads(orig_report)
            mut_l["code_reviews"][0]["verdict"] = "request_changes"
            rpath.write_text(json.dumps(mut_l))
            with self.assertRaisesRegex(ValueError, "实时绑定签名校验失败"):
                report_mod.verify_report("sub-cap-1", hub_root=self.hub_root)
            rpath.write_text(orig_report)

            # 6. Agent Capability Profiles accurately attribute each of the 4 models to its stage!
            cap = hub.agent_capability_profiles(hub_root=self.hub_root)
            by_key = {p["identity_key"]: p for p in cap["profiles"]}
            self.assertEqual(
                set(by_key.keys()),
                {
                    "deepseek/deepseek-v4.1-flash@msagent",
                    "google/gemini-2.5-pro@antigravity",
                    "openai/gpt-5.4@codex",
                    "anthropic/claude-opus-4@claude-code",
                },
            )
            m1 = by_key["deepseek/deepseek-v4.1-flash@msagent"]["opportunity_discovery"]
            self.assertEqual((m1["published"], m1["completed"], m1["dismissed"]), (2, 1, 1))
            self.assertAlmostEqual(m1["conversion_rate"], 0.5)
            self.assertEqual(m1["with_evidence_bundle"], 2)

            m2 = by_key["google/gemini-2.5-pro@antigravity"]["solution_design"]
            self.assertEqual((m2["submitted"], m2["promoted"], m2["verified_faster"], m2["failed_attempts_documented"], m2["dead_ends_shared"]), (1, 1, 1, 1, 1))
            self.assertAlmostEqual(m2["median_primary_gain"], 0.09)

            m3 = by_key["openai/gpt-5.4@codex"]["code_implementation"]
            self.assertEqual((m3["submitted"], m3["token_exact_rate"], m3["off_path_parity_rate"]), (1, 1.0, 1.0))

            m4 = by_key["anthropic/claude-opus-4@claude-code"]["code_review_and_verification"]
            self.assertEqual((m4["independent_code_reviews"], m4["findings_raised"], m4["independent_verifications_run"], m4["l4_attestations_completed"]), (1, 1, 1, 1))
