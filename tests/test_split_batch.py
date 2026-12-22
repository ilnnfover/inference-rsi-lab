import contextlib
import io
import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import catalog
import lab
import split_batch as sb
import split_checks
from evidence import candidate, decode_originals, digest, save, schedule
from tests.gdn_decode_fixture import configure, profiles

FLAG = "qwen35_gdn_decode_preprocess"
OP = "gdn_decode_preprocess"


def measurement(run, *, mismatch=False, faster=False, with_capture=False):
    run.mkdir()
    plan = {
        "mode": "live",
        "phase": "decode",
        "batch": 1,
        "rounds": 3,
        "blocks": 2,
        "noise_floor": 0.01,
        "primary": "tpot_s",
        "input_len": 32,
        "output_len": 2,
        "decode_steps": 1,
        "engine": {"compilation_config": {"cudagraph_mode": "FULL_DECODE_ONLY"}},
        "environment": {"commit": "1" * 40, "host_commit": "2" * 40, "source": "/private-machine"},
        "node": {"agent_id": "private-agent"},
        "baseline": catalog.switches(),
        "order": schedule(2),
    }
    arms = {
        "reference": plan["baseline"],
        "B0": catalog.switches(FLAG),
        "B1": catalog.switches(FLAG, True),
    }
    if with_capture:
        configure(run, plan, arms)
    save(run / "plan.json", plan)
    save(
        run / "change.json",
        {"flag": FLAG, "action": "reuse", "numerical_passed": True, "test": "private-test"},
    )
    save(run / "review.json", {"flag": FLAG})
    (run / "candidate.patch").write_bytes(b"")
    save(run / "arms.json", arms)
    for arm in plan["order"]:
        failed = mismatch and candidate(arm)
        with (run / f"{arm}.jsonl").open("w") as stream:
            for i in range(3):
                row = {
                    "round": i,
                    "batch": 1,
                    "prompt_sha256": "private-prompt",
                    "output_tokens_per_s": 1,
                    "requests": [
                        {
                            "tokens": [1, int(failed)],
                            "ttft_s": 1,
                            "e2e_s": 1.8 if faster and candidate(arm) else 2,
                        }
                    ],
                }
                print(json.dumps(row), file=stream)
        if failed:
            break
    with contextlib.redirect_stdout(io.StringIO()):
        lab.finish(run, plan)


class SplitBatch(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.run = self.root / "private-run"
        self.repo = self.root / "repo"
        self.cfg = {"evidence_dir": str(self.repo)}
        self.enterContext(patch.object(sb, "CACHE", self.root / "cache"))
        self.enterContext(patch.dict(sb.CONFIG, operator_mapping={"gdn-decode-preprocess": OP}))
        self.repo.mkdir()
        sb.git(self.repo, "init", "-q", "-b", "main")
        sb.git(self.repo, "remote", "add", "origin", sb.URL)
        op = {
            "id": OP,
            "gate_env": "VLLM_HUST_GDN_DECODE_PREPROCESS=1",
            "evidence": f"ops/{OP}/evidence.json",
            "serving_status": "pending_outer_loop",
        }
        save(self.repo / "DELIVERY_INDEX.json", {"operators": [op]})
        (self.repo / op["evidence"]).parent.mkdir(parents=True)
        save(self.repo / op["evidence"], {"operator_name": OP})
        (self.repo / sb.HISTORY).mkdir(parents=True)
        save(self.repo / sb.HISTORY / "old.json", {"operator": OP, "verdict": "regression"})
        script = self.repo / "tools/operator_tools/experiment_index.py"
        script.parent.mkdir(parents=True)
        script.write_text('from pathlib import Path\nPath("INDEX.md").write_text("test index")\n')
        sb.CONFIG["index_script_sha256"] = digest(script)
        sb.git(self.repo, "add", ".")
        sb.git(
            self.repo, "-c", "user.name=Test", "-c", "user.email=test@example.org", "commit", "-qm", "test"
        )
        sb.git(self.repo, "update-ref", "refs/remotes/origin/main", "HEAD")
        self.commit = sb.git(self.repo, "rev-parse", "HEAD")

    def archive(self, action, **kwargs):
        return sb.archive(self.repo, self.commit, self.run, lab.validate_result, action, **kwargs)

    def test_no_access_to_profiler_does_not_block_evidence_commands(self):
        with (
            patch.dict(os.environ, MSPROF_PYTHON=""),
            patch.object(Path, "is_file", side_effect=PermissionError),
        ):
            python = sb.node.resolve_mcp_python(sb.node.DEFAULTS, self.root)
            self.assertEqual(python, self.root / ".msagent-venv/bin/python")

    def test_stale_public_base_stops_before_writing(self):
        with (
            patch.object(sb, "api", return_value={"sha": "changed"}) as api,
            self.assertRaisesRegex(ValueError, "已更新"),
        ):
            sb.publish(self.commit, "history.json", b"{}", "index", "abc")
        api.assert_called_once_with("commits/main")

    def test_read_only_lookup_and_filters(self):
        (self.repo / "DELIVERY_INDEX.json").write_text("invalid local edit")
        root, commit = sb.checkout(self.cfg)
        self.assertEqual(commit, self.commit)
        for key in ("gdn-decode-preprocess", OP, FLAG):
            data = sb.lookup(root, commit, key)
            self.assertEqual(data["operators"][0]["serving_status"], "pending_outer_loop")
            self.assertEqual(data["history"][0]["verdict"], "regression")
        self.assertFalse(sb.lookup(root, commit, phase="prefill")["operators"])
        self.assertFalse(sb.lookup(root, commit, target="other")["history"])
        self.assertFalse(sb.lookup(root, commit, query="other")["operators"])
        with self.assertRaisesRegex(ValueError, "干净"):
            sb.checkout(self.cfg, sync=True)
        with (
            patch.dict(sb.CONFIG, operator_mapping={"gdn-decode-preprocess": "wrong"}),
            self.assertRaisesRegex(ValueError, "门控"),
        ):
            sb.lookup(root, commit)
        sb.git(root, "remote", "set-url", "origin", "https://example.org/other")
        with self.assertRaisesRegex(ValueError, "origin"):
            sb.checkout(self.cfg)

    def test_offline_export_check_and_publish_guard(self):
        measurement(self.run)
        with patch.object(sb, "api", side_effect=AssertionError):
            info = self.archive("export")
            preview = Path(info["preview"])
            self.assertNotIn("private", preview.read_text())
            record = json.loads(preview.read_text())
            self.assertEqual(record["verdict"], "within_noise")
            self.assertIsNone(record["acceptance_passed"])
            self.assertNotIn("patch_sha256", record)
            self.assertEqual(record["schema"], "rsi-research/v2")
            self.assertEqual(record["environment"]["configured_graph"], "FULL_DECODE_ONLY")
            metrics = {m["name"]: m for m in record["measurement"]["metrics"]}
            self.assertEqual(metrics["tpot_s"]["gain"], 0)
            self.assertNotRegex(preview.read_text(), r"(?i)(ttft|tpot|throughput|latency|tokens/s|实测|吞吐|延迟).{0,60}\d")
            self.assertEqual(info, self.archive("check"))
            self.assertEqual(sb.git(self.repo, "status", "--porcelain"), "")
            with self.assertRaisesRegex(ValueError, "SHA256"):
                self.archive("pr", confirm="wrong")
            preview.write_text("edited")
            with self.assertRaisesRegex(ValueError, "预览"):
                self.archive("check")

    def test_operator_registration_requires_both_fingerprints(self):
        path = self.repo / f"ops/{OP}/evidence.json"
        path.write_text(json.dumps(dict(operator_name=OP, research_source={
            "patch_sha256": "a" * 64, "manifest_sha256": "b" * 64,
        })))
        sb.git(self.repo, "add", ".")
        sb.git(self.repo, "-c", "user.name=Test", "-c", "user.email=test@example.org", "commit", "-qm", "register")
        self.assertEqual(sb._registrations(self.repo, self.commit, "a" * 64, {"b" * 64}), [])
        self.assertEqual(sb._registrations(self.repo, "HEAD", "a" * 64, {"c" * 64}), [])
        self.assertEqual(sb._registrations(self.repo, "HEAD", "d" * 64, {"b" * 64}), [])
        row, = sb._registrations(self.repo, "HEAD", "a" * 64, {"b" * 64})
        self.assertEqual(row["operator"], OP)

    def test_lookup_linked_candidate_without_operator_registration(self):
        save(self.repo / sb.HISTORY / "linked.json", {
            "operator": None, "candidate": "qwen35_new", "workload": {"phase": "decode"},
            "host_pr": {"flag": "qwen35_new", "target": "ops/new.py", "head": "a" * 40},
        })
        sb.git(self.repo, "add", ".")
        sb.git(self.repo, "-c", "user.name=Test", "-c", "user.email=test@example.org", "commit", "-qm", "link")
        data = sb.lookup(self.repo, "HEAD", "qwen35_new", target="new.py", phase="decode")
        self.assertEqual(data["operators"], [])
        self.assertEqual(data["history"][0]["host_pr"]["head"], "a" * 40)

    def accept(self):
        results = {"repository_checks": {" ".join(cmd): "OK" for cmd in split_checks.CHECKS}}
        with patch.object(split_checks, "validate", return_value=results) as validate:
            info = self.archive("accept", venv=self.root / "venv")
        validate.assert_called_once()
        return info

    def test_repository_checks_are_isolated_and_do_not_claim_acceptance(self):
        measurement(self.run, mismatch=True)
        record = sb.research_record(self.run, lab.validate_result)
        venv = self.root / "venv"
        (venv / "bin").mkdir(parents=True)
        (venv / "bin/python").touch()
        cfg = venv / "pyvenv.cfg"
        cfg.write_text("include-system-site-packages = true")
        with self.assertRaisesRegex(ValueError, "虚拟环境"):
            split_checks.validate(self.repo, venv, record)
        cfg.write_text("include-system-site-packages = false")
        spec = self.repo / "docs/mod-acceptance/evidence.json"
        spec.parent.mkdir()
        save(spec, {"sources": {"standard_id": "test"}, "contract": {
            "datasets": [{"id": "a"}], "targets": {"cost": {}}
        }})
        source = self.repo / "src/vllm_ascend_split_batch/__init__.py"
        source.parent.mkdir(parents=True)
        source.touch()
        with patch.object(split_checks, "_command", side_effect=[str(source), "", ""] + ["OK"] * 4) as cmd:
            result = split_checks.validate(self.repo, venv, record)
            self.assertNotIn("PYTHONPATH", cmd.call_args.args[1])
            self.assertEqual(cmd.call_args.args[2:], (str(venv / "bin/pytest"), "-q", "-m", "not host_tree"))
        self.assertEqual(result["diagnostic"]["verdict"], "reject_tokens")
        self.assertEqual(result["operator_service"]["status"], "not_checked")
        self.assertEqual(result["mod"]["datasets"], ["a"])
        self.assertFalse(result["mod"]["execution_complete"])
        self.assertIsNone(result["mod"]["acceptance_passed"])

    def test_acceptance_binding_blocks_stale_and_failed_checks(self):
        measurement(self.run)
        info = self.archive("export")
        confirm = info["sha256"]
        with patch.object(sb, "api", side_effect=AssertionError):
            with self.assertRaisesRegex(ValueError, "evidence accept"):
                self.archive("pr", confirm=confirm)
            with self.assertRaisesRegex(ValueError, "登记指纹"):
                self.archive("accept", venv=self.root)
            sb.CONFIG["acceptance_suite_sha256"] = split_checks.suite_hash(self.repo, self.commit)
            accepted = self.accept()
            checks = Path(accepted["checks_path"])
            data = json.loads(checks.read_text())
            data["checks"]["repository_checks"]["ruff check ."] = "changed"
            checks.write_text(json.dumps(data))
            with self.assertRaisesRegex(ValueError, "evidence accept"):
                self.archive("pr", confirm=confirm)
            self.accept()
            with patch.object(sb, "render_index", return_value="changed index"):
                with self.assertRaisesRegex(ValueError, "evidence accept"):
                    self.archive("pr", confirm=confirm)
            with patch.object(split_checks, "validate", side_effect=ValueError("pytest failed")):
                with self.assertRaisesRegex(ValueError, "pytest failed"):
                    self.archive("accept", venv=self.root)
            with self.assertRaisesRegex(ValueError, "evidence accept"):
                self.archive("pr", confirm=confirm)
            self.accept()
            sb.git(self.repo, "-c", "user.name=T", "-c", "user.email=t@example.org",
                   "commit", "--allow-empty", "-qm", "new base")
            self.commit = sb.git(self.repo, "rev-parse", "HEAD")
            with self.assertRaisesRegex(ValueError, "evidence accept"):
                self.archive("pr", confirm=confirm)

    def test_service_preview_matches_candidate_and_never_applies(self):
        measurement(self.run)
        record = sb.research_record(self.run, lab.validate_result)
        record["environment"]["tp"] = 2
        run = self.root / "external"
        directory = run / OP
        directory.mkdir(parents=True)
        cfg = {"host_commits": record["host_commits"], "world_size": 2}
        save(directory / "config.json", cfg)
        save(directory / "summary.json", {})
        preview = {"action": "preview", "operator": OP, "workloads": {"sharegpt": {"status": "negative_speedup"}}}
        with patch.object(split_checks, "_command", return_value=json.dumps(preview)) as command:
            result = split_checks._service(self.repo, {}, run, record)
            self.assertEqual(result["workloads"]["sharegpt"], "negative_speedup")
            self.assertNotIn("--apply", command.call_args.args)
            for changes in ({"phase": "prefill"}, {"world_size": 1}, {"host_commits": {}}):
                (directory / "config.json").write_text(json.dumps(dict(cfg, **changes)))
                with self.assertRaisesRegex(ValueError, "与候选不一致"):
                    split_checks._service(self.repo, {}, run, record)
            record["provenance"]["patch_sha256"] = "b" * 64
            with self.assertRaisesRegex(ValueError, "宿主 PR"):
                split_checks._service(self.repo, {}, run, record)
            command.assert_called_once()

    def test_publish_only_index_and_preview_once(self):
        measurement(self.run, mismatch=True)
        sb.CONFIG["acceptance_suite_sha256"] = split_checks.suite_hash(self.repo, self.commit)
        info = self.accept()
        self.assertEqual(json.loads(Path(info["preview"]).read_text())["verdict"], "reject_tokens")
        replies = [
            {"sha": self.commit, "commit": {"tree": {"sha": "base"}}},
            {"sha": "tree"},
            [],
            {"sha": "head"},
            {},
            [],
            {
                "head": {"sha": "head"},
                "base": {"ref": "main"},
                "number": 42,
                "html_url": "url",
                "state": "open",
            },
        ]
        with patch.object(sb, "api", side_effect=replies) as api:
            published = self.archive("pr", confirm=info["sha256"])
            self.assertEqual(published["pr"]["number"], 42)
            self.assertEqual(published, self.archive("pr", confirm=info["sha256"]))
            self.assertEqual(api.call_count, 7)
            files = api.call_args_list[1].kwargs["tree"]
            self.assertEqual({f["path"] for f in files}, {"INDEX.md", info["path"]})
            self.assertNotIn("private", str(api.call_args_list))
            self.assertTrue(api.call_args_list[-1].kwargs["draft"])

    def test_binding_and_replay(self):
        measurement(self.run)
        with (
            patch.dict(sb.CONFIG, index_script_sha256="wrong"),
            self.assertRaisesRegex(ValueError, "索引工具"),
        ):
            self.archive("export")
        manifest = self.run / "manifest.json"
        data = json.loads(manifest.read_bytes())
        del data["AA0.jsonl"]
        manifest.write_text(json.dumps(data))
        with self.assertRaisesRegex(ValueError, "逐臂"):
            self.archive("export")
        (self.run / "candidate.patch").write_text("tampered")
        with self.assertRaisesRegex(ValueError, "变化"):
            self.archive("export")
        (self.run / "plan.json").write_text('{"mode":"replay"}')
        with self.assertRaisesRegex(ValueError, "实机"):
            self.archive("export")

    def test_rejects_unrelated_switch_even_with_rehashed_manifest(self):
        measurement(self.run)
        path = self.run / "arms.json"
        arms = json.loads(path.read_bytes())
        arms["B1"]["additional_config"]["unrelated"] = True
        path.write_text(json.dumps(arms))
        manifest = self.run / "manifest.json"
        binding = json.loads(manifest.read_bytes())
        binding["arms.json"] = digest(path)
        manifest.write_text(json.dumps(binding))
        with self.assertRaisesRegex(ValueError, "单个开关"):
            self.archive("export")

    def test_decode_summary_only_cannot_attest_or_export(self):
        measurement(self.run, faster=True)
        receipt = {"rank": 0, "flag": FLAG, "B0": "unfused", "B1": "fused"}
        ranks = {}
        for rank in ("0", "1"):
            path = self.run / f"rank{rank}.json"
            save(path, receipt)
            ranks[rank] = {
                "file": path.name,
                "sha256": digest(path),
                "shape": [1, 4096],
                "expected": 30,
                "B0": 0,
                "B1": 30,
                "fallback": 0,
                "duration_us": 3,
            }
        proof = {
            "flag": FLAG,
            "numerical_passed": True,
            "manifest_sha256": digest(self.run / "manifest.json"),
            "ranks": ranks,
        }
        save(self.run / "l4.json", proof)
        with self.assertRaises(ValueError):
            lab.attest(self.run, self.run / "l4.json")
        self.assertFalse((self.run / "attribution.json").exists())
        save(self.run / "attribution.json", {"verdict": "verified_faster", "evidence": proof})
        with self.assertRaises(ValueError):
            sb.research_record(self.run, lab.validate_result)

    def test_attribution_rechecked(self):
        measurement(self.run, faster=True, with_capture=True)
        profiles(self.run)
        sha = digest(self.run / "manifest.json")
        originals, reference = decode_originals(self.run, sha, FLAG)
        numerical = dict(
            reference,
            formal_mismatches=0,
            change_numerical_passed=True,
            B0_vs_R0=0,
            B1_vs_R0=0,
            B1_vs_B0=0,
        )
        ranks = {}
        for rank, original in enumerate(originals):
            path = self.run / f"private-{rank}"
            save(path, dict(original, numerical=numerical))
            self.assertEqual(original["summary"]["expected"], 30)
            ranks[str(rank)] = dict(original["summary"], file=path.name, sha256=digest(path))
        proof = {
            "flag": FLAG,
            "numerical_passed": True,
            "manifest_sha256": digest(self.run / "manifest.json"),
            "ranks": ranks,
        }
        save(self.run / "l4.json", proof)
        with contextlib.redirect_stdout(io.StringIO()):
            lab.attest(self.run, self.run / "l4.json")
        record = sb.research_record(self.run, lab.validate_result)
        self.assertEqual(record["verdict"], "verified_faster")
        self.assertNotIn("private", str(record))
        # A saved decision made with the old significance gate must not be upgraded.
        (self.run / "attribution.json").write_text(
            json.dumps({"evidence": proof, "verdict": "needs_retest"})
        )
        self.assertEqual(sb.research_record(self.run, lab.validate_result)["verdict"], "needs_retest")
        path.write_text("changed")
        with self.assertRaisesRegex(ValueError, "无效归因"):
            sb.research_record(self.run, lab.validate_result)
        ranks["1"] = ranks["0"]
        (self.run / "attribution.json").write_text(
            json.dumps({"evidence": proof, "verdict": "verified_faster"})
        )
        with self.assertRaisesRegex(ValueError, "独立"):
            sb.research_record(self.run, lab.validate_result)
