"""Exercise the actual stdin/JSON boundary with a fake executable. Never call an online model."""

import io
import json
import os
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import lab
from rsi_lab import hub
from rsi_lab.agent import coding, experience, history, progress
from rsi_lab.core import node
from rsi_lab.core.evidence import digest, evidence_files, save

DATA = Path(__file__).resolve().parent / "fixtures" / "hub"
SID = "gdn-prefill-v2-srv-a"

STUB = r"""#!/usr/bin/env python3
import json, os, sys, time
from pathlib import Path
args = sys.argv
assert args[1] == "exec" and args[-1] == "-"
assert "--ephemeral" in args and "--ignore-user-config" in args
assert args[args.index("-m")+1] == "gpt-6.3-astra" and 'model_reasoning_effort="max"' in args
assert args[args.index("--sandbox")+1] == "read-only"
schema = json.loads(Path(args[args.index("--output-schema")+1]).read_text())
design = "proposals" in schema["properties"]
assert set(schema["required"]) == ({"decisions", "answer", "proposals"} if design else {"decisions", "answer"})
assert not schema["additionalProperties"]
prompt = sys.stdin.read()
Path(os.environ["ECHO"]).write_text(json.dumps([prompt, args]))
action = os.environ.get("ACTION", "ignored")
if action == "timeout":
    time.sleep(10)
if action == "fail":
    sys.exit(1)
print("model: gpt-6.3-astra\nprovider: openai\nreasoning effort:", "low" if action=="wrong" else "max",
      file=sys.stderr)
items = json.loads(prompt.splitlines()[-1])
rows = [dict(source=r["source"], action=action, reason="gdn 条件", changed="M32" if action=="retried" else "")
        for r in items]
reply = dict(answer="private answer", decisions=rows)
if design:
    reply["proposals"] = [dict(target="ops/moe.py", method="new-gmm", ops=["GroupedMatmul"]),
                          dict(target="ops/attn.py", method="new-fia", ops=["FIA"])]
Path(args[args.index("-o")+1]).write_text(json.dumps(reply))
"""


class CodingTest(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.base = hub.ensure_layout(self.root / "hub")
        self.peer = hub.ensure_layout(self.root / "peer/hub")
        self.run = self.root / "runs" / "next"
        self.run.mkdir(parents=True)
        self.records = self.run.parent / ".coding/next"
        self.prompt = self.root / "task"
        self.prompt.write_text("private task")
        self.echo = self.root / "echo"
        stub = self.root / "codex"
        stub.write_text(STUB)
        stub.chmod(0o700)
        self.enterContext(patch.multiple(hub, ROOT=self.root, HUB=self.base))
        self.enterContext(patch.multiple(lab, RUNS=self.run.parent, SKILL=self.root))
        self.enterContext(patch.dict(lab.NODE_CFG, node_id="here", agent_id="a", hardware_tag="910B"))
        self.enterContext(
            patch.dict(
                os.environ,
                PATH=str(self.root) + os.pathsep + os.environ["PATH"],
                RSI_RUNS_DIR=str(self.run.parent),
                RSI_HISTORY_HUBS=str(self.peer),
                RSI_NODE_CONFIG=str(self.root / "node.local.json"),
                ECHO=str(self.echo),
                ACTION="ignored",
            )
        )
        self.devices = self.enterContext(patch.object(node, "acquire_devices"))
        self.sub = lab.read(DATA / "submissions" / SID / "submission.json")
        self.plan = dict(
            self.sub["workload"],
            node=node.identity(lab.NODE_CFG),
            mode="live",
            environment={"commit": self.sub["base_commit"], "host_commit": self.sub["host_commit"]},
        )
        save(self.run / "plan.json", self.plan)
        save(self.run / "profile.json", {})
        hub.add_note("prior", kind="dead_end", title="gdn", phase="prefill", body="old finding")

    def tearDown(self):
        self.devices.assert_not_called()

    def invoke(self, stage, *args):
        argv = ["agent", self.run.name, stage]
        if stage != "report":
            argv += ["--prompt", str(self.prompt)]
        with patch("sys.stdout", new_callable=io.StringIO) as out:
            lab._main(argv + list(args))
        return json.loads(out.getvalue())

    def test_two_phases_are_sent_and_reviewed_separately(self):
        before = evidence_files(self.run)
        preview = self.invoke("design", "--preview")
        self.assertFalse(self.echo.exists() or self.records.exists())
        self.assertEqual(preview["history_refs"], [{"source": "notes/prior", "excerpt": "gdn old finding"}])
        design = self.invoke("design", "--study", str(self.prompt))
        prompt, args = lab.read(self.echo)
        self.assertEqual(prompt, preview["prompt"])
        self.assertIn("private task", prompt)
        self.assertTrue(any("mcp_servers.study.args=" in arg and '"design"' in arg for arg in args))
        self.assertEqual(Path(design["answer"]).read_text(), "private answer")
        self.assertEqual((self.records / "design/prompt.md").read_text(), prompt)
        draft = progress.draft_lesson(self.run)
        edited = lab.read(draft)
        edited["cause"] = "keep"
        edited["agent_decisions"][0].update(outcome="supported", reason="gdn 已脱敏")
        hub._write_atomic(draft, edited)
        hub.add_note("later", kind="insight", title="other", phase="prefill", body="new finding")
        with patch.dict(os.environ, ACTION="retried"):
            code = self.invoke("code2")
        self.assertEqual(len(code["decisions"]), 2)
        self.assertIn("new finding", lab.read(self.echo)[0])
        self.assertEqual(evidence_files(self.run), before)
        with self.assertRaisesRegex(ValueError, "已有记录"):
            self.invoke("code2")
        self.assertEqual(len(list(coding.receipts(self.run))), 2)
        progress.draft_lesson(self.run)
        progress.draft_lesson(self.run)
        final = lab.read(draft)
        self.assertEqual(final["cause"], "keep")
        self.assertEqual(len(final["agent_decisions"]), 3)
        self.assertEqual(final["agent_decisions"][0], edited["agent_decisions"][0])
        author = node.identity(lab.NODE_CFG, model_name="reviewer")
        path = progress.save_review(self.run, author)
        self.assertNotIn("private", path.read_text())
        self.assertNotIn(str(self.root), path.read_text())
        review = lab.read(path)
        self.assertIn("gdn 已脱敏", history._review_text(review))
        self.assertEqual(review["rsi"]["agent_decisions"][0]["outcome"], "inconclusive")
        final["agent_decisions"][0]["action"] = "adopted"
        hub._write_atomic(draft, final)
        with self.assertRaisesRegex(ValueError, "原始阶段"):
            progress.save_review(self.run, author)
        final["agent_decisions"].pop(0)
        hub._write_atomic(draft, final)
        with self.assertRaisesRegex(ValueError, "保留已有"):
            progress.save_review(self.run, author)

    def test_code_retrieves_selected_design_without_mutating_capture(self):
        for name, body in [("a", "GroupedMatmul"), ("b", "FusedInferAttentionScore")]:
            hub.add_note(name, kind="dead_end", phase="prefill", title=name, body=body)
        before = evidence_files(self.run)
        self.invoke("design")
        default = self.invoke("code", "--preview")
        self.assertEqual(default["history_refs"][0]["source"], "notes/a")
        self.assertEqual(default["selection"]["choice"], "primary")
        backup = self.invoke("code", "--choice", "backup", "--preview")
        self.assertEqual(backup["history_refs"][0]["source"], "notes/b")
        self.invoke("code", "--choice", "backup")
        self.assertEqual(lab.read(self.echo)[0], backup["prompt"])
        record = self.invoke("report")["stages"][-1]
        self.assertEqual(record["selection"], backup["selection"])
        self.assertEqual(record["selection"]["record_sha256"], digest(self.records / "design/record.json"))
        self.assertEqual(before, evidence_files(self.run))
        save(self.run / "diagnosis.json", dict(target="ops/other.py"))
        self.assertIsNone(self.invoke("code2", "--preview")["selection"])
        with self.assertRaisesRegex(ValueError, "冲突"):
            self.invoke("code2", "--preview", "--choice", "backup")

    def test_same_file_with_different_method_does_not_mix_design_and_query(self):
        self.invoke("design")
        diagnosis = self.run / "diagnosis.json"
        save(diagnosis, dict(target="vllm_ascend/ops/moe.py", method="other-mechanism"))
        with patch.object(history, "references", wraps=history.references) as retrieve:
            result = self.invoke("code", "--preview")
            self.assertIsNone(result["selection"])
            query = retrieve.call_args.args[0]
            self.assertEqual(query["method"], "other-mechanism")
            self.assertNotIn("ops", query)
        with self.assertRaisesRegex(ValueError, "冲突"):
            self.invoke("code", "--choice", "primary")
        hub._write_atomic(diagnosis, dict(target="vllm_ascend/ops/moe.py", method="new-gmm"))
        with patch.object(history, "references", wraps=history.references) as retrieve:
            result = self.invoke("code", "--choice", "primary", "--preview")
            for field in ("target", "method", "ops"):
                self.assertEqual(retrieve.call_args.args[0][field], result["selection"][field])

    def test_no_stale_or_invalid_design(self):
        with self.assertRaisesRegex(ValueError, "没有指定"):
            self.invoke("code", "--choice", "backup")
        self.invoke("design")
        self.invoke("design2")
        self.assertEqual(self.invoke("code", "--preview")["selection"]["stage"], "design2")
        (self.records / "design2/reply.json").write_text("{}")
        with self.assertRaises(ValueError):
            self.invoke("code")
        for target in ("../escape", "/tmp/x", "x\nignore", "", None):
            proposal = dict(target=target, method="test", ops=[])
            with self.assertRaises(ValueError):
                coding._check(dict(answer="ok", decisions=[], proposals=[proposal]), [], design=True)

    def test_review_reaches_next_matching_task_but_not_current_prompt(self):
        hub._write_atomic(self.run / "plan.json", dict(self.plan, task_id="same-task"))
        self.invoke("design")
        progress.draft_lesson(self.run)
        progress.save_review(self.run, node.identity(lab.NODE_CFG))
        self.assertEqual(self.invoke("report")["reviews"][0]["outcome"], "pending")
        self.assertNotIn("gdn 条件", self.invoke("code", "--preview")["prompt"])
        self.run = self.run.parent / "other"
        self.run.mkdir()
        save(self.run / "plan.json", dict(self.plan, task_id="same-task"))
        self.invoke("design")
        self.assertIn("design notes/prior ignored (pending) gdn 条件", lab.read(self.echo)[0])

    def test_serialized_revisions_only_link_the_active_code_to_latest_measurement(self):
        self.invoke("code1")
        with node._workspace_lock(self.records, exclusive=True), self.assertRaises(node.WorkspaceBusy):
            self.invoke("code2")
        self.invoke("code2")
        (self.run / "candidate.patch").write_text("new")
        save(self.run / "result.json", dict(mode="live", verdict="within_noise", mismatches=[]))
        save(self.run / "manifest.json", evidence_files(self.run))
        old, latest = self.invoke("report")["stages"]
        self.assertFalse(old["subsequent"])
        self.assertTrue(latest["subsequent"])
        draft = progress.draft_lesson(self.run)
        data = lab.read(draft)
        for row in data["agent_decisions"]:
            row["outcome"] = "neutral"
        hub._write_atomic(draft, data)
        progress.save_review(self.run, node.identity(lab.NODE_CFG))
        reviews = {r["stage"]: r["outcome"] for r in self.invoke("report")["reviews"]}
        self.assertEqual(reviews, {"code1": "inconclusive", "code2": "neutral"})

    def test_no_history_and_unsuccessful_calls(self):
        with patch("rsi_lab.agent.history.for_run", return_value=([], [])):
            self.assertEqual(self.invoke("design")["decisions"], [])
        self.assertEqual(len(list(coding.receipts(self.run))), 1)
        for action in ("wrong", "fail", "timeout"):
            with self.subTest(action=action), patch.dict(os.environ, ACTION=action):
                with self.assertRaises(subprocess.TimeoutExpired if action == "timeout" else ValueError):
                    self.invoke("code", "--timeout", "1")
                self.assertFalse((self.records / "code").exists())
        self.assertEqual(len(list(coding.receipts(self.run))), 1)

    def test_incomplete_unknown_duplicate_and_self_scored_decisions_are_invalid(self):
        refs = [{"source": "notes/x", "excerpt": "x"}]
        row = dict(source="notes/x", action="retried", reason="new input", changed="M=8")
        for action in coding.ACTIONS:
            coding._check(dict(answer="ok", decisions=[dict(row, action=action)]), refs)
        for rows in (
            [],
            [row, row],
            [dict(row, reason=" ")],
            [dict(row, changed="")],
            [dict(row, action="maybe")],
            [dict(row, source="unknown")],
            [dict(row, outcome="supported")],
        ):
            with self.assertRaises(ValueError):
                coding._check(dict(answer="ok", decisions=rows), refs)

    def test_review_refuses_altered_files_and_symlinks(self):
        self.invoke("code")
        progress.draft_lesson(self.run)
        for path in [self.run / "plan.json"] + list((self.records / "code").iterdir()):
            original = path.read_bytes()
            path.write_bytes(original + b" ")
            with self.subTest(path=path), self.assertRaises(ValueError):
                progress.save_review(self.run, node.identity(lab.NODE_CFG))
            path.write_bytes(original)
        other = self.root / "other"
        (self.records / "code").rename(other)
        (self.records / "code").symlink_to(other)
        with self.assertRaisesRegex(ValueError, "符号链接"):
            self.invoke("report")

    def test_scope_and_measurement_guards(self):
        with patch.dict(lab.NODE_CFG, local_parent="private"), self.assertRaisesRegex(ValueError, "工作区"):
            self.invoke("design", "--preview")
        save(self.run / "R0.settings.json", {})
        with self.assertRaisesRegex(ValueError, "计时"):
            self.invoke("code")
        self.assertFalse(self.echo.exists())
        self.invoke("code", "--preview")

    def test_quick_failure_and_later_measurement_are_observations_only(self):
        self.invoke("design")
        (self.run / "failures.jsonl").write_text("{}\n")
        experience.remember(self.run, failure=("check", "execution", "bad"))
        trial = self.root / "trial"
        trial.mkdir()
        (trial / "candidate.patch").write_text("change")
        save(trial / "quick.json", {})
        case = dict(requests=1, planned=1, mismatches=["token"], gain_vs_R0=0.1)
        experience.remember(self.run, quick=(trial, case))
        self.invoke("code")
        (self.run / "candidate.patch").write_text("change")
        save(
            self.run / "result.json",
            dict(mode="live", verdict="reject_tokens", mismatches=["token"], gains={"ttft_s": 0.1}),
        )
        save(self.run / "manifest.json", evidence_files(self.run))
        report = self.invoke("report")
        design, code = report["stages"]
        self.assertEqual(len(design["subsequent"]), 3)
        self.assertEqual(len(code["subsequent"]), 1)
        self.assertEqual(
            {obs["stage"] for obs in report["observations"].values()}, {"quick", "failure", "measurement"}
        )
        for obs in report["observations"].values():
            self.assertFalse(obs.get("primary_gain") or obs.get("gain_vs_R0"))
        self.assertNotIn("supported", str(report))
        (self.run / "candidate.patch").write_text("different")
        with self.assertRaisesRegex(ValueError, "变化"):
            self.invoke("report")

    def test_verified_candidate_on_peer_requires_plan_binding_and_later_submission(self):
        with patch("rsi_lab.core.node.utc_now", return_value="2020-01-01T00:00:00+00:00"):
            self.invoke("design")
        shutil.copytree(DATA / "submissions" / SID, self.peer / "submissions" / SID)
        shutil.copy(DATA / "tasks" / (self.sub["task_id"] + ".json"), self.peer / "tasks")
        verification = Path(
            shutil.copy(next((DATA / "verifications").glob(SID + "__*.json")), self.peer / "verifications")
        )
        meta = self.peer / "submissions" / SID / "submission.json"
        sub = dict(self.sub, source_run=self.run.name)
        hub._write_atomic(meta, sub)
        self.assertFalse(self.invoke("report")["observations"])
        sub["plan_sha256"] = digest(self.run / "plan.json")
        hub._write_atomic(meta, sub)
        hub.load_submission(SID, self.peer)
        key = "verifications/" + verification.stem
        v = dict(lab.read(verification))
        hub._write_atomic(verification, v)
        report = self.invoke("report")
        observed = report["observations"][key]
        self.assertEqual(observed["attribution"], "verified_faster")
        self.assertEqual(observed["patch_sha256"], sub["patch_sha256"])
        self.assertTrue(observed["independent"])
        self.assertAlmostEqual(observed["primary_gain"], 0.0346, places=4)
        draft = progress.draft_lesson(self.run)
        edited = lab.read(draft)
        edited["agent_decisions"][0]["outcome"] = "neutral"
        hub._write_atomic(draft, edited)
        review_path = progress.save_review(self.run, node.identity(lab.NODE_CFG))
        self.assertEqual(lab.read(review_path)["rsi"]["agent_decisions"][0]["outcome"], "neutral")
        with patch("rsi_lab.core.node.utc_now", return_value="2030-01-01T00:00:00+00:00"):
            self.invoke("code")
        self.assertFalse(self.invoke("report")["stages"][1]["subsequent"])
        hub._write_atomic(meta, dict(sub, patch_sha256="0" * 64))
        with self.assertRaisesRegex(ValueError, "补丁 SHA256"):
            hub.load_submission(SID, self.peer)
        self.assertFalse(self.invoke("report")["observations"])
        hub._write_atomic(meta, sub)
        hub._write_atomic(verification, dict(v, patch_sha256="0" * 64))
        self.assertNotIn(key, self.invoke("report")["observations"])

    def test_failure_analysis_only_uses_captured_candidates_and_bound_attempt(self):
        for key in ("one", "two", "three"):
            hub.add_note(key, kind="insight", phase="prefill", title=key, body="gdn")
        self.invoke("design")
        with patch.dict(os.environ, ACTION="adopted"):
            self.invoke("code")
        record = self.records / "code/record.json"
        self.assertEqual(len(lab.read(record)["candidate_sources"]), 4)
        self.assertEqual(len(json.loads(lab.read(self.echo)[0].splitlines()[-1])), 3)
        shutil.rmtree(self.base / "notes")
        before = evidence_files(self.run)
        design, code = self.invoke("report")["stages"]
        self.assertEqual(before, evidence_files(self.run))
        self.assertCountEqual([r["category"] for r in design["failure_analysis"]],
                              ["ignored"] * 3 + ["omitted"])
        self.assertCountEqual([r["category"] for r in code["failure_analysis"]],
                              ["insufficient"] * 3 + ["omitted"])
        self.assertEqual(design["policy_sha256"], code["policy_sha256"])
        (self.run / "candidate.patch").write_text("patch")
        save(self.run / "result.json", dict(mode="live", verdict="reject_tokens", mismatches=["x"]))
        for binding, expected in [(design["record_sha256"], "insufficient"),
                                  (digest(record), "adopted_failed")]:
            hub._write_atomic(self.run / "change.json", {"agent_record_sha256": binding})
            hub._write_atomic(self.run / "manifest.json", {k: v for k, v in evidence_files(self.run).items()
                                                         if k != "manifest.json"})
            reported = self.invoke("report")["stages"][-1]["failure_analysis"]
            self.assertCountEqual([r["category"] for r in reported], [expected] * 3 + ["omitted"])
        hub._write_atomic(record, dict(lab.read(record), candidate_sources=[]))
        with self.assertRaisesRegex(ValueError, "已变化"):
            self.invoke("report")

    def test_no_invented_omissions_from_legacy_receipt_or_conflicting_snapshot(self):
        self.invoke("code")
        path = self.records / "code/record.json"
        row = lab.read(path)
        row.pop("binding_sha256")
        row.pop("candidate_sources", None)
        row.pop("policy_sha256", None)
        hub.add_note("future", kind="insight", phase="prefill", title="new", body="later")
        for data, expected in [(row, "ignored"), (dict(row, candidate_sources=["notes/future"]), "insufficient")]:
            hub._write_atomic(path, dict(data, binding_sha256=hub.canonical_sha256(data)))
            self.assertEqual(self.invoke("report")["stages"][0]["failure_analysis"],
                             [{"source": "notes/prior", "category": expected}])

    def test_skill_manifest_binds_relative_digests_without_backfilling_legacy(self):
        self.invoke("design")
        self.assertNotIn("skills", self.invoke("report")["stages"][0])

        skill_dir = self.root / ".agents/skills/ascend-inference-loop"
        ref_file = skill_dir / "references/token-mismatch.md"
        ref_file.parent.mkdir(parents=True)
        skill_md = skill_dir / "SKILL.md"
        skill_md.write_text("skill body v1", encoding="utf-8")
        ref_file.write_text("ref body v1", encoding="utf-8")

        self.invoke("code1")
        stages = self.invoke("report")["stages"]
        self.assertNotIn("skills", stages[0])
        first = stages[1]["skills"]
        expected_files = {
            "ascend-inference-loop/SKILL.md": digest(skill_md),
            "ascend-inference-loop/references/token-mismatch.md": digest(ref_file),
        }
        self.assertEqual(first["files"], expected_files)
        self.assertEqual(first["manifest_sha256"], hub.canonical_sha256(expected_files))
        raw_record = (self.records / "code1/record.json").read_text(encoding="utf-8")
        self.assertNotIn(str(self.root), raw_record)
        self.assertNotIn("skill body v1", raw_record)

        self.invoke("code2")
        self.assertEqual(self.invoke("report")["stages"][2]["skills"], first)

        ref_file.write_text("ref body v2", encoding="utf-8")
        self.invoke("code3")
        updated = self.invoke("report")["stages"][3]["skills"]
        self.assertNotEqual(updated["manifest_sha256"], first["manifest_sha256"])
        self.assertEqual(updated["files"]["ascend-inference-loop/references/token-mismatch.md"], digest(ref_file))

        # Editing the skill tree never alters already-saved receipts.
        self.assertEqual(self.invoke("report")["stages"][1]["skills"], first)

        # Tampered manifest digest or unsafe path is rejected on read.
        path = self.records / "code1/record.json"
        original = path.read_bytes()
        for bad_skills in (
            dict(first, manifest_sha256="0" * 64),
            {"manifest_sha256": hub.canonical_sha256({"../escape.md": "a" * 64}),
             "files": {"../escape.md": "a" * 64}},
        ):
            data = lab.read(path)
            data.pop("binding_sha256")
            data["skills"] = bad_skills
            hub._write_atomic(path, dict(data, binding_sha256=hub.canonical_sha256(data)))
            with self.assertRaisesRegex(ValueError, "Skill"):
                self.invoke("report")
        path.write_bytes(original)

        # Symlinks inside .agents/skills/ are refused.
        outside = self.root / "outside.md"
        outside.write_text("outside", encoding="utf-8")
        (skill_dir / "link.md").symlink_to(outside)
        with self.assertRaisesRegex(ValueError, "符号链接"):
            coding.skill_manifest()

    def test_feedback_loop_binds_skill_version_at_each_invocation(self):
        skill = self.root / ".agents/skills/example/SKILL.md"
        skill.parent.mkdir(parents=True)
        skill.write_text("v1")
        before = digest(skill)
        invoke = coding._invoke

        def invoke_and_edit(folder, stage, *args):
            reply = invoke(folder, stage, *args)
            if stage == "code1":
                skill.write_text("v2")
            return reply

        failed = dict(passed=False, returncode=1, timed_out=False, elapsed_s=1, output_tail="failed")
        with (
            patch.object(coding, "_invoke", side_effect=invoke_and_edit),
            patch.object(coding, "_run_test_cmd", side_effect=[failed, {"passed": True}]),
        ):
            self.invoke("code", "--max-iters", "2", "--test-cmd", "stub")

        stages = self.invoke("report")["stages"]
        self.assertNotEqual(before, digest(skill))
        self.assertEqual({s["stage"]: s["skills"]["files"]["example/SKILL.md"] for s in stages},
                         {"code1": before, "code2": digest(skill)})

    def test_invalid_skill_path_fails_before_invocation_and_allows_retry(self):
        invalid = self.root / ".agents/skills/example" / r"bad\ref.md"
        invalid.parent.mkdir(parents=True)
        invalid.write_text("reference")
        with self.assertRaisesRegex(ValueError, "Skill"):
            self.invoke("design")
        self.assertFalse(self.echo.exists())
        self.assertFalse((self.records / "design").exists())

        valid = invalid.rename(invalid.with_name("ref.md"))
        self.invoke("design")
        files = self.invoke("report")["stages"][0]["skills"]["files"]
        self.assertEqual(files, {"example/ref.md": digest(valid)})
