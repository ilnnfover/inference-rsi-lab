import json
from pathlib import Path
from unittest.mock import patch

from rsi_lab.core import catalog
from rsi_lab.delivery import delivery
from rsi_lab import hub
import lab
from rsi_lab.core import node
from rsi_lab.delivery import split_batch
from tests.multiagent_fixture import MultiAgentFixture


class HostDelivery(MultiAgentFixture):
    def _delivery_run(self, independent=False):
        self._use_local_lab()
        self.enterContext(patch.object(split_batch, "CACHE", self.root / "cache"))
        self.enterContext(patch.object(lab, "doctor", return_value={"extensions": {}}))
        self.enterContext(patch.object(lab, "execute", self._simulate))
        hub.create_task("fusion", title="fusion", phase="decode")
        hub.claim_task("fusion", author=node.identity(self.node_cfg))
        ws = node.prepare_workspace("dev", catalog.read("baseline"), cfg=self.node_cfg, seed_repo=self.seed_engine)
        self._make_dev_run("dev", ws, "VLLM_HUST_TEST", "ops/gdn.py", "fuse",
                           "def step(envs):\n    return envs.VLLM_HUST_TEST\n")
        lab.submit_run("dev", task_id="fusion", submission_id="fusion", engine=ws, pre_verify=True)
        lab.verify_submission("fusion", run_name="private", agent="other" if independent else None)
        run = self.runs / "private"
        lab.attest(run, self._proofs(run, ["VLLM_HUST_TEST"])[0])
        pin = dict(catalog.read("baseline"), repository=f"https://github.com/{delivery.HOST}.git",
                   branch=delivery.BASE)
        hub._write_atomic(self.registry / "baseline.json", pin)
        return run

    def test_counterexample_blocks_same_patch_only(self):
        run = self._delivery_run(independent=True)
        sub, _ = hub.load_submission("fusion")
        sha = "patch_sha256=" + sub["patch_sha256"]
        other = "patch_sha256=" + "b" * 64
        for i, refs in enumerate(([], [other], [sha, other])):
            hub.add_note(f"bad{i}", kind="dead_end", title="state", body="wrong slot",
                         task_id="fusion", run_id="regression", evidence_refs=["snapshot", *refs])
            with self.assertRaisesRegex(ValueError, "patch_sha256"):
                hub.record_counterexample("fusion", f"bad{i}")
        hub.add_note("failure", kind="dead_end", title="state", body="wrong slot",
                     task_id="fusion", run_id="regression", evidence_refs=["snapshot", sha])
        self.assertEqual(hub.board()["tasks"][0]["stage"], "promote")
        with patch.object(lab, "_print_json") as output:
            lab._dispatch_hub(["task", "counterexample", "fusion", "--note", "failure"])
            self.assertEqual(output.call_args.args[0], hub.record_counterexample("fusion", "failure"))
        self.assertEqual(hub.board()["tasks"][0]["stage"], "revise")
        row, = hub.compare_task("fusion")["leaderboard"]
        self.assertEqual(row["failures"], ["counterexample:failure"])
        self.assertEqual(row["gain_samples"], 1)
        with self.assertRaisesRegex(ValueError, "counterexample:failure"):
            hub.promote_submission("fusion")
        self.assertTrue(hub._counterexamples(dict(sub, submission_id="retry"), hub.HUB))
        for key in ("base_commit", "host_commit", "patch_sha256"):
            self.assertFalse(hub._counterexamples(dict(sub, **{key: "different"}), hub.HUB))
        self.assertEqual(split_batch.research_record(run, lab.validate_result)["verdict"], "verified_faster")
        note = hub.HUB / "notes/failure.json"
        hub._write_atomic(note, dict(hub._read_json(note), body="edited"))
        with self.assertRaisesRegex(ValueError, "反例绑定"):
            hub.promote_submission("fusion")

    def test_counterexample_after_promotion_blocks_delivery(self):
        run = self._delivery_run(independent=True)
        hub.promote_submission("fusion")
        record = split_batch.research_record(run, lab.validate_result)
        for task in ("other", "fusion"):
            hub.add_note(task, kind="dead_end", title="state", body="mismatch",
                         task_id=task, run_id="case",
                         evidence_refs=["snapshot", "patch_sha256=" + record["provenance"]["patch_sha256"]])
        with self.assertRaisesRegex(ValueError, "同任务"):
            hub.record_counterexample("fusion", "other")
        hub.record_counterexample("fusion", "fusion")
        self.assertEqual(hub.board()["tasks"][0]["stage"], "revise")
        with self.assertRaisesRegex(ValueError, "counterexample:fusion"):
            delivery.prepare(self.seed_engine, run, record)

    def test_host_draft_from_self_verified_run(self):
        run = self._delivery_run()

        def host(action, *extra):
            with patch.object(lab, "_print_json") as output:
                lab._dispatch_hub(["host", action, "private", *extra])
                return output.call_args.args[0]

        with patch.object(delivery, "github", side_effect=AssertionError):
            with self.assertRaisesRegex(ValueError, "晋升"):
                host("export")
            hub.promote_submission("fusion", allow_self=True)
            (self.seed_engine / "vllm_ascend/ops/gdn.py").write_text("private edit")
            info = host("export")
            self.assertEqual(info, host("check"))
            self.assertIn("(self)", info["body"])
            self.assertTrue(info["commit_message"].startswith("perf: "))
            self.assertNotIn("Signed-off-by", info["commit_message"])
            with self.assertRaisesRegex(ValueError, "签署身份"):
                host("export", "--signoff", "3+tester\nother")
            signer = ("--signoff", "3+tester")
            signed = host("export", *signer)
            self.assertEqual(signed, host("check", *signer))
            self.assertNotEqual(signed["sha256"], info["sha256"])
            self.assertIn("Signed-off-by: tester <3+tester@users.noreply.github.com>", signed["commit_message"])
            with self.assertRaisesRegex(ValueError, "SHA256"):
                host("pr", *signer, "--confirm-public-sha256", info["sha256"])
            with patch.object(delivery, "authenticated_signer", return_value="4+other"):
                with self.assertRaisesRegex(ValueError, "登录账号"):
                    host("pr", *signer, "--confirm-public-sha256", signed["sha256"])
            self.assertEqual(Path(info["preview"]).read_bytes(), (run / "candidate.patch").read_bytes())
            with self.assertRaisesRegex(ValueError, "SHA256"):
                host("pr", "--confirm-public-sha256", "wrong")
        replies = [
            {"sha": self.base_commit, "commit": {"tree": {"sha": "base"}}},
            {"sha": info["tree"]}, [], {"sha": "head"}, {}, [],
            {"head": {"sha": "head"}, "base": {"ref": delivery.BASE}, "number": 17,
             "html_url": "url", "state": "open"},
        ]
        with patch.object(delivery, "github", side_effect=replies) as api:
            with patch.object(delivery, "authenticated_signer", return_value="3+tester"):
                result = host("pr", *signer, "--confirm-public-sha256", signed["sha256"])
            self.assertEqual(api.call_args_list[3].kwargs["message"], signed["commit_message"])
            self.assertEqual(api.call_args.kwargs["title"], signed["title"])
            self.assertEqual(result["pr"]["number"], 17)
            self.assertTrue(all(call.args[0] == delivery.HOST for call in api.call_args_list))
            self.assertNotIn("private", str(api.call_args_list))
            self.assertTrue(api.call_args.kwargs["draft"])
            self.assertEqual(api.call_args.kwargs["base"], delivery.BASE)
            self.assertEqual({f["path"] for f in api.call_args_list[1].kwargs["tree"]},
                             {"vllm_ascend/envs.py", "vllm_ascend/ops/gdn.py"})
        Path(info["preview"]).write_text("edited")
        with self.assertRaisesRegex(ValueError, "预览"):
            host("check")
        self._verification(hub.load_submission("fusion")[0], "later", verdict="regression")
        with self.assertRaisesRegex(ValueError, "失败"):
            host("export")

    def test_host_signoff_must_match_existing_commit(self):
        replies = [
            {"sha": "base", "commit": {"tree": {"sha": "orig"}}}, {"sha": "new"},
            [{"ref": "refs/heads/work/x", "object": {"sha": "head"}}],
            {"tree": {"sha": "new"}, "parents": [{"sha": "base"}], "message": "perf: unsigned"},
        ]
        with patch.object(delivery, "host_api", side_effect=replies) as api:
            with self.assertRaisesRegex(ValueError, "签署身份"):
                delivery.draft(api, delivery.HOST, "work/x", delivery.BASE, "base", {}, "title", "body",
                               commit_message=delivery.host_message("VLLM_HUST_DEMO", "3+tester"))

    def test_delivery_rejects_default_on_and_unrelated_files(self):
        envs_file = self.seed_engine / "vllm_ascend/envs.py"
        target = self.seed_engine / "vllm_ascend/ops/gdn.py"
        target.write_text("def step(envs):\n    return envs.VLLM_HUST_TEST\n")
        original = envs_file.read_text()

        def build():
            data = lab.git(self.seed_engine, "diff", "--binary", "HEAD")
            delivery.code_tree(self.seed_engine, self.base_commit, data, "VLLM_HUST_TEST", "ops/gdn.py")

        pos = original.rindex("}")
        envs_file.write_text(
            original[:pos] + '    "VLLM_HUST_TEST": lambda: os.getenv("VLLM_HUST_TEST", "1") == "1",\n' + original[pos:]
        )
        with self.assertRaisesRegex(ValueError, "默认关闭"):
            build()
        envs_file.write_text(
            original[:pos] + '    "VLLM_HUST_TEST": lambda: os.getenv("VLLM_HUST_TEST", "0") == "1",\n' + original[pos:]
        )
        target.write_text("# envs.VLLM_HUST_TEST\n")
        with self.assertRaisesRegex(ValueError, "调用点"):
            build()
        (self.seed_engine / ".gitignore").write_text("private")
        with self.assertRaisesRegex(ValueError, "交付范围"):
            build()

    def test_delivery_audit_distinguishes_publication_and_activation(self):
        import base64
        import hashlib

        run = self._delivery_run(independent=True)
        with patch.object(delivery, "github", side_effect=AssertionError), patch.object(lab, "_print_json") as out:
            lab._dispatch_hub(["delivery", "status", "fusion"])
            info = out.call_args.args[0]
            self.assertFalse(info["promoted"])
            self.assertIsNone(info["split_batch"])
            self.assertIsNone(info["acceptance_passed"])
            with self.assertRaisesRegex(ValueError, "host-pr"):
                split_batch.delivery_status({}, self.seed_engine, "fusion", evidence_pr=1)
            with self.assertRaisesRegex(ValueError, "算子 ID"):
                split_batch.operator_handoff(self.seed_engine, run, lab.validate_result, "../oops", 1)
        hub.promote_submission("fusion")
        record = split_batch.research_record(run, lab.validate_result)
        proposal, _, _ = delivery.prepare(self.seed_engine, run, record)
        host = dict(head={"sha": "a" * 40}, base={"ref": delivery.BASE}, number=42,
                    state="open", merged=False, draft=True)
        commit = {"tree": {"sha": proposal["tree"]}, "parents": [{"sha": self.base_commit}]}
        with patch.object(delivery, "host_api", side_effect=[host, commit]):
            info = split_batch.operator_handoff(self.seed_engine, run, lab.validate_result, "fusion", 42)
        bundle = lab.read(Path(info["preview"]))
        self.assertIn("operator_service", bundle["unassessed_by_lab"])
        self.assertEqual(bundle["research"], record)
        self.assertNotIn("private", json.dumps(bundle))
        pr = dict(host, head={"sha": "b" * 40}, base={"ref": "main"}, number=43)
        payload = json.dumps(dict(record, host_pr=bundle["host_pr"])).encode()
        sha = hashlib.sha256(payload).hexdigest()
        files = [{"filename": f"{split_batch.HISTORY}/rsi-{record['candidate']}-{sha[:24]}.json"}]
        blob = {"content": base64.b64encode(payload).decode()}

        def audit():
            with patch.object(delivery, "host_api", side_effect=[host, commit]), patch.object(
                split_batch, "api", side_effect=[pr, files, blob]
            ):
                return split_batch.delivery_status({}, self.seed_engine, "fusion", 42, 43)

        info = audit()
        self.assertEqual(info["evidence_pr"]["sha256"], sha)
        self.assertTrue(info["host_pr"]["draft"])
        self.assertIn("review_host_pr", info["next_actions"])
        self.assertTrue(info["promoted"])
        self.assertTrue(info["patch_only"])
        self.assertFalse(info["enabled"])
        host.update(state="closed", merged=True)
        self.assertEqual(audit()["host_pr"]["state"], "merged")
        self.assertIn("review_baseline", audit()["next_actions"])
        host["head"]["sha"] = "c" * 40
        with self.assertRaisesRegex(ValueError, "证据 PR"):
            audit()
        commit["parents"] = []
        with self.assertRaisesRegex(ValueError, "宿主 PR"):
            audit()

    def test_link_verifies_exact_promoted_tree(self):
        run = self._delivery_run(independent=True)
        hub.promote_submission("fusion")
        record = split_batch.research_record(run, lab.validate_result)
        proposal, _, _ = delivery.prepare(self.seed_engine, run, record)
        self.assertIn("(independent)", proposal["body"])
        pr = {"head": {"sha": "a" * 40}, "base": {"ref": delivery.BASE}, "number": 42, "state": "open"}
        commit = {"tree": {"sha": proposal["tree"]}, "parents": [{"sha": self.base_commit}]}

        def archive():
            return split_batch.archive(self.root, "base", run, lab.validate_result, "export",
                                       host_pr=42, engine=self.seed_engine)

        with patch.object(delivery, "host_api", side_effect=[pr, commit]), patch.object(
            split_batch, "render_index", return_value="index"
        ), patch.object(split_batch, "git", return_value=""):
            result = archive()
            public = json.loads(Path(result["preview"]).read_bytes())
            self.assertEqual(public["host_pr"]["head"], "a" * 40)
            self.assertEqual(public["host_pr"]["flag"], "VLLM_HUST_TEST")
            self.assertEqual(public["host_commits"]["vllm-ascend"], self.base_commit)
            self.assertIsNone(public["acceptance_passed"])
            self.assertNotIn("private", str(public))
        for changed in ({"tree": {"sha": "other"}}, {"parents": [{"sha": "other"}]}):
            with patch.object(delivery, "host_api", side_effect=[pr, dict(commit, **changed)]):
                with self.assertRaisesRegex(ValueError, "宿主 PR"):
                    archive()
        (run / "VLLM_HUST_TEST-1.csv").write_text("tampered")
        with self.assertRaisesRegex(ValueError, "无效归因"):
            archive()
