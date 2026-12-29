import subprocess
import sys
from unittest.mock import patch

import lab
from rsi_lab import hub
from rsi_lab.core import catalog, node
from rsi_lab.core.evidence import candidate, digest, save
from tests.hub_fixture import register_env_switch, write_arm
from tests.multiagent_fixture import MultiAgentFixture


class PrivateBaselines(MultiAgentFixture):
    def test_two_private_generations_use_separate_hubs(self):
        self._use_local_lab()
        first = self._candidate("gdn")
        self.enterContext(patch.object(lab, "doctor", return_value={"extensions": {}}))
        self.enterContext(patch.object(lab, "execute", self._simulate))
        lab.verify_submission("gdn", run_name="first")
        trial = self.runs / "first"
        lab.attest(trial, self._proofs(trial, [first["flag"]])[0])
        hub.promote_submission("gdn", allow_self=True)
        lab.combine(["gdn"], "a")
        a = self.runs / "a"
        parent = lab.advance_baseline(a, "v1", self._proofs(a, [first["flag"]]), confirm=True)
        self.base_commit = parent["development"]
        before = {f: digest(f) for d in (self.registry, self.hub_root) for f in d.rglob("*") if f.is_file()}

        def local(*args):
            with patch.object(sys, "argv", ["lab.py", "local", "v1", *map(str, args)]):
                lab.main()

        with self.assertRaisesRegex(ValueError, "远端"):
            local("sync")
        with self.assertRaisesRegex(ValueError, "其他父"):
            local("task", "create", "oops", "--title", "oops", "--phase", "decode", "--workspace", "another")
        local("task", "create", "second", "--title", "second", "--phase", "decode",
              "--input-len", "32", "--output-len", "2", "--decode-steps", "1", "--batch", "1", "--rounds", "3")
        local("task", "claim", "second")
        lab._main(["workspace", "select", "v1"])
        preview, = lab._main(["profile", "dev2", "--task", "second", "--use-task-workload", "--preview"])
        self.assertEqual(preview["parent"]["workspace"], "v1")
        self.assertEqual(hub.HUB, self.hub_root)
        with self.assertRaisesRegex(ValueError, "未找到任务"):
            hub.get_task("second")
        explicit, = lab._main(["profile", "dev2", "--task", "second", "--use-task-workload",
                               "--preview", "--workspace", "v1"])
        self.assertEqual(explicit["parent"], dict(preview["parent"], source="explicit"))
        with lab.local_parent("v1"):
            self.assertEqual(catalog.switches(), lab.read(a / "arms.json")["B1"])
            pkg = lab.ENGINE / "vllm_ascend"
        dev = self.runs / "dev2"

        def fake_handoff(run, *_):
            save(run / "alignment.json", {"status": "anchored", "groups": [{"context": ["decode"]}]})
            save(run / "diagnosis.json", {"author": "test", "observation": "slow", "hypothesis": "fuse",
                 "target": "vllm_ascend/ops/moe.py", "falsifier": "no gain", "method": "moe"})

        with patch.object(lab, "handoff", fake_handoff):
            local("profile", "dev2", "--task", "second", "--use-task-workload", "--csv")
        change = {"action": "new", "flag": "VLLM_HUST_MOE", "review": "", "numerical_passed": False}
        hub._write_atomic(dev / "change.json", change)
        local("check", "dev2")
        register_env_switch(pkg / "envs.py", "VLLM_HUST_MOE")
        (pkg / "ops/moe.py").write_text("# VLLM_HUST_MOE")
        hub._write_atomic(dev / "change.json", dict(change, change="moe", numerical_passed=True, test="passed"))
        local("verify", "dev2")
        local("learn", "dev2", "--rule", "private rule")
        with lab.local_parent("v1"):
            self.assertEqual(hub.explore(query="private rule")["skill_references"][0]["source"], "local")
        with self.assertRaisesRegex(ValueError, "复盘须"):
            lab.learn(dev, "private rule")
        with self.assertRaisesRegex(ValueError, "本机研发基线"):
            lab.submit_run("dev2", task_id="second")
        local("submit", "dev2", "--task", "second", "--id", "moe")
        local("verify-submission", "moe", "--run", "second-check")
        trial = self.runs / "second-check"
        proof = self._proofs(trial, ["VLLM_HUST_MOE"])[0]
        with self.assertRaisesRegex(ValueError, "原实验"):
            lab.attest(trial, proof)
        local("attest", "second-check", "--evidence", proof)
        local("task", "promote", "moe", "--allow-self")
        local("combine", "moe", "--run", "b")
        b = self.runs / "b"
        proof = self._proofs(b, ["VLLM_HUST_MOE"])[0]
        args = ["advance-baseline", "b", "--workspace", "v2", "--evidence", proof, "--confirm"]
        with self.assertRaisesRegex(ValueError, "私有"):
            local(*args, "--share", "public")
        local(*args)
        with lab.local_parent("v2"):
            self.assertEqual(catalog.read("baseline")["enabled"], ["gdn", "moe"])
            self.assertEqual(catalog.switches(), lab.read(b / "arms.json")["B1"])
            self.assertFalse(hub.list_submissions())
            lab.git(lab.ENGINE, "merge-base", "--is-ancestor", self.base_commit, "HEAD")
        with lab.local_parent("v1"):
            self.assertEqual(catalog.read("baseline")["enabled"], ["gdn"])
            self.assertEqual(hub.list_submissions()[0]["submission_id"], "moe")
        self.assertEqual(catalog.REGISTRY, self.registry)
        self.assertEqual(hub.HUB, self.hub_root)
        self.assertEqual(before, {f: digest(f) for d in (self.registry, self.hub_root) for f in d.rglob("*") if f.is_file()})

    def test_combination_and_explicit_local_baseline(self):
        self._use_local_lab()
        # Give the two independent envs edits disjoint Git context.
        envs_file = self.seed_engine / "vllm_ascend/envs.py"
        envs_file.write_text("import os\n\nenv_variables = {\n    # insert here\n" + "    # padding\n" * 8 + "}\n")
        (self.seed_engine / "vllm_ascend/ops/next.py").write_text("# original")
        (self.seed_engine / "vllm_ascend/ops/extra.py").write_text("# original")
        lab.git(self.seed_engine, "add", "vllm_ascend/ops/next.py", "vllm_ascend/ops/extra.py")
        lab.git(self.seed_engine, "commit", "-qam", "separate insertion points")
        self.base_commit = lab.git(self.seed_engine, "rev-parse", "HEAD").decode().strip()
        pin = dict(catalog.read("baseline"), development=self.base_commit)
        hub._write_atomic(self.registry / "baseline.json", pin)
        ids = ["gdn", "moe"]
        gdn = self._candidate("gdn", workload={"blocks": 2})
        self._verification(gdn, "g1", hit="verified_faster")
        hub.promote_submission("gdn")
        moe = self._candidate("moe")
        with self.assertRaisesRegex(ValueError, "晋升门槛"):
            lab.combine(ids, "unverified")
        self._verification(moe, "m1", hit="verified_faster")
        hub.promote_submission("moe")
        with patch.object(lab, "doctor", return_value={"extensions": {}}), patch.object(lab, "execute") as execute:
            with self.assertRaises(subprocess.CalledProcessError):
                lab.combine(ids, "conflict")
            execute.assert_not_called()

        # Repeat the scenario with a newly submitted, non-overlapping patch.
        hub.create_task("other", title="other", mode="solo", phase="decode", target="__init__.py")
        hub.claim_task("other", author=node.identity(self.node_cfg))
        ws = node.prepare_workspace("other", pin, cfg=self.node_cfg, seed_repo=self.seed_engine)
        self._make_dev_run("other", ws, "VLLM_HUST_OTHER", "__init__.py", "other", "# VLLM_HUST_OTHER\n",
                           workload={"blocks": 1})
        ws_envs = ws / "vllm_ascend/envs.py"
        ws_envs.write_text(
            envs_file.read_text().replace(
                "# insert here",
                '"VLLM_HUST_OTHER": lambda: os.getenv("VLLM_HUST_OTHER", "0") == "1",',
            )
        )
        other = lab.submit_run("other", task_id="other", submission_id="other", engine=ws, pre_verify=True)
        self._verification(other, "o1", hit="verified_faster")
        hub.promote_submission("other")
        ids = ["gdn", "other"]
        flags = ["VLLM_HUST_" + sid.upper() for sid in ids]

        def fake_execute(run, arm, plan, *, source=None, engine=None):
            arms = lab.read(run / "arms.json")
            for flag in flags:
                self.assertNotIn(flag, arms["reference"]["env"])
                self.assertEqual(arms["B0"]["env"][flag], "0")
                self.assertEqual(arms["B1"]["env"][flag], "1")
            write_arm(run / f"{arm}.jsonl", tpot=0.9 if candidate(arm) else 1.0)

        with patch.object(lab, "doctor", return_value={"extensions": {}}), patch.object(lab, "execute", fake_execute):
            self.assertEqual(lab.combine(ids, "combo")["verdict"], "review_signal")
        run = self.runs / "combo"
        self.assertEqual(lab.validate_result(run)["sign_test_p"], 0.25)
        evidence = self._proofs(run, flags)
        with self.assertRaisesRegex(ValueError, "confirm"):
            lab.advance_baseline(run, "next", evidence)
        with self.assertRaisesRegex(ValueError, "每个开关"):
            lab.advance_baseline(run, "next", evidence[:1], confirm=True)
        result = lab.advance_baseline(run, "next", evidence, confirm=True)
        self.assertEqual(result["enabled"], ids)
        self.assertTrue(all(t["stage"] == "done" for t in hub.board()["tasks"]))
        self.assertFalse(hub.explore()["suggested_next_actions"])
        self.assertEqual(catalog.read("baseline"), pin)
        self.assertEqual(lab.git(self.seed_engine, "status", "--porcelain"), b"")
        with self.assertRaises(FileExistsError):
            lab.advance_baseline(run, "next", evidence, confirm=True)
        shared = lab.advance_baseline(run, "published", evidence, confirm=True, share="v2")
        rebuilt = lab.checkout_baseline("v2", "remote")
        self.assertEqual(shared["development"], rebuilt["development"])
        self.assertEqual(catalog.read("baseline"), pin)
        path = self.hub_root / "baselines/v2.json"
        original = path.read_text()
        path.write_text(original.replace("VLLM_HUST_GDN", "VLLM_HUST_BAD"))
        with self.assertRaisesRegex(ValueError, "校验失败"):
            lab.checkout_baseline("v2", "broken")
        path.write_text(original)
        with patch.object(lab, "ENGINE", self.seed_engine), patch.object(catalog, "REGISTRY", self.registry):
            lab._select_workspace("published")
            self.base_commit = shared["development"]
            hub.create_task("next-task", phase="decode", title="new", mode="solo", target="ops/next.py")
            hub.claim_task("next-task", author=node.identity(self.node_cfg))
            self._make_dev_run("new", lab.ENGINE, "VLLM_HUST_NEXT", "ops/next.py", "next", "# VLLM_HUST_NEXT")
            lab.submit_run("new", task_id="next-task", submission_id="new", pre_verify=True)
        with self.assertRaisesRegex(ValueError, "基线"):
            lab.verify_submission("new", run_name="wrong-version")
        with patch.object(lab, "ENGINE", self.seed_engine), patch.object(catalog, "REGISTRY", self.registry):
            lab._select_workspace("remote")
            with patch.object(lab, "doctor", return_value={"extensions": {}}), patch.object(lab, "execute", self._simulate):
                v = lab.verify_submission("new", agent="other", run_name="verified-new")
            self.assertEqual(v["base_commit"], shared["development"])
            self.assertEqual(v["verdict"], "review_signal")
        self.assertEqual(catalog.read("baseline"), pin)
        hub.attach_attribution("new", "verified-new", "verified_faster", "e" * 64, expected=v)
        hub.promote_submission("new")
        with patch.object(lab, "ENGINE", self.seed_engine), patch.object(catalog, "REGISTRY", self.registry):
            lab._select_workspace("remote")
            hub.create_task("extra", phase="decode", title="extra", target="ops/extra.py")
            hub.claim_task("extra", author=node.identity(self.node_cfg))
            ws_envs = lab.ENGINE / "vllm_ascend/envs.py"
            source = ws_envs.read_text()
            self._make_dev_run("extra", lab.ENGINE, "VLLM_HUST_EXTRA", "ops/extra.py", "extra", "# VLLM_HUST_EXTRA")
            ws_envs.write_text(
                source.replace(
                    "# padding",
                    '"VLLM_HUST_EXTRA": lambda: os.getenv("VLLM_HUST_EXTRA", "0") == "1",',
                    1,
                )
            )
            extra = lab.submit_run("extra", task_id="extra", submission_id="extra", pre_verify=True)
        self._verification(extra, "extra-v", hit="verified_faster")
        hub.promote_submission("extra")
        with patch.object(lab, "ENGINE", self.seed_engine), patch.object(catalog, "REGISTRY", self.registry):
            lab._select_workspace("remote")
            with patch.object(lab, "doctor", return_value={"extensions": {}}), patch.object(lab, "execute", self._simulate):
                lab.combine(["new", "extra"], "combo3")
            child = self.runs / "combo3"
            proofs = self._proofs(child, ["VLLM_HUST_NEXT", "VLLM_HUST_EXTRA"])
            version = lab.advance_baseline(child, "dev3", proofs, confirm=True, share="v3")
        rebuilt = lab.checkout_baseline("v3", "rebuilt3")
        self.assertEqual(rebuilt["development"], version["development"])
        self.assertEqual(rebuilt["enabled"], ["gdn", "other", "new", "extra"])
        self.assertEqual(lab.checkout_baseline("v2", "rollback")["development"], shared["development"])
        with patch.object(sys, "argv", ["lab.py", "inventory", "--workspace", "next"]):
            lab.main()
            self.assertEqual(catalog.switches(), lab.read(run / "arms.json")["B1"])
