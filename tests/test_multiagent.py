import datetime as dt
import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from contextlib import ExitStack
from pathlib import Path
from unittest.mock import patch

import catalog
import delivery
import hub
import lab
import node
import split_batch
from evidence import candidate, digest, save, schedule
from tools import pipeline, quick_submissions, startup, startup_probe


GRAPH = dict(cudagraph_mode="FULL_AND_PIECEWISE", cudagraph_capture_sizes=[1, 2, 16],
             max_cudagraph_capture_size=16)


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


def _write_arm(path, rate=0.5, ttft=1.0, tpot=1.0, tokens=(1, 2), n=3, prompt="abc"):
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


def _write_quick_arm(run, arm, plan, *, drift=False):
    graph = dict(plan["engine"]["compilation_config"], max_cudagraph_capture_size=512)
    save(run / f"{arm}.graph.json", GRAPH if drift else graph)
    _write_arm(run / "0" / f"{arm}.jsonl")
    save(run / f"{arm}.command.json", {"exit_code": 0, "devices": "0,1", "process_s": .001, "run": run.name})
    save(run / f"{arm}.timing.json", {"engine_init_s": .0005, "warmup_s": .0001, "measurement_s": .0001})
    settings = lab.read(run / "arms.json")["B1"] if candidate(arm) else plan["baseline"]
    save(run / f"{arm}.settings.json", settings)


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
            save(
                run / "arms.json",
                {
                    "reference": catalog.switches(),
                    "B0": catalog.switches(flag, False),
                    "B1": catalog.switches(flag, True),
                },
            )
            for label in schedule(wl["blocks"]):
                _write_arm(
                    run / f"{label}.jsonl",
                    tpot=tpot_b1 if candidate(label) else 1.0,
                    n=wl["rounds"],
                )
            lab.finish(run, plan)
        return run

    def _candidate(self, name, *, workload=None):
        target = f"ops/{name}.py"
        hub.create_task(name, title=name, phase="decode", mode="solo", target=target)
        hub.claim_task(name, author=node.identity(self.node_cfg))
        ws = node.prepare_workspace(name, catalog.read("baseline"), cfg=self.node_cfg, seed_repo=self.seed_engine)
        flag = f"qwen35_{name}"
        self._make_dev_run(name, ws, flag, target, name, f"# {flag}\n", workload=workload)
        return lab.submit_run(name, task_id=name, submission_id=name, engine=ws, pre_verify=True)

    def _verification(self, sub, name, verdict="review_signal", hit=None, gain=0.1, *, blocks=None):
        files = {"candidate.patch": sub["patch_sha256"], "manifest.json": "a" * 64, "result.json": "b" * 64}
        plan = hub.confirmation(sub["workload"], {"blocks": blocks})
        hub.record_verification(
            sub, verify_id=name, run_id=name, verifier={"node_id": "b", "agent_id": "verifier"},
            plan=plan,
            result={"verdict": verdict, "sign_test_p": 0.5 ** plan["blocks"],
                    "block_gains": [gain] * plan["blocks"], "gains": {"tpot_s": gain}},
            manifest_sha256=files["manifest.json"], result_sha256=files["result.json"],
            evidence_digests={"files": files, "arm_jsonl": {"R0.jsonl": "c" * 64}},
            attribution_verdict=hit, attribution_sha256="e" * 64 if hit else None,
        )

    def _use_local_lab(self):
        for module, key, value in (
            (catalog, "REGISTRY", self.registry), (hub, "HUB", self.hub_root),
            (lab, "NODE_CFG", self.node_cfg), (lab, "RUNS", self.runs),
            (lab, "HOST", self.host_repo), (lab, "ENGINE", self.seed_engine),
        ):
            self.enterContext(patch.object(module, key, value))

    @staticmethod
    def _simulate(run, arm, plan, **kwargs):
        save(run / f"{arm}.graph.json", GRAPH)
        _write_arm(run / f"{arm}.jsonl", tpot=0.9 if candidate(arm) else 1.0, n=plan["rounds"])

    def test_post_measurement_profiles_bound_to_formal_run(self):
        from tools import l4_capture

        self._use_local_lab()
        self._candidate("gdn")
        self.enterContext(patch.object(lab, "doctor", lambda **kw: {"node": node.identity(lab.NODE_CFG), "extensions": {}}))
        with patch.object(lab, "execute", self._simulate):
            lab._dispatch_hub(["verify-submission", "gdn", "--run", "review", "--agent", "other", "--local-only"])
        run = self.runs / "review"
        v = lab.read(self.hub_root / "verifications/gdn__review.json")
        recorded = lab.read(run / "plan.json")
        self.assertEqual(recorded["environment"]["runtime"]["node"], recorded["node"])
        with self.assertRaisesRegex(ValueError, "原独立复验者"):
            l4_capture.capture(run)
        self.enterContext(patch.dict(lab.NODE_CFG, agent_id="other"))
        plan, rec, result = l4_capture.bound_result(run)
        self.assertEqual(rec, v)
        with (patch.object(hub, "_region_alerts", return_value={"gdn": [{"trial": "test"}]}),
              patch.object(node, "acquire_devices") as devices):
            with self.assertRaisesRegex(ValueError, "inspect_tokens"):
                l4_capture.capture(run)
            devices.assert_not_called()
            row, = lab.progress.next_runs(self.runs, "review", self.locks, [rec], cfg=lab.NODE_CFG)
            self.assertEqual((row["stage"], row["command"]), ("inspect_tokens", None))
        engine = node.workspace_engine(plan["workspace"], lab.NODE_CFG)
        config = engine / "vllm_ascend/ascend_config.py"
        original = config.read_bytes()
        config.write_bytes(original + b"# changed\n")
        with self.assertRaisesRegex(ValueError, "补丁"):
            l4_capture.capture(run)
        config.write_bytes(original)
        arms = lab.read(run / "arms.json")
        calls = []

        def profile(path, arm, q, *, engine):
            self.assertEqual(arm, "profile")
            self.assertEqual(q["profile_rounds"], 1)
            self.assertEqual(q["original_manifest_sha256"], v["manifest_sha256"])
            self.assertEqual(str(engine), plan["environment"]["source"])
            self.assertEqual(q["baseline"], arms[path.name])
            calls.append(q["activation_arm"])
            lab.save(path / "profile.settings.json", q["baseline"])
            lab.save(path / "profile.graph.json", GRAPH)
            _write_arm(path / "profile-rounds.jsonl", n=1)
            (path / "raw").mkdir()
            for i in range(2):
                lab.save(path / "raw" / f"anchors-{i}.json", {"1": {}})

        def export(path, raw, csv_only, source):
            self.assertEqual(source, engine)
            self.assertEqual(len(calls), 2)
            lab.save(path / "alignment.json", {"excluded": [], "unmatched": {}})

        with (patch.object(lab, "execute", profile), patch.object(lab, "align_profile", export),
              patch.object(l4_capture.alignment, "validate_capture")):
            l4_capture.capture(run)
            with self.assertRaises(FileExistsError):
                l4_capture.capture(run)
        self.assertEqual(calls, ["B0", "B1"])
        root = self.runs / ".l4/review"
        self.assertEqual(lab.read(root / "captured.json"), {k: lab.digest(root / k / "inputs.json") for k in calls})
        self.assertEqual(l4_capture.bound_result(run), (plan, rec, result))
        self.assertFalse((run / "attribution.json").exists())

    def test_l4_graph_must_match_manifest_bound_reference(self):
        from tools import l4_capture

        ref = self.runs / "R0.graph.json"
        save(ref, GRAPH)
        save(self.runs / "manifest.json", {ref.name: digest(ref)})
        for arm in ("B0", "B1"):
            path = self.runs / arm
            path.mkdir()
            with self.assertRaisesRegex(ValueError, "图配置"):
                l4_capture.check_graph(self.runs, path)
            graph = path / "profile.graph.json"
            save(graph, dict(GRAPH, cudagraph_capture_sizes=[1, 2, 8, 16]))
            with self.assertRaisesRegex(ValueError, "图配置"):
                l4_capture.check_graph(self.runs, path)
            shutil.copyfile(ref, graph)
            l4_capture.check_graph(self.runs, path)
        ref.write_text(json.dumps(GRAPH))
        with self.assertRaisesRegex(ValueError, "图配置"):
            l4_capture.check_graph(self.runs, path)

    def test_profile_round_and_gdn_recipe_fail_closed(self):
        from tools import gdn_prefill_l4 as gdn
        from tools import l4_capture

        row = dict(prompt_sha256="abc", round=0, batch=1, requests=[{"tokens": [1, 2]}])
        plan = dict(batch=1, output_len=2)
        for change in (dict(prompt_sha256="bad"), dict(requests=[]), dict(requests=[{"tokens": [1, 3]}])):
            with self.assertRaises(ValueError):
                l4_capture.check_round(row, dict(row, **change), plan)
        rows = [{"Type": op, "line": i} for i, op in enumerate(gdn.FIRST)]
        rows[gdn.FIRST.index(gdn.WRITE)]["Type"] = "IndexPutV2"
        with self.assertRaisesRegex(AssertionError, "incomplete kernel chain"):
            gdn.classify(rows, gdn.FIRST.index(gdn.CORE))
        with self.assertRaises(AssertionError):
            gdn.tokens(dict(row, batch=32, requests=[{"tokens": [1, 2]}] * 32), 0)

    def test_one_block_screen_confirms_with_two(self):
        self._use_local_lab()
        workload = {"batch": 1, "input_len": 32, "output_len": 2, "decode_steps": 1, "rounds": 3, "blocks": 1}
        hub.create_opportunity("a", title="a", phase="decode", observation="slow", target="ops/gdn.py",
                               hypothesis="fuse", falsifier="no improvement", workload=workload,
                               recommended_mode="competitive")
        task = hub.claim_opportunity("a", approach="fuse", author=node.identity(self.node_cfg))["task"]
        self._make_dev_run("screen", self.seed_engine, "qwen35_test", "ops/gdn.py", "fuse", "# qwen35_test",
                           workload=workload)
        sub = lab.submit_run("screen", task_id=task["task_id"], submission_id="candidate",
                             approach="fuse", engine=self.seed_engine, pre_verify=True)
        with patch.object(lab, "doctor", return_value={"extensions": {}}), patch.object(lab, "execute", self._simulate):
            verification = lab.verify_submission("candidate", agent="other", run_name="confirm")
        self.assertEqual(task["confirmation"]["blocks"], 2)
        self.assertEqual(verification["sign_test_p"], 0.25)
        self.assertEqual(len(verification["block_gains"]), 2)
        self.assertEqual(len(lab.read(self.runs / "confirm/plan.json")["order"]), 12)
        self.assertIsNone(verification["acceptance_passed"])
        self.assertNotEqual(sub["workload_sha256"], verification["workload_sha256"])
        self.assertEqual(hub.scenario(sub["workload"]), hub.scenario(verification["workload"]))
        self.assertEqual(hub.compare_task(task["task_id"])["leaderboard"][0]["stage"], "attest")
        with self.assertRaisesRegex(ValueError, "晋升门槛"):
            hub.promote_submission("candidate")
        run = self.runs / "confirm"
        lab.attest(run, self._proofs(run, [sub["flag"]])[0])
        self.assertEqual(hub.compare_task(task["task_id"])["leaderboard"][0]["stage"], "promote")
        hub.promote_submission("candidate")
        self.assertTrue(catalog.read("local")[0]["performance_verified"])

    def test_old_screen_does_not_override_locked_confirmation(self):
        self._use_local_lab()
        sub = self._candidate("gdn", workload={"blocks": 2})
        self._verification(sub, "old-screen", hit="verified_faster")
        task = dict(hub.get_task("gdn"), workload_locked=True, workload=sub["workload"],
                    workload_sha256=sub["workload_sha256"], confirmation={"blocks": 5})
        records = hub.list_verifications(submission_id="gdn")
        result = hub.evaluate_submission(sub, records, task)
        self.assertEqual(result["stage"], "retest")
        self.assertFalse(result["confirmed"])
        self._verification(sub, "failed", verdict="regression")
        records = hub.list_verifications(submission_id="gdn")
        self.assertEqual(hub.evaluate_submission(sub, records, task)["stage"], "revise")

    def test_attest_requires_exact_verification_and_retries_safely(self):
        self._use_local_lab()
        sub = self._candidate("gdn")
        with patch.object(lab, "doctor", return_value={"extensions": {}}), patch.object(lab, "execute", self._simulate):
            v = lab.verify_submission("gdn", run_name="own")
        run = self.runs / "own"
        proof = self._proofs(run, [sub["flag"]])[0]
        path = self.hub_root / "verifications/gdn__own.json"
        path.unlink()
        with self.assertRaisesRegex(ValueError, "唯一"):
            lab.attest(run, proof)
        for key in ("verifier", "manifest_sha256", "result_sha256", "patch_sha256"):
            bad = dict(v)
            if key == "verifier":
                bad.update(verifier=dict(v["verifier"], agent_id="other"), independent=True)
            else:
                bad[key] = "c" * 64
            bad["binding_sha256"] = hub.verification_binding_sha256(bad)
            hub._write_atomic(path, bad)
            with self.assertRaises(ValueError):
                lab.attest(run, proof)
            self.assertIsNone(lab.read(path)["attribution_verdict"])
        hub._write_atomic(path, v)
        duplicate = path.with_name("duplicate.json")
        shutil.copyfile(path, duplicate)
        with self.assertRaisesRegex(ValueError, "唯一"):
            lab.attest(run, proof)
        duplicate.unlink()
        lab.attest(run, proof)
        signed = path.read_bytes()
        lab.attest(run, proof)
        self.assertEqual(path.read_bytes(), signed)
        self.assertEqual(hub.board()["tasks"][0]["stage"], "promote_self")
        with self.assertRaisesRegex(ValueError, "拒绝覆盖"):
            hub.attach_attribution("gdn", "own", "not_activated", "e" * 64, expected=v)

    def test_confirmation_is_frozen_separately_from_screen(self):
        self._use_local_lab()
        lab._dispatch_hub(["task", "create", "protocol", "--mode", "competitive", "--phase", "decode",
                           "--title", "test", "--blocks", "2", "--confirm-blocks", "6",
                           "--confirm-rounds", "9", "--confirm-noise-floor", "0.02"])
        task = hub.get_task("protocol")
        screen = task["workload"]
        formal = hub.confirmation(screen, task["confirmation"])
        self.assertEqual((screen["blocks"], formal["blocks"], formal["rounds"], formal["noise_floor"]),
                         (2, 6, 9, 0.02))
        hub.assert_workload_matches(task, formal, formal=True)
        for key, val in (("blocks", 5), ("rounds", 8), ("noise_floor", 0.01), ("input_len", 128)):
            with self.assertRaisesRegex(ValueError, key):
                hub.assert_workload_matches(task, dict(formal, **{key: val}), formal=True)

    def test_neutral_verification_workspace_cleanup_and_override(self):
        self._use_local_lab()
        self._candidate("gdn", workload={"blocks": 2})

        def neutral(run, arm, plan, **kwargs):
            # Includes clean R0/R1 and every later candidate arm, even with execute stubbed.
            with self.assertRaises(node.WorkspaceBusy):
                node.remove_workspace(plan["workspace"], self.node_cfg, force=True)
            save(run / f"{arm}.graph.json", GRAPH)
            _write_arm(run / f"{arm}.jsonl", n=plan["rounds"])

        with patch.object(lab, "doctor", return_value={"extensions": {}}), patch.object(lab, "execute", neutral):
            for name, keep in (("default", False), ("debug", True)):
                record = lab.verify_submission("gdn", agent="other", run_name=name, keep_workspace=keep,
                                               audit=name == "debug")
                self.assertEqual(record["verdict"], "within_noise")
                plan = lab.read(self.runs / name / "plan.json")
                self.assertEqual(plan["confirmation_decision"]["audit"], name == "debug")
                workspace = plan["workspace"]
                self.assertEqual((self.workspaces / workspace).exists(), keep)

    def test_verification_workspace_collision_cleanup_and_keep(self):
        self._use_local_lab()
        self._candidate("gdn")
        prefix = "x" * 57
        old = self.workspaces / ("verify-" + prefix) / "engine"
        old.mkdir(parents=True)
        (old / "important").write_text("preserve")
        with patch.object(lab, "doctor", side_effect=ValueError("stop before measurement")):
            for suffix in ("a", "b"):
                with self.assertRaisesRegex(ValueError, "stop before measurement"):
                    lab.verify_submission("gdn", run_name=prefix + suffix, keep_workspace=True)
            before = set(self.workspaces.glob("verify-*"))
            self.assertEqual(len(before), 3)
            with self.assertRaises(ValueError):
                lab.verify_submission("gdn", run_name=prefix + "c")
            self.assertEqual(before, set(self.workspaces.glob("verify-*")))
        self.assertEqual((old / "important").read_text(), "preserve")

    def test_verification_lease_across_clones(self):
        self._use_local_lab()
        self._candidate("gdn")
        remote, a, b = (self.root / name for name in ("lease.git", "server-a", "server-b"))
        subprocess.run(["git", "init", "-q", "--bare", "-b", "main", remote], check=True)
        _init_git_repo(a, {"README": "test"})
        shutil.copytree(self.hub_root, a / "hub")
        lab.git(a, "config", "user.name", "test")
        lab.git(a, "config", "user.email", "test@local")
        lab.git(a, "add", "hub")
        lab.git(a, "commit", "-qm", "candidate")
        lab.git(a, "remote", "add", "origin", remote)
        lab.git(a, "push", "-q", "-u", "origin", "main")
        subprocess.run(["git", "clone", "-q", remote, b], check=True)
        lab.git(b, "config", "user.name", "test")
        lab.git(b, "config", "user.email", "test@local")
        owner = node.identity(self.node_cfg)
        with self.assertRaisesRegex(RuntimeError, "interrupted"), hub.verification_lease("gdn", owner, hub_root=a / "hub"):
            lab.git(b, "pull", "-q", "--ff-only")
            self.assertEqual(hub.board(b / "hub")["tasks"][0]["stage"], "verifying")
            self.assertFalse(hub.explore(b / "hub")["suggested_next_actions"])
            with self.assertRaisesRegex(ValueError, "正在复验"), hub.verification_lease("gdn", owner, hub_root=b / "hub"):
                self.fail("duplicate verifier")
            # Simulate an unrelated push while the first node is still measuring.
            lab.git(b, "commit", "--allow-empty", "-qm", "other work")
            lab.git(b, "push", "-q")
            raise RuntimeError("interrupted")
        lab.git(b, "pull", "-q", "--ff-only")
        self.assertFalse(hub.active_verifications(b / "hub"))
        stale = b / "hub/verification_claims/old.json"
        hub._write_atomic(stale, {"submission_id": "gdn", "owner": owner, "expires_at": "2000-01-01T00:00:00Z"})
        lab.git(b, "add", str(stale))
        lab.git(b, "commit", "-qm", "stale lease")
        lab.git(b, "push", "-q")
        with patch.object(hub, "HUB", b / "hub"), patch.object(lab, "doctor", return_value={"extensions": {}}), \
                patch.object(lab, "execute", self._simulate):
            lab._dispatch_hub(["verify-submission", "gdn", "--run", "remote-verify", "--agent", "other"])
        lab.git(a, "pull", "-q", "--ff-only")
        self.assertEqual(hub.board(a / "hub")["tasks"][0]["stage"], "attest")
        self.assertFalse(hub.active_verifications(a / "hub"))
        self.assertFalse(lab.git(b, "status", "--porcelain"))

        # 1. Local preflight errors (e.g. existing run dir) must fail BEFORE pushing any Git lease commit.
        head_before = lab.git(b, "rev-parse", "HEAD").decode().strip()
        with patch.object(hub, "HUB", b / "hub"), self.assertRaisesRegex(ValueError, "本地实验目录已存在"):
            lab._dispatch_hub(["verify-submission", "gdn", "--run", "remote-verify", "--agent", "other"])
        self.assertEqual(lab.git(b, "rev-parse", "HEAD").decode().strip(), head_before)

        # 2. Rebase conflict on release must abort rebase, keep local measured commit, and raise clear error.
        lab.git(a, "pull", "-q", "--ff-only")
        with self.assertRaisesRegex(RuntimeError, "变基失败"), hub.verification_lease(
            "gdn", owner, hub_root=a / "hub"
        ) as lease_res:
            lab.git(b, "pull", "-q", "--ff-only")
            # Server B edits REPORT.md concurrently while A is measuring.
            (b / "hub/submissions/gdn/REPORT.md").write_text("concurrent-review-from-b\n")
            lab.git(b, "add", "hub/submissions/gdn/REPORT.md")
            lab.git(b, "commit", "-qm", "concurrent review")
            lab.git(b, "push", "-q")
            # Server A produces a verification result and conflicting REPORT.md update.
            (a / "hub/verifications/gdn__vconflict.json").write_text('{"verify_id": "vconflict"}\n')
            (a / "hub/submissions/gdn/REPORT.md").write_text("measured-report-from-a\n")
            lease_res["verify_id"] = "vconflict"
        self.assertFalse((a / ".git/rebase-merge").exists())
        self.assertFalse((a / ".git/rebase-apply").exists())
        self.assertTrue((a / "hub/verifications/gdn__vconflict.json").is_file())

        # 3. Body exception must NOT be masked even when release push fails (e.g. remote unreachable).
        for f in (b / "hub/verification_claims").glob("*.json"):
            f.unlink()
        lab.git(b, "add", "-A", "hub/verification_claims")
        lab.git(b, "commit", "-qm", "clear conflict lease")
        lab.git(b, "push", "-q")
        lab.git(a, "fetch", "origin", "main")
        lab.git(a, "reset", "--hard", "origin/main")
        with self.assertRaisesRegex(RuntimeError, "original-npu-crash"), hub.verification_lease(
            "gdn", owner, hub_root=a / "hub"
        ):
            lab.git(a, "remote", "set-url", "origin", str(self.root / "missing-remote.git"))
            raise RuntimeError("original-npu-crash")

    def test_remote_verification_id_rejected_before_lease_workspace_and_devices(self):
        self._use_local_lab()
        sub = self._candidate("gdn")
        self._candidate("moe")
        self._verification(sub, "from-other-node")
        self.assertFalse((self.runs / "from-other-node").exists())
        before = lab.evidence_files(self.hub_root)
        with (patch.object(hub, "verification_lease") as lease, patch.object(node, "temporary_workspace") as ws,
              patch.object(node, "acquire_devices") as devices, patch.object(lab, "execute") as launch):
            for mode in ("--claim", "--parallel", "--local-only"):
                with self.assertRaisesRegex(ValueError, "验证记录已存在"):
                    lab._main(["verify-submission", "gdn", "--run", "from-other-node", mode])
            with self.assertRaisesRegex(ValueError, "验证记录已存在"):
                lab.verify_submission("gdn", run_name="from-other-node", hub_root=self.hub_root)
            with self.assertRaisesRegex(ValueError, "验证记录已存在"):
                lab._main(["pipeline", "confirm", "gdn", "--run", "from-other-node", "--preview"])
            for mocked in (lease, ws, devices, launch):
                mocked.assert_not_called()
        self.assertEqual(before, lab.evidence_files(self.hub_root))
        self.assertFalse((self.runs / "from-other-node").exists())
        self.assertEqual(lab._preflight_verification("moe", run_name="from-other-node")[6], "from-other-node")
        with self.assertRaisesRegex(ValueError, "attest"):
            lab._preflight_verification("gdn", run_name="fresh")

    def test_imported_run_id_is_reserved_for_unambiguous_attribution(self):
        self._use_local_lab()
        sub = self._candidate("gdn")
        self._verification(sub, "imported")
        record = self.hub_root / "verifications/gdn__imported.json"
        imported = dict(lab.read(record), run_id="elsewhere")
        imported["binding_sha256"] = hub.verification_binding_sha256(imported)
        hub._write_atomic(record, imported)
        hub.validate_verification_record(imported, sub)
        with self.assertRaisesRegex(ValueError, "验证记录已存在"):
            lab._preflight_verification("gdn", run_name="elsewhere")
        with self.assertRaisesRegex(ValueError, "验证记录已存在"):
            self._verification(sub, "elsewhere")
        self.assertEqual(len(hub.list_verifications("gdn")), 1)

    def test_screen_submissions_isolated_and_bound(self):
        self._use_local_lab()
        decode = self._candidate("gdn")
        self._candidate("moe")
        with self.assertRaisesRegex(ValueError, "相同基线"):
            quick_submissions.screen(["gdn", "moe"], "0,1")
        with self.assertRaisesRegex(ValueError, "不重复"):
            quick_submissions.screen(["gdn", "gdn"], "0,1")
        hub.create_task("prefill", title="prefill", phase="prefill")
        hub.claim_task("prefill", author=node.identity(self.node_cfg))
        flag = decode["flag"]
        self._make_dev_run("prefill", self.seed_engine, flag, "ops/gdn.py", "prefill-fuse", f"# {flag}\n",
                           workload={"phase": "prefill", "primary": "ttft_s", "output_len": 1, "decode_steps": None})
        lab.submit_run("prefill", task_id="prefill", submission_id="prefill", pre_verify=True)
        Path(self.node_cfg["runtime_env"]).touch()
        groups = quick_submissions.pending_groups()
        self.assertEqual(sorted(len(g["submissions"]) for g in groups), [1, 2])
        before = lab.evidence_files(self.hub_root)
        calls = []

        def execute(run, arm, plan, *, engine, source=None):
            calls.append(arm)
            self.assertEqual(source is not None, arm == "R0")
            with node.acquire_devices(["0", "1"], {"run": run.name}, self.locks):
                self.assertEqual(len(node._HELD_LOCKS), 2)
                _write_arm(run / "0" / f"{arm}.jsonl", tokens=(1,), ttft=0.9 if candidate(arm) else 1.0)
                _write_arm(run / "1" / f"{arm}.jsonl", tokens=(1, 3) if candidate(arm) else (1, 2))

        with patch.object(lab, "doctor", return_value={"extensions": {}}), patch.object(lab, "execute", execute):
            folder = quick_submissions.screen(["prefill", "gdn"], "0,1")
        self.assertEqual(calls, ["R0", "00-0-B1"])
        summary = lab.read(folder / "quick.json")
        self.assertEqual(summary["separate_quick_starts"], 4)
        prefill, decode = summary["workloads"]
        self.assertAlmostEqual(prefill["gain_vs_R0"], 0.1)
        self.assertIsNone(decode["gain_vs_R0"])
        self.assertEqual(decode["next"], "inspect_tokens")
        self.assertFalse((folder / "manifest.json").exists() or (folder / "result.json").exists())
        self.assertEqual(lab.evidence_files(self.hub_root), before)
        self.assertFalse(list(self.workspaces.glob("screen-*")))
        self.assertEqual(node.inspect_locks(self.locks), {})

        def drift(run, arm, plan, **kwargs):
            execute(run, arm, plan, **kwargs)
            Path(self.node_cfg["runtime_env"]).write_text("changed")

        calls.clear()
        with (
            patch.object(lab, "doctor", return_value={"extensions": {}}),
            patch.object(lab, "execute", drift),
            self.assertRaisesRegex(ValueError, "环境或补丁"),
        ):
            quick_submissions.screen(["prefill", "gdn"], "0,1")
        self.assertEqual(calls, ["R0"])
        self.assertEqual(len(list(folder.parent.glob("*/failures.jsonl"))), 1)
        self.assertEqual(node.inspect_locks(self.locks), {})

    def _confirmation_screen(self, *, tpot=1.0, mismatch=False, drift=False, shared=False, ids=("gdn",), compact=True):
        def execute(run, arm, plan, **kwargs):
            on = candidate(arm)
            graph = dict(plan["engine"]["compilation_config"], max_cudagraph_capture_size=512) if compact else GRAPH
            save(run / f"{arm}.graph.json", graph)
            tokens = (1, 3) if on and mismatch else (1, 2)
            duration = tpot if on else 1.1 if arm == "R1" and drift else 1.
            for i, wl in enumerate(plan["screen_workloads"]):
                path = run / str(i) / f"{arm}.jsonl"
                if wl["phase"] == "prefill":
                    _write_arm(path, tokens=(1,), ttft=.97 if on else 1.)
                else:
                    _write_arm(path, tpot=duration, tokens=tokens)
            save(run / f"{arm}.command.json", {"exit_code": 0, "devices": "0,1", "process_s": 0.001,
                                               "source_kind": "candidate" if on else "clean",
                                               "commit": plan["environment"]["commit"],
                                               "arm": arm, "sweep": plan["sweep"]})
            save(run / f"{arm}.timing.json", {"engine_init_s": .0005, "warmup_s": .0001, "measurement_s": .0001})
            save(run / f"{arm}.settings.json", lab.read(run / "arms.json")["B1"] if on else plan["baseline"])

        with patch.object(lab, "execute", execute):
            return quick_submissions.screen(ids, "0,1", shared=shared, fast_start=compact, compact_graphs=compact)

    def _confirmation_candidate(self):
        self._use_local_lab()
        Path(self.node_cfg["runtime_env"]).touch()
        self.enterContext(patch.object(lab, "doctor", return_value={"extensions": {}}))
        self._candidate("gdn", workload={"blocks": 1, "input_len": 1024})

    def _interrupted(self):
        self._confirmation_candidate()
        sub, _ = hub.load_submission("gdn")
        run = self.runs / "interrupted"
        run.mkdir()
        plan = dict(hub.confirmation(sub["workload"]), mode="live", devices="0,1", verification_of="gdn",
                    submission_patch_sha256=sub["patch_sha256"], node={"agent_id": "other"})
        save(run / "plan.json", plan)
        save(run / "arms.json", {})
        return sub

    def _next_retry(self):
        return lab.progress.next_runs(self.runs, "interrupted", self.locks, hub.list_verifications(),
                                      cfg=self.node_cfg)[0]

    def _assert_blocked_before_resources(self, stage):
        before = lab.evidence_files(self.hub_root)
        with (patch.object(hub, "verification_lease") as lease, patch.object(node, "temporary_workspace") as ws,
              patch.object(node, "acquire_devices") as devices, patch.object(lab, "execute") as launch):
            row = self._next_retry()
            self.assertEqual((row["stage"], row["command"], row["needs_npu"]), (stage, None, False))
            preview = pipeline.confirmation_plan("gdn", None, "0,1", run_name="should-not-run")
            self.assertEqual((preview["stage"], preview["planned_starts"]), (stage, 0))
            for mode in ("--claim", "--local-only", "--parallel"):
                with self.assertRaisesRegex(ValueError, stage):
                    lab._main(["verify-submission", "gdn", "--run", "should-not-run", "--agent", "other",
                               mode, "--recheck-reason", "cannot override a veto"])
            with self.assertRaisesRegex(ValueError, stage):
                lab.verify_submission("gdn", run_name="should-not-run")
            for mocked in (lease, ws, devices, launch):
                mocked.assert_not_called()
        self.assertFalse((self.runs / "should-not-run").exists())
        self.assertEqual(before, lab.evidence_files(self.hub_root))

    def test_interrupted_verification_consults_current_evidence(self):
        sub = self._interrupted()
        self.assertIn("verify-submission gdn --run interrupted-retry", self._next_retry()["command"])
        self._verification(sub, "finished")
        self._assert_blocked_before_resources("attest")
        hub.add_note("failure", kind="dead_end", title="state", body="wrong slot", task_id="gdn",
                     run_id="failure", evidence_refs=["snapshot", "patch_sha256=" + sub["patch_sha256"]])
        hub.record_counterexample("gdn", "failure")
        self._assert_blocked_before_resources("revise")
        self.assertEqual(self._next_retry()["failures"], ["counterexample:failure"])
        hub.claim_task("gdn", author=node.identity(self.node_cfg))
        lab.submit_run("gdn", task_id="gdn", submission_id="newer", engine=node.workspace_engine("gdn", self.node_cfg),
                       pre_verify=True)
        self._assert_blocked_before_resources("superseded")
        self.assertEqual(pipeline.confirmation_plan("newer", None, "0,1")["stage"], "revise")

    def test_region_alert_blocks_dispatch_without_changing_formal_verdict(self):
        sub = self._interrupted()
        alerts = {"gdn": [{"trial": "trial-a", "cases": [{"case": "P1", "token_offset": 3}]}]}
        with patch.object(hub, "_region_alerts", return_value=alerts):
            self._assert_blocked_before_resources("inspect_tokens")
            self.assertEqual(hub.board()["mode_c_verification_queue"], [])
            self.assertEqual(self._next_retry()["token_alerts"], alerts["gdn"])
            self.assertEqual(hub.explore()["suggested_next_actions"][0]["stage"], "inspect_tokens")
            self.assertEqual(hub.evaluate_submission(sub, [], hub.get_task("gdn"))["stage"], "verify")
        self.assertTrue(self._next_retry()["needs_npu"])
        self._verification(sub, "finished", hit="verified_faster")
        with patch.object(hub, "_region_alerts", return_value=alerts), self.assertRaisesRegex(ValueError, "inspect_tokens"):
            hub.promote_submission("gdn")
        self.assertEqual(catalog.read("local"), [])

    def test_post_lease_rechecks_decision_and_lease_identity(self):
        sub = self._interrupted()
        claim = self.hub_root / "verification_claims/gdn__a.json"
        owner = node.identity(self.node_cfg)
        hub._write_atomic(claim, {"submission_id": "gdn", "expires_at": "2099-01-01T00:00:00+00:00",
                                  "owner": owner, "lease_id": "gdn__a"})
        with self.assertRaisesRegex(ValueError, "verifying"):
            lab._preflight_verification("gdn")
        self.assertEqual(self._next_retry()["stage"], "verifying")
        with self.assertRaisesRegex(ValueError, "租约"):
            lab._preflight_verification("gdn", lease_id="old")
        self.assertTrue(lab._preflight_verification("gdn", lease_id="gdn__a"))
        self._verification(sub, "late", hit="verified_faster")
        with self.assertRaisesRegex(ValueError, "promote"):
            lab.verify_submission("gdn", lease_id="gdn__a", run_name="cancelled")
        self.assertFalse((self.runs / "cancelled").exists())

    def test_quick_invalidated_during_claim_stops_before_workspace(self):
        self._confirmation_candidate()
        batch = self._confirmation_screen(tpot=.96)
        claim = self.hub_root / "verification_claims/gdn__a.json"

        def acquire(sid, owner, **kwargs):
            hub._write_atomic(claim, {"submission_id": sid, "expires_at": "2099-01-01T00:00:00+00:00",
                                      "owner": owner, "lease_id": "gdn__a"})
            Path(self.node_cfg["runtime_env"]).write_text("changed during claim")
            return lab.nullcontext({"lease_id": "gdn__a"})

        with (patch.object(hub, "verification_lease", side_effect=acquire) as lease,
              patch.object(node, "temporary_workspace") as ws, patch.object(node, "acquire_devices") as devices,
              self.assertRaisesRegex(ValueError, "脚本")):
            lab._main(["pipeline", "confirm", "gdn", "--run", "cancelled", "--devices", "0,1", "--claim",
                       "--quick-batch", str(batch), "--audit"])
        lease.assert_called_once()
        ws.assert_not_called()
        devices.assert_not_called()
        self.assertFalse((self.runs / "cancelled").exists())

    def test_confirmation_keeps_latest_independent_per_protocol(self):
        sub = self._interrupted()
        self._verification(sub, "two", "within_noise", gain=.001)
        self.assertEqual(lab._verification_plan("gdn", blocks=4)[1]["planned_starts"], 20)
        self._verification(sub, "four", "within_noise", gain=.002, blocks=4)
        for blocks, expected in ((2, "two"), (4, "four")):
            status = lab._verification_plan("gdn", blocks=blocks)[1]
            self.assertEqual(status["latest_independent"]["verify_id"], expected)
            self.assertEqual((status["stage"], status["planned_starts"]), ("retest", 0))
        self.assertEqual(hub.board()["summary"]["retest_planned_starts"], 0)
        self.assertEqual(self._next_retry()["stage"], "defer")
        self.assertEqual(lab._verification_plan("gdn", rounds=7)[1]["planned_starts"], 12)
        # A real failure remains a veto even when the run used another protocol.
        self._verification(sub, "failure", "regression", gain=-.1, blocks=4)
        self.assertEqual(lab._verification_plan("gdn", audit=True)[1]["recommendation"], "blocked")

    def test_confirmation_requires_matching_quick_runtime(self):
        from tools import quick_value

        sub = self._interrupted()
        self._verification(sub, "neutral", "within_noise", gain=.001)
        with patch.dict(os.environ, HCCL_OP_EXPANSION_MODE="AIV"):
            root = self._confirmation_screen(tpot=.96)
            self.assertEqual(pipeline.confirmation_plan("gdn", [root], "0,1")["planned_starts"], 12)
            for change in (patch.dict(lab.NODE_CFG, vllm_plugins="other"),
                           patch.dict(os.environ, HCCL_OP_EXPANSION_MODE="CCU_SCHED")):
                with change, self.assertRaisesRegex(ValueError, "运行环境"):
                    lab._preflight_verification("gdn", batches=[root], audit=True)
            # Older batches can still be replayed for cost accounting only.
            plan = lab.read(root / "plan.json")
            plan.pop("profile_runtime")
            hub._write_atomic(root / "plan.json", plan)
            self.assertEqual(quick_value.load_batch(root)["starts"], 2)
            with self.assertRaisesRegex(ValueError, "运行环境"):
                pipeline.confirmation_plan("gdn", [root], "0,1")

    def test_confirmation_uses_requested_hub_for_quick_patch_check(self):
        sub = self._interrupted()
        root = self._confirmation_screen(tpot=.96)
        other = self.root / "other-hub"
        with patch.object(hub, "HUB", other):
            hub.create_task("gdn", title="other", phase="decode", mode="solo", target="ops/gdn.py")
            hub.claim_task("gdn", author=node.identity(self.node_cfg))
            engine = node.prepare_workspace("other", catalog.read("baseline"), cfg=self.node_cfg,
                                            seed_repo=self.seed_engine)
            self._make_dev_run("other", engine, "qwen35_gdn", "ops/gdn.py", "gdn", "# other patch\n",
                               workload={"blocks": 1, "input_len": 1024})
            lab.submit_run("other", task_id="gdn", submission_id="gdn", engine=engine, pre_verify=True)
            alt, _ = hub.load_submission("gdn")
            self.assertNotEqual(sub["patch_sha256"], alt["patch_sha256"])
            self._verification(alt, "neutral", "within_noise", gain=.001)
            self.assertEqual(lab._preflight_verification("gdn", batches=[root],
                                                         hub_root=self.hub_root)[-1]["planned_starts"], 12)
        self.assertEqual(lab._verification_plan("gdn", hub_root=other)[1]["planned_starts"], 0)
        with self.assertRaisesRegex(ValueError, "补丁或负载不匹配"):
            lab._preflight_verification("gdn", hub_root=other, batches=[root])

    def test_noisy_retest_requires_audit_or_comparable_quick_and_preserves_formal_protocol(self):
        sub = self._interrupted()
        self._verification(sub, "neutral", "within_noise", gain=.001)
        plan = pipeline.confirmation_plan("gdn", None, "0,1")
        self.assertEqual((plan["stage"], plan["defer_reason"], plan["planned_starts"]),
                         ("retest", "independent_within_noise", 0))
        self.assertEqual(plan["latest_independent"]["verify_id"], "neutral")
        summary = hub.board()["summary"]
        self.assertEqual((summary["retest_planned_starts"], summary["retest_deferred_starts"]), (0, 12))
        retry = self._next_retry()
        self.assertEqual((retry["stage"], retry["needs_npu"]), ("defer", False))
        with self.assertRaisesRegex(ValueError, "暂缓"):
            lab.verify_submission("gdn", run_name="skip", recheck_reason="not an audit")
        self.assertFalse((self.runs / "skip").exists())
        # An unlocked, different protocol must not inherit a noise decision.
        self.assertEqual(lab._verification_plan("gdn", blocks=4)[1]["planned_starts"], 20)
        self.assertEqual(pipeline.confirmation_plan("gdn", None, "0,1", audit=True)["planned_starts"], 12)
        strong = self._confirmation_screen(tpot=.96)
        with patch.object(lab, "execute", side_effect=self._simulate) as launch, patch.object(lab, "_print_json"):
            lab._main(["pipeline", "confirm", "gdn", "--local-only", "--devices", "0,1",
                       "--run", "strong", "--quick-batch", str(strong)])
        self.assertEqual([call.args[1] for call in launch.call_args_list], schedule(2))
        decision = lab.read(self.runs / "strong/plan.json")["confirmation_decision"]
        self.assertEqual((decision["recommendation"], decision["audit"]), ("confirm", False))
        self.assertTrue(decision["observations"][0]["batch_id"])

    def test_confirmation_preview_and_defer_before_lease_then_audit_in_full(self):
        self._confirmation_candidate()
        root = self._confirmation_screen(tpot=.99)
        args = ["pipeline", "confirm", "gdn", "--quick-batch", str(root), "--devices", "0,1", "--run", "audit"]
        before = lab.evidence_files(self.hub_root)
        with (
            patch.object(hub, "verification_lease") as lease,
            patch.object(node, "prepare_workspace") as prepare,
            patch.object(node, "acquire_devices") as devices,
            patch.object(lab, "_print_json") as output,
        ):
            lab._main([*args, "--preview"])
            plan, = output.call_args.args
            self.assertEqual((plan["recommendation"], plan["planned_starts"], plan["formal_starts"]), ("defer", 0, 12))
            self.assertIsNone(plan["acceptance_passed"])
            with self.assertRaisesRegex(ValueError, "暂缓"):
                lab._main([*args, "--claim"])
            lease.assert_not_called()
            prepare.assert_not_called()
            devices.assert_not_called()
        self.assertFalse((self.runs / "audit").exists())
        self.assertEqual(before, lab.evidence_files(self.hub_root))
        with (patch.object(lab, "execute", side_effect=self._simulate) as launch, patch.object(lab, "_print_json"),
              patch.object(pipeline, "confirmation_rows", wraps=pipeline.confirmation_rows) as replay):
            lab._main([*args, "--audit", "--local-only", "--keep-workspace"])
        replay.assert_called_once()
        self.assertEqual([call.args[1] for call in launch.call_args_list], schedule(2))
        formal = lab.read(self.runs / "audit/plan.json")
        self.assertEqual(formal["engine"], lab.engine_config())
        self.assertNotIn("quick", formal)
        decision = formal["confirmation_decision"]
        self.assertEqual((decision["defer_reason"], decision["audit"]), ("quick_within_floor", True))
        self.assertTrue(node.workspace_engine(formal["workspace"], self.node_cfg).exists())

    def test_confirmation_preview_checks_lease_again_before_allocation_even_on_audit(self):
        self._confirmation_candidate()
        root = self._confirmation_screen(tpot=.96)
        args = ["pipeline", "confirm", "gdn", "--devices", "0,1", "--run", "v1"]
        with patch.object(lab, "_print_json") as output:
            lab._main([*args, "--preview"])
        plan, = output.call_args.args
        self.assertEqual((plan["stage"], plan["planned_starts"], plan["observations"]), ("verify", 12, []))
        lease = self.hub_root / "verification_claims/gdn__remote.json"
        hub._write_atomic(lease, {"submission_id": "gdn", "expires_at": "2099-01-01T00:00:00+00:00"})
        before = lab.evidence_files(self.hub_root)
        with patch.object(hub, "verification_lease") as lease_call, patch.object(node, "temporary_workspace") as ws:
            for extra in ([], ["--quick-batch", str(root), "--audit"]):
                for mode in ("--claim", "--local-only"):
                    with self.assertRaisesRegex(ValueError, "verifying"):
                        lab._main([*args, mode, *extra])
            lease_call.assert_not_called()
            ws.assert_not_called()
        self.assertFalse((self.runs / "v1").exists())
        self.assertEqual(lab.evidence_files(self.hub_root), before)
        hub._write_atomic(lease, dict(lab.read(lease), expires_at="2000-01-01T00:00:00+00:00"))
        self.assertEqual(pipeline.confirmation_plan("gdn", [root], "0,1")["planned_starts"], 12)

    def test_confirmation_routes_positive_measurement_to_attribution_and_promotion(self):
        self._confirmation_candidate()
        root = self._confirmation_screen(tpot=.96)
        sub, _ = hub.load_submission("gdn")
        self._verification(sub, "measured")
        for stage in ("attest", "promote"):
            plan = pipeline.confirmation_plan("gdn", [root], "0,1", audit=True)
            self.assertEqual(plan["blocked_by"], [stage])
            self.assertEqual((plan["recommendation"], plan["planned_starts"]), ("blocked", 0))
            if stage == "attest":
                self._verification(sub, "with-proof", hit="verified_faster")
        hub.promote_submission("gdn")
        self.assertEqual(pipeline.confirmation_plan("gdn", None, "0,1")["blocked_by"], ["promoted"])

    def test_confirmation_follows_board_for_replaced_closed_and_competing_submissions(self):
        self._confirmation_candidate()
        hub.claim_task("gdn", author=node.identity(self.node_cfg))
        ws = node.workspace_engine("gdn", self.node_cfg)
        lab.submit_run("gdn", task_id="gdn", submission_id="newer", engine=ws, pre_verify=True)
        task = hub.get_task("gdn")
        path = self.hub_root / "tasks/gdn.json"
        self.assertEqual([s["submission_id"] for s in hub.board()["submission_actions"]], ["newer"])
        self.assertEqual(pipeline.confirmation_plan("gdn", None, "0,1")["blocked_by"], ["superseded"])
        self.assertEqual(pipeline.confirmation_plan("newer", None, "0,1")["planned_starts"], 12)
        hub._write_atomic(path, dict(task, mode="competitive"))
        self.assertEqual(len(hub.board()["submission_actions"]), 2)
        self.assertEqual(pipeline.confirmation_plan("gdn", None, "0,1")["planned_starts"], 12)
        hub._write_atomic(path, dict(task, status="closed"))
        self.assertEqual(pipeline.confirmation_plan("newer", None, "0,1")["blocked_by"], ["closed"])

    def test_confirmation_preview_does_not_refresh_saved_workspace_or_write_hub(self):
        self._confirmation_candidate()
        overlay = node.workspace_engine("gdn", self.node_cfg) / ".git/registry"
        shutil.copytree(self.registry, overlay, dirs_exist_ok=True)
        hub._write_atomic(overlay / "baseline.json", dict(catalog.read("baseline"), version="v1"))
        recipe = {"version": "v1", "development": self.base_commit, "switches_sha256": hub.canonical_sha256(catalog.switches())}
        hub._write_atomic(self.hub_root / "baselines/v1.json", dict(recipe, sha256=hub.canonical_sha256(recipe)))
        hub._write_atomic(self.registry / "local.json", [
            {"id": "new", "base_commit": self.base_commit, "patch_only": True, "flags": ["qwen35_new"]}])
        before = lab.evidence_files(overlay), lab.evidence_files(self.hub_root)
        with patch.object(lab, "_print_json") as output:
            lab._main(["pipeline", "confirm", "gdn", "--workspace", "gdn", "--devices", "0,1", "--preview"])
        self.assertEqual(output.call_args.args[0]["planned_starts"], 12)
        self.assertEqual(before, (lab.evidence_files(overlay), lab.evidence_files(self.hub_root)))
        self.assertEqual(catalog.REGISTRY, self.registry)
        with pipeline.workspace("gdn"):
            self.assertEqual(catalog.read("local")[0]["id"], "new")

    def test_confirmation_mixed_observations_keep_positive_and_reject_duplicate(self):
        self._confirmation_candidate()
        weak = self._confirmation_screen(tpot=1.2)
        strong = self._confirmation_screen(tpot=.98, shared=True)
        plan = pipeline.confirmation_plan("gdn", [weak, strong], "0,1")
        self.assertEqual((plan["recommendation"], plan["planned_starts"]), ("confirm", 12))
        self.assertEqual(plan["observed_batch_starts"], 5)
        self.assertEqual(plan["observed_batch_card_minutes"], sum(r["batch_card_minutes"] for r in plan["observations"]))
        with patch.object(lab, "_dispatch_hub") as dispatch:
            lab._main(["pipeline", "confirm", "gdn", "--quick-batch", str(weak), "--claim",
                       "--quick-batch", str(strong), "--run", "actual", "--devices", "0,1"])
            dispatch.assert_called_once_with(["verify-submission", "gdn", "--quick-batch", str(weak), "--claim",
                                              "--quick-batch", str(strong), "--run", "actual", "--devices", "0,1"])
        copy = self.root / "copy"
        shutil.copytree(weak, copy)
        with self.assertRaisesRegex(ValueError, "不重复"):
            pipeline.confirmation_plan("gdn", [weak, copy], "0,1")

    def test_confirmation_same_patch_selects_only_the_requested_workload(self):
        self._confirmation_candidate()
        hub.create_task("prefill", title="prefill", phase="prefill")
        hub.claim_task("prefill", author=node.identity(self.node_cfg))
        self._make_dev_run("prefill", self.seed_engine, "qwen35_gdn", "ops/gdn.py", "prefill", "# qwen35_gdn\n",
                           workload={"phase": "prefill", "primary": "ttft_s", "output_len": 1, "decode_steps": None})
        lab.submit_run("prefill", task_id="prefill", submission_id="prefill", pre_verify=True)
        root = self._confirmation_screen(ids=("prefill", "gdn"), compact=False)
        prefill = pipeline.confirmation_plan("prefill", [root], "0,1")
        decode = pipeline.confirmation_plan("gdn", [root], "0,1")
        self.assertEqual(prefill["observations"][0]["batch_id"], decode["observations"][0]["batch_id"])
        self.assertEqual(prefill["patch_sha256"], decode["patch_sha256"])
        self.assertEqual((prefill["recommendation"], prefill["planned_starts"]), ("confirm", 24))
        self.assertEqual((decode["recommendation"], decode["planned_starts"]), ("defer", 0))
        (root / "R0.graph.json").unlink()
        blocked = pipeline.confirmation_plan("prefill", [root], "0,1", audit=True)
        self.assertEqual(blocked["observations"][0]["next"], "incomparable_graph")
        self.assertEqual(blocked["planned_starts"], 0)

    def test_confirmation_audit_cannot_override_mismatch_or_drift(self):
        self._confirmation_candidate()
        for options, reason in (({"mismatch": True}, "inspect_tokens"),
                                ({"drift": True, "shared": True}, "unstable_reference")):
            root = self._confirmation_screen(**options)
            plan = pipeline.confirmation_plan("gdn", [root], "0,1", audit=True)
            self.assertEqual((plan["recommendation"], plan["planned_starts"]), ("blocked", 0))
            self.assertEqual(plan["observations"][0]["next"], reason)
            with patch.object(hub, "verification_lease") as lease, self.assertRaisesRegex(ValueError, "不可比"):
                lab._main(["pipeline", "confirm", "gdn", "--quick-batch", str(root), "--claim",
                           "--devices", "0,1", "--audit"])
            lease.assert_not_called()

    def test_confirmation_rejects_wrong_submission_environment_and_edited_summary(self):
        self._confirmation_candidate()
        self._candidate("moe")
        root = self._confirmation_screen()
        with self.assertRaisesRegex(ValueError, "未包含提交"):
            pipeline.confirmation_plan("moe", [root], "0,1")
        with self.assertRaisesRegex(ValueError, "设备"):
            pipeline.confirmation_plan("gdn", [root], "1,0")
        runtime = Path(self.node_cfg["runtime_env"])
        runtime.write_text("changed")
        with self.assertRaisesRegex(ValueError, "脚本"):
            pipeline.confirmation_plan("gdn", [root], "0,1")
        runtime.write_text("")
        model = self.model_dir / "tokenizer.json"
        model.write_text("changed")
        with self.assertRaisesRegex(ValueError, "环境已变化"):
            pipeline.confirmation_plan("gdn", [root], "0,1")
        model.write_text("{}")
        summary = lab.read(root / "quick.json")
        summary["workloads"][0]["gain_vs_R0"] = .4
        (root / "quick.json").write_text(json.dumps(summary))
        with self.assertRaisesRegex(ValueError, "逐请求复算"):
            pipeline.confirmation_plan("gdn", [root], "0,1", audit=True)

    def test_confirmation_blocks_known_failure_and_wrong_source(self):
        self._confirmation_candidate()
        root = self._confirmation_screen(tpot=.95)
        sub, _ = hub.load_submission("gdn")
        hub.add_note("failure", kind="dead_end", title="state", body="wrong slot",
                     task_id="gdn", run_id="regression", evidence_refs=["snapshot", "patch_sha256=" + sub["patch_sha256"]])
        hub.record_counterexample("gdn", "failure")
        plan = pipeline.confirmation_plan("gdn", [root], "0,1", audit=True)
        self.assertEqual(plan["failures"], ["counterexample:failure"])
        self.assertEqual((plan["recommendation"], plan["planned_starts"]), ("blocked", 0))
        command = root / "R0.command.json"
        command.write_text(json.dumps(dict(lab.read(command), source_kind="candidate")))
        with self.assertRaisesRegex(ValueError, "源码"):
            pipeline.confirmation_plan("gdn", [root], "0,1")

    def test_quick_checks_inline_submission_evidence(self):
        self._use_local_lab()
        self._candidate("gdn")
        path = self.hub_root / "submissions/gdn/submission.json"
        original = lab.read(path)
        legacy = lab.read(path)
        del legacy["evidence_digests"]["inline_sha256"]
        legacy["binding_sha256"] = hub.submission_binding_sha256(legacy)
        for sub in (original, legacy):
            path.write_text(json.dumps(sub))
            quick_submissions.load_groups(["gdn"], False)
            for field, key in (("change", "test"), ("diagnosis", "method"), ("review", "target")):
                with self.subTest(legacy=sub is legacy, field=field):
                    altered = {**sub, field: {**sub[field], key: ""}}
                    path.write_text(json.dumps(altered))
                    with self.assertRaisesRegex(ValueError, "提交.*校验失败"):
                        quick_submissions.load_groups(["gdn"], False)
        unbound = dict(original, schema_version=2)
        del unbound["binding_sha256"]
        path.write_text(json.dumps(unbound))
        with self.assertRaisesRegex(ValueError, "绑定"):
            quick_submissions.load_groups(["gdn"], False)

    def test_legacy_submission_accepts_compact_json_only_with_original_hash(self):
        self._use_local_lab()
        self._candidate("gdn")
        path = self.hub_root / "submissions/gdn/submission.json"
        legacy = lab.read(path)
        del legacy["evidence_digests"]["inline_sha256"]
        legacy["change"]["test"] = "数值测试通过"
        for raw in (
            json.dumps(legacy["change"], ensure_ascii=False, separators=(",", ":")) + "\n",
            json.dumps(legacy["change"]),
            json.dumps(legacy["change"], indent=4) + "\n",
        ):
            with self.subTest(raw=raw):
                change = self.runs / "gdn/change.json"
                change.write_text(raw)
                legacy["change_sha256"] = digest(change)
                legacy["evidence_digests"]["files"]["change.json"] = digest(change)
                legacy["binding_sha256"] = hub.submission_binding_sha256(legacy)
                path.write_text(json.dumps(legacy))
                quick_submissions.load_groups(["gdn"], False)
                lab._preflight_verification("gdn")
                altered = dict(legacy, change=dict(legacy["change"], test="替换测试说明"))
                path.write_text(json.dumps(altered))
                with self.assertRaisesRegex(ValueError, "change 内容校验失败"):
                    hub.load_submission("gdn")

    def _planned_quick_fixture(self):
        self._use_local_lab()
        Path(self.node_cfg["runtime_env"]).touch()
        prefill = {"phase": "prefill", "primary": "ttft_s", "output_len": 1, "decode_steps": None}
        targets = [("prefill", "a", prefill), ("b", "b", {}), ("c", "c", {"noise_floor": .02}),
                   ("d", "d", {}), ("decode", "a", {})]
        for name, flag, changes in targets:
            hub.create_task(name, title=name, phase=changes.get("phase", "decode"))
            hub.claim_task(name, author=node.identity(self.node_cfg))
            ws = node.prepare_workspace(name, catalog.read("baseline"), cfg=self.node_cfg, seed_repo=self.seed_engine)
            self._make_dev_run(name, ws, f"qwen35_{flag}", "ops/gdn.py", name, f"# {flag}\n", workload=changes)
            lab.submit_run(name, task_id=name, submission_id=name, engine=ws, pre_verify=True)
        launches = []
        before = lab.evidence_files(self.hub_root)

        def execute(run, arm, plan, **kwargs):
            self.assertEqual(len(node._HELD_LOCKS), 2)
            launches.append((arm, [w["phase"] for w in plan["screen_workloads"]]))
            save(run / f"{arm}.graph.json", GRAPH)
            save(run / f"{arm}.command.json", {"exit_code": 0, "devices": "0,1", "process_s": .001})
            save(run / f"{arm}.timing.json", {"engine_init_s": .0005, "warmup_s": .0001, "measurement_s": .0001})
            settings = lab.read(run / "arms.json")["B1"] if candidate(arm) else plan["baseline"]
            save(run / f"{arm}.settings.json", settings)
            for i, workload in enumerate(plan["screen_workloads"]):
                tokens = (1,) if workload["phase"] == "prefill" else (1, 2)
                _write_arm(run / str(i) / f"{arm}.jsonl", tokens=tokens)

        self.enterContext(patch.object(lab, "doctor", return_value={"extensions": {}}))
        return [name for name, _, _ in targets], execute, launches, before

    def test_planned_quick_graph_count_matches_confirmation_on_single_batches(self):
        from tools import quick_batches

        self._confirmation_candidate()
        folder = self._confirmation_screen(tpot=.9, compact=False)
        path = folder / "00-0-B1.graph.json"
        for graph in (GRAPH, dict(GRAPH, cudagraph_capture_sizes=[1, 2, 4, 8, 16]), None):
            with self.subTest(graph=graph):
                if graph is None:
                    path.unlink()
                else:
                    path.write_text(json.dumps(graph))
                with patch.object(quick_submissions, "screen", return_value=folder):
                    result = quick_batches.run(["gdn"], "0,1")
                preview = pipeline.confirmation_plan("gdn", [folder], "0,1")
                row, = result["batches"][0]["rows"]
                self.assertEqual(row["next"], preview["observations"][0]["next"])
                self.assertEqual(result["comparable"], int(graph == GRAPH))
                self.assertGreater(result["card_minutes"], 0)
                if graph != GRAPH:
                    self.assertEqual(row["next"], "incomparable_graph")
                    self.assertIsNone(row["gain"])
                    self.assertIsNone(result["card_minutes_per_comparable"])
                    self.assertEqual(preview["planned_starts"], 0)

    def test_planned_quick_uses_only_requested_workloads_and_replays_both_batches(self):
        from tools import quick_batches

        ids, execute, launches, before = self._planned_quick_fixture()
        with patch.object(lab, "execute", execute):
            report = quick_batches.run(ids, "0,1", fast_start=True)
        self.assertNotIn("this_invocation", report)
        self.assertEqual([arm for arm, _ in launches], ["R0", "00-0-B1", "00-0-B1", "00-0-B1", "R1", "R0", "00-0-B1"])
        self.assertEqual([len(cases) for _, cases in launches], [2, 2, 1, 1, 2, 1, 1])
        self.assertEqual(launches[0][1], ["decode", "prefill"])
        self.assertEqual(report["comparable"], 5)
        self.assertEqual(report["engine_starts"], 7)
        self.assertEqual(lab.evidence_files(self.hub_root), before)
        self.assertEqual(node.inspect_locks(self.locks), {})

    def test_named_quick_retry_reuses_only_whole_replayed_batches(self):
        from tools import quick_batches

        ids, execute, launches, before = self._planned_quick_fixture()
        root = self.runs / ".quick"
        options = {"fast_start": True, "request_id": "lost-reply"}

        def interrupt(run, arm, plan, **kwargs):
            if len(launches) == 6:
                raise RuntimeError("incomplete second batch")
            execute(run, arm, plan, **kwargs)

        with patch.object(lab, "execute", interrupt), self.assertRaisesRegex(RuntimeError, "incomplete"):
            quick_batches.run(ids, "0,1", **options)
        self.assertEqual(len(launches), 6)
        self.assertEqual(len(lab.read(root / "requests/lost-reply/state.json")["completed"]), 1)
        shared = lab.evidence_files(root / "shared")
        launches.clear()
        with patch.object(lab, "execute", execute):
            report = quick_batches.run(ids, "0,1", **options)
        self.assertEqual([label for label, _ in launches], ["R0", "00-0-B1"])
        self.assertEqual([batch["reused"] for batch in report["batches"]], [True, False])
        self.assertEqual(report["engine_starts"], 7)
        self.assertEqual(report["this_invocation"], {"engine_starts": 2, "reused_batches": 1,
                                                      "card_minutes": report["batches"][1]["card_minutes"]})
        self.assertEqual(lab.evidence_files(root / "shared"), shared)
        self.assertEqual(len(list((root / "submissions").glob("trial-*"))), 2)

        receipts = lab.evidence_files(root)
        with (patch.object(lab, "execute") as launch, patch.object(node, "acquire_devices") as lock,
              patch.object(node, "temporary_workspace") as workspace):
            retry = quick_batches.run(ids, "0,1", **options)
            launch.assert_not_called()
            lock.assert_not_called()
            workspace.assert_not_called()
        self.assertEqual(retry["this_invocation"], {"engine_starts": 0, "reused_batches": 2, "card_minutes": 0})
        self.assertEqual(retry["card_minutes"], report["card_minutes"])
        self.assertEqual(retry["comparable"], report["comparable"])
        for previous, current in zip(report["batches"], retry["batches"], strict=True):
            self.assertEqual(previous["batch_id"], current["batch_id"])
            self.assertEqual(previous["rows"], current["rows"])
        self.assertEqual(lab.evidence_files(root), receipts)
        self.assertEqual(lab.evidence_files(self.hub_root), before)
        self.assertEqual(node.inspect_locks(self.locks), {})

    def test_named_quick_retry_is_not_a_second_confirmation_observation(self):
        from tools import quick_batches

        self._confirmation_candidate()
        weak = self._confirmation_screen(tpot=1.2)
        strong = self._confirmation_screen(tpot=.98)
        options = {"fast_start": True, "compact_graphs": True}
        with patch.object(quick_submissions, "screen", side_effect=[weak, strong]) as screen:
            results = [quick_batches.run(["gdn"], "0,1", request_id=name, **options)
                       for name in ("first", "first", "second")]
        self.assertEqual(screen.call_count, 2)
        self.assertEqual([row["this_invocation"]["engine_starts"] for row in results], [2, 0, 2])
        original, replay, fresh = [Path(row["batches"][0]["path"]) for row in results]
        self.assertEqual(pipeline.confirmation_plan("gdn", [replay], "0,1")["recommendation"], "defer")
        with self.assertRaisesRegex(ValueError, "不重复"):
            pipeline.confirmation_plan("gdn", [original, replay], "0,1")
        self.assertEqual(pipeline.confirmation_plan("gdn", [replay, fresh], "0,1")["recommendation"], "confirm")

    def test_named_quick_does_not_record_a_batch_that_changed_during_replay(self):
        from tools import quick_batches, quick_value

        ids, execute, launches, _ = self._planned_quick_fixture()
        replay = quick_value.load_batch

        def change_after_read(folder):
            result = replay(folder)
            (folder / "baseline/0/R0.jsonl").write_bytes(b"")
            return result

        with (patch.object(lab, "execute", execute), patch.object(quick_value, "load_batch", change_after_read),
              self.assertRaisesRegex(ValueError, "证据已变化")):
            quick_batches.run(ids, "0,1", request_id="race", fast_start=True)
        self.assertEqual(len(launches), 5)
        self.assertEqual(lab.read(self.runs / ".quick/requests/race/state.json")["completed"], [])

    def test_named_quick_rejects_drift_or_damaged_state_before_another_launch(self):
        from tools import quick_batches

        ids, execute, launches, _ = self._planned_quick_fixture()
        options = {"fast_start": True, "request_id": "same"}
        with patch.object(lab, "execute", execute):
            first = quick_batches.run(ids, "0,1", **options)
        self.assertEqual(first["this_invocation"]["engine_starts"], len(launches))
        launch = self.enterContext(patch.object(lab, "execute"))
        with self.assertRaisesRegex(ValueError, "新请求编号"):
            quick_batches.run(ids[::-1], "0,1", **options)
        with self.assertRaisesRegex(ValueError, "新请求编号"):
            quick_batches.run(ids, "1,0", **options)
        with self.assertRaisesRegex(ValueError, "新请求编号"):
            quick_batches.run(ids, "0,1", request_id="same")
        with patch.object(lab, "doctor", return_value={"extensions": {"other": "digest"}}), \
                self.assertRaisesRegex(ValueError, "新请求编号"):
            quick_batches.run(ids, "0,1", **options)
        runtime = Path(self.node_cfg["runtime_env"])
        runtime.write_text("changed")
        with self.assertRaisesRegex(ValueError, "新请求编号"):
            quick_batches.run(ids, "0,1", **options)
        runtime.write_text("")
        path = Path(first["batches"][0]["path"]) / "baseline/0/R0.jsonl"
        original = path.read_bytes()
        path.write_bytes(original + b" ")
        with self.assertRaisesRegex(ValueError, "证据已变化"):
            quick_batches.run(ids, "0,1", **options)
        path.write_bytes(original)
        state = self.runs / ".quick/requests/same/state.json"
        state.write_text(json.dumps(dict(lab.read(state), completed=[])))
        with self.assertRaisesRegex(ValueError, "记录校验失败"):
            quick_batches.run(ids, "0,1", **options)
        launch.assert_not_called()

    def test_shared_quick_references_and_text_control(self):
        self._use_local_lab()
        Path(self.node_cfg["runtime_env"]).touch()
        self._candidate("gdn")
        self._candidate("moe")
        # The same patch also targets another phase. Its two workloads
        # share one B1 and the Decode reference is measured only once.
        hub.create_task("prefill", title="prefill", phase="prefill")
        hub.claim_task("prefill", author=node.identity(self.node_cfg))
        self._make_dev_run("prefill", self.seed_engine, "qwen35_gdn", "ops/gdn.py", "prefill", "# qwen35_gdn\n",
                           workload={"phase": "prefill", "primary": "ttft_s", "output_len": 1, "decode_steps": None})
        lab.submit_run("prefill", task_id="prefill", submission_id="prefill", pre_verify=True)
        before = lab.evidence_files(self.hub_root)
        launches = []
        engines = {}

        def execute(run, arm, plan, *, source, engine):
            name = run.name
            workspaces = list(self.workspaces.glob("screen-*"))
            self.assertEqual(len(workspaces), 2)
            for pending in workspaces:
                with self.assertRaises(node.WorkspaceBusy):
                    node.remove_workspace(pending.name, self.node_cfg, force=True)
            save(run / f"{arm}.graph.json", GRAPH)
            self.assertEqual(source is not None, arm in ("R0", "R1"))
            self.assertEqual(plan["engine"].get("language_model_only", False), name != "default")
            self.assertEqual(plan["engine"]["safetensors_load_strategy"], "lazy")
            self.assertFalse(plan["engine"]["enable_prefix_caching"])
            owner = {"run": name, "sweep": plan["sweep"]}
            with node.acquire_devices(["0", "1"], owner, self.locks):
                self.assertEqual(len(node._HELD_LOCKS), 2)
                launches.append((name, arm, len(plan["screen_workloads"])))
                engines[name] = source or engine
                for i, wl in enumerate(plan["screen_workloads"]):
                    tokens = (1,) if wl["phase"] == "prefill" else (1, 2)
                    if arm == "R1" and wl["phase"] == "prefill":
                        tokens = (2,)
                    if name == "candidate-01":
                        self.assertEqual(lab.digest(run / str(i) / "R0.jsonl"),
                                         lab.digest(run.parent / "baseline/1/R0.jsonl"))
                    _write_arm(run / str(i) / f"{arm}.jsonl", tokens=tokens, tpot=0.9 if candidate(arm) else 1)
                save(run / f"{arm}.command.json", {"process_s": 200})
                save(run / f"{arm}.timing.json", {"engine_init_s": 150})

        with patch.object(lab, "doctor", return_value={"extensions": {}}), patch.object(lab, "execute", execute):
            folder = quick_submissions.screen(["prefill", "moe", "gdn"], "0,1", shared=True,
                                             check_text=True, lazy_weights=True)
        self.assertEqual(lab.read(folder / "quick.json")["safetensors_load_strategy"], "lazy")
        self.assertNotIn("safetensors_load_strategy", lab.engine_config())
        self.assertEqual(launches, [
            ("default", "R0", 2), ("baseline", "R0", 2), ("candidate-00", "00-0-B1", 2),
            ("candidate-01", "00-0-B1", 1), ("baseline", "R1", 2),
        ])
        self.assertEqual(engines["default"], engines["baseline"])
        self.assertEqual(len(set(engines.values())), 3)
        self.assertTrue(lab.read(folder / "text_check.json")["tokens_match"])
        summary = lab.read(folder / "quick.json")
        self.assertEqual(summary["engine_starts"], 5)
        self.assertEqual(len(summary["graph_sha256"]), 4)
        lab.validate_files(folder, summary["graph_sha256"])
        a, b, c = summary["workloads"]
        self.assertEqual(a["next"], "unstable_reference")
        self.assertIsNone(a["gain_vs_R0"])
        self.assertTrue(a["reference_mismatches"])
        self.assertEqual(b["reference_index"], c["reference_index"])
        self.assertAlmostEqual(b["gain_vs_R0"], 0.1)
        self.assertTrue(b["order_matched"])
        self.assertTrue(c["reference_stable"])
        self.assertFalse(c["order_matched"])
        self.assertEqual(c["next"], "incomparable_order")
        self.assertIsNone(c["gain_vs_R0"])
        self.assertFalse((folder / "manifest.json").exists() or (folder / "result.json").exists())
        self.assertEqual(lab.evidence_files(self.hub_root), before)
        self.assertEqual(node.inspect_locks(self.locks), {})
        self.assertFalse(any(w.exists() for w in engines.values()))

    def test_quick_model_info_uses_only_screen_r0_and_detects_changes(self):
        self._use_local_lab()
        Path(self.node_cfg["runtime_env"]).touch()
        self._candidate("gdn")
        self._candidate("moe")
        calls = []

        def execute(run, arm, plan, **kwargs):
            seed = run / "R0.modelinfo.json"
            save(run / f"{arm}.graph.json", GRAPH)
            calls.append((run.name, arm))
            self.assertEqual(plan["reuse_model_info"], run.name != "default")
            if arm == "R0":
                self.assertFalse(seed.exists())
                seed.write_text(run.name)
            else:
                self.assertEqual(seed.read_text(), "baseline")
                if run.name == "candidate-01":
                    seed.write_text("replaced")
            _write_arm(run / "0" / f"{arm}.jsonl")
            save(run / f"{arm}.command.json", {"process_s": 200})
            save(run / f"{arm}.timing.json", {"engine_init_s": 150})

        with (
            patch.object(lab, "doctor", return_value={"extensions": {}}),
            patch.object(lab, "execute", execute),
            self.assertRaisesRegex(ValueError, "证据已变化.*R0.modelinfo.json"),
        ):
            quick_submissions.screen(["gdn", "moe"], "0,1", shared=True, check_text=True, reuse_model_info=True)
        self.assertEqual(calls, [
            ("default", "R0"), ("baseline", "R0"), ("candidate-00", "00-0-B1"), ("candidate-01", "00-0-B1"),
        ])
        self.assertEqual(node.inspect_locks(self.locks), {})

    def test_startup_probe_only_loads_workloads_and_checks_tokens(self):
        self._use_local_lab()
        Path(self.node_cfg["runtime_env"]).touch()
        workload = {"batch": 1, "input_len": 32, "output_len": 2, "phase": "decode", "primary": "tpot_s",
                    "rounds": 3, "noise_floor": 0.01, "blocks": 2, "decode_steps": 1}
        save(self.runs / "plan.json", {"quick": True, "screen_workloads": [workload], "engine": {"model": "foreign"}})
        calls = []

        def execute(run, arm, plan, *, source):
            self.assertEqual(arm, "R0")
            self.assertNotEqual(source, self.seed_engine)
            self.assertEqual(len(node._HELD_LOCKS), 2)
            self.assertEqual(plan["engine"]["model"], str(self.model_dir))
            calls.append(run.name)
            _write_arm(run / "0/R0.jsonl", tokens=(1, 3) if mismatch and run.name == "lazy" else (1, 2))
            save(run / "R0.command.json", {"exit_code": 0, "process_s": 200})
            save(run / "R0.timing.json", {"rounds": 3, "measurement_s": 1, "warmup_s": 1, "engine_init_s": 180})
            compile_log = (
                "torch.compile took 50 s in total\nInitial profiling/warmup run took 1.5 s\n"
                if plan["startup_compiler"] == "aot" else
                "torch.compile and initial profiling/warmup run together took 47.3 s in total\n"
            )
            (run / "R0.log").write_text(
                "vLLM's torch.compile cache is disabled.\nGraph capturing finished in 16 secs\n"
                "Loading weights took 28 seconds\nModel runner load_model total time: 33 seconds\n" + compile_log
            )

        with patch.object(lab, "doctor", return_value={"extensions": {}}), patch.object(lab, "execute", execute):
            mismatch = False
            folder = startup_probe.probe(self.runs, "0,1")
            summary = lab.read(folder / "summary.json")
            self.assertEqual(calls, ["start", "lazy", "jit-lazy", "jit", "end"])
            self.assertEqual([r["compile_and_first_run_s"] for r in summary["arms"]], [51.5, 51.5, 47.3, 47.3, 51.5])
            self.assertIsNone(summary["acceptance_passed"])
            calls.clear()
            mismatch = True
            with self.assertRaisesRegex(ValueError, "分歧"):
                startup_probe.probe(self.runs, "0,1")
            self.assertEqual(calls, ["start", "lazy"])
        self.assertEqual(node.inspect_locks(self.locks), {})

    @unittest.skipUnless(hasattr(os, "memfd_create"), "requires Linux memfd")
    def test_tp2_probe_seals_shards_and_releases_them_on_error(self):
        from tools import tp2_cache

        self._use_local_lab()
        Path(self.node_cfg["runtime_env"]).touch()
        workload = {"batch": 1, "input_len": 32, "output_len": 2, "phase": "decode", "primary": "tpot_s",
                    "rounds": 3, "noise_floor": 0.01, "blocks": 2, "decode_steps": 1}
        save(self.runs / "plan.json", {"quick": True, "screen_workloads": [workload]})
        calls = []
        roots = []

        def execute(run, arm, plan, *, source):
            self.assertEqual(arm, "R0")
            self.assertEqual(plan["startup_compiler"], "aot")
            self.assertIs(plan["quick_compile_cache"], False)
            config = plan["engine"]
            calls.append(run.name)
            if run.name == "fill":
                self.assertEqual(config["worker_cls"], "tools.tp2_export.ExportWorker")
                root = Path(os.environ["RSI_TP2_EXPORT_DIR"])
                roots.append(root)
                for rank in range(2):
                    with (root / tp2_cache.PART.format(rank=rank, part=0)).open("r+b") as out:
                        out.write(bytes([rank]))
            else:
                self.assertNotIn("RSI_TP2_EXPORT_DIR", os.environ)
                self.assertNotIn("worker_cls", config)
            if run.name.startswith("reuse-"):
                self.assertEqual(config["load_format"], "sharded_state")
                self.assertEqual(Path(config["model_weights"]), roots[-1])
                shards = sorted(roots[-1].iterdir())
                self.assertEqual([p.read_bytes() for p in shards], [b"\0", b"\1"])
                with self.assertRaises(PermissionError), shards[0].open("r+b", buffering=0) as out:
                    out.write(b"X")
                if tamper == "link":
                    shards[0].unlink()
                    shards[0].symlink_to(shards[1])
            else:
                self.assertEqual(config["safetensors_load_strategy"], "lazy")
                self.assertNotIn("model_weights", config)
            _write_arm(run / "0/R0.jsonl", tokens=(1, 2))
            save(run / "R0.command.json", {"exit_code": 0, "process_s": 200})
            save(run / "R0.timing.json", {"rounds": 3, "measurement_s": 1, "warmup_s": 1, "engine_init_s": 180})
            evidence = ""
            if run.name == "fill":
                evidence = "TP2 export rank=0 parts=1 export_s=2.00\nTP2 export rank=1 parts=1 export_s=2.33\n"
            elif run.name.startswith("reuse-") and tamper != "loader":
                evidence = "[sharded_state_loader.py:157] Loading weights took 5 seconds\n"
            (run / "R0.log").write_text(
                "vLLM's torch.compile cache is disabled.\nGraph capturing finished in 16 secs\n"
                "Loading weights took 28 seconds\nModel runner load_model total time: 33 seconds\n"
                "torch.compile took 50 s in total\nInitial profiling/warmup run took 1.5 s\n" + evidence
            )

        with (
            patch.object(lab, "doctor", return_value={"extensions": {}}),
            patch.object(lab, "execute", execute),
            patch.object(tp2_cache, "memory_available", return_value=20 * tp2_cache.GIB),
        ):
            tamper = False
            folder = startup_probe.probe(self.runs, "0,1", tp2_shards=True)
            self.assertEqual(calls, ["start", "fill", "reuse-1", "reuse-2", "end"])
            self.assertFalse(roots[-1].exists())
            summary = lab.read(folder / "summary.json")
            self.assertEqual(summary["arms"][1]["shards"], {
                "parts": 2, "bytes": 2, "export_s": {"0": 2.0, "1": 2.33},
            })
            self.assertIsNone(summary["acceptance_passed"])
            for tamper, reason in [("link", "TP2 分片发生变化"), ("loader", "缺少 sharded_state")]:
                calls.clear()
                with self.assertRaisesRegex(ValueError, reason):
                    startup_probe.probe(self.runs, "0,1", tp2_shards=True)
                self.assertEqual(calls, ["start", "fill", "reuse-1"])
                self.assertFalse(roots[-1].exists())
        self.assertEqual(node.inspect_locks(self.locks), {})

    @unittest.skipUnless(hasattr(os, "memfd_create"), "requires Linux memfd")
    def test_tp2_probe_requires_memory_and_both_ranks(self):
        from tools import tp2_cache

        self._use_local_lab()
        engine = lab.engine_config()
        with self.assertRaisesRegex(ValueError, "BF16 TP2"), tp2_cache.temporary_shards(
            dict(engine, tensor_parallel_size=4)
        ):
            self.fail("unexpected TP4 export")
        with (
            patch.object(tp2_cache, "memory_available", return_value=0),
            self.assertRaisesRegex(ValueError, "内存不足"),
            tp2_cache.temporary_shards(engine),
        ):
            self.fail("allocated shards without memory")
        with (
            patch.object(tp2_cache, "memory_available", return_value=20 * tp2_cache.GIB),
            tp2_cache.temporary_shards(engine, parts=1) as shards,
        ):
            with self.assertRaisesRegex(ValueError, "不能同时启用"):
                list(startup_probe.variants(engine, 2, shards))
            with self.assertRaisesRegex(RuntimeError, "interrupted"), shards.exporting():
                raise RuntimeError("interrupted")
            self.assertNotIn("RSI_TP2_EXPORT_DIR", os.environ)
            with (shards.root / tp2_cache.PART.format(rank=0, part=0)).open("r+b") as out:
                out.write(b"rank 0")
            with self.assertRaisesRegex(ValueError, "缺少 TP2"):
                shards.seal(self.root / "R0.log")
        self.assertFalse(shards.root.exists())
        for fd in shards.files.values():
            with self.assertRaises(OSError):
                os.fstat(fd)

    @unittest.skipUnless(hasattr(os, "memfd_create"), "requires Linux memfd")
    def test_tp2_probe_requires_complete_rank_export_logs(self):
        from tools import tp2_cache

        self._use_local_lab()
        log = self.root / "R0.log"
        for evidence, reason in [
            ("", "双卡导出计时"),
            ("TP2 export rank=1 parts=2 export_s=1.99", "导出分片数量"),
        ]:
            with (
                patch.object(tp2_cache, "memory_available", return_value=20 * tp2_cache.GIB),
                tp2_cache.temporary_shards(lab.engine_config(), parts=1) as shards,
            ):
                log.write_text("TP2 export rank=0 parts=1 export_s=1.24\n" + evidence)
                for path in shards.files:
                    with path.open("r+b") as out:
                        out.write(b"part")
                with self.assertRaisesRegex(ValueError, reason):
                    shards.seal(log)

    @unittest.skipUnless(hasattr(os, "memfd_create"), "requires Linux memfd")
    def test_tp2_writev_offsets_sizes_and_short_write(self):
        from tools.tp2_cache import write_safetensors

        fd = os.memfd_create("rsi-vector-test")
        self.addCleanup(os.close, fd)
        tensors = {
            "scale": ("F32", (), memoryview(b"1234")),
            "weight": ("BF16", (1, 3), memoryview(b"abcdef")),
            "empty": ("BF16", (0,), memoryview(b"")),
        }
        with patch.object(os, "sysconf", return_value=2):
            write_safetensors(fd, tensors)
        data = os.pread(fd, 4096, 0)
        size = int.from_bytes(data[:8], "little")
        self.assertEqual(size % 8, 0)
        self.assertEqual(json.loads(data[8:8 + size]), {
            "scale": {"dtype": "F32", "shape": [], "data_offsets": [0, 4]},
            "weight": {"dtype": "BF16", "shape": [1, 3], "data_offsets": [4, 10]},
            "empty": {"dtype": "BF16", "shape": [0], "data_offsets": [10, 10]},
        })
        self.assertEqual(data[8 + size:], b"1234abcdef")
        for dtype, shape in [("I64", (1,)), ("BF16", (3,))]:
            with self.assertRaisesRegex(ValueError, "类型或尺寸"):
                write_safetensors(fd, {"bad": (dtype, shape, memoryview(b"1234"))})
        with patch.object(os, "writev", return_value=1), self.assertRaisesRegex(OSError, "未完整写入"):
            write_safetensors(fd, tensors)

    def test_fast_start_keeps_both_arms_and_reports_wait_time(self):
        self._use_local_lab()
        Path(self.node_cfg["runtime_env"]).touch()
        self._candidate("gdn")
        calls = []

        def execute(run, arm, plan, **kwargs):
            calls.append(arm)
            self.assertTrue(plan["engine"]["language_model_only"])
            self.assertEqual(plan["engine"]["safetensors_load_strategy"], "lazy")
            self.assertIs(plan["quick_compile_cache"], False)
            self.assertIn("reuse_model_info", plan)
            _write_arm(run / "0" / f"{arm}.jsonl", tokens=(1, 2))

        with patch.object(lab, "doctor", return_value={"extensions": {}}), patch.object(lab, "execute", execute):
            for extra in ({"check_text": True}, {"compile_cache": "check"}):
                with self.assertRaisesRegex(ValueError, "fast-start"):
                    quick_submissions.screen(["gdn"], "0,1", fast_start=True, **extra)
            folder = quick_submissions.screen(["gdn"], "0,1", fast_start=True)
        self.assertEqual(calls, ["R0", "00-0-B1"])
        summary = lab.read(folder / "quick.json")
        self.assertTrue(summary["fast_start"])
        self.assertGreaterEqual(summary["time_to_result_s"], summary["total_wall_s"])
        self.assertIsNone(summary["acceptance_passed"])
        self.assertEqual(summary["workloads"][0]["next"], "needs_full_verify")

    def test_compact_quick_binds_all_graphs_and_rejects_drift(self):
        from tools import quick_value

        self._use_local_lab()
        Path(self.node_cfg["runtime_env"]).touch()
        for name in ("gdn", "moe"):
            self._candidate(name, workload={"input_len": 1024})
        calls = []
        drift = False

        def execute(run, arm, plan, **kwargs):
            calls.append(arm)
            cfg = plan["engine"]["compilation_config"]
            self.assertEqual(cfg["cudagraph_capture_sizes"], [1, 512])
            _write_quick_arm(run, arm, plan, drift=drift)

        self.enterContext(patch.object(lab, "doctor", return_value={"extensions": {}}))
        self.enterContext(patch.object(lab, "execute", execute))
        for shared in (False, True):
            calls.clear()
            ids = ["gdn", "moe"] if shared else ["gdn"]
            folder = quick_submissions.screen(ids, "0,1", shared=shared, fast_start=True, compact_graphs=True)
            self.assertEqual(calls, ["R0", "00-0-B1", "00-0-B1", "R1"] if shared else ["R0", "00-0-B1"])
            summary = lab.read(folder / "quick.json")
            self.assertEqual(summary["compact_graphs"], [1, 512])
            self.assertEqual(len(summary["graph_sha256"]), len(calls))
            self.assertIsNone(summary["acceptance_passed"])
            self.assertEqual(len(quick_value.load_batch(folder)["rows"]), len(ids))
            graph = folder / next(iter(summary["graph_sha256"]))
            graph.write_text("{}")
            with self.assertRaisesRegex(ValueError, "证据已变化"):
                quick_value.load_batch(folder)
            (folder / "quick.json").write_text(json.dumps(dict(summary, graph_sha256={})))
            with self.assertRaisesRegex(ValueError, "摘要不完整"):
                quick_value.load_batch(folder)
        calls.clear()
        drift = True
        with self.assertRaisesRegex(ValueError, "实测图档位"):
            quick_submissions.screen(["gdn"], "0,1", fast_start=True, compact_graphs=True)
        self.assertEqual(calls, ["R0"])
        self.assertEqual(node.inspect_locks(self.locks), {})

    def test_overlapping_inspection_requires_r0_hit_and_same_metadata_for_comparison(self):
        import worker
        from tools import quick_value

        self._use_local_lab()
        Path(self.node_cfg["runtime_env"]).touch()
        self._candidate("gdn", workload={"input_len": 1024})
        self._candidate("moe", workload={"input_len": 1024})
        calls = []
        miss = False

        def execute(run, arm, plan, **kwargs):
            calls.append(arm)
            _write_quick_arm(run, arm, plan)
            if arm == "R0":
                seed = run / "R0.modelinfo.json"
                save(seed, {"hash": "abc", "modelinfo": {"architecture": worker.MODEL_CLASS}})
                hit = plan.get("overlap_model_info") and not miss
                (run / "R0.log").write_text(
                    ("Quick model info wait 0.2 s\n" if hit else "") +
                    f"Loaded model info for class vllm.model_executor.models.qwen3_5.{worker.MODEL_CLASS}" +
                    (" from cache" if hit else "") + f"\nQuick model info captured {digest(seed)}\n"
                )

        self.enterContext(patch.object(lab, "doctor", return_value={"extensions": {}}))
        self.enterContext(patch.object(lab, "execute", execute))
        serial, overlap = [quick_submissions.screen(["gdn"], "0,1", fast_start=True, compact_graphs=True,
                                                    overlap_model_info=enable) for enable in (False, True)]
        self.assertEqual(calls, ["R0", "00-0-B1"] * 2)
        self.assertIsNone(quick_value.compare_iterations(serial, overlap)["acceptance_passed"])
        seed = overlap / "R0.modelinfo.json"
        old_digest = digest(seed)
        seed.write_text(json.dumps(dict(lab.read(seed), hash="other")))
        with self.assertRaisesRegex(ValueError, "启动记录不符"):
            quick_value.load_batch(overlap)
        log = overlap / "R0.log"
        log.write_text(log.read_text().replace(old_digest, digest(seed)))
        with self.assertRaisesRegex(ValueError, "模型描述不同"):
            quick_value.compare_iterations(serial, overlap)
        calls.clear()
        shared = quick_submissions.screen(["gdn", "moe"], "0,1", shared=True, fast_start=True,
                                          compact_graphs=True, overlap_model_info=True)
        self.assertEqual(calls, ["R0", "00-0-B1", "00-0-B1", "R1"])
        self.assertEqual(len(quick_value.load_batch(shared)["rows"]), 2)
        miss = True
        calls.clear()
        with self.assertRaisesRegex(ValueError, "命中记录"):
            quick_submissions.screen(["gdn"], "0,1", fast_start=True, overlap_model_info=True)
        self.assertEqual(calls, ["R0"])
        self.assertEqual(node.inspect_locks(self.locks), {})

    def test_quick_compile_cache_control_and_mismatch(self):
        self._use_local_lab()
        Path(self.node_cfg["runtime_env"]).touch()
        self._candidate("gdn")
        calls = []

        def execute(run, arm, plan, **kwargs):
            self.assertTrue(plan["engine"]["language_model_only"])
            save(run / f"{arm}.graph.json", GRAPH)
            calls.append((run.name, arm, plan["quick_compile_cache"]))
            _write_arm(run / "0" / f"{arm}.jsonl", tokens=(2, 1) if mismatch and run.name == "default" else (1, 2))
            save(run / f"{arm}.command.json", {"exit_code": 0, "process_s": 210})
            save(run / f"{arm}.timing.json", {
                "engine_init_s": 160 if plan["quick_compile_cache"] else 150,
                "measurement_s": 25, "warmup_s": 4, "rounds": plan["rounds"],
            })

        with patch.object(lab, "doctor", return_value={"extensions": {}}), patch.object(lab, "execute", execute):
            mismatch = True
            with self.assertRaisesRegex(ValueError, "关闭编译缓存后的基线"):
                quick_submissions.screen(["gdn"], "0,1", text_only=True, compile_cache="check")
            self.assertEqual([arm for _, arm, _ in calls], ["R0", "R0"])
            failed = next((self.runs / ".quick/submissions").iterdir())
            self.assertFalse(lab.read(failed / "compile_cache_check.json")["tokens_match"])
            self.assertFalse((failed / "quick.json").exists())
            self.assertEqual(node.inspect_locks(self.locks), {})
            calls.clear()
            mismatch = False
            folder = quick_submissions.screen(["gdn"], "0,1", shared=True, text_only=True, compile_cache="check")
            self.assertEqual(calls, [
                ("default", "R0", True), ("baseline", "R0", False),
                ("candidate-00", "00-0-B1", False), ("baseline", "R1", False),
            ])
            self.assertEqual(lab.read(folder / "quick.json")["engine_starts"], 4)
            summary = startup.report(folder)
            self.assertEqual(summary["shared_screen"]["extra_control_starts"], 1)
            self.assertEqual(summary["observed_process_card_min"], 28)
            self.assertIsNone(summary["text_check"])
            self.assertTrue(summary["compile_cache_check"]["tokens_match"])
            self.assertEqual(summary["compile_cache_check"]["costs"]["no_compile_cache"]["engine_init_s"], 150)
            calls.clear()
            quick_submissions.screen(["gdn"], "0,1", text_only=True, compile_cache="off")
            self.assertEqual([(arm, enabled) for _, arm, enabled in calls], [("R0", False), ("00-0-B1", False)])

    def test_text_only_mismatch_stops_before_patch(self):
        self._use_local_lab()
        Path(self.node_cfg["runtime_env"]).touch()
        self._candidate("gdn")
        calls = []

        def execute(run, arm, plan, **kwargs):
            calls.append(arm)
            save(run / f"{arm}.graph.json", GRAPH)
            _write_arm(run / "0" / f"{arm}.jsonl", tokens=(1, 3) if run.name == "default" else (1, 2))
            save(run / f"{arm}.command.json", {"process_s": 200})
            save(run / f"{arm}.timing.json", {"engine_init_s": 150})

        with (
            patch.object(lab, "doctor", return_value={"extensions": {}}),
            patch.object(lab, "execute", execute),
            self.assertRaisesRegex(ValueError, "纯文本基线"),
        ):
            quick_submissions.screen(["gdn"], "0,1", shared=True, check_text=True)
        self.assertEqual(calls, ["R0", "R0"])
        folder = next((self.runs / ".quick/shared").iterdir())
        self.assertFalse(lab.read(folder / "text_check.json")["tokens_match"])
        self.assertTrue((folder / "failures.jsonl").is_file())
        self.assertFalse((folder / "quick.json").exists())
        self.assertEqual(node.inspect_locks(self.locks), {})

    def test_quick_requires_same_completed_prefix_for_gain(self):
        for name in ("R0", "R1", "00-0-B1"):
            save(self.runs / f"{name}.graph.json", GRAPH)
        wl = {"phase": "decode", "primary": "tpot_s", "batch": 1, "input_len": 32, "output_len": 2,
              "decode_steps": 1, "rounds": 3, "noise_floor": 0.01, "blocks": 2, "submission_id": "m"}
        workloads = [dict(wl, input_len=n) for n in (32, 64, 96)]
        refs = {}
        for i, workload in enumerate(workloads):
            folder = self.runs / str(i)
            folder.mkdir()
            refs[hub.workload_sha256(workload)] = folder
            for arm in ("R0", "R1", "00-0-B1"):
                _write_arm(folder / f"{arm}.jsonl", tpot=0.9 if candidate(arm) else 1)

        # The last position matches even when the first two workloads are reversed.
        a, b, c = workloads
        for order in ([b, a, c], [a, a, c]):
            rows = quick_submissions.results(self.runs, {"screen_workloads": order}, refs)
            self.assertIsNone(rows[2]["gain_vs_R0"])
            self.assertEqual(rows[2]["next"], "incomparable_order")
        plan = {"screen_workloads": workloads}
        for arm in ("00-0-B1", "R1"):
            path = self.runs / "0" / f"{arm}.jsonl"
            _write_arm(path, tokens=(1, 3), n=1)
            rows = quick_submissions.results(self.runs, plan, refs)
            self.assertTrue(rows[0]["mismatches" if candidate(arm) else "reference_mismatches"])
            self.assertEqual([r["gain_vs_R0"] for r in rows], [None] * 3)
            if candidate(arm):
                self.assertIsNone(quick_submissions.results(self.runs, plan)[1]["gain_vs_R0"])
            _write_arm(path)

    def test_shared_quick_suppresses_drift_and_rejects_different_inputs(self):
        for name in ("R0", "R1", "00-0-B1"):
            save(self.runs / f"{name}.graph.json", GRAPH)
        wl = {"phase": "decode", "primary": "tpot_s", "batch": 1, "input_len": 32, "output_len": 2,
              "decode_steps": 1, "rounds": 3, "noise_floor": 0.01, "blocks": 2, "submission_id": "m"}
        plan = {"screen_workloads": [wl]}
        folder = self.runs / "0"
        folder.mkdir()
        refs = {hub.workload_sha256(wl): folder}
        _write_arm(folder / "R0.jsonl")
        _write_arm(folder / "00-0-B1.jsonl", tpot=0.9)
        for time, expected in [(1.01, True), (1.02, False), (0.98, False)]:
            _write_arm(folder / "R1.jsonl", tpot=time)
            row = quick_submissions.results(self.runs, plan, refs)[0]
            self.assertEqual(row["reference_stable"], expected)
            self.assertEqual(row["gain_vs_R0"] is not None, expected)
        _write_arm(folder / "R1.jsonl", prompt="wrong")
        with self.assertRaisesRegex(ValueError, "输入不一致"):
            quick_submissions.results(self.runs, plan, refs)

    def test_other_phase_promotion_does_not_block_same_patch_verification(self):
        self._use_local_lab()
        decode = self._candidate("gdn")
        hub.create_task("prefill", title="prefill", phase="prefill")
        hub.claim_task("prefill", author=node.identity(self.node_cfg))
        flag = decode["flag"]
        self._make_dev_run("prefill", self.seed_engine, flag, "ops/gdn.py", "prefill-fuse", f"# {flag}\n",
                           workload={"phase": "prefill", "primary": "ttft_s", "decode_steps": None})
        prefill = lab.submit_run("prefill", task_id="prefill", submission_id="prefill", pre_verify=True)
        self.assertEqual(prefill["patch_sha256"], decode["patch_sha256"])

        def measure(run, arm, plan, **kwargs):
            _write_arm(run / f"{arm}.jsonl", ttft=0.9 if candidate(arm) else 1.0, n=plan["rounds"])

        with patch.object(lab, "doctor", return_value={"extensions": {}}), patch.object(lab, "execute", measure):
            lab.verify_submission("prefill", agent="other", run_name="p")
            trial = self.runs / "p"
            lab.attest(trial, self._proofs(trial, [flag])[0])
            hub.promote_submission("prefill")
            with self.assertRaisesRegex(ValueError, "不适用于本轮"):
                catalog.review(self.seed_engine, decode["diagnosis"], decode["change"], "decode")
            with self.assertRaisesRegex(ValueError, "不适用于本轮"):
                catalog.review(self.seed_engine, decode["diagnosis"], decode["change"], "decode",
                               verification_patch_sha256="0" * 64)
            result = lab.verify_submission("gdn", agent="other", run_name="d")
            self.assertEqual(result["primary"], "tpot_s")
            self.assertEqual(result["verdict"], "within_noise")
            self.assertIsNone(result["attribution_verdict"])
            self.assertEqual(catalog.read("local")[0]["submission_id"], "prefill")

        # One neutral and one positive require inspection before recording Decode.
        with patch.object(lab, "doctor", return_value={"extensions": {}}), patch.object(lab, "execute", self._simulate):
            for name in ("d2", "d3"):
                reason = "resolve conflicting votes" if name == "d3" else None
                lab.verify_submission("gdn", agent="other", run_name=name, recheck_reason=reason, audit=name == "d2")
                trial = self.runs / name
                lab.attest(trial, self._proofs(trial, [flag])[0])
                if name == "d2":
                    self.assertEqual(hub.compare_task("gdn")["leaderboard"][0]["stage"], "inspect")
            hub.promote_submission("gdn")
            hub.promote_submission("prefill")
            item, = catalog.read("local")
            self.assertEqual(item["phase"], "both")
            self.assertEqual(item["by_phase"]["prefill"]["verifications"], ["p"])
            self.assertEqual(item["by_phase"]["decode"]["verifications"], ["d2", "d3"])
            for sid in ("prefill", "gdn"):
                parts, _, wl = lab._combination([sid], self.hub_root)
                self.assertEqual(parts[0]["owner"], item["id"])
                self.assertEqual(wl["phase"], catalog.promotions()[sid]["phase"])
            lab.combine(["gdn"], "dual")
            run = self.runs / "dual"
            new = lab.advance_baseline(run, "dual-stage", self._proofs(run, [flag]), confirm=True)
            self.assertEqual(new["enabled"], ["prefill"])
            item["patch_sha256"] = "a" * 64
            hub._write_atomic(self.registry / "local.json", [item])
            with self.assertRaisesRegex(ValueError, "已存在开关"):
                hub.promote_submission("gdn")

    def test_versioned_baseline_catalog_isolation(self):
        self._use_local_lab()
        other_entry = {
            "id": "sub-on-v2",
            "base_commit": "f" * 40,
            "phase": "decode",
            "target": "ops/gdn.py",
            "method": "v2-only-method",
            "flags": ["qwen35_v2_only"],
            "patch_only": True,
            "runtime_verified": True,
            "performance_verified": True,
        }
        hub._write_atomic(self.registry / "local.json", [other_entry])
        rows = catalog.audit(self.seed_engine, self.host_repo)
        v2_row = next(r for r in rows if r["id"] == "sub-on-v2")
        self.assertEqual(v2_row["implemented"], "other_baseline")
        self.assertFalse(v2_row["baseline_matches"])

        # Same (target, method) with a fresh flag is allowed on the original baseline.
        diag = {
            "author": "msagent",
            "observation": "obs",
            "hypothesis": "hyp",
            "falsifier": "fal",
            "target": "vllm_ascend/ops/gdn.py",
            "method": "v2-only-method",
        }
        decision = catalog.review(
            self.seed_engine, diag, {"flag": "qwen35_v1_fresh", "action": "new", "review": ""}, "decode"
        )
        self.assertEqual(decision["matches"], [])
        # Reusing the exact same qwen35_* flag across baselines is still blocked to keep registry flags unique.
        with self.assertRaisesRegex(ValueError, "已有相同候选 sub-on-v2"):
            catalog.review(
                self.seed_engine, diag, {"flag": "qwen35_v2_only", "action": "new", "review": "dup"}, "decode"
            )

    def test_rank_uses_all_valid_measurements_and_failure_veto(self):
        self._use_local_lab()
        sub = self._candidate("gdn")
        for i, gain in enumerate([0.9, 0.04, 0.05]):
            self._verification(sub, f"v{i}", hit="verified_faster", gain=gain)
        self._verification(sub, "screen", gain=0.99)
        row, = hub.compare_task("gdn")["leaderboard"]
        self.assertAlmostEqual(row["median_independent_gain"], 0.475)
        self.assertEqual(row["gain_samples"], 4)
        self.assertEqual(row["independent_verified_faster"], 3)
        self._verification(sub, "contradiction", hit="correctness_failed")
        row, = hub.compare_task("gdn")["leaderboard"]
        self.assertEqual((row["stage"], row["independent_failures"], row["gain_samples"]), ("revise", 1, 4))
        with self.assertRaisesRegex(ValueError, "失败"):
            hub.promote_submission("gdn")

    def test_noise_streak_pauses_but_manual_recheck_is_possible(self):
        self._use_local_lab()
        sub = self._candidate("gdn", workload={"blocks": 1})
        for i in range(4):
            self._verification(sub, f"n{i}", "within_noise", gain=-0.006)
            plan = pipeline.confirmation_plan("gdn", None, "0,1")
            self.assertEqual(plan["stage"], "retest" if i == 0 else "paused")
            self.assertEqual(plan["planned_starts"], 0)
            self.assertEqual(plan["recommendation"], "defer" if i == 0 else "blocked")
            self.assertEqual(pipeline.confirmation_plan("gdn", None, "0,1", audit=True)["planned_starts"],
                             12 if i == 0 else 0)
        self.assertEqual(hub.board()["tasks"][0]["stage"], "paused")
        self.assertFalse(hub.board()["mode_c_verification_queue"])
        action, = hub.explore()["suggested_next_actions"]
        self.assertEqual(action["action"], "inspect")
        records = hub.list_verifications("gdn")
        other = dict(records[-1], devices="2,3")
        self.assertFalse(hub._repeated_noise([records[-2], other]))
        with self.assertRaisesRegex(ValueError, "paused"):
            lab._preflight_verification("gdn", run_name="automatic")
        manual = lab._preflight_verification("gdn", run_name="explicit", recheck_reason="new device pair")
        self.assertEqual(manual[4]["blocks"], 2)
        self._verification(sub, "outlier", hit="verified_faster", gain=0.035)
        row, = hub.compare_task("gdn")["leaderboard"]
        self.assertEqual((row["stage"], row["gain_samples"], row["median_independent_gain"]),
                         ("inspect", 5, -0.006))
        self.assertEqual(row["independent_verified_faster"], 1)
        for allow_self in (True, False):
            with self.assertRaisesRegex(ValueError, "复核"):
                hub.promote_submission("gdn", allow_self=allow_self)
        self.assertEqual(catalog.read("local"), [])

    def test_queue_ranks_screen_signal_before_unmeasured_and_noise(self):
        self._use_local_lab()
        self._candidate("moe")
        for name, tpot in (("a", 0.995), ("z", 0.94)):
            hub.create_task(name, title=name, phase="decode", target="ops/gdn.py")
            hub.claim_task(name, author=node.identity(self.node_cfg))
            ws = node.prepare_workspace(name, catalog.read("baseline"), cfg=self.node_cfg, seed_repo=self.seed_engine)
            self._make_dev_run(name, ws, f"qwen35_{name}", "ops/gdn.py", "fuse", f"# {name}",
                               with_verified_result=True, tpot_b1=tpot)
            lab.submit_run(name, task_id=name, submission_id=name, engine=ws)
        rows = hub.board()["mode_c_verification_queue"]
        self.assertEqual([r["priority"] for r in rows], ["high", "medium"])
        self.assertEqual([r["quick_suggested"] for r in rows], [False, True])
        confirm, defer = hub.explore()["suggested_next_actions"]
        self.assertEqual(confirm["items"], ["z", "moe"])
        self.assertEqual((defer["stage"], defer["items"]), ("defer", ["a"]))

    def test_expired_claim_and_closed_task(self):
        self._use_local_lab()
        task = hub.create_task("solo", title="test", mode="solo", phase="decode", target="ops/gdn.py")
        claim = hub.claim_task("solo", claim_id="a")
        self.assertEqual(hub.board()["tasks"][0]["stage"], "develop")
        hub._write_atomic(self.hub_root / "claims/solo__a.json", dict(claim, expires_at="2000-01-01T00:00:00+00:00"))
        self.assertEqual(hub.board()["tasks"][0]["stage"], "takeover")
        self.assertEqual(hub.explore()["suggested_next_actions"][0]["items"], ["solo"])
        hub._write_atomic(self.hub_root / "tasks/solo.json", dict(task, status="closed"))
        self.assertFalse(hub.explore()["suggested_next_actions"])

    def test_reclaim_preserves_release_context_and_lock(self):
        self._use_local_lab()
        hub.create_task("solo", title="gdn", phase="decode")
        first = hub.claim_task("solo")
        cid = first["claim_id"]
        hub.update_claim("solo", cid, status="released", note="prior result within noise")
        row, = hub.board()["tasks"]
        self.assertEqual(row["last_release"]["claim_id"], cid)
        action, = hub.explore()["suggested_next_actions"]
        self.assertEqual(action["last_releases"]["solo"]["note"], "prior result within noise")
        self.assertFalse(hub.explore(phase="prefill")["suggested_next_actions"])
        with self.assertRaisesRegex(ValueError, "历史"):
            hub.claim_task("solo", claim_id=cid)
        second = hub.claim_task("solo")
        self.assertNotEqual(second["claim_id"], cid)
        self.assertEqual(hub.get_task_lock("solo")["claim_id"], second["claim_id"])
        self.assertFalse(hub.explore()["suggested_next_actions"])
        with self.assertRaisesRegex(ValueError, "活跃"):
            hub.claim_task("solo")
        with self.assertRaisesRegex(ValueError, "已结束"):
            hub.update_claim("solo", cid, status="abandoned")
        self.assertEqual(len(hub.list_claims("solo")), 2)
        hub.update_claim("solo", second["claim_id"], status="abandoned", note="new reason")
        self.assertEqual(hub.board()["tasks"][0]["last_release"]["note"], "new reason")

    def test_one_block_with_valid_l4_is_still_a_screen(self):
        self._use_local_lab()
        task = hub.create_task("test", title="test", phase="decode")
        self.assertEqual(task["workload"]["blocks"], 1)
        run = self._make_dev_run("dev", self.seed_engine, "qwen35_test", "ops/gdn.py", "fuse",
                                 "# qwen35_test", workload={"blocks": 1}, with_verified_result=True)
        self.assertEqual(lab.validate_result(run)["verdict"], "review_signal")
        lab.attest(run, self._proofs(run, ["qwen35_test"])[0])
        self.assertEqual(lab.read(run / "attribution.json")["verdict"], "needs_retest")

    def test_unlocked_confirmation_rejects_invalid_overrides_before_allocating(self):
        self._use_local_lab()
        self._candidate("gdn")
        with patch.object(hub, "verification_lease") as lease, patch.object(node, "prepare_workspace") as prepare:
            for option, value in (("--blocks", "1"), ("--rounds", "1"), ("--devices", "0,0")):
                with self.assertRaises(ValueError):
                    lab._dispatch_hub(["verify-submission", "gdn", "--run", "bad", option, value])
            lease.assert_not_called()
            prepare.assert_not_called()
            self.assertFalse((self.runs / "bad").exists())
        self.assertEqual(lab._preflight_verification("gdn", blocks=2)[4]["blocks"], 2)
        wl = lab._preflight_verification("gdn", blocks=6, rounds=9)[4]
        self.assertEqual((wl["blocks"], wl["rounds"]), (6, 9))

    def test_noisy_screen_is_visible_without_claiming_a_gain(self):
        self._use_local_lab()
        hub.create_task("noise", title="noise", phase="decode", target="ops/gdn.py")
        hub.claim_task("noise", author=node.identity(self.node_cfg))
        self._make_dev_run("noise", lab.ENGINE, "qwen35_noise", "ops/gdn.py", "fuse", "# noise",
                           with_verified_result=True, tpot_b1=0.995)
        lab.submit_run("noise", task_id="noise", submission_id="nz")
        board = hub.board()
        self.assertFalse(board["mode_c_verification_queue"])
        self.assertEqual((board["summary"]["pending_formal_starts"], board["summary"]["deferred_formal_starts"]),
                         (0, 24))
        row, = board["submission_actions"]
        self.assertEqual((row["stage"], row["defer_reason"], row["planned_starts"]),
                         ("verify", "development_within_noise", 0))
        screen = row["screening"]
        self.assertEqual(screen["verdict"], "within_noise")
        self.assertLess(screen["gain"], screen["noise"])
        self.assertIn("噪声", screen["advice"])
        action, = hub.explore()["suggested_next_actions"]
        self.assertEqual(action["screening"]["nz"], screen)
        self.assertEqual(action["stage"], "defer")
        with (patch.object(hub, "verification_lease") as lease, patch.object(node, "temporary_workspace") as ws,
              patch.object(node, "acquire_devices") as devices, patch.object(lab, "_print_json") as output):
            for mode in ("--claim", "--local-only", "--parallel"):
                with self.assertRaisesRegex(ValueError, "暂缓"):
                    lab._main(["verify-submission", "nz", "--run", "skip", mode])
            for extra, starts in (([], 0), (["--audit"], 24)):
                lab._main(["pipeline", "confirm", "nz", "--preview", *extra])
                self.assertEqual(output.call_args.args[0]["planned_starts"], starts)
            for mocked in (lease, ws, devices):
                mocked.assert_not_called()
        self.assertFalse((self.runs / "skip").exists())

    def test_combination_rejects_mismatched_workload(self):
        self._use_local_lab()
        for name, batch in (("moe", 1), ("gdn", 2)):
            sub = self._candidate(name, workload={"batch": batch})
            self._verification(sub, name, hit="verified_faster")
            hub.promote_submission(name)
        with self.assertRaisesRegex(ValueError, "Workload"):
            lab.combine(["moe", "gdn"], "mismatch")
        self.assertFalse((self.runs / "mismatch").exists())

    def test_next_actions_and_direction_counts(self):
        self._use_local_lab()
        sub = self._candidate("gdn")

        def check(stage, effective=0, evaluated=0):
            self.assertEqual(hub.board()["tasks"][0]["stage"], stage)
            actions = hub.explore()["suggested_next_actions"]
            self.assertEqual([a["stage"] for a in actions], ["defer" if stage == "retest" else stage])
            for filters in ({"phase": "prefill"}, {"target": "moe"}, {"query": "unrelated"}):
                self.assertFalse(hub.explore(**filters)["suggested_next_actions"])
            row, = hub.agent_capability_profiles(agent=self.node_cfg["agent_id"])["profiles"]
            counts = row["code_implementation"]["by_direction"]["gdn"]
            self.assertEqual(counts, {"effective": effective, "evaluated": evaluated})

        check("verify")
        self._verification(sub, "noise", "within_noise")
        check("retest")
        self._verification(sub, "signal")
        check("attest")
        for name in ("faster", "again"):
            self._verification(sub, name, hit="verified_faster")
            check("promote", 1, 1)
        self._verification(sub, "failure", "patch_tokens")
        check("revise", 0, 1)

    @staticmethod
    def _proofs(run, flags):
        evidence = []
        for flag in flags:
            path = run / f"{flag}.json"
            for rank in ("0", "1"):
                (run / f"{flag}-{rank}.csv").write_text(f"synthetic {flag} rank {rank}")
            ranks = {
                r: {
                    "file": f"{flag}-{r}.csv",
                    "sha256": digest(run / f"{flag}-{r}.csv"),
                    "shape": [1],
                    "expected": 1,
                    "B0": 0,
                    "B1": 1,
                    "fallback": 0,
                    "duration_us": 1,
                }
                for r in ("0", "1")
            }
            save(
                path,
                {
                    "flag": flag,
                    "manifest_sha256": digest(run / "manifest.json"),
                    "numerical_passed": True,
                    "ranks": ranks,
                },
            )
            evidence.append(path)
        return evidence

    def _delivery_run(self, independent=False):
        self._use_local_lab()
        self.enterContext(patch.object(split_batch, "CACHE", self.root / "cache"))
        self.enterContext(patch.object(lab, "doctor", return_value={"extensions": {}}))
        self.enterContext(patch.object(lab, "execute", self._simulate))
        hub.create_task("fusion", title="fusion", phase="decode")
        hub.claim_task("fusion", author=node.identity(self.node_cfg))
        ws = node.prepare_workspace("dev", catalog.read("baseline"), cfg=self.node_cfg, seed_repo=self.seed_engine)
        self._make_dev_run("dev", ws, "qwen35_test", "ops/gdn.py", "fuse",
                           "def step(cfg):\n    return cfg.qwen35_test\n")
        lab.submit_run("dev", task_id="fusion", submission_id="fusion", engine=ws, pre_verify=True)
        lab.verify_submission("fusion", run_name="private", agent="other" if independent else None)
        run = self.runs / "private"
        lab.attest(run, self._proofs(run, ["qwen35_test"])[0])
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
                             {"vllm_ascend/ascend_config.py", "vllm_ascend/ops/gdn.py"})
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
                               commit_message=delivery.host_message("qwen35_demo", "3+tester"))

    def test_delivery_rejects_default_on_and_unrelated_files(self):
        config = self.seed_engine / "vllm_ascend/ascend_config.py"
        target = self.seed_engine / "vllm_ascend/ops/gdn.py"
        target.write_text("def step(cfg):\n    return cfg.qwen35_test\n")
        original = config.read_text()

        def build():
            data = lab.git(self.seed_engine, "diff", "--binary", "HEAD")
            delivery.code_tree(self.seed_engine, self.base_commit, data, "qwen35_test", "ops/gdn.py")

        config.write_text(original + "    qwen35_test: bool = True\n")
        with self.assertRaisesRegex(ValueError, "默认关闭"):
            build()
        config.write_text(original + "    qwen35_test: bool = False\n")
        target.write_text("# cfg.qwen35_test\n")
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
            self.assertEqual(public["host_pr"]["flag"], "qwen35_test")
            self.assertEqual(public["host_commits"]["vllm-ascend"], self.base_commit)
            self.assertIsNone(public["acceptance_passed"])
            self.assertNotIn("private", str(public))
        for changed in ({"tree": {"sha": "other"}}, {"parents": [{"sha": "other"}]}):
            with patch.object(delivery, "host_api", side_effect=[pr, dict(commit, **changed)]):
                with self.assertRaisesRegex(ValueError, "宿主 PR"):
                    archive()
        (run / "qwen35_test-1.csv").write_text("tampered")
        with self.assertRaisesRegex(ValueError, "无效归因"):
            archive()

    def test_single_self_promotion_upgrade_and_late_failure(self):
        self._use_local_lab()
        sub = self._candidate("gdn", workload={"blocks": 1})
        with (
            patch.object(lab, "doctor", return_value={"extensions": {}}),
            patch.object(lab, "execute", self._simulate),
        ):
            own = lab.verify_submission("gdn", run_name="own")
            self.assertEqual(hub.board()["tasks"][0]["stage"], "attest_self")
            plan = pipeline.confirmation_plan("gdn", None, "0,1")
            self.assertEqual((plan["independent"], plan["planned_starts"]), (False, 0))
            with patch.dict(self.node_cfg, agent_id="independent"):
                plan = pipeline.confirmation_plan("gdn", None, "0,1")
                self.assertEqual((plan["independent"], plan["planned_starts"]), (True, 12))
            self.assertEqual(hub.compare_task("gdn")["leaderboard"][0]["stage"], "attest_self")
            self.assertFalse(own["independent"])
            public = split_batch.research_record(self.runs / "own", lab.validate_result)
            self.assertEqual(public["provenance"]["verification"], "self")
            lab.attest(self.runs / "own", self._proofs(self.runs / "own", [sub["flag"]])[0])
            with self.assertRaisesRegex(ValueError, "独立"):
                hub.promote_submission("gdn")
            action, = hub.explore()["suggested_next_actions"]
            self.assertEqual(action["stage"], "promote_self")
            self.assertEqual(hub.compare_task("gdn")["leaderboard"][0]["stage"], "promote_self")
            self.assertIn("--allow-self", action["action"])
            self.assertEqual(len(hub.board()["mode_c_verification_queue"]), 1)
            registered = hub.promote_submission("gdn", allow_self=True)["promoted"]
            self.assertEqual(registered["verification_level"], "self")
            self.assertEqual(hub.board()["mode_c_verification_queue"][0]["stage"], "self_verified")
            with patch.dict(self.node_cfg, agent_id="independent"):
                upgrade = pipeline.confirmation_plan("gdn", None, "0,1")
                self.assertEqual((upgrade["stage"], upgrade["planned_starts"]), ("self_verified", 12))
            self.assertIsNone(registered["performance_verified"])
            row, = hub.compare_task("gdn")["leaderboard"]
            self.assertEqual((row["stage"], row["gain_samples"]), ("self_verified", 0))
            profile, = hub.agent_capability_profiles(agent=self.node_cfg["agent_id"])["profiles"]
            self.assertEqual(profile["solution_design"]["verified_faster"], 0)
            lab.combine(["gdn"], "single")
            single = self.runs / "single"
            proofs = self._proofs(single, [sub["flag"]])
            with self.assertRaisesRegex(ValueError, "独立"):
                lab.advance_baseline(single, "shared", proofs, confirm=True, share="v1")
            with self.assertRaisesRegex(ValueError, "归因"):
                lab.advance_baseline(single, "missing", [], confirm=True)
            local = lab.advance_baseline(single, "solo-baseline", proofs, confirm=True)
            self.assertEqual(local["enabled"], ["gdn"])
            with self.assertRaises(FileExistsError):
                lab.advance_baseline(single, "solo-baseline", proofs, confirm=True)
            with patch.object(lab, "ENGINE"), patch.object(catalog, "REGISTRY", self.registry):
                lab._select_workspace("solo-baseline")
                self.assertEqual(catalog.switches(), lab.read(single / "arms.json")["B1"])
            other = lab.verify_submission("gdn", agent="other", run_name="indep")
            self.assertTrue(other["independent"])
            public = split_batch.research_record(self.runs / "indep", lab.validate_result)
            self.assertEqual(public["provenance"]["verification"], "independent")
            lab.attest(self.runs / "indep", self._proofs(self.runs / "indep", [sub["flag"]])[0])
            promoted = hub.promote_submission("gdn")["promoted"]
            self.assertEqual(promoted["verification_level"], "independent")
            self.assertEqual(promoted["verifications"], ["own", "indep"])
            self.assertTrue(promoted["performance_verified"])
            hub.promote_submission("gdn")
            self.assertEqual(catalog.read("local"), [promoted])
            lab._combination(["gdn"], self.hub_root)
            lab.combine(["gdn"], "confirmed")
            run = self.runs / "confirmed"
            proof = self._proofs(run, [sub["flag"]])
            shared = lab.advance_baseline(run, "shared", proof, confirm=True, share="v1")
            self.assertEqual(lab.checkout_baseline("v1", "rebuilt")["development"], shared["development"])
            self._verification(sub, "later", hit="correctness_failed")
            with self.assertRaisesRegex(ValueError, "失败"):
                hub.promote_submission("gdn", allow_self=True)
            with self.assertRaisesRegex(ValueError, "失败"):
                lab._combination(["gdn"], self.hub_root)
            self.assertEqual(catalog.read("local"), [promoted])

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
        with patch.object(hub, "atomic_claim_git", side_effect=AssertionError):
            local("task", "claim", "second")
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
        change = {"action": "new", "flag": "qwen35_moe", "review": "", "numerical_passed": False}
        hub._write_atomic(dev / "change.json", change)
        local("check", "dev2")
        with (pkg / "ascend_config.py").open("a") as dst:
            dst.write("    qwen35_moe: bool = False\n")
        (pkg / "ops/moe.py").write_text("# qwen35_moe")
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
        with patch.object(hub, "verification_lease", side_effect=AssertionError):
            local("verify-submission", "moe", "--run", "second-check")
        trial = self.runs / "second-check"
        proof = self._proofs(trial, ["qwen35_moe"])[0]
        with self.assertRaisesRegex(ValueError, "原实验"):
            lab.attest(trial, proof)
        local("attest", "second-check", "--evidence", proof)
        local("task", "promote", "moe", "--allow-self")
        local("combine", "moe", "--run", "b")
        b = self.runs / "b"
        proof = self._proofs(b, ["qwen35_moe"])[0]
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
        # Give the two independent config edits disjoint Git context.
        config = self.seed_engine / "vllm_ascend/ascend_config.py"
        config.write_text(config.read_text() + "    # insert here\n" + "    # padding\n" * 8)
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
        self._make_dev_run("other", ws, "qwen35_other", "__init__.py", "other", "# qwen35_other\n",
                           workload={"blocks": 1})
        cfg = ws / "vllm_ascend/ascend_config.py"
        cfg.write_text(config.read_text().replace("# insert here", "qwen35_other: bool = False"))
        other = lab.submit_run("other", task_id="other", submission_id="other", engine=ws, pre_verify=True)
        self._verification(other, "o1", hit="verified_faster")
        hub.promote_submission("other")
        ids = ["gdn", "other"]
        flags = ["qwen35_" + sid for sid in ids]

        def fake_execute(run, arm, plan, *, source=None, engine=None):
            arms = lab.read(run / "arms.json")
            for flag in flags:
                self.assertNotIn(flag, arms["reference"]["additional_config"])
                self.assertFalse(arms["B0"]["additional_config"][flag])
                self.assertTrue(arms["B1"]["additional_config"][flag])
            _write_arm(run / f"{arm}.jsonl", tpot=0.9 if candidate(arm) else 1.0)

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
        path.write_text(original.replace("qwen35_gdn", "qwen35_bad"))
        with self.assertRaisesRegex(ValueError, "校验失败"):
            lab.checkout_baseline("v2", "broken")
        path.write_text(original)
        with patch.object(lab, "ENGINE", self.seed_engine), patch.object(catalog, "REGISTRY", self.registry):
            lab._select_workspace("published")
            self.base_commit = shared["development"]
            hub.create_task("next-task", phase="decode", title="new", mode="solo", target="ops/next.py")
            hub.claim_task("next-task", author=node.identity(self.node_cfg))
            self._make_dev_run("new", lab.ENGINE, "qwen35_next", "ops/next.py", "next", "# qwen35_next")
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
            cfg = lab.ENGINE / "vllm_ascend/ascend_config.py"
            source = cfg.read_text()
            self._make_dev_run("extra", lab.ENGINE, "qwen35_extra", "ops/extra.py", "extra", "# qwen35_extra")
            cfg.write_text(source.replace("# padding", "qwen35_extra: bool = False", 1))
            extra = lab.submit_run("extra", task_id="extra", submission_id="extra", pre_verify=True)
        self._verification(extra, "extra-v", hit="verified_faster")
        hub.promote_submission("extra")
        with patch.object(lab, "ENGINE", self.seed_engine), patch.object(catalog, "REGISTRY", self.registry):
            lab._select_workspace("remote")
            with patch.object(lab, "doctor", return_value={"extensions": {}}), patch.object(lab, "execute", self._simulate):
                lab.combine(["new", "extra"], "combo3")
            child = self.runs / "combo3"
            proofs = self._proofs(child, ["qwen35_next", "qwen35_extra"])
            version = lab.advance_baseline(child, "dev3", proofs, confirm=True, share="v3")
        rebuilt = lab.checkout_baseline("v3", "rebuilt3")
        self.assertEqual(rebuilt["development"], version["development"])
        self.assertEqual(rebuilt["enabled"], ["gdn", "other", "new", "extra"])
        self.assertEqual(lab.checkout_baseline("v2", "rollback")["development"], shared["development"])
        with patch.object(sys, "argv", ["lab.py", "inventory", "--workspace", "next"]):
            lab.main()
            self.assertEqual(catalog.switches(), lab.read(run / "arms.json")["B1"])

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
            "import os, node\n"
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
            self.assertRaisesRegex(RuntimeError, "跨服务器原子推送竞争失败.*已自动回滚"),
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
            # Lease renewal works for active non-expired claim
            renewed = hub.renew_claim("task-merge", "c-early", lease_hours=48, hub_root=self.hub_root)
            self.assertEqual(hub.get_task_lock("task-merge", self.hub_root)["expires_at"], renewed["expires_at"])

            # Expired claim MUST NOT be renewable!
            claim_path = self.hub_root / "claims/task-merge__c-early.json"
            expired_ts = (dt.datetime.now(dt.timezone.utc) - dt.timedelta(hours=1)).isoformat()
            c_exp = json.loads(claim_path.read_text())
            c_exp["expires_at"] = expired_ts
            claim_path.write_text(json.dumps(c_exp))
            with self.assertRaisesRegex(ValueError, "过期，禁止续期"):
                hub.renew_claim("task-merge", "c-early", lease_hours=24, hub_root=self.hub_root)

            # Default CLI `task claim` is atomic (calls atomic_claim_git); `--local-only` uses local claim_task
            with (
                patch.object(hub, "atomic_claim_git", return_value={"ok": "atomic"}) as mock_atomic,
                patch.object(hub, "claim_task", return_value={"ok": "local"}) as mock_local,
            ):
                lab._dispatch_hub(["task", "claim", "task-merge"])
                mock_atomic.assert_called_once()
                mock_local.assert_not_called()
                lab._dispatch_hub(["task", "claim", "task-merge", "--local-only"])
                mock_local.assert_called_once()

    def test_claim_transfer_preserves_agent_identity_and_atomic_push(self):
        remote = self.root / "remote-transfer.git"
        subprocess.run(["git", "init", "-q", "--bare", "-b", "main", str(remote)], check=True)
        srv_a = self.root / "tr-a"
        _init_git_repo(srv_a, {"README.md": "init\n"})
        with patch.object(catalog, "REGISTRY", self.registry):
            hub.create_task("task-tr", title="Transfer test", mode="solo", phase="decode", hub_root=srv_a / "hub")
        subprocess.run(["git", "-C", srv_a, "add", "."], check=True)
        subprocess.run(
            ["git", "-C", srv_a, "-c", "user.name=A", "-c", "user.email=a@x", "commit", "-qm", "init task"],
            check=True,
        )
        subprocess.run(["git", "-C", srv_a, "remote", "add", "origin", str(remote)], check=True)
        subprocess.run(["git", "-C", srv_a, "push", "-q", "-u", "origin", "main"], check=True)
        subprocess.run(["git", "-C", srv_a, "config", "user.name", "SrvA"], check=True)
        subprocess.run(["git", "-C", srv_a, "config", "user.email", "a@x"], check=True)

        c1 = hub.atomic_claim_git(
            srv_a,
            "task-tr",
            author={"node_id": "srv-a", "agent_id": "coder-1", "hardware_tag": "Ascend910B2"},
            approach="gdn-pack",
            hub_root=srv_a / "hub",
        )
        # Transfer coder-1 -> coder-2 atomically
        c2 = hub.atomic_transfer_git(
            srv_a,
            "task-tr",
            from_claim_id=c1["claim_id"],
            to_owner={"node_id": "srv-b", "agent_id": "coder-2", "hardware_tag": "Ascend910B2"},
            note="profiled kv=1024, handing off implementation",
            hub_root=srv_a / "hub",
        )
        self.assertTrue(c2["atomic_pushed"])
        self.assertEqual(c2["owner"]["agent_id"], "coder-2")
        self.assertEqual(c2["approach"], "gdn-pack")
        self.assertEqual(c2["transferred_from"]["owner"]["agent_id"], "coder-1")
        # Original claim preserved with original owner identity and status=transferred
        old_c1 = json.loads((srv_a / f"hub/claims/task-tr__{c1['claim_id']}.json").read_text())
        self.assertEqual(old_c1["status"], "transferred")
        self.assertEqual(old_c1["owner"]["agent_id"], "coder-1")
        self.assertEqual(old_c1["transferred_to"]["claim_id"], c2["claim_id"])
        # Lock moved seamlessly to coder-2 with previous_owner recorded
        lock = hub.get_task_lock("task-tr", srv_a / "hub")
        self.assertEqual(lock["claim_id"], c2["claim_id"])
        self.assertEqual(lock["previous_owner"]["agent_id"], "coder-1")

        # Second hop: coder-2 -> coder-3 preserves full 2-hop handoff_history
        c3 = hub.transfer_claim(
            "task-tr",
            from_claim_id=c2["claim_id"],
            to_owner={"node_id": "srv-b", "agent_id": "coder-3"},
            note="passing to verifier-coder",
            hub_root=srv_a / "hub",
        )
        self.assertEqual(len(c3["handoff_history"]), 2)
        self.assertEqual(
            [h["from_owner"]["agent_id"] for h in c3["handoff_history"]],
            ["coder-1", "coder-2"],
        )
        # Cannot transfer to identical owner or transfer an expired claim
        with self.assertRaisesRegex(ValueError, "身份相同"):
            hub.transfer_claim(
                "task-tr",
                from_claim_id=c3["claim_id"],
                to_owner={"node_id": "srv-b", "agent_id": "coder-3"},
                hub_root=srv_a / "hub",
            )
        c3_path = srv_a / f"hub/claims/task-tr__{c3['claim_id']}.json"
        c3_data = json.loads(c3_path.read_text())
        c3_data["expires_at"] = (dt.datetime.now(dt.timezone.utc) - dt.timedelta(minutes=5)).isoformat()
        c3_path.write_text(json.dumps(c3_data))
        with self.assertRaisesRegex(ValueError, "过期，禁止转交"):
            hub.transfer_claim(
                "task-tr",
                from_claim_id=c3["claim_id"],
                to_owner={"node_id": "srv-c", "agent_id": "coder-4"},
                hub_root=srv_a / "hub",
            )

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
