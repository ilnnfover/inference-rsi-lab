import subprocess
from pathlib import Path
from unittest.mock import patch

import lab
from rsi_lab import hub
from rsi_lab.core import catalog, node
from rsi_lab.core.evidence import candidate, digest, save, schedule
from tests.hub_fixture import HubFixture, register_env_switch, write_arm
from tests.scope_fixture import plan_for
from tools.quick import quick_submissions

GRAPH = dict(cudagraph_mode="FULL_AND_PIECEWISE", cudagraph_capture_sizes=[1, 2, 16],
             max_cudagraph_capture_size=16)


class MultiAgentFixture(HubFixture):
    def setUp(self):
        super().setUp()
        self.model_dir = self.root / "model"
        self.model_dir.mkdir()
        for name in ("config.json", "tokenizer.json", "chat_template.jinja"):
            (self.model_dir / name).write_text("{}")
        (self.model_dir / "model-00001.safetensors").write_bytes(b"weights")
        self.node_cfg = self.save_node_config("agent-1", model_path=str(self.model_dir))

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
        register_env_switch(ws_engine / "vllm_ascend/envs.py", flag)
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
                write_arm(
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
        flag = f"VLLM_HUST_{name.upper()}"
        self._make_dev_run(name, ws, flag, target, name, f"# {flag}\n", workload=workload)
        return lab.submit_run(name, task_id=name, submission_id=name, engine=ws, pre_verify=True)

    def _verification(self, sub, name, verdict="review_signal", hit=None, gain=0.1, *, blocks=None, cards=None):
        files = {"candidate.patch": sub["patch_sha256"], "manifest.json": "a" * 64, "result.json": "b" * 64}
        plan = hub.confirmation(sub["workload"], {"blocks": blocks})
        verifier = {"node_id": "b", "agent_id": "verifier"}
        if cards:
            plan = dict(plan_for(cards, node="b", agent="verifier"), **plan,
                        submission_patch_sha256=sub["patch_sha256"])
            plan["environment"].update(commit=sub["base_commit"], host_commit=sub["host_commit"])
            verifier = plan["node"]
            snapshot = self.root / f"{name}-plan.json"
            save(snapshot, plan)
            files["plan.json"] = digest(snapshot)
        hub.record_verification(
            sub, verify_id=name, run_id=name, verifier=verifier,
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
        write_arm(run / f"{arm}.jsonl", tpot=0.9 if candidate(arm) else 1.0, n=plan["rounds"])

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
                    write_arm(path, tokens=(1,), ttft=.97 if on else 1.)
                else:
                    write_arm(path, tpot=duration, tokens=tokens)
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
