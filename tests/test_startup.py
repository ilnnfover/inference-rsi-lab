import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import lab
from tools.probes.startup import report
from tools.probes.storage_probe import check_copy, costs, pcie_nvme, preflight, probe, residency, stage_stats, task_plan, track_cost


class Startup(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def test_nested_and_incomplete(self):
        root = self.root
        lab.save(root / "plan.json", {"order": ["R0", "AA0", "AA1", "R1", "00-0-B0"], "rounds": 7})
        for arm in ("profile", "export", "R0", "AA0"):
            lab.save(root / f"{arm}.command.json", {
                "start": f"2026-01-01T00:{'05:03' if arm == 'AA0' else '00:00'}+00:00",
                "end": f"2026-01-01T00:{'10:03' if arm == 'AA0' else '05:00'}+00:00",
                "process_s": 300, "exit_code": 0,
            })
            lab.save(root / f"{arm}.timing.json", dict(
                engine_init_s=240, warmup_s=3, measurement_s=12, rounds=1 if arm == "AA0" else 7,
            ))
            (root / f"{arm}.log").write_text(
                "Loading weights took 68.12 seconds\nLoading weights took 72.82 seconds\n"
                "Model loading took 32 GiB memory and 77.14 seconds\n"
                "Model runner load_model total time: 78.12 seconds\n"
                "torch.compile takes 55.0 s in total\n"
                "No available shared memory broadcast block found in 60 seconds\n"
                "Graph capturing finished in 16 secs, took 1.09 GiB\n"
                "init engine (profile, create kv cache, warmup model) took 60.20 seconds\n"
            )
        lab.save(root / "AA1.command.json", {"exit_code": 1, "process_s": 60})
        (root / "R1.log").touch()
        (root / "R1.timing.json").write_text("{")
        before = lab.evidence_files(root)
        output = report(root)
        self.assertEqual(lab.evidence_files(root), before)
        a, b, c, d = output["arms"]
        self.assertEqual([a["weights_s"], a["load_model_s"], a["compile_s"], a["capture_s"],
                          a["init_engine_log_s"]], [72.82, 78.12, 55, 16, 60.2])
        self.assertTrue(a["broadcast_warning"])
        self.assertEqual(a["outside_worker_timers_s"], 45)
        self.assertEqual(b["gap_s"], 3)
        self.assertEqual([b["status"], c["status"], d["status"]], ["early_stop", "failed", "incomplete"])
        self.assertEqual(output["unobserved"], ["00-0-B0"])
        self.assertEqual(output["complete_arm_stats"]["weights_s"]["n"], 1)
        self.assertEqual(output["observed_process_card_min"], 22)
        self.assertIsNone(d["weights_s"])

    def test_resident_screen_estimate_requires_complete_pair(self):
        order = ["R0", "00-0-B1"]
        workloads = [{"phase": "prefill"}, {"phase": "decode"}]
        lab.save(self.root / "plan.json", {
            "quick": True, "screen_workloads": workloads, "order": order, "rounds": 14,
        })
        for arm in order:
            lab.save(self.root / f"{arm}.command.json", {"process_s": 300, "exit_code": 0})
            lab.save(self.root / f"{arm}.timing.json", {
                "rounds": 14, "engine_init_s": 240, "warmup_s": 5, "measurement_s": 30,
            })
            result = report(self.root)
            self.assertEqual(result["workload"], workloads)
            self.assertEqual(result["resident_screen"]["estimated_avoided_init_s"], None if arm == "R0" else 480)

    def test_resident_screen_accounts_for_text_control_once(self):
        plan = {
            "quick": True, "screen_workloads": [{"phase": "prefill"}, {"phase": "decode"}],
            "order": ["R0", "00-0-B1"], "rounds": 6,
        }
        lab.save(self.root / "plan.json", plan)
        lab.save(self.root / "quick.json", {"total_card_minutes": 31})
        lab.save(self.root / "text_check.json", {"tokens_match": True})
        control = self.root / "default"
        control.mkdir()
        lab.save(control / "plan.json", dict(plan, order=["R0"]))

        def record(folder, arm, start, end):
            lab.save(folder / f"{arm}.command.json", {
                "start": f"2026-01-01T00:{start}+00:00", "end": f"2026-01-01T00:{end}+00:00",
                "process_s": 300, "exit_code": 0,
            })
            lab.save(folder / f"{arm}.timing.json", {
                "rounds": 6, "engine_init_s": 250 if folder == control else 210, "warmup_s": 5, "measurement_s": 20,
            })

        record(self.root, "R0", "05:03", "10:03")
        record(self.root, "00-0-B1", "10:08", "15:08")
        partial = report(self.root)
        self.assertEqual(partial["unobserved"], ["default/R0"])
        self.assertIsNone(partial["resident_screen"]["estimated_avoided_init_s"])
        record(control, "R0", "00:00", "05:00")
        summary = report(self.root)
        self.assertEqual([r["arm"] for r in summary["arms"]], ["R0", "R0", "00-0-B1"])
        self.assertEqual(summary["arms"][0]["folder"], "default")
        self.assertEqual([r["gap_s"] for r in summary["arms"]], [None, 3, 5])
        self.assertEqual(summary["observed_process_card_min"], 30)
        self.assertEqual(summary["resident_screen"]["observed_processes"], 3)
        self.assertEqual(summary["resident_screen"]["extra_control_starts"], 1)
        self.assertEqual(summary["resident_screen"]["estimated_avoided_init_s"], 420)
        self.assertEqual(summary["resident_screen"]["total_card_minutes"], 31)
        self.assertTrue(summary["text_check"]["tokens_match"])
        (control / "R0.timing.json").unlink()
        self.assertIsNone(report(self.root)["resident_screen"]["estimated_avoided_init_s"])

    def test_startup_requires_explicit_valid_round_counts(self):
        plan = {
            "quick": True, "screen_workloads": [{"phase": "prefill"}, {"phase": "decode"}],
            "order": ["R0", "00-0-B1"], "rounds": 6,
        }
        timing = {"engine_init_s": 210, "warmup_s": 5, "measurement_s": 20}
        for arm in plan["order"]:
            lab.save(self.root / f"{arm}.command.json", {"process_s": 300, "exit_code": 0})
        lab.save(self.root / "R0.timing.json", dict(timing, rounds=6))
        for planned, actual in [(6, None), (None, 6), (6, 6.0), (6, True), (6, 7), (0, 0)]:
            with self.subTest(planned=planned, actual=actual):
                current = dict(plan, rounds=planned)
                if planned is None:
                    del current["rounds"]
                (self.root / "plan.json").write_text(json.dumps(current))
                (self.root / "00-0-B1.timing.json").write_text(
                    json.dumps(timing if actual is None else dict(timing, rounds=actual))
                )
                summary = report(self.root)
                self.assertEqual(summary["arms"][1]["status"], "incomplete")
                self.assertIsNone(summary["resident_screen"]["estimated_avoided_init_s"])

    def test_shared_report_separates_control_and_baseline(self):
        groups = [f"candidate-{i:02d}" for i in range(4)]
        lab.save(self.root / "batch.json", {"groups": groups, "text_check": True})
        for name in ["default", "baseline", *groups]:
            folder = self.root / name
            folder.mkdir()
            arms = ["00-0-B1"] if name in groups else ["R0"]
            if name == "baseline":
                arms.append("R1")
            lab.save(folder / "plan.json", {
                "quick": True, "order": arms, "rounds": 3, "screen_workloads": [{"phase": "prefill"}],
            })
            for label in arms:
                lab.save(folder / f"{label}.command.json", {"exit_code": 0, "process_s": 300})
                lab.save(folder / f"{label}.timing.json", {
                    "rounds": 3, "engine_init_s": 250 if name == "default" else 210,
                    "warmup_s": 5, "measurement_s": 20,
                })
        (self.root / "default/R0.log").write_text(
            "Multi-modal warmup completed in 38.5s\nReadonly multi-modal warmup completed in 3.3s\n"
        )
        summary = report(self.root)
        self.assertEqual([r["folder"] for r in summary["arms"]], ["default", "baseline", *groups, "baseline"])
        self.assertEqual(summary["arms"][0]["mm_warmup_s"], 38.5)
        self.assertEqual(summary["arms"][0]["readonly_mm_warmup_s"], 3.3)
        self.assertIsNone(summary["arms"][1]["mm_warmup_s"])
        self.assertEqual(summary["observed_process_card_min"], 70)
        self.assertEqual(summary["shared_screen"]["shared_starts"], 6)
        self.assertEqual(summary["shared_screen"]["estimated_avoided_init_s"], 420)
        cls = "vllm.model_executor.models.qwen3_5.Qwen3_5MoeForConditionalGeneration"
        (self.root / "baseline/R0.log").write_text(
            f"Loaded model info for class {cls}\nRegistry inspect model class: Elapsed time 23.45 secs\n"
        )
        (self.root / "baseline/R1.log").write_text(
            f"Loaded model info for class {cls} from cache\nRegistry inspect model class: Elapsed time 0.00012 secs\n"
        )
        (self.root / "candidate-00/00-0-B1.log").write_text("Quick model info seeded abc\n")
        warm = self.root / "baseline/R1.timing.json"
        warm.write_text(json.dumps(dict(lab.read(warm), engine_init_s=187)))
        summary = report(self.root)
        rows = summary["arms"]
        self.assertEqual([r["model_info_hit"] for r in rows], [None, False, None, None, None, None, True])
        self.assertEqual([rows[1]["registry_inspect_s"], rows[-1]["registry_inspect_s"]], [23.45, 0.00012])
        self.assertEqual(summary["shared_screen"]["estimated_avoided_init_s"], 3 * 210 - 187)
        timing = lab.read(warm)
        del timing["rounds"]
        warm.write_text(json.dumps(timing))
        self.assertIsNone(report(self.root)["shared_screen"]["estimated_avoided_init_s"])
        (self.root / "baseline/R1.timing.json").unlink()
        self.assertIsNone(report(self.root)["shared_screen"]["estimated_avoided_init_s"])

    def test_copy(self):
        a, b = self.root / "a", self.root / "b"
        for folder in (a, b):
            folder.mkdir()
            for name in ("config.json", "tokenizer.json", "chat_template.jinja", "a.safetensors"):
                (folder / name).write_bytes(b"ok")
        self.assertEqual(check_copy(a, b), 8)
        receipt = b / ".checkpoint-receipt.json"
        receipt.write_text("{}")
        self.assertEqual(check_copy(a, b), 8)
        receipt.unlink()
        receipt.symlink_to(a / "config.json")
        with self.assertRaisesRegex(ValueError, "清单"):
            check_copy(a, b)
        receipt.unlink()
        (b / "extra.json").write_text("{}")
        with self.assertRaisesRegex(ValueError, "清单"):
            check_copy(a, b)
        (b / "extra.json").unlink()
        with patch("tools.probes.storage_probe.mount_id", side_effect=[1, 2]), self.assertRaisesRegex(ValueError, "落盘"):
            check_copy(a, b)
        shard = b / "a.safetensors"
        shard.write_bytes(b"no")
        with self.assertRaisesRegex(ValueError, "校验"):
            check_copy(a, b)
        shard.unlink()
        shard.symlink_to(a / shard.name)
        with self.assertRaisesRegex(ValueError, "落盘"):
            check_copy(a, b)

    def test_storage_preflight_uses_resolved_mount_without_copy_or_hash(self):
        source = self.root / "source"
        source.mkdir()
        for name in ("config.json", "tokenizer.json", "chat_template.jinja", "a.safetensors"):
            (source / name).write_bytes(b"ok")
        alias = self.root / "nested"
        alias.symlink_to(source)
        nfs = {"backing": "nfs", "filesystem": "nfs4", "read_only": True, "available_bytes": 100}
        disk = {"backing": "pcie_nvme", "read_only": True, "available_bytes": 7}
        dest = self.root / "not-yet-copied"
        with (
            patch("tools.probes.storage_probe.storage", side_effect=[nfs, nfs, nfs, disk]) as storage,
            patch.object(lab, "digest", side_effect=AssertionError("preflight must not hash weights")),
            patch.object(lab.node, "acquire_devices") as lock,
        ):
            duplicate = preflight(source, alias)
            self.assertIn("same_filesystem", duplicate["issues"])
            self.assertIn("pcie_nvme_unconfirmed", duplicate["issues"])
            self.assertEqual(storage.call_args.args, (source,))
            staged = preflight(source, dest)
            self.assertIn("not_writable", staged["issues"])
            self.assertIn("insufficient_space", staged["issues"])
            self.assertEqual(staged["required_bytes"], 8)
            self.assertEqual(staged["shards"], 1)
            self.assertFalse(staged["hashes_checked"])
            self.assertFalse(dest.exists())
            storage.side_effect = [dict(nfs, filesystem="nfs"), disk]
            self.assertIn("source_not_nfs4", preflight(source, dest)["issues"])
            lock.assert_not_called()

    def test_nvme_checks_all_underlying_devices_and_transport(self):
        mapped = self.root / "dm-0"
        slaves = mapped / "slaves"
        slaves.mkdir(parents=True)
        for i in range(2):
            controller = self.root / f"nvme{i}"
            namespace = controller / f"nvme{i}n1"
            partition = namespace / f"nvme{i}n1p1"
            partition.mkdir(parents=True)
            (controller / "transport").write_text("pcie\n")
            (partition / "partition").touch()
            (slaves / partition.name).symlink_to(partition)
        self.assertTrue(pcie_nvme(mapped))
        (self.root / "nvme1/transport").write_text("tcp\n")
        self.assertFalse(pcie_nvme(mapped))
        (self.root / "sdb").mkdir()
        self.assertFalse(pcie_nvme(self.root / "sdb"))

    def test_storage_failure_charges_elapsed_lock_time(self):
        with (
            patch("tools.probes.storage_probe.time.monotonic", side_effect=[10, 100]),
            self.assertRaisesRegex(RuntimeError, "stop"),
            track_cost(self.root, 60, 15, "yes"),
        ):
            raise RuntimeError("stop")
        cost = lab.read(self.root / "cost.json")
        self.assertEqual(cost["copy_card_minutes"], 2)
        self.assertEqual(cost["locked_card_minutes"], 3)
        self.assertEqual(cost["verify_s"], 15)

    def test_storage_stage_stats_skip_missing_log_fields(self):
        rows = [
            {"storage": "local", "weights_s": 2, "load_model_s": 5, "process_s": 10},
            {"storage": "local", "weights_s": None, "load_model_s": 7, "process_s": 12},
            {"storage": "source", "process_s": 22},
        ]
        results = stage_stats(rows)
        self.assertEqual(results["source"]["weights_s"], {"n": 0})
        self.assertEqual(results["local"]["weights_s"]["n"], 1)
        self.assertEqual(results["local"]["load_model_s"], {"n": 2, "min": 5, "max": 7, "median": 6})

    def test_storage_task_binds_current_engine_and_validates_workload(self):
        tid = "task-opp-prefill-comm-overlap"
        fixture_hub = Path(__file__).resolve().parent / "fixtures" / "hub"
        task = lab.hub.get_task(tid, hub_root=fixture_hub)
        pin = lab.catalog.read("baseline")
        env = {"commit": pin["development"], "host_commit": pin["host"]}
        with (
            patch.object(lab, "snapshot", return_value=env),
            patch.object(lab, "engine_config", return_value={"model": "current"}),
            patch.object(lab.hub, "get_task", return_value=task),
        ):
            plan = task_plan(tid, "0,1")
            self.assertEqual(plan["engine"]["model"], "current")
            self.assertEqual(plan["order"], ["R0"])
            self.assertEqual(plan["workload_sha256"], lab.hub.workload_sha256(plan))
            with self.assertRaisesRegex(ValueError, "TP2"):
                task_plan(tid, "0,0")
            env["host_commit"] = "other"
            with self.assertRaisesRegex(ValueError, "固定基线"):
                task_plan(tid, "0,1")
            task["workload_sha256"] = "invalid"
            with self.assertRaisesRegex(ValueError, "负载"):
                task_plan(tid, "0,1")

    def test_storage_cost(self):
        def rows(a, b):
            return [{"storage": k, "process_s": v} for k, times in (("source", a), ("local", b)) for v in times]
        self.assertEqual(costs(rows([105, 90, 90], [80, 80, 80]), 50)["estimated_break_even_starts"], 4)
        self.assertIsNone(costs(rows([105, 80], [80, 81]), 50)["estimated_break_even_starts"])
        self.assertIsNone(costs(rows([105, 90], [80, 80]), None)["estimated_break_even_starts"])

    @unittest.skipUnless(Path("/dev/shm").is_dir(), "requires tmpfs for a second filesystem")
    def test_residency_is_byte_weighted_and_clamps_partial_pages(self):
        (self.root / "a.safetensors").write_bytes(b"0" * 1025)
        (self.root / "b.safetensors").write_bytes(b"0" * 8192)
        with patch("tools.probes.storage_probe.subprocess.run") as run:
            run.return_value.stdout = "4096 1025\n0 8192\n"
            row = residency(self.root)
            self.assertEqual(row, {"bytes": 9217, "resident_bytes": 1025, "fraction": 1025 / 9217})
            for output in ("0 1025\n", "unexpected\n", "0 1025\n0 8191\n", "-1 1025\n0 8192\n"):
                run.return_value.stdout = output
                self.assertIsNone(residency(self.root)["fraction"])
            run.side_effect = FileNotFoundError("private path")
            self.assertEqual(residency(self.root), {"fraction": None, "error": "FileNotFoundError"})

    def test_probe(self):
        with tempfile.TemporaryDirectory(dir="/dev/shm") as tmp:
            local = Path(tmp)
            if local.stat().st_dev == self.root.stat().st_dev:
                self.skipTest("need separate filesystems")
            for folder in (self.root, local):
                for name in ("config.json", "tokenizer.json", "chat_template.jinja", "a.safetensors"):
                    (folder / name).write_bytes(b"ok")
            run = self.root / "original"
            run.mkdir()
            lab.save(run / "plan.json", dict(
                mode="live", devices="0,1", rounds=3, batch=1, input_len=32, output_len=1,
                engine={"model": str(self.root), "tensor_parallel_size": 2}, environment={"weights_stat": {}},
            ))

            def execute(folder, arm, plan, *, source):
                self.assertEqual(arm, "R0")
                owner = {"run": folder.name, "sweep": plan.get("sweep")}
                with lab.node.acquire_devices(["0", "1"], owner, lab.NODE_CFG["locks_dir"]):
                    self.assertEqual(len(lab.node._HELD_LOCKS), 2)
                lab.save(folder / "R0.command.json", dict(process_s=7, exit_code=0))
                lab.save(folder / "R0.timing.json", dict(engine_init_s=4, warmup_s=1, measurement_s=1, rounds=3))
                with (folder / "R0.jsonl").open("w") as out:
                    for i in range(3):
                        print(json.dumps(dict(round=i, prompt_sha256="x", batch=1, output_tokens_per_s=1,
                                              requests=[dict(tokens=[1], ttft_s=1)])), file=out)

            with self.assertRaisesRegex(ValueError, "对照条件"):
                probe(run, local, 10, 3)
            with (
                patch.object(lab, "RUNS", self.root),
                patch("tools.probes.storage_probe.storage", side_effect=[
                    {"filesystem": "nfs4", "backing": "nfs"},
                    {"filesystem": "xfs", "backing": "pcie_nvme"},
                ] * 2),
                patch.object(lab, "snapshot", return_value={"weights_stat": {}}),
                patch.object(lab, "reference_source"),
                patch.object(lab, "execute", execute),
                patch.dict(lab.NODE_CFG, locks_dir=self.root / "locks"),
            ):
                probe(run, local, 10, 3)
                def sample(folder):
                    self.assertFalse(lab.node._HELD_LOCKS)
                    return {"fraction": 0.8 if folder == self.root else 0.4}

                with (
                    patch("tools.probes.storage_probe.task_plan", return_value=lab.read(run / "plan.json")),
                    patch("tools.probes.storage_probe.residency", side_effect=sample),
                ):
                    probe(None, local, None, 3, task="task-name", devices="0,1", page_cache=True)
            existing = lab.read(next(self.root.glob(".storage/task-name-*/storage.json")))
            self.assertEqual(set(existing["page_cache"]), {"before_hash", "after_hash", "after_runs"})
            for row in existing["page_cache"].values():
                self.assertEqual(row["source"]["fraction"], 0.8)
                self.assertEqual(row["local"]["fraction"], 0.4)
            self.assertIsNone(existing["copy_s"])
            self.assertIsNone(existing["estimated_break_even_starts"])
            self.assertEqual(len(existing["rows"]), 6)
            result = lab.read(next(self.root.glob(".storage/original-*/storage.json")))
            self.assertNotIn("page_cache", result)
            self.assertTrue(result["storage_check"]["hashes_checked"])
            self.assertIsNone(result["copy_card_minutes"])
            self.assertGreater(result["locked_card_minutes"], 0)
            self.assertEqual(result["stage_stats"]["source"]["process_s"]["n"], 3)
            self.assertEqual([r["storage"] for r in result["rows"]],
                             ["source", "local", "local", "source", "source", "local"])
            self.assertEqual(list(run.iterdir()), [run / "plan.json"])
