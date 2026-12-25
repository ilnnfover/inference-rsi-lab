import signal
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from tools.probes import import_probe as probe
from tools.probes import import_workers


def report(mode):
    roles = {}
    for stage, names in enumerate(probe.STAGES):
        for role in names:
            start = 3 * stage if mode == "serial" else 0
            release = 3 * stage + 2 if mode == "serial" else stage + 2
            roles[role] = {
                "pid": 100 + len(roles), "created": start, "started": start + 1, "imported": start + 2,
                "released": release, "plugins": release + 0.1, "ready": release + 1,
                "pss_kib": 1024, "cpu_s": 2,
            }
    ready = max(r["ready"] for r in roles.values())
    return {"mode": mode, "roles": roles, "ready_s": ready, "wall_s": ready + 1}


class ImportProbeTests(unittest.TestCase):
    def setUp(self):
        self.batch = [report(mode) for mode in probe.ORDER]

    def test_elapsed_follows_last_rank_not_sum_of_workers(self):
        self.batch[1]["roles"]["tp1"]["ready"] += 1
        self.batch[1]["ready_s"] += 1
        summary = probe.summarize(self.batch)
        self.assertIsNone(summary["acceptance_passed"])
        self.assertEqual(summary["scope"], "imports_only")
        self.assertEqual(summary["paired_ready_saved_s"], [3, 4])
        self.assertEqual(summary["mean_ready_saved_s"], 3.5)
        self.assertEqual(summary["arms"][1]["cpu_s"], 8)
        self.assertEqual(summary["arms"][1]["pss_mib"], 4)

    def test_reject_partial_reordered_or_reused_process(self):
        for reports in (self.batch[:3], self.batch[1:] + self.batch[:1]):
            with self.assertRaises(ValueError):
                probe.summarize(reports)
        self.batch[0]["roles"]["tp1"]["pid"] = self.batch[0]["roles"]["tp0"]["pid"]
        with self.assertRaisesRegex(ValueError, "独立进程"):
            probe.summarize(self.batch)

    def test_unexpected_device_setup_or_source_path_fails_probe(self):
        torch = Mock()
        torch.npu.is_initialized.return_value = False
        torch.distributed.is_initialized.return_value = False
        sources = {"ASCEND_VLLM_HOST": "/host", "ASCEND_QWEN_SOURCE": "/engine"}
        modules = {
            "torch": torch, "vllm": Mock(__file__="/host/vllm/__init__.py"),
            "vllm_ascend": Mock(__file__="/engine/vllm_ascend/__init__.py"),
        }
        with patch.dict(sys.modules, modules), patch.dict(probe.os.environ, sources):
            import_workers.check_runtime()
            for state in (torch.npu, torch.distributed):
                state.is_initialized.return_value = True
                with self.assertRaisesRegex(RuntimeError, "初始化"):
                    import_workers.check_runtime()
                state.is_initialized.return_value = False
            modules["vllm"].__file__ = "/host-other/vllm/__init__.py"
            with self.assertRaisesRegex(RuntimeError, "导入源码"):
                import_workers.check_runtime()

    def test_import_can_overlap_but_release_must_wait_for_parent(self):
        for role, key, value in (("core", "released", 2.5), ("tp0", "imported", 5), ("tp1", "ready", 9)):
            with (
                self.subTest(role=role),
                patch.dict(self.batch[1]["roles"][role], {key: value}),
                self.assertRaisesRegex(ValueError, "依赖"),
            ):
                probe.summarize(self.batch)
        self.batch[0]["roles"]["tp0"]["created"] = 5
        with self.assertRaisesRegex(ValueError, "依赖"):
            probe.summarize(self.batch)

    def test_timeout_reaps_session_and_keeps_log(self):
        proc = Mock(pid=12)
        proc.wait.side_effect = [subprocess.TimeoutExpired("import", 1), -9]
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.object(probe.subprocess, "Popen", return_value=proc) as create,
            patch.object(probe.os, "killpg") as kill,
        ):
            with self.assertRaises(subprocess.TimeoutExpired):
                probe.launch(Path(tmp), "0-serial", {}, timeout=1)
            self.assertTrue(create.call_args.kwargs["start_new_session"])
            kill.assert_called_once_with(12, signal.SIGKILL)
            self.assertEqual(proc.wait.call_count, 2)
            self.assertTrue((Path(tmp) / "0-serial.log").exists())
            self.assertFalse((Path(tmp) / "0-serial.json").exists())
