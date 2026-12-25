import json
import multiprocessing
import os
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from tools.probes import hbm_recovery as recovery


def reference(rank):
    return {"rank": rank, "sha256": f"weight-{rank}", "output_sha256": f"output-{rank}"}


def fake_owner(devices, source, control, writers):
    control.send([reference(r) for r in range(2)])
    while True:
        message = control.recv()
        if message == "release":
            control.send([0, 0])
            return
        if message == "check":
            control.send("unchanged")
        else:
            for rank in range(2):
                writers[rank].send((message, reference(rank)))


def dead_owner(devices, source, control, writers):
    os._exit(42)


def fake_reader(devices, rank, source, channel, report, step, abort):
    if channel is None:
        report.send(reference(rank))
        return
    report.send("ready")
    number, row = channel.recv()
    if number != step or row["rank"] != rank:
        raise ValueError("wrong request")
    if abort:
        report.send(dict(row, fault_armed=True))
        os._exit(23)
    report.send(row)


def late_exit(devices, rank, source, channel, report, step, abort):
    fake_reader(devices, rank, source, channel, report, step, abort)
    if rank == 1 and channel is not None:
        os._exit(9)


def lose_once(devices, rank, source, channel, report, step, abort):
    fake_reader(devices, rank, source, channel, report, step, abort)
    marker = Path(os.environ["HOLDER_TEST_MARKER"])
    if rank == 0 and channel is not None and step == 1 and not marker.exists():
        marker.touch()
        os._exit(9)


def hang(devices, rank, source, channel, report, step, abort):
    time.sleep(30)


class Recovery(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.locks = self.root / "locks"
        self.before = {p.pid for p in multiprocessing.active_children()}
        self.enterContext(patch.object(recovery.lab, "RUNS", self.root))
        self.enterContext(patch.dict(recovery.lab.NODE_CFG, locks_dir=str(self.locks)))
        self.enterContext(patch.object(recovery.lab, "device_map", return_value={"0": "3", "1": "4"}))
        self.enterContext(patch.object(recovery, "owner", fake_owner))
        self.enterContext(patch.object(recovery, "reader", fake_reader))
        self.checks = []

        def check(physical, *, require_idle=True, baseline=None):
            self.assertEqual(physical, ["3", "4"])
            self.assertTrue(all((self.locks / f"npu-{r}.lock").stat().st_size for r in range(2)))
            if require_idle:
                self.assertEqual({p.pid for p in multiprocessing.active_children()}, self.before)
            self.checks.append(require_idle)
            return [10, 12]

        self.enterContext(patch.object(recovery, "inspect", side_effect=check))

    def tearDown(self):
        self.assertEqual({p.pid for p in multiprocessing.active_children()}, self.before)
        self.assertFalse(recovery.lab.node.inspect_locks(self.locks))

    def test_fault_discards_both_ranks_before_reloading(self):
        result = recovery.run("0,1", fault=1, timeout=8)
        old, new = result["generations"]
        self.assertTrue(old["invalidated"])
        self.assertEqual(old["reader_exit_codes"], [0, 23])
        self.assertEqual(len(old["reads"]), 1)
        self.assertNotEqual(old["owner_pid"], new["owner_pid"])
        self.assertFalse(new["invalidated"])
        self.assertEqual(len(new["reads"]), 2)
        self.assertIsNone(result["acceptance_passed"])
        self.assertEqual(self.checks, [True, True, False, True, False, True, True])

    def test_normal_reuse(self):
        result = recovery.run("0,1", timeout=8)
        one, = result["generations"]
        self.assertEqual(len(one["reads"]), 2)
        self.assertFalse(one["invalidated"])

    def test_a_report_followed_by_crash_is_not_success(self):
        with patch.object(recovery, "reader", late_exit), self.assertRaises(recovery.ReaderLost):
            recovery.run("0,1", timeout=8)
        self.assertFalse(list(self.root.rglob("summary.json")))
        self.assertTrue(list(self.root.rglob("failures.jsonl")))

    def test_real_loss_does_not_require_fault_injection(self):
        with (
            patch.object(recovery, "reader", lose_once),
            patch.dict(os.environ, HOLDER_TEST_MARKER=str(self.root / "lost")),
        ):
            result = recovery.run("0,1", timeout=8)
        self.assertEqual(result["status"], "recovered")
        old, new = result["generations"]
        self.assertFalse(old["injected"])
        self.assertEqual(old["reader_exit_codes"], [9, 0])
        self.assertEqual(len(old["reads"]), 1)
        self.assertEqual(len(new["reads"]), 2)

    def test_driver_must_clear_before_second_owner(self):
        calls = 0

        def stalled(physical, *, require_idle=True, baseline=None):
            nonlocal calls
            calls += 1
            if calls >= 4:
                raise RuntimeError("HBM still busy")
            return [50, 51]

        with (
            patch.object(recovery, "inspect", side_effect=stalled),
            self.assertRaisesRegex(RuntimeError, "HBM still busy"),
        ):
            recovery.run("0,1", timeout=8, fault=0)
        attempt = json.loads(next(self.root.rglob("attempt.json")).read_text())
        self.assertEqual(len(attempt["generations"]), 1)
        self.assertTrue(list(self.root.rglob("cost.json")))
        self.assertFalse(list(self.root.rglob("summary.json")))

    def test_dead_owner_does_not_publish_or_hang(self):
        with patch.object(recovery, "owner", dead_owner), self.assertRaisesRegex(RuntimeError, "交接"):
            recovery.run("0,1", timeout=5)
        self.assertFalse(list(self.root.rglob("summary.json")))

    def test_failed_read_invalidates_even_if_caller_handles_error(self):
        record = {}
        reference_rows = [reference(r) for r in (0, 1)]
        with recovery.generation("0,1", None, 5, reference_rows, record) as attach:
            with self.assertRaises(recovery.ReaderLost):
                attach(0)
            with self.assertRaisesRegex(RuntimeError, "失效"):
                attach()
        self.assertTrue(record["invalidated"])
        self.assertEqual(record["reads"], [])

    def test_hung_pair_is_reaped(self):
        with patch.object(recovery, "reader", hang), self.assertRaises(TimeoutError):
            recovery.run("0,1", timeout=1)
        self.assertFalse(list(self.root.rglob("summary.json")))


class Guards(unittest.TestCase):
    def test_invalid_inputs_before_device_access(self):
        with self.assertRaises(ValueError):
            recovery.run("0,0")
        with self.assertRaises(ValueError):
            recovery.run("0,1", fault=2)

    def test_reject_wrong_rank_hash_or_output(self):
        base = [reference(0), reference(1)]
        for fields in ({"rank": 1}, {"sha256": "wrong"}, {"output_sha256": "wrong"}):
            with self.assertRaises(ValueError):
                recovery.validate([dict(base[0], **fields), base[1]], base)

    def test_driver_state_requires_explicit_empty_process_table(self):
        text = ("| 3 910B2 | OK |\n| 0 | bus | 3430 / 65536 |\n"
                "| 4 910B2 | OK |\n| 0 | bus | 3432 / 65536 |\n"
                "| No running processes found in NPU 4 |\n")
        self.assertEqual(recovery.driver_state(text, ["4", "3"]), ([3432, 3430], False))
        text += "| No running processes found in NPU 3 |\n"
        self.assertEqual(recovery.driver_state(text, ["3", "4"]), ([3430, 3432], True))
        with self.assertRaises(RuntimeError):
            recovery.driver_state(text, ["3", "8"])

    def test_wait_for_driver_memory_after_context_exit(self):
        with (
            patch.object(recovery.time, "sleep") as sleep,
            patch.object(recovery.subprocess, "check_output", return_value="table"),
            patch.object(recovery, "driver_state", side_effect=[
                ([45, 46], True), ([10, 11], False), ([11, 11], True),
            ]),
        ):
            self.assertEqual(recovery.inspect(["3", "4"], baseline=[10, 11]), [11, 11])
        self.assertEqual(sleep.call_count, 2)

    def test_refuse_copy_strided_or_wrong_rank(self):
        torch = Mock()
        weight = Mock(dtype=torch.bfloat16, requires_grad=False, shape=(64, 64))
        weight.device.type = "npu"
        weight.device.index = 1
        weight.stride.return_value = (64, 1)
        weight.storage_offset.return_value = 0
        weight.data_ptr.return_value = 17
        torch.nn.Parameter.return_value.data_ptr.return_value = 17
        recovery.bind(torch, weight, 1, 64)
        with self.assertRaises(ValueError):
            recovery.bind(torch, weight, 0, 64)
        torch.nn.Parameter.return_value.data_ptr.return_value = 42
        with self.assertRaisesRegex(ValueError, "复制"):
            recovery.bind(torch, weight, 1, 64)
        weight.stride.return_value = (1, 64)
        with self.assertRaisesRegex(ValueError, "布局"):
            recovery.bind(torch, weight, 1, 64)

    def test_shard_change_and_path_escape(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            model = root / "model"
            model.mkdir()
            shard = model / "weights.safetensors"
            index = model / "model.safetensors.index.json"
            index.write_text(json.dumps({"weight_map": {recovery.KEY: shard.name}}))
            shard.write_bytes(b"placeholder")
            stamp = recovery.checkpoint(model)[1]
            shard.write_bytes(b"changed")
            self.assertNotEqual(recovery.checkpoint(model)[1], stamp)
            target = root / "outside"
            target.touch()
            index.write_text(json.dumps({"weight_map": {recovery.KEY: "../outside"}}))
            with self.assertRaises(ValueError):
                recovery.checkpoint(model)
