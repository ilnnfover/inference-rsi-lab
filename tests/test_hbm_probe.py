import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock

from tools import hbm_probe

# A file-backed scalar exercises real spawn, remapping, abrupt exit and locks
# without requiring torch or making a claim about hardware IPC support.
FAKE_TORCH = """
import os
from pathlib import Path
from types import SimpleNamespace

class Tensor:
    def __init__(self, device):
        assert os.environ["ASCEND_RT_VISIBLE_DEVICES"] == "2,3"
        self.device = SimpleNamespace(type="npu", index=int(device[-1]))
        self.path = Path(os.environ["RSI_LOCKS_DIR"]) / device
    def fill_(self, value):
        self.path.write_text(str(value))
    def __getitem__(self, index):
        return self
    def item(self):
        return int(self.path.read_text())

npu = SimpleNamespace(set_device=lambda rank: None, mem_get_info=lambda: (10, 20),
                      empty_cache=lambda: None, synchronize=lambda: None)
bfloat16 = None
def empty(size, dtype, device):
    return Tensor(device)
"""


class HBMProbe(unittest.TestCase):
    def test_two_readers(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)
            for name in ("torch", "torch_npu"):
                package = path / f"{name}-1.0.dist-info"
                package.mkdir()
                (package / "METADATA").write_text(f"Name: {name}\nVersion: 1.0\n")
            (path / "torch.py").write_text(FAKE_TORCH)
            (path / "torch_npu.py").touch()
            env = dict(os.environ, PYTHONPATH=tmp, RSI_LOCKS_DIR=tmp)
            for flags in ([], ["--abort-first"]):
                cmd = [sys.executable, "-m", "tools.hbm_probe", "--devices", "2,3", *flags]
                output = subprocess.check_output(cmd, text=True, env=env, timeout=30)
                info, first, second = map(json.loads, output.splitlines())
                self.assertEqual(info["abort_first"], bool(flags))
                self.assertEqual([first["rank"], second["rank"]], [0, 1])
                self.assertEqual(len(second["reader_process_s"]), 2)
                self.assertEqual(hbm_probe.lab.node.inspect_locks(tmp), {})

    def test_reject_before_device_access(self):
        with self.assertRaises(ValueError):
            hbm_probe.probe("0,0", False, 20)
        with self.assertRaises(ValueError):
            hbm_probe.probe("0,1", False, 0)
        pipe = Mock()
        pipe.poll.return_value = False
        with self.assertRaises(TimeoutError):
            hbm_probe.receive(pipe, 1)
