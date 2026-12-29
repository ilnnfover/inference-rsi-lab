"""Isolated Git repositories, registry and synthetic measurements for Hub tests."""

import atexit
import json
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

from rsi_lab.core import node
from rsi_lab.core.evidence import save

_SEED_TEMPLATE = None


def private_profile_parent(test, name="v1"):
    from unittest.mock import patch

    import lab
    from rsi_lab import hub
    from rsi_lab.core import catalog

    test.enterContext(patch.dict(lab.NODE_CFG, workspaces_dir=test.root / "workspaces"))
    # Intentionally reuse the same Git commit to isolate the switch difference.
    pin = dict(catalog.read("baseline"), enabled=["gdn-decode-preprocess"], version=None)
    engine = node.workspace_engine(name, lab.NODE_CFG)
    overlay = engine / ".git/registry"
    overlay.mkdir(parents=True)
    for filename, data in catalog.registry_snapshot().items():
        (overlay / filename).write_text(data)
    (overlay / "baseline.json").write_text(json.dumps(pin))
    with patch.object(catalog, "REGISTRY", overlay):
        source = dict(pin, switches_sha256=hub.canonical_sha256(catalog.switches()))
    lab.save(engine.parent / "baseline-source.json", {"source": source})

    def git(repo, *args):
        if args == ("rev-parse", "HEAD"):
            return pin["host" if repo == lab.HOST else "development"].encode()
        return b""

    test.enterContext(patch.object(lab, "git", git))
    return engine


def init_git_repo(path, files):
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


def write_arm(path, rate=0.5, ttft=1.0, tpot=1.0, tokens=(1, 2), n=3, prompt="abc"):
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


def register_env_switch(path, flag, default="0"):
    text = path.read_text()
    entry = f'    "{flag}": lambda: os.getenv("{flag}", "{default}") == "1",\n'
    pos = text.rindex("}")
    path.write_text(text[:pos] + entry + text[pos:])


def _seed_template():
    """Build immutable seed git repos once per process; each test copies them via copytree."""
    global _SEED_TEMPLATE
    if _SEED_TEMPLATE is not None and _SEED_TEMPLATE["root"].exists():
        return _SEED_TEMPLATE
    root = Path(tempfile.mkdtemp(prefix="rsi-lab-seed-"))
    atexit.register(shutil.rmtree, root, ignore_errors=True)
    host_repo = root / "host-vllm"
    host_commit = init_git_repo(host_repo, {"vllm/__init__.py": "# host\n"})
    seed_engine = root / "seed-engine"
    base_commit = init_git_repo(
        seed_engine,
        {
            ".gitignore": "*.so\n_version.py\n",
            "vllm_ascend/__init__.py": "",
            "vllm_ascend/ascend_config.py": "class AscendConfig:\n    base_opt: bool = False\n",
            "vllm_ascend/envs.py": "import os\n\nenv_variables = {\n}\n",
            "vllm_ascend/ops/gdn.py": "def gdn_step():\n    return 1\n",
            "vllm_ascend/ops/moe.py": "def moe_step():\n    return 1\n",
        },
    )
    va_base = root / "va-base"
    pkg = va_base / "vllm_ascend"
    pkg.mkdir(parents=True)
    (pkg / "_version.py").write_text("__version__ = '0.1'\n")
    (pkg / "libvllm_ascend_kernels.so").write_bytes(b"ELF-kernel")
    (pkg / "vllm_ascend_C.cpython-312-aarch64-linux-gnu.so").write_bytes(b"ELF-ext")
    node.copy_native_extensions(va_base, seed_engine)
    _SEED_TEMPLATE = {
        "root": root,
        "host_repo": host_repo,
        "host_commit": host_commit,
        "seed_engine": seed_engine,
        "base_commit": base_commit,
        "va_base": va_base,
    }
    return _SEED_TEMPLATE


class HubFixture(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.hub_root = self.root / "hub"
        self.registry = self.root / "registry"
        self.registry.mkdir()
        self.runs = self.root / "runs"
        self.runs.mkdir()
        self.workspaces = self.root / "workspaces"
        self.locks = self.root / "locks"

        tpl = _seed_template()
        self.host_repo = self.root / "host-vllm"
        self.seed_engine = self.root / "seed-engine"
        self.va_base = self.root / "va-base"
        shutil.copytree(tpl["host_repo"], self.host_repo)
        shutil.copytree(tpl["seed_engine"], self.seed_engine)
        shutil.copytree(tpl["va_base"], self.va_base)
        self.host_commit = tpl["host_commit"]
        self.base_commit = tpl["base_commit"]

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

    def save_node_config(self, agent_id, **settings):
        return node.save_config(
            {
                "node_id": "srv-a",
                "agent_id": agent_id,
                "host_vllm": str(self.host_repo),
                "va_base": str(self.va_base),
                "runtime_python": "/usr/bin/python3",
                "runtime_env": str(self.root / "env.sh"),
                "runs_dir": str(self.runs),
                "workspaces_dir": str(self.workspaces),
                "locks_dir": str(self.locks),
                "hardware_tag": "Ascend910B2",
                "npu_slots": ["0,1", "2,3"],
                **settings,
            },
            config_path=self.root / "node.local.json",
        )
