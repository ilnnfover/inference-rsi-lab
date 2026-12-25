"""Run Split-Batch's own checks on the proposed research archive, never on the live checkout."""

import hashlib
import json
import os
import subprocess
import tempfile
from pathlib import Path

from rsi_lab.core.evidence import digest

CHECKS = (
    ("ruff", "check", "."),
    ("ruff", "format", "--check", "."),
    ("pytest", "@tests/offline-checks.args"),
    ("pytest", "-q", "-m", "not host_tree"),
)


def suite_hash(root, commit):
    # Publishing a new history entry changes only JSON data and the generated index.
    rows = subprocess.check_output(["git", "-C", root, "ls-tree", "-r", "-z", commit]).split(b"\0")
    pinned = [
        row
        for row in rows
        if not row.endswith(b"\tINDEX.md")
        and not (b"\tdocs/optimization-history/" in row and row.endswith(b".json"))
    ]
    return hashlib.sha256(b"\0".join(pinned)).hexdigest()


def _command(stage, env, *command):
    proc = subprocess.run(
        command, cwd=stage, env=env, text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT
    )
    if proc.returncode:
        raise ValueError(f"Split-Batch 检查失败 {command[0]} ({proc.returncode})\n{proc.stdout[-2000:]}")
    return proc.stdout


def _environment(venv, home):
    venv = Path(venv).expanduser().resolve(strict=True)
    cfg = (venv / "pyvenv.cfg").read_text().lower().splitlines()
    if "include-system-site-packages = false" not in cfg or not (venv / "bin/python").is_file():
        raise ValueError("需要不继承系统包的 Split-Batch 测试虚拟环境")
    return {
        "PATH": str(venv / "bin") + os.pathsep + os.defpath,
        "HOME": home,
        "LANG": "C.UTF-8",
        "PYTHONDONTWRITEBYTECODE": "1",
    }


def _service(stage, env, run, record):
    op = record["operator"]
    if not op:
        raise ValueError("需要已登记服务路由的算子，不能按文件名推断归属")
    run = Path(run).resolve(strict=True)
    cfg = json.loads((run / op / "config.json").read_bytes())
    hosts = record["host_commits"].copy()
    if record["provenance"]["patch_sha256"] != hashlib.sha256(b"").hexdigest():
        if not record.get("host_pr"):
            raise ValueError("非空补丁须先核对宿主 PR 才能关联服务采集")
        hosts["vllm-ascend"] = record["host_pr"]["head"]
    if (
        type(cfg["world_size"]) is not int
        or cfg["world_size"] < 1
        or cfg["host_commits"] != hosts
        or cfg.get("phase", "decode") != record["workload"]["phase"]
        or cfg["world_size"] != record["environment"]["tp"]
    ):
        raise ValueError("服务采集双宿主、阶段或卡数与候选不一致")
    preview = json.loads(
        _command(
            stage,
            env,
            "python",
            "-m",
            "tools.operator_tools.serving_sync",
            "--run",
            str(run),
            "--operator",
            op,
        )
    )
    if preview["action"] != "preview" or preview["operator"] != op:
        raise ValueError("服务复核结果不匹配")
    return {
        "status": "archive_validated",
        "operator": op,
        "host_commits": hosts,
        "workloads": {name: item["status"] for name, item in preview["workloads"].items()},
        "summary_sha256": digest(run / op / "summary.json"),
    }


def validate(stage, venv, record, serving_run=None):
    with tempfile.TemporaryDirectory() as home:
        env = _environment(venv, home)
        bindir = Path(venv).expanduser().resolve() / "bin"
        # An editable install can otherwise test code from an unrelated working copy.
        module = "vllm_ascend_split_batch"
        installed = _command(
            stage,
            env,
            str(bindir / "python"),
            "-I",
            "-c",
            f"import importlib.util; print(importlib.util.find_spec('{module}').origin)",
        )
        package = Path(installed.strip()).parent
        source = stage / "src" / module
        for path in source.rglob("*.py"):
            other = package / path.relative_to(source)
            if not other.is_file() or digest(other) != digest(path):
                raise ValueError(f"虚拟环境中的 Split-Batch 源码与目标版本不符 {path.name}")
        # Some upstream checks inspect tracked files, including the proposed JSON.
        _command(stage, env, "git", "init", "-q")
        _command(stage, env, "git", "add", "-f", "--", ".")
        results = {}
        for tool, *args in CHECKS:
            stdout = _command(stage, env, str(bindir / tool), *args)
            results[" ".join([tool, *args])] = stdout.strip().splitlines()[-1]
        service = _service(stage, env, serving_run, record) if serving_run else {"status": "not_checked"}
    mod = json.loads((stage / "docs/mod-acceptance/evidence.json").read_bytes())
    return {
        "repository_checks": results,
        "diagnostic": {
            "verdict": record["verdict"],
            "token_mismatches": record["measurement"]["token_mismatches"],
            "attribution": (record["attribution"] or {}).get("verdict", "not_checked"),
        },
        "operator_microbenchmark": "not_checked",
        "operator_service": service,
        "combination": "not_checked",
        "mod": {
            "protocol": mod["sources"]["standard_id"],
            "datasets": [d["id"] for d in mod["contract"]["datasets"]],
            "targets": list(mod["contract"]["targets"]),
            "execution_complete": False,
            "acceptance_passed": None,
        },
    }
