"""Pinned source and switch metadata for standalone operator replay."""

import ast
import hashlib
import io
import json
import re
import subprocess
import zipfile
from functools import lru_cache
from pathlib import Path

from rsi_lab.paths import ROOT

REGISTRY = ROOT / "registry"
NEW_FLAG_RE = re.compile(r"VLLM_HUST_[A-Z0-9_]+")


def _env_var_entries(text: str, flag: str) -> list[ast.AST]:
    """Return AST value nodes for `flag` in `env_variables` inside vllm_ascend/envs.py."""
    if not text.strip():
        return []
    tree = ast.parse(text)
    entries = []
    for node in tree.body:
        target = None
        value = None
        if isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
            target, value = node.target.id, node.value
        elif isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
            target, value = node.targets[0].id, node.value
        if target != "env_variables" or not isinstance(value, ast.Dict):
            continue
        for key, val in zip(value.keys, value.values, strict=True):
            if isinstance(key, ast.Constant) and key.value == flag:
                entries.append(val)
    return entries




def env_switch_defined(text: str, flag: str) -> bool:
    try:
        return bool(_env_var_entries(text, flag))
    except SyntaxError:
        return False






def read(name, registry=None):
    if registry is not None:
        return json.loads(registry[name + ".json"])
    return json.loads((REGISTRY / (name + ".json")).read_text())


def registry_snapshot():
    return {p.name: p.read_text() for p in REGISTRY.glob("*.json")}


def fingerprint(files=None):
    files = registry_snapshot() if files is None else files
    return hashlib.sha256(b"".join(files[k].encode("utf-8") for k in sorted(files))).hexdigest()


@lru_cache(maxsize=16)
def _historical_registry(expected):
    """Read committed snapshots without checking out a different revision."""
    git = ["git", "-C", str(ROOT)]
    revisions = subprocess.check_output([*git, "log", "--format=%H", "--", "registry"]).splitlines()
    for revision in revisions:
        data = subprocess.check_output([*git, "archive", "--format=zip", revision, "registry/"])
        with zipfile.ZipFile(io.BytesIO(data)) as archive:
            files = {Path(p).name: archive.read(p).decode("utf-8") for p in archive.namelist()
                     if Path(p).parent == Path("registry") and p.endswith(".json")}
        if fingerprint(files) == expected:
            return files
    raise ValueError("本地历史缺少与采集摘要匹配的 registry")


def offline_registry(environment):
    expected = environment.get("registry")
    if "registry_files" in environment:
        files = environment["registry_files"]
        if not isinstance(files, dict) or fingerprint(files) != expected:
            raise ValueError("registry 快照与采集摘要不一致")
        return files
    if expected and expected != fingerprint():
        return _historical_registry(expected)
    return None


def inventory(registry=None):
    return [dict(item, source=src) for src in ("upstream", "local", "rejected") for item in read(src, registry)]


def audit(engine, host):
    pin = read("baseline")
    for path, key in [(engine, "development"), (host, "host")]:
        head = subprocess.check_output(["git", "-C", path, "rev-parse", "HEAD"], text=True).strip()
        if pin[key] != head:
            raise ValueError(f"{key} 未匹配固定提交 {pin[key]}，实际为 {head}")
    pkg = engine / "vllm_ascend"
    rows = []
    for item in inventory():
        if item["source"] == "rejected":
            rows.append(
                dict(
                    item, implemented=None, enabled=False, runtime_verified=None, performance_verified=None
                )
            )
            continue
        if item.get("patch_only"):
            same_base = item.get("base_commit") in (None, pin["development"])
            rows.append(
                dict(
                    item,
                    implemented="patch_only" if same_base else "other_baseline",
                    baseline_matches=same_base,
                    enabled=False,
                    runtime_verified=item.get("runtime_verified"),
                    performance_verified=item.get("performance_verified"),
                )
            )
            continue
        target = pkg / item["target"]
        text = target.read_text()
        for symbol in item["flags"] or [item["symbol"]]:
            if symbol not in text:
                raise ValueError(f"{target} 缺少登记标识 {symbol}")
        rows.append(
            dict(
                item,
                implemented=True,
                enabled=(item["id"] in pin["enabled"]) if item["flags"] else None,
                runtime_verified=None,
                performance_verified=None,
            )
        )
    if set(pin["enabled"]) - {r["id"] for r in rows if r["flags"] and r["implemented"] is True}:
        raise ValueError("存在不可激活的基线开关")
    return rows


def validate_diagnosis(diagnosis, engine):
    for field in ("author", "observation", "hypothesis", "falsifier", "target", "method"):
        if not isinstance(diagnosis.get(field), str) or not diagnosis[field].strip():
            raise ValueError(f"缺少诊断字段 {field}")
    target = (engine / diagnosis["target"]).resolve()
    if not target.is_relative_to(engine / "vllm_ascend") or not target.is_file():
        raise ValueError("未定位到引擎源码文件")
    return target.relative_to(engine / "vllm_ascend").as_posix()




def switches(flag=None, active=False, *, registry=None):
    # Clear inherited HUST toggles in the runner before applying these settings.
    flags = {flag} if isinstance(flag, str) else set(flag or [])
    config, env = {}, {}
    enabled = read("baseline", registry)["enabled"]
    for item in inventory(registry):
        if item["source"] == "rejected" or not item["flags"]:
            continue
        if item.get("patch_only") and flags.isdisjoint(item["flags"]):
            continue
        for key in item["flags"]:
            on = (item["id"] in enabled and key == item["flags"][0]) or (key in flags and active)
            if key.startswith("VLLM_HUST_"):
                env[key] = "1" if on else "0"
            else:
                config[key] = on
    for extra_flag in sorted(flags - config.keys() - env.keys()):
        if not NEW_FLAG_RE.fullmatch(extra_flag):
            raise ValueError("未登记的开关")
        env[extra_flag] = "1" if active else "0"
    return {"additional_config": config, "env": env}
