"""Pinned upstream inventory, candidate review and single-variable arm construction."""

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
DYNAMIC_NAMES = ("local", "rejected")
_STATE_REGISTRY_PROVIDER = None


def register_state_registry(provider) -> None:
    """Register a dynamic state-repo registry resolver without adding a core -> hub import."""
    global _STATE_REGISTRY_PROVIDER
    _STATE_REGISTRY_PROVIDER = provider


def _state_registry_dir() -> Path | None:
    if _STATE_REGISTRY_PROVIDER is None:
        return None
    if REGISTRY.resolve() != (ROOT / "registry").resolve():
        return None
    path = _STATE_REGISTRY_PROVIDER()
    return Path(path) if path is not None else None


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


def _is_env_lookup(node: ast.AST, flag: str) -> bool:
    """Match os.getenv(flag, '0'|''|None) or os.environ.get(flag, '0'|''|None)."""
    if not isinstance(node, ast.Call) or node.keywords:
        return False
    func = node.func
    is_getenv = (
        isinstance(func, ast.Attribute)
        and func.attr == "getenv"
        and isinstance(func.value, ast.Name)
        and func.value.id == "os"
    )
    is_environ_get = (
        isinstance(func, ast.Attribute)
        and func.attr == "get"
        and isinstance(func.value, ast.Attribute)
        and func.value.attr == "environ"
        and isinstance(func.value.value, ast.Name)
        and func.value.value.id == "os"
    )
    if not (is_getenv or is_environ_get) or not (1 <= len(node.args) <= 2):
        return False
    first = node.args[0]
    if not (isinstance(first, ast.Constant) and first.value == flag):
        return False
    if len(node.args) == 2:
        default = node.args[1]
        if not (isinstance(default, ast.Constant) and default.value in ("0", "", None)):
            return False
    return True


def env_switch_defined(text: str, flag: str) -> bool:
    try:
        return bool(_env_var_entries(text, flag))
    except SyntaxError:
        return False


def is_default_off_env_switch(text: str, flag: str) -> bool:
    """Verify `flag` is registered once in `vllm_ascend/envs.py` as default-off (`== '1'`)."""
    try:
        entries = _env_var_entries(text, flag)
    except SyntaxError:
        return False
    if len(entries) != 1 or not isinstance(entries[0], ast.Lambda):
        return False
    fn = entries[0]
    args = fn.args
    if args.posonlyargs or args.args or args.kwonlyargs or args.vararg or args.kwarg:
        return False
    body = fn.body
    if (
        not isinstance(body, ast.Compare)
        or len(body.ops) != 1
        or not isinstance(body.ops[0], ast.Eq)
        or len(body.comparators) != 1
    ):
        return False
    left, right = body.left, body.comparators[0]
    is_one = lambda n: isinstance(n, ast.Constant) and n.value == "1"
    return (_is_env_lookup(left, flag) and is_one(right)) or (is_one(left) and _is_env_lookup(right, flag))


def require_default_off_env_switch(
    engine_or_text,
    flag: str,
    message: str = "要求在 vllm_ascend/envs.py 中定义默认关闭的 VLLM_HUST_* 开关",
) -> None:
    if isinstance(engine_or_text, Path):
        envs_path = engine_or_text / "vllm_ascend/envs.py"
        if not envs_path.is_file():
            raise ValueError(message)
        text = envs_path.read_text()
    else:
        text = engine_or_text
    if not is_default_off_env_switch(text, flag):
        raise ValueError(message)


def _read_state_dynamic(state_dir: Path, name: str) -> list[dict]:
    """Read per-entity hub/registry/<name>/*.json (and merge legacy <name>.json if present)."""
    by_id = {}
    legacy = state_dir / f"{name}.json"
    if legacy.is_file():
        for item in json.loads(legacy.read_text()):
            by_id[item["id"]] = item
    folder = state_dir / name
    if folder.is_dir():
        for path in sorted(folder.glob("*.json")):
            item = json.loads(path.read_text())
            by_id[item["id"]] = item
    return [by_id[k] for k in sorted(by_id)]


def read(name, registry=None):
    if registry is not None:
        return json.loads(registry[name + ".json"])
    if name in DYNAMIC_NAMES:
        state_dir = _state_registry_dir()
        if state_dir is not None:
            return _read_state_dynamic(state_dir, name)
    return json.loads((REGISTRY / (name + ".json")).read_text())


def registry_snapshot():
    files = {p.name: p.read_bytes().decode("utf-8") for p in REGISTRY.glob("*.json")}
    state_dir = _state_registry_dir()
    if state_dir is not None:
        for name in DYNAMIC_NAMES:
            items = _read_state_dynamic(state_dir, name)
            files[f"{name}.json"] = json.dumps(items, ensure_ascii=False, indent=2) + "\n"
    return files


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


def promotions():
    """Look up each phase by submission ID, retaining the single switch owner's id."""
    rows = {}
    for item in read("local"):
        for phase, details in item.get("by_phase", {item["phase"]: {}}).items():
            row = dict(item, **details, phase=phase)
            rows[row.get("submission_id", row["id"])] = row
    return rows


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


def review(engine, diagnosis, change, phase, *, verification_patch_sha256=None):
    """Demand an explicit explanation for overlapping paths, aliases and rejected work."""
    target = validate_diagnosis(diagnosis, engine)
    method = diagnosis["method"].strip().casefold()
    flag = change["flag"]
    action = change["action"]
    if action not in ("reuse", "extend", "new"):
        raise ValueError("action 应为 reuse、extend 或 new")
    pin = read("baseline")
    matches = []
    exact = []
    for item in inventory():
        other_base = bool(
            item.get("patch_only") and item.get("base_commit") and item["base_commit"] != pin["development"]
        )
        same_flag = flag in item["flags"]
        if other_base and not same_flag:
            continue
        same_method = item["method"].casefold() == method
        same_target = item["target"] == target
        # A sibling phase may have promoted this exact patch after both submissions were frozen.
        # Skip only that registration, keeping all other conflict and source checks in force.
        if (
            verification_patch_sha256 and action == "new" and same_target
            and item["source"] == "local" and item.get("patch_only") is True
            and item["flags"] == [flag] and {item["phase"], phase} == {"prefill", "decode"}
            and item.get("base_commit") == pin["development"]
            and item.get("patch_sha256") == verification_patch_sha256
        ):
            continue
        if same_flag or same_method or same_target:
            matches.append(item)
        if same_flag:
            if item["source"] == "rejected" or item["phase"] not in ("both", phase):
                raise ValueError(f"该开关不适用于本轮 {item['id']}")
            exact.append(item)
        if action == "new" and (same_flag or (same_method and same_target)):
            raise ValueError(f"已有相同候选 {item['id']}，请复用或说明增强差异")
    if len(exact) > 1 or (action == "reuse" and not exact):
        raise ValueError("复用需唯一匹配已登记开关")
    if action == "reuse" and exact[0].get("patch_only"):
        raise ValueError(f"候选 {exact[0]['id']} 尚未合入基线，不可空补丁复用，请用 verify-submission 复验")
    if action == "reuse" and (exact[0]["method"].casefold() != method or exact[0]["target"] != target):
        raise ValueError("复用时 method 与 target 必须和登记一致")
    if action == "extend" and exact:
        raise ValueError("增强已有实现需要独立开关")
    if action == "extend" and not matches:
        raise ValueError("增强需匹配原有实现")
    if matches and (not isinstance(change.get("review"), str) or not change["review"].strip()):
        raise ValueError("需要说明已有实现的命中、回退或差异")
    if not exact and not NEW_FLAG_RE.fullmatch(flag):
        raise ValueError("新增开关必须是 VLLM_HUST_* 大写环境变量（在 vllm_ascend/envs.py 默认关闭注册）")
    if exact and exact[0]["id"] in pin["enabled"]:
        raise ValueError("候选已在冻结基线开启，需先独立制定消融实验")
    envs_file = engine / "vllm_ascend/envs.py"
    if not exact and envs_file.exists():
        base = subprocess.check_output(
            ["git", "-C", engine, "show", "HEAD:vllm_ascend/envs.py"], text=True
        )
        if env_switch_defined(base, flag):
            raise ValueError("该开关已在基线 envs.py 定义，先补充登记再复用")
    return {
        "action": action,
        "flag": flag,
        "matches": matches,
        "review": change.get("review", ""),
        "registry_sha256": fingerprint(),
        "target": target,
        "method": method,
    }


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
