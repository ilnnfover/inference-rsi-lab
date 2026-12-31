"""Per-server environment profile, isolated engine workspaces, and local NPU slot locks."""

import datetime as dt
import fcntl
import json
import os
import re
import shutil
import socket
import subprocess
import sys
import tempfile
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path

from rsi_lab.paths import ROOT

LOCAL_CONFIG = ROOT / "node.local.json"
DEFAULT_PLUGINS = (
    "ascend,ascend_kv_connector,ascend_model,ascend_model_loader,"
    "ascend_service_profiling,aot-cache-guard"
)
DEFAULTS = {
    "node_id": "",
    "agent_id": "",
    "host_vllm": "/root/npu-stack/git/vllm-partial",
    "va_base": "/root/npu-stack/git/va-partial",
    "runtime_python": "/root/.venvs/vllm-ascend-npu/bin/python",
    "runtime_env": "/root/.venvs/vllm-ascend-npu.env",
    "model_path": "",
    "mcp_python": "/root/.venvs/msprof-mcp/bin/python",
    "runs_dir": str(ROOT / "runs"),
    "hub_dir": "",
    "evidence_dir": "",
    "history_hubs": [],
    "workspaces_dir": str(ROOT / "workspaces"),
    "locks_dir": str(ROOT / ".locks"),
    "vllm_plugins": DEFAULT_PLUGINS,
    "hardware_tag": "",
    "model_provider": "",
    "model_name": "",
    "agent_harness": "",
    "npu_slots": [],
}
ENV_MAP = {
    "node_id": "RSI_NODE_ID",
    "agent_id": "RSI_AGENT_ID",
    "host_vllm": "RSI_HOST_VLLM",
    "va_base": "RSI_VA_BASE",
    "runtime_python": "RSI_RUNTIME_PYTHON",
    "runtime_env": "RSI_RUNTIME_ENV",
    "model_path": "RSI_MODEL_PATH",
    "mcp_python": "MSPROF_PYTHON",
    "runs_dir": "RSI_RUNS_DIR",
    "hub_dir": "RSI_HUB_DIR",
    "evidence_dir": "RSI_EVIDENCE_DIR",
    "workspaces_dir": "RSI_WORKSPACES_DIR",
    "locks_dir": "RSI_LOCKS_DIR",
    "vllm_plugins": "RSI_VLLM_PLUGINS",
    "hardware_tag": "RSI_HARDWARE_TAG",
    "model_provider": "RSI_MODEL_PROVIDER",
    "model_name": "RSI_MODEL_NAME",
    "agent_harness": "RSI_AGENT_HARNESS",
}
SAFE_ID = re.compile(r"^[a-zA-Z0-9][a-zA-Z0-9_.-]{0,63}$")
_HELD_LOCKS = {}


def utc_now():
    return dt.datetime.now(dt.UTC).isoformat()


def sanitize_id(value, label="标识符"):
    if not isinstance(value, str) or not SAFE_ID.fullmatch(value):
        raise ValueError(f"无效{label}: {value!r}（仅允许字母、数字、._-，长度 1-64）")
    return value


def default_node_id():
    raw = re.sub(r"[^a-zA-Z0-9_.-]+", "-", socket.gethostname()).strip("-._")
    return (raw or "local")[:64]


def load_config(config_path=None):
    path = Path(config_path) if config_path else Path(os.environ.get("RSI_NODE_CONFIG", LOCAL_CONFIG))
    cfg = dict(DEFAULTS)
    if path.is_file():
        data = json.loads(path.read_text())
        if not isinstance(data, dict):
            raise ValueError(f"无效节点配置 {path}")
        for key in DEFAULTS:
            if key in data and data[key] is not None:
                cfg[key] = data[key]
    for key, env_key in ENV_MAP.items():
        val = os.environ.get(env_key)
        if val:
            cfg[key] = val
    if "RSI_HISTORY_HUBS" in os.environ:
        cfg["history_hubs"] = [p for p in os.environ["RSI_HISTORY_HUBS"].split(os.pathsep) if p]
    if not isinstance(cfg["history_hubs"], list):
        cfg["history_hubs"] = []
    slots_env = os.environ.get("RSI_NPU_SLOTS")
    if slots_env:
        cfg["npu_slots"] = [s.strip() for s in slots_env.split(";") if s.strip()]
    if not cfg["node_id"]:
        cfg["node_id"] = default_node_id()
    if not cfg["agent_id"]:
        cfg["agent_id"] = os.environ.get("USER") or "agent"
    cfg["config_path"] = str(path)
    cfg["config_exists"] = path.is_file()
    return cfg


def save_config(updates, config_path=None):
    path = Path(config_path) if config_path else Path(os.environ.get("RSI_NODE_CONFIG", LOCAL_CONFIG))
    current = {}
    if path.is_file():
        current = json.loads(path.read_text())
    for key, value in updates.items():
        if key not in DEFAULTS:
            raise ValueError(f"未知节点配置项 {key}")
        if value is not None:
            current[key] = value
    if current.get("node_id"):
        sanitize_id(current["node_id"], "node_id")
    if current.get("agent_id"):
        sanitize_id(current["agent_id"], "agent_id")
    if "history_hubs" in updates:
        paths = [Path(p).resolve(strict=True) for p in updates["history_hubs"]]
        if any(p.name != "hub" or ".local-hubs" in p.parts or not p.is_dir() for p in paths):
            raise ValueError("历史来源须为普通 Lab 的 hub 目录")
        current["history_hubs"] = [str(p) for p in paths]
    if "npu_slots" in current and (
        not isinstance(current["npu_slots"], list)
        or not all(isinstance(s, str) and s.strip() for s in current["npu_slots"])
    ):
        raise ValueError("npu_slots 应为设备组字符串列表，如 ['0,1', '2,3']")
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(current, ensure_ascii=False, indent=2) + "\n")
    tmp.replace(path)
    return load_config(path)


def format_identity_key(ident):
    provider = str(ident.get("model_provider", "")).strip()
    model = str(ident.get("model_name", "")).strip()
    harness = str(ident.get("agent_harness", "")).strip()
    if model:
        base = f"{provider}/{model}" if provider else model
        return f"{base}@{harness}" if harness else base
    return f"{ident.get('node_id', 'unknown')}/{ident.get('agent_id', 'unknown')}"


def identity(
    cfg=None,
    *,
    agent=None,
    model_provider=None,
    model_name=None,
    agent_harness=None,
):
    cfg = cfg or load_config()
    node_id = sanitize_id(cfg["node_id"], "node_id")
    agent_id = sanitize_id(agent or cfg["agent_id"], "agent_id")
    provider = (model_provider if model_provider is not None else cfg.get("model_provider", "")).strip()
    model = (model_name if model_name is not None else cfg.get("model_name", "")).strip()
    harness = (agent_harness if agent_harness is not None else cfg.get("agent_harness", "")).strip()
    ident = {
        "node_id": node_id,
        "agent_id": agent_id,
        "hardware_tag": cfg.get("hardware_tag", ""),
        "model_provider": provider,
        "model_name": model,
        "agent_harness": harness,
        "model_declared": bool(model),
    }
    ident["identity_key"] = format_identity_key(ident)
    return ident


def resolve_mcp_python(cfg=None, root=ROOT):
    cfg = cfg or load_config()
    explicit = os.environ.get("MSPROF_PYTHON")
    if explicit:
        return Path(explicit)
    configured = Path(cfg["mcp_python"])
    try:
        if configured.is_file():
            return configured
    except PermissionError:
        # The default profiler environment may live under another user's home.
        pass
    return Path(root) / ".msagent-venv/bin/python"


def workspace_engine(workspace_id, cfg=None):
    cfg = cfg or load_config()
    ws = sanitize_id(workspace_id, "workspace")
    return Path(cfg["workspaces_dir"]).resolve() / ws / "engine"


class WorkspaceBusy(RuntimeError):
    """A measurement and a destructive workspace operation would overlap."""


def _lock_directory(fd, workspace, *, exclusive):
    mode = fcntl.LOCK_EX if exclusive else fcntl.LOCK_SH
    try:
        fcntl.flock(fd, mode | fcntl.LOCK_NB)
    except BlockingIOError:
        raise WorkspaceBusy(f"工作区 {workspace.name} 正在使用，无法获取工作区锁，请稍后重试") from None
    # Recheck after each acquisition, including upgrades from shared to exclusive.
    if not os.path.samestat(os.fstat(fd), workspace.stat(follow_symlinks=False)):
        raise WorkspaceBusy(f"工作区 {workspace.name} 已被替换，请重新检查")


@contextmanager
def _workspace_lock(workspace, *, exclusive):
    # Lock the directory itself so all clients agree even with different NPU lock roots.
    fd = os.open(workspace, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    try:
        _lock_directory(fd, workspace, exclusive=exclusive)
        yield fd
    finally:
        os.close(fd)


@contextmanager
def workspace_guard(engine, cfg):
    """Pin a managed checkout across launches, including time spent running clean controls."""
    engine = Path(engine)
    if engine.name != "engine" or engine.parent.parent.resolve() != Path(cfg["workspaces_dir"]).resolve():
        yield
        return
    with _workspace_lock(engine.parent, exclusive=False):
        if not engine.is_dir():
            raise ValueError(f"工作区不存在: {engine.parent.name}")
        yield


@dataclass
class TemporaryWorkspace:
    engine: Path
    keep: bool


@contextmanager
def temporary_workspace(prefix, baseline, *, cfg, seed_repo, keep=False):
    root = Path(cfg["workspaces_dir"]).resolve()
    root.mkdir(parents=True, exist_ok=True)
    workspace = Path(tempfile.mkdtemp(prefix=prefix, dir=root))
    with new_checkout(workspace, baseline, cfg=cfg, seed_repo=seed_repo, keep=keep) as checkout:
        yield checkout


@contextmanager
def new_checkout(workspace, baseline, *, cfg, seed_repo, keep=False):
    """Populate a newly reserved directory and keep its original handle through cleanup."""
    checkout = TemporaryWorkspace(workspace / "engine", keep)
    with _workspace_lock(workspace, exclusive=True) as fd:
        if any(workspace.iterdir()):
            raise ValueError(f"新工作区必须为空: {workspace}")
        try:
            _prepare_workspace(checkout.engine, baseline, cfg, seed_repo)
            _lock_directory(fd, workspace, exclusive=False)
            yield checkout
        finally:
            if not checkout.keep:
                try:
                    _lock_directory(fd, workspace, exclusive=True)
                    shutil.rmtree(workspace)
                except WorkspaceBusy as exc:
                    print(f"保留工作区 {workspace}，{exc}", file=sys.stderr)
                except FileNotFoundError:
                    if workspace.exists():
                        raise


def copy_native_extensions(va_base, dest_engine):
    src_pkg = Path(va_base) / "vllm_ascend"
    dst_pkg = Path(dest_engine) / "vllm_ascend"
    if not dst_pkg.is_dir():
        raise ValueError(f"引擎目录缺少 vllm_ascend: {dst_pkg}")
    copied = []
    for pattern in ("_version.py", "*.so"):
        for src in sorted(src_pkg.glob(pattern)):
            dst = dst_pkg / src.name
            if not dst.exists():
                shutil.copy2(src, dst)
            copied.append(dst.name)
    return copied


def prepare_workspace(workspace_id, baseline, *, cfg=None, seed_repo=None, replace=False):
    """Create an isolated clean vllm-ascend checkout for one agent or verification job."""
    cfg = cfg or load_config()
    engine = workspace_engine(workspace_id, cfg)
    if not replace and engine.exists():
        with workspace_guard(engine, cfg):
            head = subprocess.check_output(["git", "-C", engine, "rev-parse", "HEAD"], text=True).strip()
            if head != baseline["development"]:
                raise ValueError(f"工作区 {workspace_id} 处于非基线提交 {head}，请使用新名称或 --replace")
            return engine
    engine.parent.mkdir(parents=True, exist_ok=True)
    with _workspace_lock(engine.parent, exclusive=True):
        return _prepare_workspace(engine, baseline, cfg, seed_repo, replace=replace)


def _prepare_workspace(engine, baseline, cfg, seed_repo, *, replace=False):
    commit = baseline["development"]
    ref = baseline["reference"]
    url = baseline["repository"]
    if engine.exists():
        if not replace:
            raise WorkspaceBusy(f"工作区 {engine.parent.name} 已由其他进程创建，请重新检查")
        shutil.rmtree(engine)
    stage = engine.parent / f".stage-{engine.parent.name}-{os.getpid()}"
    if stage.exists():
        shutil.rmtree(stage)
    try:
        if seed_repo and Path(seed_repo).joinpath(".git").exists():
            subprocess.run(
                ["git", "clone", "--quiet", "--no-local", "--no-checkout", str(seed_repo), str(stage)],
                check=True,
            )
            has_commit = (
                subprocess.run(
                    ["git", "-C", stage, "cat-file", "-e", f"{commit}^{{commit}}"],
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                    check=False,
                ).returncode
                == 0
            )
            if not has_commit:
                subprocess.run(
                    ["git", "-C", stage, "fetch", "--no-tags", "--depth=30", url, commit],
                    check=True,
                )
            subprocess.run(["git", "-C", stage, "switch", "-q", "-C", "rsi-dev", commit], check=True)
        else:
            subprocess.run(["git", "init", "-q", "-b", "rsi-dev", str(stage)], check=True)
            subprocess.run(["git", "-C", stage, "remote", "add", "origin", url], check=True)
            subprocess.run(
                ["git", "-C", stage, "fetch", "--no-tags", "--depth=30", url, commit],
                check=True,
            )
            subprocess.run(["git", "-C", stage, "switch", "-q", "-C", "rsi-dev", commit], check=True)
        has_ref = (
            subprocess.run(
                ["git", "-C", stage, "cat-file", "-e", f"{ref}^{{commit}}"],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                check=False,
            ).returncode
            == 0
        )
        if has_ref:
            subprocess.run(["git", "-C", stage, "branch", "-f", "baseline", ref], check=True)
        va_base = Path(cfg["va_base"])
        if va_base.joinpath("vllm_ascend").is_dir():
            copy_native_extensions(va_base, stage)
        elif seed_repo and Path(seed_repo).joinpath("vllm_ascend").is_dir():
            copy_native_extensions(seed_repo, stage)
        stage.rename(engine)
    except Exception:
        if stage.exists():
            shutil.rmtree(stage, ignore_errors=True)
        raise
    return engine


def list_workspaces(cfg=None):
    cfg = cfg or load_config()
    base = Path(cfg["workspaces_dir"])
    if not base.is_dir():
        return []
    rows = []
    for entry in sorted(base.iterdir()):
        engine = entry / "engine"
        if (entry / "r11.json").is_file():
            rows.append({"workspace": entry.name, "engine": "R11", "plan": str(entry)})
            continue
        if not entry.is_dir() or not engine.joinpath(".git").exists():
            continue
        head = subprocess.check_output(["git", "-C", engine, "rev-parse", "HEAD"], text=True).strip()
        dirty = bool(
            subprocess.check_output(["git", "-C", engine, "status", "--porcelain"], text=True).strip()
        )
        rows.append({"workspace": entry.name, "engine": str(engine), "commit": head, "dirty": dirty})
    return rows


def remove_workspace(workspace_id, cfg=None, *, force=False):
    cfg = cfg or load_config()
    engine = workspace_engine(workspace_id, cfg)
    if not engine.parent.exists():
        raise ValueError(f"工作区不存在: {workspace_id}")
    with _workspace_lock(engine.parent, exclusive=True):
        if not engine.exists():
            raise ValueError(f"工作区不存在: {workspace_id}")
        if not force:
            dirty = subprocess.check_output(["git", "-C", engine, "status", "--porcelain"], text=True).strip()
            if dirty:
                raise ValueError(f"工作区 {workspace_id} 存在未提交改动，如需强制删除请加 --force")
        shutil.rmtree(engine.parent)


def _write_lock_metadata(fh, payload):
    fh.seek(0)
    fh.truncate()
    fh.write(json.dumps(payload, ensure_ascii=False))
    fh.flush()


@contextmanager
def acquire_devices(devices, owner, locks_dir):
    """Acquire re-entrant, non-blocking OS locks for each logical NPU ID in sorted order.

    An outer experiment (profile / verify / verify-submission) holds the lock continuously
    across all arms (R0, AA0, AA1, R1, ABBA). Inner execute() calls re-enter without
    releasing the OS flock between arms, updating only the active stage/arm metadata.
    """
    locks_root = Path(locks_dir).resolve()
    locks_root.mkdir(parents=True, exist_ok=True)
    ordered = sorted(set(devices), key=lambda x: int(x))
    acquired_new = []
    reentered = []
    try:
        for dev in ordered:
            key = (str(locks_root), dev)
            if key in _HELD_LOCKS:
                entry = _HELD_LOCKS[key]
                prev_payload = dict(entry["payload"])
                same_run = bool(owner.get("run")) and prev_payload.get("run") == owner.get("run")
                same_sweep = bool(owner.get("sweep")) and prev_payload.get("sweep") == owner.get("sweep")
                if not (same_run or same_sweep):
                    raise RuntimeError(
                        f"NPU 逻辑设备 {dev} 已被本机其他任务占用（{json.dumps(prev_payload, ensure_ascii=False)}），"
                        "请选择其他空闲设备组，或执行 `python lab.py node slots` 查看占用"
                    )
                entry["depth"] += 1
                updated = dict(prev_payload, **owner, device=dev, pid=os.getpid(), updated_at=utc_now())
                entry["payload"] = updated
                _write_lock_metadata(entry["fh"], updated)
                reentered.append((key, prev_payload))
                continue
            lock_path = locks_root / f"npu-{dev}.lock"
            fh = lock_path.open("a+")
            try:
                fcntl.flock(fh.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                fh.seek(0)
                holder = fh.read().strip()
                fh.close()
                raise RuntimeError(
                    f"NPU 逻辑设备 {dev} 已被本机其他任务占用（{holder or lock_path}），"
                    "请选择其他空闲设备组，或执行 `python lab.py node slots` 查看占用"
                ) from None
            payload = dict(owner, device=dev, pid=os.getpid(), acquired_at=utc_now())
            _write_lock_metadata(fh, payload)
            _HELD_LOCKS[key] = {"fh": fh, "path": lock_path, "depth": 1, "payload": payload}
            acquired_new.append(key)
        yield ordered
    finally:
        for key, prev_payload in reversed(reentered):
            entry = _HELD_LOCKS.get(key)
            if entry is not None:
                entry["depth"] -= 1
                entry["payload"] = prev_payload
                _write_lock_metadata(entry["fh"], prev_payload)
        for key in reversed(acquired_new):
            entry = _HELD_LOCKS.pop(key, None)
            if entry is not None:
                fh = entry["fh"]
                try:
                    fh.seek(0)
                    fh.truncate()
                    fcntl.flock(fh.fileno(), fcntl.LOCK_UN)
                finally:
                    fh.close()


def inspect_locks(locks_dir):
    """Report currently active local NPU locks (both external processes and this process)."""
    locks_root = Path(locks_dir).resolve()
    if not locks_root.is_dir():
        return {}
    active = {}
    for lock_path in sorted(locks_root.glob("npu-*.lock")):
        dev = lock_path.stem.removeprefix("npu-")
        key = (str(locks_root), dev)
        if key in _HELD_LOCKS:
            active[dev] = dict(_HELD_LOCKS[key]["payload"], depth=_HELD_LOCKS[key]["depth"])
            continue
        fh = lock_path.open("a+")
        try:
            fcntl.flock(fh.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            fcntl.flock(fh.fileno(), fcntl.LOCK_UN)
        except BlockingIOError:
            fh.seek(0)
            raw = fh.read().strip()
            try:
                active[dev] = json.loads(raw) if raw else {"device": dev, "status": "locked"}
            except json.JSONDecodeError:
                active[dev] = {"device": dev, "raw": raw}
        finally:
            fh.close()
    return active
