"""Versioned JSON/JSONL I/O, manifest integrity checks, and canonical hashing."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from rsi_lab.core.evidence import digest, validate_files
from rsi_lab.core.workload import canonical_sha256

from .contracts import SCHEMA_VERSION, SCOPE, require_finite_payload

TIMESTAMP_KEYS = frozenset({"created_at", "updated_at", "timestamp", "generated_at"})


def save_json(path: Path, data: Any) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    clean = require_finite_payload(data)
    text = json.dumps(clean, ensure_ascii=False, indent=2, sort_keys=True, allow_nan=False) + "\n"
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(text, encoding="utf-8", newline="\n")
    tmp.replace(path)
    return path


def load_json(path: Path) -> Any:
    def _reject_constant(val: str) -> Any:
        raise ValueError(f"JSON 包含非法非有限常量 {val}: {path}")

    return json.loads(path.read_text(encoding="utf-8"), parse_constant=_reject_constant)


def save_jsonl(path: Path, rows: list[dict[str, Any]]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = []
    for row in rows:
        clean = require_finite_payload(row)
        lines.append(json.dumps(clean, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False))
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(("\n".join(lines) + "\n") if lines else "", encoding="utf-8", newline="\n")
    tmp.replace(path)
    return path


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    def _reject_constant(val: str) -> Any:
        raise ValueError(f"JSONL 包含非法非有限常量 {val}: {path}")

    rows: list[dict[str, Any]] = []
    for idx, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        obj = json.loads(line, parse_constant=_reject_constant)
        if not isinstance(obj, dict):
            raise ValueError(f"JSONL 第 {idx} 行不是对象: {path}")
        rows.append(obj)
    return rows


def check_version_header(
    data: dict[str, Any],
    *,
    expected_scope: str = SCOPE,
    expected_version: int = SCHEMA_VERSION,
) -> None:
    if not isinstance(data, dict):
        raise ValueError("版本化产物必须是 JSON 对象")
    scope = data.get("scope")
    version = data.get("schema_version")
    if scope != expected_scope:
        raise ValueError(f"scope 冲突: 期望 {expected_scope!r}，实际 {scope!r}")
    if version != expected_version or isinstance(version, bool):
        raise ValueError(f"不支持的 schema_version: 期望 {expected_version!r}，实际 {version!r}")


def code_digests(package_root: Path | None = None) -> dict[str, str]:
    root = (package_root or Path(__file__).resolve().parent).resolve()
    out: dict[str, str] = {}
    for p in sorted(root.rglob("*.py")):
        if "__pycache__" in p.parts:
            continue
        out[p.relative_to(root).as_posix()] = digest(p)
    return out


def collect_digests(root: Path, relpaths: list[str]) -> dict[str, str]:
    resolved_root = root.resolve()
    files: dict[str, str] = {}
    for rel in sorted(set(relpaths)):
        norm = Path(rel).as_posix()
        if norm.startswith("/") or ".." in Path(norm).parts:
            raise ValueError(f"清单拒绝越界路径: {rel}")
        target = root / norm
        if target.is_symlink():
            raise ValueError(f"清单拒绝符号链接: {rel}")
        if not target.is_file():
            raise ValueError(f"清单缺少文件: {rel}")
        if not target.resolve().is_relative_to(resolved_root):
            raise ValueError(f"清单路径逃逸根目录: {rel}")
        files[norm] = digest(target)
    return files


def write_manifest(root: Path, relpaths: list[str], *, kind: str = "operator_lab_manifest") -> dict[str, Any]:
    files = collect_digests(root, relpaths)
    manifest = {
        "scope": SCOPE,
        "schema_version": SCHEMA_VERSION,
        "kind": kind,
        "files": files,
    }
    save_json(root / "manifest.json", manifest)
    return manifest


def verify_manifest(root: Path, *, manifest_name: str = "manifest.json") -> dict[str, Any]:
    mpath = root / manifest_name
    if mpath.is_symlink() or not mpath.is_file():
        raise ValueError(f"清单缺失或为符号链接: {mpath}")
    manifest = load_json(mpath)
    check_version_header(manifest)
    files = manifest.get("files")
    if not isinstance(files, dict) or not files:
        raise ValueError(f"清单 files 字段无效: {mpath}")
    for rel in files:
        target = root / rel
        if target.is_symlink():
            raise ValueError(f"证据文件不允许是符号链接: {rel}")
    validate_files(root, files)
    return manifest


def _strip_hash_ignored(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {
            k: _strip_hash_ignored(v)
            for k, v in sorted(obj.items())
            if k != "policy_sha256" and k not in TIMESTAMP_KEYS
        }
    if isinstance(obj, list):
        return [_strip_hash_ignored(item) for item in obj]
    return obj


def policy_sha256(policy: dict[str, Any]) -> str:
    """Compute canonical digest excluding self-reference and timestamps."""
    return canonical_sha256(require_finite_payload(_strip_hash_ignored(policy)))
