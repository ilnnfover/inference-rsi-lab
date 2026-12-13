"""Portable, tamper-evident cross-server Profiling evidence bundles under hub/evidence/."""

import gzip
import hashlib
import json
import re
import shutil
from pathlib import Path

import node
from evidence import digest

ROOT = Path(__file__).resolve().parent
HUB = ROOT / "hub"
DEFAULT_MAX_INLINE_KB = 1024
GZIP_THRESHOLD_BYTES = 64 * 1024
ROOT_SUMMARY_FILES = (
    "plan.json",
    "profile.json",
    "alignment.json",
    "mcp.json",
    "diagnosis.json",
    "opportunities.json",
)
RAW_ANCHOR_FILES = (
    "step_map.json",
    "anchors-0.json",
    "anchors-1.json",
    "skipped-0.json",
    "skipped-1.json",
)
RAW_TABLE_PATTERNS = (
    "op_statistic.csv",
    "step_trace_time.csv",
    "kernel_details.csv",
    "communication_matrix.json",
    "communication.json",
    "profiler_info_*.json",
)
LARGE_TRACE_PATTERNS = (
    "trace_view.json",
    "*.db",
)


def _canonical_sha256(obj):
    raw = json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False).encode()
    return hashlib.sha256(raw).hexdigest()


def _write_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


def bundle_binding_sha256(meta):
    payload = {
        "schema_version": meta["schema_version"],
        "evidence_id": meta["evidence_id"],
        "run_id": meta["run_id"],
        "author": meta["author"],
        "files": meta["files"],
        "large_artifacts": meta["large_artifacts"],
    }
    return _canonical_sha256(payload)


def _rank_label(rel_posix):
    match = re.search(r"(?:^|[/_])rank([01])(?:[/_]|$)", rel_posix)
    return f"rank{match[1]}" if match else None


def _collect_raw_candidates(raw_dir):
    """Collect structured rank0/rank1 tables, anchors, and large trace artifacts cleanly."""
    raw = Path(raw_dir)
    if not raw.is_dir():
        return [], []
    structured = []
    large = []
    seen = set()

    for name in RAW_ANCHOR_FILES:
        p = raw / name
        if p.is_file():
            rel = f"raw/{name}"
            structured.append((p, rel))
            seen.add(p.resolve())

    for pattern in RAW_TABLE_PATTERNS:
        for p in sorted(raw.rglob(pattern)):
            if not p.is_file() or p.resolve() in seen:
                continue
            rel_raw = p.relative_to(raw).as_posix()
            rank = _rank_label(rel_raw)
            dest_rel = f"raw/{rank}/{p.name}" if rank else f"raw/{rel_raw}"
            structured.append((p, dest_rel))
            seen.add(p.resolve())

    for pattern in LARGE_TRACE_PATTERNS:
        for p in sorted(raw.rglob(pattern)):
            if not p.is_file() or p.resolve() in seen:
                continue
            rel_raw = p.relative_to(raw).as_posix()
            rank = _rank_label(rel_raw)
            dest_rel = f"raw/{rank}/{p.name}" if rank else f"raw/{rel_raw}"
            large.append((p, dest_rel))
            seen.add(p.resolve())

    return structured, large


def export_bundle(
    run_dir,
    *,
    evidence_id=None,
    max_inline_kb=DEFAULT_MAX_INLINE_KB,
    artifact_base_url="",
    author=None,
    replace=False,
    hub_root=None,
):
    """Export a run's complete structured Profiling evidence into hub/evidence/<id>/ for cross-server reuse."""
    run = Path(run_dir)
    if not run.is_dir():
        raise ValueError(f"未找到实验目录: {run}")
    base = Path(hub_root) if hub_root else HUB
    eid = node.sanitize_id(evidence_id or run.name, "evidence_id")
    dest = base / "evidence" / eid
    if dest.exists():
        if not replace:
            return verify_bundle(eid, hub_root=base)
        shutil.rmtree(dest)

    max_bytes = int(max_inline_kb) * 1024
    if max_bytes <= 0:
        raise ValueError("max_inline_kb 必须为正整数")

    files_meta = {}
    large_meta = {}

    def _stage_file(src, logical_rel, *, force_large_if_over=True):
        orig_bytes = src.stat().st_size
        orig_sha = digest(src)
        raw_data = src.read_bytes()
        if orig_bytes <= GZIP_THRESHOLD_BYTES and orig_bytes <= max_bytes:
            out_path = dest / logical_rel
            out_path.parent.mkdir(parents=True, exist_ok=True)
            out_path.write_bytes(raw_data)
            files_meta[logical_rel] = {
                "stored_path": logical_rel,
                "compressed": False,
                "original_bytes": orig_bytes,
                "stored_bytes": orig_bytes,
                "original_sha256": orig_sha,
                "stored_sha256": orig_sha,
            }
            return
        gz_data = gzip.compress(raw_data, compresslevel=6, mtime=0)
        if len(gz_data) <= max_bytes:
            stored_rel = logical_rel + ".gz"
            out_path = dest / stored_rel
            out_path.parent.mkdir(parents=True, exist_ok=True)
            out_path.write_bytes(gz_data)
            files_meta[logical_rel] = {
                "stored_path": stored_rel,
                "compressed": True,
                "original_bytes": orig_bytes,
                "stored_bytes": len(gz_data),
                "original_sha256": orig_sha,
                "stored_sha256": hashlib.sha256(gz_data).hexdigest(),
            }
            return
        if not force_large_if_over:
            raise ValueError(f"文件 {logical_rel} 压缩后仍超过 {max_inline_kb} KB")
        uri = ""
        if artifact_base_url.strip():
            uri = artifact_base_url.rstrip("/") + "/" + logical_rel
        large_meta[logical_rel] = {
            "original_bytes": orig_bytes,
            "compressed_bytes": len(gz_data),
            "original_sha256": orig_sha,
            "uri": uri,
            "source_local_path": str(src.resolve()),
            "note": (
                "超出 Git 内联阈值，已记录精确 SHA256；请通过外部对象存储/共享目录获取后用 evidence verify-artifact 校验"
                if not uri
                else "外部大文件指针，下载后须核对 original_sha256"
            ),
        }

    dest.mkdir(parents=True, exist_ok=True)
    try:
        for name in ROOT_SUMMARY_FILES:
            p = run / name
            if p.is_file():
                _stage_file(p, name)

        raw_dir = run / "raw"
        if not raw_dir.is_dir() and (run / "profile.json").is_file():
            raw_str = str(json.loads((run / "profile.json").read_text()).get("raw") or "").strip()
            if raw_str and Path(raw_str).is_dir():
                raw_dir = Path(raw_str)
        structured, large = _collect_raw_candidates(raw_dir)
        for src, logical_rel in structured:
            _stage_file(src, logical_rel)
        for src, logical_rel in large:
            _stage_file(src, logical_rel)

        if not files_meta:
            raise ValueError(f"目录 {run} 中未发现可导出的 Profiling 证据文件")

        meta = {
            "schema_version": 1,
            "evidence_id": eid,
            "run_id": run.name,
            "author": author or node.identity(),
            "created_at": node.utc_now(),
            "max_inline_kb": int(max_inline_kb),
            "artifact_base_url": artifact_base_url.strip(),
            "files": files_meta,
            "large_artifacts": large_meta,
        }
        meta["bundle_sha256"] = bundle_binding_sha256(meta)
        _write_json(dest / "bundle.json", meta)
    except Exception:
        shutil.rmtree(dest, ignore_errors=True)
        raise
    return meta


def get_bundle(evidence_id, hub_root=None):
    base = Path(hub_root) if hub_root else HUB
    eid = node.sanitize_id(evidence_id, "evidence_id")
    path = base / "evidence" / eid / "bundle.json"
    if not path.is_file():
        raise ValueError(f"未找到 Profiling 证据包: {eid}")
    return json.loads(path.read_text())


def list_bundles(hub_root=None):
    base = Path(hub_root) if hub_root else HUB
    root = base / "evidence"
    if not root.is_dir():
        return []
    out = []
    for entry in sorted(root.iterdir()):
        meta_path = entry / "bundle.json"
        if entry.is_dir() and meta_path.is_file():
            meta = json.loads(meta_path.read_text())
            out.append(
                {
                    "evidence_id": meta["evidence_id"],
                    "run_id": meta["run_id"],
                    "author": meta["author"].get("identity_key") or meta["author"].get("agent_id"),
                    "inlined_files": len(meta.get("files", {})),
                    "large_artifacts": len(meta.get("large_artifacts", {})),
                    "bundle_sha256": meta["bundle_sha256"][:16],
                    "created_at": meta.get("created_at"),
                }
            )
    return out


def verify_bundle(evidence_id, hub_root=None):
    """Verify every inlined file's stored and decompressed SHA256 plus bundle_sha256."""
    base = Path(hub_root) if hub_root else HUB
    eid = node.sanitize_id(evidence_id, "evidence_id")
    bdir = base / "evidence" / eid
    meta = get_bundle(eid, base)
    if meta.get("bundle_sha256") != bundle_binding_sha256(meta):
        raise ValueError(f"证据包 {eid} 的 bundle_sha256 校验失败（疑似元数据被篡改）")
    for logical_rel, info in meta.get("files", {}).items():
        stored = bdir / info["stored_path"]
        if not stored.is_file() or stored.is_symlink():
            raise ValueError(f"证据包 {eid} 缺失或包含非法文件: {info['stored_path']}")
        if digest(stored) != info["stored_sha256"]:
            raise ValueError(f"证据包 {eid} 文件校验失败: {info['stored_path']}")
        if info.get("compressed"):
            decompressed = gzip.decompress(stored.read_bytes())
            if hashlib.sha256(decompressed).hexdigest() != info["original_sha256"]:
                raise ValueError(f"证据包 {eid} 解压内容校验失败: {logical_rel}")
    return meta


def unpack_bundle(evidence_id, dest_dir, *, hub_root=None):
    """Verify and unpack a Git-synced evidence bundle into a standard analyzable directory."""
    base = Path(hub_root) if hub_root else HUB
    meta = verify_bundle(evidence_id, base)
    bdir = base / "evidence" / meta["evidence_id"]
    out_root = Path(dest_dir)
    out_root.mkdir(parents=True, exist_ok=True)
    restored = []
    for logical_rel, info in meta["files"].items():
        target = out_root / logical_rel
        target.parent.mkdir(parents=True, exist_ok=True)
        raw_bytes = (bdir / info["stored_path"]).read_bytes()
        data = gzip.decompress(raw_bytes) if info.get("compressed") else raw_bytes
        target.write_bytes(data)
        restored.append(logical_rel)
    return {
        "evidence_id": meta["evidence_id"],
        "dest": str(out_root.resolve()),
        "restored_files": restored,
        "large_artifacts": meta["large_artifacts"],
        "bundle_sha256": meta["bundle_sha256"],
    }


def verify_external_artifact(evidence_id, logical_rel, local_file, *, hub_root=None):
    """Verify an externally downloaded large trace artifact against the bundle's SHA256."""
    meta = verify_bundle(evidence_id, hub_root)
    info = meta.get("large_artifacts", {}).get(logical_rel)
    if not info:
        raise ValueError(f"证据包 {evidence_id} 中未登记大文件 {logical_rel}")
    path = Path(local_file)
    if not path.is_file():
        raise ValueError(f"本地文件不存在: {path}")
    actual = digest(path)
    if actual != info["original_sha256"]:
        raise ValueError(
            f"外部大文件 {logical_rel} SHA256 不匹配（预期 {info['original_sha256']}，实际 {actual}）"
        )
    return {"evidence_id": evidence_id, "artifact": logical_rel, "sha256": actual, "valid": True}
