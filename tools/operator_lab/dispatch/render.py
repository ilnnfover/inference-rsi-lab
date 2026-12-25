"""Deterministic renderer emitting a read-only whitelist policy module."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from rsi_lab.core.evidence import digest

from ..artifacts import load_json, save_json
from ..contracts import BASELINE_VARIANT_ID, SCHEMA_VERSION, SCOPE


def build_table_source(policy: dict[str, Any], *, test_only: bool) -> str:
    """Pure deterministic Python source generator shared by render and read-only audit."""
    known = set(policy["variants"])
    whitelist: dict[str, str] = {}
    for rk in sorted(policy["routes"]):
        selected = policy["routes"][rk]["selected_variant"]
        if selected not in known:
            raise ValueError(f"未知实现 {selected!r} 不能写入导出表")
        if selected != BASELINE_VARIANT_ID:
            whitelist[rk] = selected
    lines = [
        '"""Auto-generated read-only shape dispatch whitelist. Do not edit by hand."""',
        "",
        f'POLICY_SHA256 = {policy["policy_sha256"]!r}',
        f'CONTEXT_ID = {policy["context_id"]!r}',
        f"TEST_ONLY = {bool(test_only)!r}",
        f'BASELINE_VARIANT_ID = {BASELINE_VARIANT_ID!r}',
        "WHITELIST = {",
    ]
    for rk in sorted(whitelist):
        lines.append(f"    {rk!r}: {whitelist[rk]!r},")
    lines.extend(
        [
            "}",
            "",
            "",
            "def select_variant(route_key_id: str) -> str:",
            '    """Return whitelisted variant ID or baseline default."""',
            "    return WHITELIST.get(route_key_id, BASELINE_VARIANT_ID)",
            "",
        ]
    )
    return "\n".join(lines)


def render_policy(root: Path, *, mode: str) -> dict[str, Any]:
    """Audit experiment and emit exports/policy_table.py + exports/binding.json."""
    if mode not in ("test-only", "experiment"):
        raise ValueError(f"非法 render 模式: {mode!r}")
    test_only = mode == "test-only"
    root = root.resolve()

    plan = load_json(root / "plan.json")
    if not test_only and (plan.get("backend") == "tp2_synthetic" or plan.get("replay_only") is True):
        raise ValueError("合成子图 replay_only 计划禁止导出可执行实验策略 (--experiment)")

    from .audit import audit_experiment

    audit_experiment(root, require_experiment_eligible=not test_only)
    policy = load_json(root / "policy.json")
    source = build_table_source(policy, test_only=test_only)

    exports = root / "exports"
    exports.mkdir(parents=True, exist_ok=True)
    table_path = exports / "policy_table.py"
    tmp = table_path.with_suffix(".py.tmp")
    tmp.write_text(source, encoding="utf-8", newline="\n")
    tmp.replace(table_path)

    # Confirm emitted bytes match deterministic generator before writing binding.
    if table_path.read_text(encoding="utf-8") != source:
        raise ValueError("渲染自检失败: 策略表内容不一致")

    binding = {
        "scope": SCOPE,
        "schema_version": SCHEMA_VERSION,
        "mode": mode,
        "test_only": test_only,
        "policy_sha256": policy["policy_sha256"],
        "root_manifest_sha256": digest(root / "manifest.json"),
        "policy_table_sha256": digest(table_path),
    }
    save_json(exports / "binding.json", binding)
    return {
        "status": "rendered",
        "mode": mode,
        "test_only": test_only,
        "policy_sha256": policy["policy_sha256"],
        "table_path": str(table_path),
        "binding_path": str(exports / "binding.json"),
    }
