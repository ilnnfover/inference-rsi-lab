"""Pure workload contract normalization and canonical SHA-256 helpers."""

import hashlib
import json
from typing import Any

WORKLOAD_KEYS: tuple[str, ...] = (
    "phase",
    "batch",
    "input_len",
    "output_len",
    "decode_steps",
    "primary",
    "rounds",
    "blocks",
    "noise_floor",
)


def canonical_bytes(obj: Any) -> bytes:
    """Serialize obj deterministically to UTF-8 JSON bytes without NaN/Inf."""
    return json.dumps(
        obj,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    ).encode()


def canonical_sha256(obj: Any) -> str:
    """Return the hex SHA-256 digest of canonical_bytes(obj)."""
    return hashlib.sha256(canonical_bytes(obj)).hexdigest()


def canonical_workload(data: dict[str, Any]) -> dict[str, Any]:
    """Normalize and validate all comparable workload contract fields."""
    phase = data.get("phase")
    if phase not in ("prefill", "decode"):
        raise ValueError(f"Workload 阶段必须为 prefill 或 decode，实际为 {phase!r}")
    out: dict[str, Any] = {
        "phase": phase,
        "batch": int(data["batch"]),
        "input_len": int(data["input_len"]),
        "output_len": int(data["output_len"]),
        "decode_steps": None if phase == "prefill" else int(data["decode_steps"]),
        "primary": str(data["primary"]),
        "rounds": int(data["rounds"]),
        "blocks": int(data["blocks"]),
        "noise_floor": float(data["noise_floor"]),
    }
    valid_primaries = (
        {"ttft_s", "input_tokens_per_s"}
        if phase == "prefill"
        else {"tpot_s", "output_tokens_per_s"}
    )
    if out["primary"] not in valid_primaries:
        raise ValueError(f"Workload 主指标 {out['primary']!r} 与阶段 {phase} 不一致")
    if (
        out["batch"] < 1
        or out["input_len"] < 1
        or out["output_len"] < 1
        or out["rounds"] < 3
        or out["blocks"] < 1
        or not 0 <= out["noise_floor"] < 1
    ):
        raise ValueError(f"无效 Workload 参数: {out}")
    if phase == "prefill" and out["primary"] == "input_tokens_per_s" and out["output_len"] != 1:
        raise ValueError("Prefill 以 input_tokens_per_s 为主指标时要求 output_len=1")
    if phase == "decode" and (
        out["output_len"] < 2 or not 1 <= out["decode_steps"] < out["output_len"]
    ):
        raise ValueError(
            f"Decode workload 要求 output_len>=2 且 1 <= decode_steps < output_len: {out}"
        )
    return out


def workload_sha256(workload: dict[str, Any]) -> str:
    """Return the canonical SHA-256 identity of a normalized workload."""
    return canonical_sha256(canonical_workload(workload))


def scenario(workload: dict[str, Any]) -> dict[str, Any]:
    """Identity of the inference problem. Keep the full hash for immutable run evidence."""
    wl = canonical_workload(workload)
    return {k: v for k, v in wl.items() if k not in ("blocks", "rounds", "noise_floor")}
