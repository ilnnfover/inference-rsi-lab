"""Immutable contracts, validation helpers, and four distinct identity keys."""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from hub_records import canonical_sha256

SCOPE = "operator_lab"
SCHEMA_VERSION = 1
STATS_VERSION = 1
BASELINE_VARIANT_ID = "baseline"
EPS = 1e-12
EMPTY_SHA256 = "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
GDN_TRIAL_FILE = "vllm_ascend/ops/triton/gdn_decode_preprocess_trial.py"

CASE_STATUSES = (
    "unsupported",
    "missing_evidence",
    "invalid",
    "incorrect",
    "regression",
    "inconclusive",
    "win",
)
FIELD_ORIGINS = ("observed", "derived", "synthetic", "unknown")
CLASS_COVERAGES = ("tested", "proven_unreachable", "missing")
STAGES = ("discovery", "heldout")


def is_finite_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def is_positive_finite(value: Any) -> bool:
    return is_finite_number(value) and value > 0.0


def is_positive_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool) and value > 0


def require_finite_payload(obj: Any, path: str = "$") -> Any:
    """Recursively reject NaN, Inf, and non-JSON-safe container keys."""
    if obj is None or isinstance(obj, (bool, str, int)):
        return obj
    if isinstance(obj, float):
        if not math.isfinite(obj):
            raise ValueError(f"非有限浮点数不允许出现在契约或产物中: {path}={obj!r}")
        return obj
    if isinstance(obj, list):
        return [require_finite_payload(item, f"{path}[{i}]") for i, item in enumerate(obj)]
    if isinstance(obj, tuple):
        return [require_finite_payload(item, f"{path}[{i}]") for i, item in enumerate(obj)]
    if isinstance(obj, dict):
        out: dict[str, Any] = {}
        for k, v in obj.items():
            if not isinstance(k, str):
                raise ValueError(f"字典键必须是字符串: {path}.{k!r}")
            out[k] = require_finite_payload(v, f"{path}.{k}")
        return out
    raise ValueError(f"不支持的契约值类型: {path} ({type(obj).__name__})")


def normalize_target(target: str | None) -> str:
    if not target:
        return ""
    return target.strip().removeprefix("vllm_ascend/").replace("\\", "/")


def normalize_context(context: dict[str, Any]) -> dict[str, Any]:
    required = ("engine_commit", "host_commit", "model_type", "hardware_tag", "dtype", "tp", "ep", "pcp")
    missing = [k for k in required if k not in context or context[k] in (None, "")]
    if missing:
        raise ValueError(f"context 缺少必需字段: {', '.join(missing)}")
    return require_finite_payload(dict(sorted(context.items())))


def make_context_id(context: dict[str, Any]) -> str:
    return f"ctx-{canonical_sha256(normalize_context(context))[:16]}"


def make_case_id(
    *,
    context_id: str,
    operator_id: str,
    callsite: str,
    phase: str,
    inputs: dict[str, Any],
    logical_tokens: int | None,
    op_rows: int | None,
    graph_desc: dict[str, Any] | None = None,
    extra: dict[str, Any] | None = None,
) -> str:
    payload = {
        "context_id": context_id,
        "operator_id": operator_id,
        "callsite": callsite,
        "phase": phase,
        "inputs": inputs,
        "logical_tokens": logical_tokens,
        "op_rows": op_rows,
        "graph_desc": graph_desc or {},
        "extra": extra or {},
    }
    return f"case-{canonical_sha256(require_finite_payload(payload))[:16]}"


def make_route_key(
    *,
    runtime_mode: str,
    graph_key: str | None,
    static_features: dict[str, Any] | None = None,
) -> tuple[str, dict[str, Any]]:
    """Build a canonical route key and its deterministic ID.

    Required fields must never be treated as wildcards when unknown.
    """
    if runtime_mode not in ("NONE", "FULL", "PIECEWISE", "UNKNOWN"):
        raise ValueError(f"非法 runtime_mode: {runtime_mode!r}")
    if runtime_mode == "FULL" and (not graph_key or graph_key == "unknown"):
        raise ValueError("FULL 模式下 graph_key 未知，不能作为稳定 route_key")
    payload = require_finite_payload(
        {
            "runtime_mode": runtime_mode,
            "graph_key": graph_key,
            "static_features": dict(sorted((static_features or {}).items())),
        }
    )
    route_key_id = f"rk-{canonical_sha256(payload)[:16]}"
    return route_key_id, payload


def make_variant_id(
    *,
    name: str,
    code_sha256: str,
    build_id: str,
    abi: str,
    effective_switches: dict[str, Any],
    patch_sha256: str,
) -> str:
    """Include effective switches so two empty-patch variants never collide."""
    if not name or not patch_sha256:
        raise ValueError("variant name 与 patch_sha256 不能为空")
    payload = require_finite_payload(
        {
            "name": name,
            "code_sha256": code_sha256,
            "build_id": build_id,
            "abi": abi,
            "effective_switches": dict(sorted(effective_switches.items())),
            "patch_sha256": patch_sha256,
        }
    )
    return f"var-{name}-{canonical_sha256(payload)[:12]}"


def subgraph_variants(
    adapter_id: str,
    context: dict,
    *,
    candidate_sha256: str | None,
    patch_sha256: str | None = None,
) -> list[dict]:
    """Reproduce the legacy Python subgraph ABI and candidate code binding."""
    variants: list[dict[str, Any]] = [{"variant_id": BASELINE_VARIANT_ID, "name": "baseline"}]
    if candidate_sha256:
        vid = make_variant_id(
            name=f"{adapter_id}_candidate",
            code_sha256=candidate_sha256,
            build_id=context.get("engine_commit", "synthetic"),
            abi="legacy_subgraph_run_case_inputs",
            effective_switches={},
            patch_sha256=patch_sha256 or EMPTY_SHA256,
        )
        variants.append(
            {
                "variant_id": vid,
                "name": f"{adapter_id}_candidate",
                "candidate_sha256": candidate_sha256,
            }
        )
    return variants


@dataclass(frozen=True)
class GdnTrial:
    """Opt into F/V measurement with a single new trial module."""
    patch_path: Path


def gdn_trial_variants(commit: str, patch_sha: str) -> list[dict]:
    """Freeze the fused baseline version and trial identity in the batch inputs."""
    name = "trial_gdn_decode_preprocess"
    vid = make_variant_id(name=name, code_sha256=commit, build_id="gdn-trial",
                          abi="fused_gdn_decode_preprocess_5tuple", effective_switches={}, patch_sha256=patch_sha)
    return [
        {"variant_id": BASELINE_VARIANT_ID, "name": "fused_gdn_decode_preprocess",
         "role": "F", "engine_commit": commit, "numerical_reference": "unfused"},
        {"variant_id": vid, "name": name, "role": "V", "patch_sha256": patch_sha},
    ]


def sample_key(sample: dict[str, Any]) -> tuple[str, str, str, str, int, int, str]:
    """Return the unique key identifying one rank's measurement arm."""
    return (
        str(sample["batch_id"]),
        str(sample["stage"]),
        str(sample["case_id"]),
        str(sample["variant_id"]),
        int(sample["rank"]),
        int(sample["pair_id"]),
        str(sample["arm"]),
    )


def validate_sample_record(sample: dict[str, Any]) -> dict[str, Any]:
    required = ("batch_id", "stage", "case_id", "variant_id", "rank", "pair_id", "arm", "order", "seed", "repeats")
    missing = [k for k in required if k not in sample]
    if missing:
        raise ValueError(f"样本缺少必需字段: {', '.join(missing)}")
    if sample["stage"] not in STAGES:
        raise ValueError(f"非法 stage: {sample['stage']!r}")
    if sample["rank"] not in (0, 1) or isinstance(sample["rank"], bool):
        raise ValueError(f"非法 rank: {sample['rank']!r}")
    if isinstance(sample["pair_id"], bool) or not isinstance(sample["pair_id"], int) or sample["pair_id"] < 0:
        raise ValueError(f"非法 pair_id: {sample['pair_id']!r}")
    if not is_positive_int(sample["repeats"]):
        raise ValueError(f"repeats 必须为正整数: {sample['repeats']!r}")
    if sample["order"] not in ("AB", "BA"):
        raise ValueError(f"order 必须为 AB 或 BA: {sample['order']!r}")
    num_status = sample.get("numerical_status", "unknown")
    if num_status not in ("ok", "failed", "skipped", "unknown"):
        raise ValueError(f"非法 numerical_status: {num_status!r}")
    elapsed = sample.get("elapsed_us")
    if elapsed is not None and not is_positive_finite(elapsed):
        raise ValueError(f"elapsed_us 必须为有限正数或 null: {elapsed!r}")
    return sample
