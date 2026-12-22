"""Static operator adapter registry and deterministic request resolution."""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Any

from .contracts import normalize_target

ADAPTER_VERSION = "1.0"


class ConfigConflictError(ValueError):
    """Raised when adapter resolution hits ambiguity or contradictory identity."""


@dataclass(frozen=True)
class AdapterSpec:
    adapter_id: str
    adapter_version: str
    backend: str
    phases: tuple[str, ...]
    targets: tuple[str, ...]
    methods: tuple[str, ...]
    flags: tuple[str, ...]
    capabilities: tuple[str, ...]
    exclude_methods: tuple[str, ...] = ()
    exclude_flags: tuple[str, ...] = ()
    notes: str = ""


@dataclass(frozen=True)
class Resolution:
    status: str  # "resolved" | "unsupported"
    adapter_id: str | None
    adapter_version: str | None
    backend: str | None
    capabilities: tuple[str, ...]
    reason_codes: tuple[str, ...]

    def as_dict(self) -> dict[str, Any]:
        return {
            "status": self.status,
            "adapter_id": self.adapter_id,
            "adapter_version": self.adapter_version,
            "backend": self.backend,
            "capabilities": list(self.capabilities),
            "reason_codes": list(self.reason_codes),
        }


ADAPTERS: tuple[AdapterSpec, ...] = (
    AdapterSpec(
        adapter_id="mm_allreduce",
        adapter_version=ADAPTER_VERSION,
        backend="tp2_hccl",
        phases=("prefill", "decode", "both"),
        targets=("ops/linear.py",),
        methods=("mm-allreduce", "fused-mm-allreduce", "mm_allreduce"),
        flags=("qwen35_mm_allreduce_fused",),
        capabilities=("extract", "replay", "graph_replay", "pipeline_replay"),
        notes="TP2 HCCL MM-AllReduce; keeps exact ops/linear.py and patch constraints.",
    ),
    AdapterSpec(
        adapter_id="gdn_decode_preprocess",
        adapter_version=ADAPTER_VERSION,
        backend="tp2_independent",
        phases=("decode",),
        targets=("ops/gdn.py",),
        methods=("pack-norm-gates",),
        flags=(
            "qwen35_gdn_decode_preprocess",
            "VLLM_HUST_GDN_DECODE_PREPROCESS",
            "qwen35_gdn_decode_shape_dispatch",
        ),
        capabilities=("extract", "replay", "graph_replay", "pipeline_replay", "dispatch"),
        exclude_methods=("unpack-rearrange", "merge-projections", "pack-conv-weights", "split-ba"),
        exclude_flags=(
            "VLLM_HUST_GDN_UNPACK_FUSED",
            "VLLM_HUST_GDN_MERGE_INPROJ",
            "VLLM_HUST_D4_CONV_PACK",
            "VLLM_HUST_GDN_SPLIT_BA",
        ),
        notes="Decode-only fused preprocess returning 5-tuple (query, key, value, g, beta).",
    ),
    AdapterSpec(
        adapter_id="gdn_chunk",
        adapter_version=ADAPTER_VERSION,
        backend="tp2_synthetic",
        phases=("prefill",),
        targets=("ops/gdn.py",),
        methods=("gdn-chunk", "chunk-gated-delta-rule"),
        flags=(),
        capabilities=("extract", "replay"),
        notes="Legacy subgraph CLI 'gdn' prefill mapping.",
    ),
    AdapterSpec(
        adapter_id="gdn_recurrent",
        adapter_version=ADAPTER_VERSION,
        backend="tp2_synthetic",
        phases=("decode",),
        targets=("ops/gdn.py",),
        methods=("gdn-recurrent", "recurrent-gated-delta-rule"),
        flags=(),
        capabilities=("extract", "replay"),
        notes="Legacy subgraph CLI 'gdn' decode mapping.",
    ),
    AdapterSpec(
        adapter_id="moe_router",
        adapter_version=ADAPTER_VERSION,
        backend="tp2_synthetic",
        phases=("prefill", "decode", "both"),
        targets=("ops/fused_moe/router.py",),
        methods=("moe-router", "top8-router"),
        flags=(),
        capabilities=("extract", "replay"),
        notes="Top-8 router only; not full sparse GMM MoE.",
    ),
    AdapterSpec(
        adapter_id="rmsnorm",
        adapter_version=ADAPTER_VERSION,
        backend="tp2_synthetic",
        phases=("prefill", "decode", "both"),
        targets=("ops/layernorm.py",),
        methods=("add-rms-norm", "rmsnorm"),
        flags=(),
        capabilities=("extract", "replay"),
        notes="AddRmsNormBias legacy replay or opt-in Decode paired_eager diagnostics.",
    ),
    AdapterSpec(
        adapter_id="rope",
        adapter_version=ADAPTER_VERSION,
        backend="tp2_synthetic",
        phases=("prefill", "decode", "both"),
        targets=("ops/rotary_embedding.py",),
        methods=("rope", "partial-rotary-q64"),
        flags=(),
        capabilities=("extract", "replay"),
        notes="Query 64-dim local rotary replay only; not full MRoPE.",
    ),
    AdapterSpec(
        adapter_id="attention",
        adapter_version=ADAPTER_VERSION,
        backend="tp2_synthetic",
        phases=("prefill", "decode", "both"),
        targets=("ops/attention.py",),
        methods=("attention", "fused-infer-attention"),
        flags=(),
        capabilities=("extract", "replay"),
        notes="Unpadded paged/non-paged FIA replay.",
    ),
)

_BY_ID: dict[str, AdapterSpec] = {spec.adapter_id: spec for spec in ADAPTERS}


def list_adapters() -> list[AdapterSpec]:
    return list(ADAPTERS)


def get_adapter(adapter_id: str) -> AdapterSpec:
    if adapter_id not in _BY_ID:
        raise KeyError(f"未登记的适配器: {adapter_id!r}")
    return _BY_ID[adapter_id]


def _legacy_op_to_ids(op_name: str, phase: str) -> list[str]:
    norm = op_name.strip().casefold()
    if norm == "gdn":
        if phase == "prefill":
            return ["gdn_chunk"]
        if phase == "decode":
            return ["gdn_recurrent"]
        return []
    if norm in _BY_ID:
        return [norm]
    return []


def resolve(request: dict[str, Any]) -> Resolution:
    """Resolve an operator request deterministically on CPU without order sensitivity."""
    op_id = (request.get("operator_id") or "").strip()
    target = normalize_target(request.get("target"))
    method = (request.get("method") or "").strip().casefold()
    flag = (request.get("flag") or "").strip()
    phase = (request.get("phase") or "").strip().casefold()
    backend = (request.get("backend") or "").strip()
    required_caps = tuple(request.get("required_capabilities") or ())

    def _is_excluded(spec: AdapterSpec) -> bool:
        return (
            (method and method in tuple(m.casefold() for m in spec.exclude_methods))
            or (flag and flag in spec.exclude_flags)
        )

    matches: list[AdapterSpec] = []
    if op_id:
        candidate_ids = _legacy_op_to_ids(op_id, phase)
        if not candidate_ids:
            return Resolution("unsupported", None, None, None, (), ("unknown_operator_id",))
        spec = _BY_ID[candidate_ids[0]]
        if _is_excluded(spec):
            raise ConfigConflictError(
                f"显式 operator_id={op_id!r} 与排除项 method={method!r}/flag={flag!r} 冲突"
            )
        if target and target not in spec.targets:
            raise ConfigConflictError(f"显式 operator_id={op_id!r} 与 target={target!r} 冲突")
        if flag and spec.flags and flag not in spec.flags:
            raise ConfigConflictError(f"显式 operator_id={op_id!r} 与 flag={flag!r} 冲突")
        if flag and not spec.flags:
            raise ConfigConflictError(f"适配器 {spec.adapter_id!r} 不支持 flag={flag!r}")
        if method and spec.methods and method not in tuple(m.casefold() for m in spec.methods):
            if op_id.casefold() != "gdn":
                raise ConfigConflictError(f"显式 operator_id={op_id!r} 与 method={method!r} 冲突")
        matches = [spec]
    else:
        if not flag and not method and not target:
            return Resolution("unsupported", None, None, None, (), ("insufficient_identity",))
        # Check cross-flag conflicts strictly first.
        flag_owners = [s for s in ADAPTERS if flag and flag in s.flags]
        if len(flag_owners) > 1:
            ids = ", ".join(sorted(s.adapter_id for s in flag_owners))
            raise ConfigConflictError(f"flag={flag!r} 命中多个适配器: [{ids}]")
        if len(flag_owners) == 1:
            spec = flag_owners[0]
            if method and method in tuple(m.casefold() for m in spec.exclude_methods):
                raise ConfigConflictError(
                    f"flag={flag!r} 指向 {spec.adapter_id} 但与排除方法 method={method!r} 冲突"
                )
            if target and target not in spec.targets:
                raise ConfigConflictError(
                    f"flag={flag!r} 指向 {spec.adapter_id} 但与 target={target!r} 冲突"
                )
            if method and method not in tuple(m.casefold() for m in spec.methods):
                other_owners = [
                    s.adapter_id
                    for s in ADAPTERS
                    if s.adapter_id != spec.adapter_id and method in tuple(m.casefold() for m in s.methods)
                ]
                if other_owners:
                    raise ConfigConflictError(
                        f"flag={flag!r} 指向 {spec.adapter_id} 但 method={method!r} 属于 [{', '.join(sorted(other_owners))}]"
                    )
            matches.append(spec)
        else:
            for spec in ADAPTERS:
                if _is_excluded(spec):
                    continue
                method_hit = bool(method and method in tuple(m.casefold() for m in spec.methods))
                target_hit = bool(target and target in spec.targets)
                if not flag and method_hit and (not target or target_hit):
                    matches.append(spec)

        if len(matches) > 1:
            if phase:
                phase_narrowed = [s for s in matches if phase in s.phases]
                if len(phase_narrowed) == 1:
                    matches = phase_narrowed
            if len(matches) > 1:
                ids = ", ".join(sorted(s.adapter_id for s in matches))
                raise ConfigConflictError(f"适配器解析存在歧义: [{ids}]")

    if not matches:
        return Resolution("unsupported", None, None, None, (), ("no_matching_adapter",))

    return _resolve_capabilities(matches[0], phase, backend, required_caps)


def _resolve_capabilities(spec, phase, backend, required_caps):
    if spec.adapter_id == "rmsnorm" and "paired_eager" in required_caps:
        spec = replace(
            spec,
            adapter_version="2.0",
            backend="tp2_independent",
            phases=("decode",),
            capabilities=(*spec.capabilities, "paired_eager"),
        )
    reasons: list[str] = []
    if phase and phase not in spec.phases:
        reasons.append("unsupported_phase")
    if backend and backend != spec.backend:
        reasons.append("unsupported_backend")
    missing_caps = [c for c in required_caps if c not in spec.capabilities]
    if missing_caps:
        reasons.append(f"missing_capabilities:{','.join(missing_caps)}")
    if reasons:
        return Resolution(
            "unsupported", spec.adapter_id, spec.adapter_version, spec.backend, spec.capabilities, tuple(reasons)
        )
    return Resolution(
        "resolved", spec.adapter_id, spec.adapter_version, spec.backend, spec.capabilities, ("exact_match",)
    )
