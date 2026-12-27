"""Compare archived execution conditions without consulting the current machine."""

import re
from typing import Any

from rsi_lab.core.workload import WORKLOAD_KEYS, canonical_sha256, canonical_workload, scenario

R0_FIELDS = ("node", "hardware", "physical", "base", "host", "parent", "baseline", "model",
             "dtype", "parallel", "graph", "engine", "workload", "runtime")
REPEAT_FIELDS = (*R0_FIELDS, "candidate", "protocol")
_PARALLEL = ("tensor_parallel_size", "enable_expert_parallel")
_GRAPH = ("enforce_eager", "compilation_config")


def _physical(plan, runtime):
    logical = plan.get("devices")
    mapping = runtime.get("logical_to_physical") or {}
    if not logical or not mapping:
        return None
    ranks = logical.split(",")
    if len(ranks) != 2 or len(set(ranks)) != 2 or not all(d.isdecimal() for d in ranks):
        raise ValueError("工况需要两个不同的逻辑卡号")
    cards = [mapping.get(d) for d in ranks]
    if None in cards:
        return None
    if len(set(cards)) != 2 or not all(isinstance(d, str) and d.isdecimal() for d in cards):
        raise ValueError("双卡物理映射无效")
    return cards


def _fingerprint(values, keys):
    if all(values.get(k) is not None for k in keys):
        return canonical_sha256({k: values[k] for k in keys})


def _runtime(plan, env, runtime):
    settings = plan.get("profile_runtime") or {}
    if (not runtime.get("versions") or not runtime.get("extensions")
            or not env.get("runner") or not env.get("launcher")
            or not settings.get("inherited_sha256") or not settings.get("runtime_env_sha256")
            or settings.get("vllm_plugins") is None):
        return None
    return canonical_sha256([runtime["versions"], runtime["extensions"], env["runner"], env["launcher"],
                             settings["inherited_sha256"], settings["runtime_env_sha256"], settings["vllm_plugins"]])


def scope(plan: dict[str, Any]) -> dict[str, Any]:
    """Extract only rank IDs, public identifiers and digests from a checked plan.

    Callers verify the manifest and enforce parent isolation before looking up runs.
    Missing legacy fields stay unknown. Conflicting snapshots raise ValueError.
    """
    env, engine = plan.get("environment", {}), plan.get("engine", {})
    runtime = env.get("runtime", {})
    declared, measured = plan.get("node", {}), runtime.get("node", {})
    for key in ("node_id", "hardware_tag"):
        if declared.get(key) and measured.get(key) and declared[key] != measured[key]:
            raise ValueError(f"计划与运行时工况冲突 {key}")
    pin = runtime.get("pin") or {}
    for key, commit in (("development", "commit"), ("host", "host_commit")):
        if pin.get(key) and env.get(commit) and pin[key] != env[commit]:
            raise ValueError(f"基线与实测工况冲突 {commit}")
    extras = {k: v for k, v in engine.items() if k not in ("model", "dtype", *_GRAPH, *_PARALLEL)}
    workload = protocol = None
    # A partial historical query may contain only a phase.
    if all(k in plan or k == "decode_steps" and plan.get("phase") == "prefill" for k in WORKLOAD_KEYS):
        wl = canonical_workload(plan)
        workload = canonical_sha256(scenario(wl))
        if plan.get("protocol"):
            protocol = canonical_sha256([plan["protocol"], wl["blocks"], wl["rounds"], wl["noise_floor"]])
    value = {
        "node": (declared.get("node_id") and measured.get("node_id")) or None,
        "hardware": (declared.get("hardware_tag") and measured.get("hardware_tag")) or None,
        "physical": _physical(plan, runtime),
        "base": env.get("commit"),
        "host": env.get("host_commit"),
        # Absence of local_parent in a full snapshot denotes the shared baseline.
        "parent": canonical_sha256([env.get("local_parent"), pin.get("version")]) if env.get("commit") else None,
        "baseline": _fingerprint(plan.get("baseline") or {}, ("env", "additional_config")),
        "model": (_fingerprint(env, ("model_files", "weights_stat"))
                  if env.get("model_files", {}).get("config.json") and env.get("weights_stat") else None),
        "dtype": engine.get("dtype"),
        "parallel": _fingerprint(engine, _PARALLEL),
        "graph": _fingerprint(engine, _GRAPH),
        "engine": canonical_sha256(extras) if engine else None,
        "workload": workload,
        "runtime": _runtime(plan, env, runtime),
        "candidate": plan.get("submission_patch_sha256"),
        "protocol": protocol,
    }
    validate(value)
    return value


def validate(value: dict) -> None:
    """Reject malformed or nonpublic scope fields before sharing or quoting them."""
    if not isinstance(value, dict) or set(value) != set(REPEAT_FIELDS):
        raise ValueError("工况字段不完整或包含未知字段")
    for key, item in value.items():
        if item is None:
            continue
        if key == "physical":
            valid = (isinstance(item, list) and len(item) == 2 and item[0] != item[1]
                     and all(isinstance(d, str) and re.fullmatch(r"0|[1-9][0-9]{0,4}", d) for d in item))
        else:
            public = key in ("node", "hardware", "base", "host", "dtype")
            pattern = r"[A-Za-z0-9_.-]{1,128}" if public else r"[0-9a-f]{64}"
            valid = isinstance(item, str) and re.fullmatch(pattern, item)
        if not valid:
            raise ValueError(f"无效工况字段 {key}")


def compare(current: dict, previous: dict, *, repeat: bool = False) -> dict:
    """Compare two scopes for R0 or repeat use. Nonmatches can still be historical leads."""
    fields = REPEAT_FIELDS if repeat else R0_FIELDS
    missing = [k for k in fields if not current.get(k) or not previous.get(k)]
    differences = [k for k in fields if k not in missing and current[k] != previous[k]]
    return dict(matched=not (missing or differences), differences=differences, missing=missing)
