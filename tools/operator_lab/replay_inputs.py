"""Read-only checks shared by batch previews, execution and dispatch audits."""

from pathlib import Path

from hub_records import canonical_sha256

from .artifacts import check_version_header, load_json, load_jsonl
from .contracts import make_context_id
from .gdn_workloads import extract_workloads
from .rmsnorm_evidence import requires_rmsnorm_binding, verify_inputs
from .sources import LoadedProfile, load_profiles


def requires_gdn_binding(plan: dict, workloads: list[dict]) -> bool:
    """仅实际观察到 GDN 来源的整机提取结果需要原件绑定。"""
    gdn = "gdn_decode_preprocess"
    return (plan.get("operator_id") == gdn and plan.get("source_kind") == "observed") or any(
        case.get("operator_id") == gdn and case.get("source_kind") == "observed"
        for case in workloads
    )


def gdn_build_digest(plan: dict, workloads: list[dict]) -> str:
    """绑定建表时已经过逐步校验的计划、原件清单和完整 workload。"""
    return canonical_sha256({"plan": plan, "workloads": workloads})


def _check_receipt(root: Path, plan: dict, workloads: list[dict]) -> None:
    if "probe" in plan or any("probe_family" in case for case in workloads):
        raise ValueError("GDN 合成探针不能声明实测来源")
    receipt = root / "build_report.json"
    if not receipt.is_file() or receipt.is_symlink():
        raise ValueError("GDN 缺少原始构建回执，请在新目录重新构建")
    report = load_json(receipt)
    check_version_header(report)
    if report.get("gdn_inputs_sha256") != gdn_build_digest(plan, workloads):
        raise ValueError("GDN 构建后计划或工作负载发生变化，请在新目录重新构建")


def _reload_sources(profiles: list[dict], *, name: str = "GDN") -> list[LoadedProfile]:
    if not profiles or any(not item.get("path") for item in profiles):
        raise ValueError(f"{name} 构建缺少采集来源路径")
    loaded, duplicates = load_profiles([Path(item["path"]) for item in profiles])
    if duplicates or len(loaded) != len(profiles):
        raise ValueError(f"{name} 采集来源重复或缺失")
    for item, profile in zip(profiles, loaded, strict=True):
        if (
            profile.name != item["name"]
            or profile.inputs_sha256 != item["inputs_sha256"]
            or profile.files != item["sources"]
        ):
            raise ValueError(f"{name} 采集原件与构建回执不符: {profile.name}")

    return loaded


def _check_gdn_build(root: Path, plan: dict, workloads: list[dict]) -> None:
    _check_receipt(root, plan, workloads)
    loaded = _reload_sources(plan["profiles"])
    signature = loaded[0].context_sig
    context_id = make_context_id({k: v for k, v in signature.items() if k != "baseline"})
    if plan["context_id"] != context_id or canonical_sha256(plan["context"]) != canonical_sha256(
        signature
    ):
        raise ValueError("GDN 实验上下文与采集来源不一致")
    extracted = extract_workloads(
        loaded, context_id=context_id, allow_derived_layout=plan["allow_derived_layout"]
    )
    expected = dict(
        plan, source_kind=extracted.source_kind, route_envelopes=extracted.route_envelopes
    )
    if gdn_build_digest(expected, extracted.workloads) != gdn_build_digest(plan, workloads):
        raise ValueError("GDN 工作负载或覆盖范围与采集原件不符")


def load_workloads(root: Path, plan: dict) -> list[dict]:
    """Load the frozen cases, rechecking any paired RMSNorm evidence before fitting."""
    workloads = load_jsonl(root / "workloads.jsonl")
    if requires_rmsnorm_binding(plan, workloads):
        verify_inputs(root, plan, workloads, _reload_sources(plan["profiles"], name="RMSNorm"))
    return workloads


def load_batch_inputs(root: Path) -> tuple[dict, list[dict]]:
    """执行及审计前只读复核 GDN 或 RMSNorm 采集原件与构建回执。"""
    plan = load_json(root / "plan.json")
    check_version_header(plan)
    workloads = load_workloads(root, plan)
    if requires_gdn_binding(plan, workloads):
        _check_gdn_build(root, plan, workloads)
    return plan, workloads
