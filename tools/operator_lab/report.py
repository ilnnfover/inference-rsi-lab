"""Human-readable dispatch report rendering and per-case explanation."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from .artifacts import load_json, load_jsonl
from .contracts import BASELINE_VARIANT_ID


def render_dispatch_markdown(
    plan: dict[str, Any],
    workloads: list[dict[str, Any]],
    policy: dict[str, Any],
    probes: list[dict[str, Any]],
) -> str:
    wl_map = {w["case_id"]: w for w in workloads}
    agg = policy["aggregate"]
    lines = [
        "# Operator Lab Shape Dispatch Report",
        "",
        f"- Context ID: `{policy['context_id']}`",
        f"- Policy SHA256: `{policy['policy_sha256']}`",
        f"- Fixture Only: `{policy['fixture_only']}`",
        f"- Source Kind: `{policy['source_kind']}`",
        f"- Acceptance Passed: `{policy['acceptance_passed']}`",
        f"- Hit Count: `{agg['hit_count']} / {agg['total_production_cases']}`",
        (
            f"- Weighted Local Gain: `{agg['weighted_local_gain'] * 100:.2f}%`"
            if agg["weighted_local_gain"] is not None
            else "- Weighted Local Gain: `null` (missing production cases)"
        ),
        "",
        "## Route Decisions",
        "",
        "| Route Key | Logical Rows | Op Rows | Selected | Status | Reason | Ref (μs) | Net (μs) | Noise δ | Conflicts |",
        "| --- | --- | --- | --- | --- | --- | ---: | ---: | ---: | --- |",
    ]
    for rk, route in sorted(policy["routes"].items()):
        logical = [str((wl_map.get(c) or {}).get("logical_tokens", "missing")) for c in route["required_cases"]]
        op_rows = sorted({str((wl_map.get(c) or {}).get("op_rows", "missing")) for c in route["required_cases"]})
        ref_vals, net_vals, deltas = [], [], []
        for cid in route["required_cases"]:
            cs = policy["cases"].get(cid) or {}
            if cs.get("ref_us") is not None:
                ref_vals.append(f"{cs['ref_us']:.2f}")
            if cs.get("selected_us") is not None:
                net_vals.append(f"{cs['selected_us']:.2f}")
            hc = (route.get("heldout_cases") or {}).get(cid)
            if hc and hc.get("metrics"):
                deltas.append(f"{hc['metrics']['delta']:.4f}")
        conflict_text = (
            ", ".join(f"{c['variant_id']}@{c['case_id']}:{c['status']}" for c in route["conflicts"])
            if route["conflicts"]
            else "-"
        )
        lines.append(
            f"| `{rk}` | `{','.join(logical)}` | `{','.join(op_rows)}` | `{route['selected_variant']}` | "
            f"`{route['status']}` | `{route['reason']}` | `{'/'.join(ref_vals) or '-'}` | "
            f"`{'/'.join(net_vals) or '-'}` | `{'/'.join(sorted(set(deltas))) or '-'}` | {conflict_text} |"
        )
    lines.extend(["", "## Next Probes", ""])
    if not probes:
        lines.append("- None.")
    else:
        for p in probes:
            extra = f" missing={','.join(p['missing_fields'])}" if p["missing_fields"] else ""
            lines.append(f"- P{p['priority']} `{p['case_id']}`: `{p['reason']}` (score={p['value_score']:.2f}{extra})")
    lines.append("")
    return "\n".join(lines)


def explain_case(root: Path, case_id: str) -> dict[str, Any]:
    """Return structured explanation for one case including all shared-graph conflicts."""
    root = root.resolve()
    workloads = load_jsonl(root / "workloads.jsonl")
    matches = [w for w in workloads if w["case_id"] == case_id]
    if len(matches) != 1:
        raise ValueError(f"未找到唯一 case_id: {case_id!r}")
    wl = matches[0]
    rk = wl["route_key_id"]
    policy = load_json(root / "policy.json")
    route = policy["routes"][rk]
    case_rec = policy["cases"].get(case_id) or {}
    return {
        "case_id": case_id,
        "route_key_id": rk,
        "route_key": route["route_key"],
        "logical_tokens": wl.get("logical_tokens"),
        "op_rows": wl.get("op_rows"),
        "selected_variant": case_rec.get("selected_variant", BASELINE_VARIANT_ID),
        "frozen_winner": route["frozen_winner"],
        "status": route["status"],
        "reason": route["reason"],
        "envelope_closed": route["envelope_closed"],
        "envelope_reasons": route["envelope_reasons"],
        "required_cases_in_route": route["required_cases"],
        "conflicts": route["conflicts"],
        "discovery_summary": route["discovery_summary"],
        "heldout_case": (route.get("heldout_cases") or {}).get(case_id),
        "ref_us": case_rec.get("ref_us"),
        "selected_us": case_rec.get("selected_us"),
    }
