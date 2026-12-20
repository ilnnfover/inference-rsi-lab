"""Single paired slow-rank statistical engine for new operator_lab samples."""

from __future__ import annotations

import math
import statistics
from pathlib import Path
from typing import Any

from alignment import percentile

from .artifacts import load_jsonl, verify_manifest
from .contracts import BASELINE_VARIANT_ID, EPS, STAGES, sample_key, validate_sample_record


def paired_slow_rank_median(rank0_us: list[float], rank1_us: list[float]) -> float:
    """Compute median of per-round slow rank max(rank0[i], rank1[i])."""
    if len(rank0_us) != len(rank1_us) or not rank0_us:
        raise ValueError("双卡逐轮计时数组长度不一致或为空")
    per_round_max = [max(a, b) for a, b in zip(rank0_us, rank1_us, strict=True)]
    return float(statistics.median(per_round_max))


def load_and_validate_batch_samples(
    batch_dir: Path, *, expected_ranks: tuple[int, ...] = (0, 1)
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Verify batch manifest and load deduplicated rank-{0,1}.jsonl records."""
    manifest = verify_manifest(batch_dir)
    meta = manifest.get("batch") or {}
    if meta.get("batch_id") != batch_dir.name or meta.get("stage") not in STAGES:
        raise ValueError(f"批次清单 batch_id/stage 与目录不符: {batch_dir.name}")
    samples: list[dict[str, Any]] = []
    seen_keys: set[tuple[str, str, str, str, int, int, str]] = set()
    for rank in expected_ranks:
        rel = f"samples/rank-{rank}.jsonl"
        if rel not in manifest["files"]:
            raise ValueError(f"批次清单未覆盖 {rel}: {batch_dir.name}")
        rows = load_jsonl(batch_dir / rel)
        for row in rows:
            validate_sample_record(row)
            if row["batch_id"] != meta["batch_id"] or row["stage"] != meta["stage"]:
                raise ValueError(f"样本 batch_id/stage 与批次清单不符: {batch_dir.name}/{rel}")
            if row["rank"] != rank:
                raise ValueError(f"rank-{rank}.jsonl 中出现跨卡记录 rank={row['rank']}")
            key = sample_key(row)
            if key in seen_keys:
                raise ValueError(f"批次出现重复样本键: {key}")
            seen_keys.add(key)
            samples.append(row)
    return manifest, samples


def _group_pairs(
    records: list[dict[str, Any]],
) -> tuple[dict[tuple[str, int], dict[int, dict[str, dict[str, Any]]]], list[str]]:
    grouped: dict[tuple[str, int], dict[int, dict[str, dict[str, Any]]]] = {}
    errors: list[str] = []
    for row in records:
        pid = int(row["pair_id"])
        rk = int(row["rank"])
        arm = str(row["arm"])
        slot = grouped.setdefault((row["batch_id"], pid), {}).setdefault(rk, {})
        if arm in slot:
            errors.append(f"duplicate_arm:pair={pid}:rank={rk}:arm={arm}")
        slot[arm] = row
    return grouped, errors


def _per_call_us(row: dict[str, Any]) -> float | None:
    elapsed = row.get("elapsed_us")
    if elapsed is None:
        return None
    if not isinstance(elapsed, (int, float)) or isinstance(elapsed, bool) or not math.isfinite(elapsed) or elapsed <= 0:
        return None
    return float(elapsed) / int(row["repeats"])


def _check_source_sha(rows: list[dict[str, Any]], expected_sources: set[str] | None) -> list[str]:
    srcs = [str(r.get("source_sha256") or "").strip() for r in rows]
    if any(not s for s in srcs):
        return ["missing_source_sha256"]
    if len(set(srcs)) != 1:
        return ["source_sha256_mismatch"]
    if expected_sources is not None and srcs[0] not in expected_sources:
        return ["source_not_in_plan"]
    return []


def _extract_aa_noise(
    aa_records: list[dict[str, Any]],
    *,
    min_rounds: int,
    min_noise_floor: float,
    expected_sources: set[str] | None = None,
) -> tuple[float | None, list[str], list[float]]:
    if not aa_records:
        return None, ["missing_aa"], []
    grouped, errs = _group_pairs(aa_records)
    if errs:
        return None, ["invalid_aa"] + errs, []
    if len(grouped) < min_rounds:
        return None, ["insufficient_aa_rounds"], []
    g_aa: list[float] = []
    orders = {"AB": 0, "BA": 0}
    for _, ranks in sorted(grouped.items()):
        if set(ranks.keys()) != {0, 1}:
            return None, ["aa_missing_rank"], []
        arms_0, arms_1 = ranks[0], ranks[1]
        if len(arms_0) != 2 or len(arms_1) != 2 or set(arms_0.keys()) != set(arms_1.keys()):
            return None, ["aa_incomplete_arms"], []
        a_name, b_name = sorted(arms_0.keys())
        all_four = [arms_0[a_name], arms_1[a_name], arms_0[b_name], arms_1[b_name]]
        if any(r.get("numerical_status") != "ok" for r in all_four):
            return None, ["aa_unverified_numerical_status"], []
        src_errs = _check_source_sha(all_four, expected_sources)
        if src_errs:
            return None, ["aa_" + e for e in src_errs], []
        if (
            len({r["order"] for r in all_four}) != 1
            or len({r["seed"] for r in all_four}) != 1
            or len({int(r["repeats"]) for r in all_four}) != 1
        ):
            return None, ["aa_pair_alignment_mismatch"], []
        orders[arms_0[a_name]["order"]] += 1
        vals = []
        for nm in (a_name, b_name):
            t0 = _per_call_us(arms_0[nm])
            t1 = _per_call_us(arms_1[nm])
            if t0 is None or t1 is None:
                return None, ["aa_invalid_timing"], []
            vals.append(max(t0, t1))
        g_aa.append(1.0 - vals[1] / vals[0])
    if orders["AB"] == 0 or orders["BA"] == 0 or orders["AB"] != orders["BA"]:
        return None, ["aa_unbalanced_order"], []
    delta = max(float(min_noise_floor), float(percentile([abs(g) for g in g_aa], 0.95)))
    return delta, [], g_aa


def evaluate_fallback_samples(
    rows: list[dict[str, Any]],
    *,
    min_rounds: int = 8,
    expected_sources: set[str] | None = None,
) -> dict[str, float] | None:
    """Validate paired baseline/fallback samples strictly before counting aggregate gain.

    Returns median ref/fallback slow-rank latencies ONLY when full pairing, AB/BA
    balance, numerical status, source consistency, and min_rounds all pass.
    """
    if not rows:
        return None
    grouped, errs = _group_pairs(rows)
    if errs or len(grouped) < min_rounds:
        return None
    ref_vals: list[float] = []
    fb_vals: list[float] = []
    orders = {"AB": 0, "BA": 0}
    for _, ranks in sorted(grouped.items()):
        if set(ranks.keys()) != {0, 1}:
            return None
        a0, a1 = ranks[0], ranks[1]
        if "baseline" not in a0 or "baseline" not in a1 or "fallback" not in a0 or "fallback" not in a1:
            return None
        r0, r1, f0, f1 = a0["baseline"], a1["baseline"], a0["fallback"], a1["fallback"]
        all_four = [r0, r1, f0, f1]
        if any(r.get("numerical_status") != "ok" for r in all_four):
            return None
        if _check_source_sha(all_four, expected_sources):
            return None
        if (
            len({r["order"] for r in all_four}) != 1
            or len({r["seed"] for r in all_four}) != 1
            or len({int(r["repeats"]) for r in all_four}) != 1
        ):
            return None
        orders[r0["order"]] += 1
        t_r0, t_r1, t_f0, t_f1 = _per_call_us(r0), _per_call_us(r1), _per_call_us(f0), _per_call_us(f1)
        if None in (t_r0, t_r1, t_f0, t_f1):
            return None
        assert t_r0 is not None and t_r1 is not None and t_f0 is not None and t_f1 is not None
        ref_vals.append(max(t_r0, t_r1))
        fb_vals.append(max(t_f0, t_f1))
    if orders["AB"] == 0 or orders["BA"] == 0 or orders["AB"] != orders["BA"]:
        return None
    return {
        "median_ref_us": float(statistics.median(ref_vals)),
        "median_fallback_us": float(statistics.median(fb_vals)),
    }


def evaluate_case_variant(
    samples: list[dict[str, Any]],
    aa_samples: list[dict[str, Any]],
    *,
    variant_id: str,
    min_rounds: int = 8,
    min_noise_floor: float = 0.01,
    min_abs_saved_us: float = 0.0,
    eps: float = EPS,
    expected_sources: set[str] | None = None,
) -> dict[str, Any]:
    """Evaluate one (case_id, variant_id) pair set under Section 4.2 rules."""
    evidence_refs = sorted({f"{r['batch_id']}:rank-{r['rank']}:pair-{r['pair_id']}:{r['arm']}" for r in samples})
    if not samples:
        return {
            "variant_id": variant_id,
            "status": "missing_evidence",
            "reason_codes": ["missing_samples"],
            "evidence_refs": [],
            "metrics": None,
        }

    # Explicit numerical/state failures always take highest priority (global block).
    for row in samples:
        if row.get("numerical_status") == "failed":
            return {
                "variant_id": variant_id,
                "status": "incorrect",
                "reason_codes": ["numerical_or_state_failure"],
                "evidence_refs": evidence_refs,
                "metrics": None,
            }

    # Any non-"ok" numerical status (skipped/unknown) cannot pass as valid evidence.
    for row in samples:
        if row.get("numerical_status") != "ok":
            return {
                "variant_id": variant_id,
                "status": "invalid",
                "reason_codes": [f"unverified_numerical_status:{row.get('numerical_status')}"],
                "evidence_refs": evidence_refs,
                "metrics": None,
            }

    delta, aa_errs, _ = _extract_aa_noise(
        aa_samples,
        min_rounds=min_rounds,
        min_noise_floor=min_noise_floor,
        expected_sources=expected_sources,
    )
    if delta is None:
        return {
            "variant_id": variant_id,
            "status": "invalid" if "missing_aa" not in aa_errs else "missing_evidence",
            "reason_codes": aa_errs,
            "evidence_refs": evidence_refs,
            "metrics": None,
        }

    grouped, errs = _group_pairs(samples)
    if errs:
        return {
            "variant_id": variant_id,
            "status": "invalid",
            "reason_codes": errs,
            "evidence_refs": evidence_refs,
            "metrics": None,
        }
    if len(grouped) < min_rounds:
        return {
            "variant_id": variant_id,
            "status": "missing_evidence",
            "reason_codes": ["insufficient_rounds"],
            "evidence_refs": evidence_refs,
            "metrics": None,
        }

    gains: list[float] = []
    ab_gains: list[float] = []
    ba_gains: list[float] = []
    rank_gains: dict[int, list[float]] = {0: [], 1: []}
    ref_slow: list[float] = []
    var_slow: list[float] = []
    repeats_seen: set[int] = set()
    ref_arm_name = BASELINE_VARIANT_ID
    var_arm_name = "candidate"

    for (_, pid), ranks in sorted(grouped.items()):
        if set(ranks.keys()) != {0, 1}:
            return {
                "variant_id": variant_id,
                "status": "invalid",
                "reason_codes": [f"missing_rank:pair={pid}"],
                "evidence_refs": evidence_refs,
                "metrics": None,
            }
        a0, a1 = ranks[0], ranks[1]
        if ref_arm_name not in a0 or ref_arm_name not in a1 or var_arm_name not in a0 or var_arm_name not in a1:
            return {
                "variant_id": variant_id,
                "status": "invalid",
                "reason_codes": [f"missing_arm:pair={pid}"],
                "evidence_refs": evidence_refs,
                "metrics": None,
            }
        r0, r1 = a0[ref_arm_name], a1[ref_arm_name]
        v0, v1 = a0[var_arm_name], a1[var_arm_name]
        all_four = [r0, r1, v0, v1]

        # Candidate must actually hit on BOTH ranks to count as a valid candidate win.
        if v0.get("hit") is not True or v1.get("hit") is not True:
            return {
                "variant_id": variant_id,
                "status": "inconclusive",
                "reason_codes": [f"candidate_not_hit:pair={pid}"],
                "evidence_refs": evidence_refs,
                "metrics": None,
            }

        src_errs = _check_source_sha(all_four, expected_sources)
        if src_errs:
            return {
                "variant_id": variant_id,
                "status": "invalid",
                "reason_codes": [f"{e}:pair={pid}" for e in src_errs],
                "evidence_refs": evidence_refs,
                "metrics": None,
            }

        if (
            len({r["order"] for r in all_four}) != 1
            or len({r["seed"] for r in all_four}) != 1
            or len({int(r["repeats"]) for r in all_four}) != 1
        ):
            return {
                "variant_id": variant_id,
                "status": "invalid",
                "reason_codes": [f"pair_alignment_mismatch:pair={pid}"],
                "evidence_refs": evidence_refs,
                "metrics": None,
            }

        repeats_seen.add(int(r0["repeats"]))
        t_r0, t_r1 = _per_call_us(r0), _per_call_us(r1)
        t_v0, t_v1 = _per_call_us(v0), _per_call_us(v1)
        if None in (t_r0, t_r1, t_v0, t_v1):
            return {
                "variant_id": variant_id,
                "status": "invalid",
                "reason_codes": [f"invalid_timing:pair={pid}"],
                "evidence_refs": evidence_refs,
                "metrics": None,
            }
        assert t_r0 is not None and t_r1 is not None and t_v0 is not None and t_v1 is not None
        a_i = max(t_r0, t_r1)
        b_i = max(t_v0, t_v1)
        g_i = 1.0 - b_i / a_i
        ref_slow.append(a_i)
        var_slow.append(b_i)
        gains.append(g_i)
        if r0["order"] == "AB":
            ab_gains.append(g_i)
        else:
            ba_gains.append(g_i)
        rank_gains[0].append(1.0 - t_v0 / t_r0)
        rank_gains[1].append(1.0 - t_v1 / t_r1)

    if not ab_gains or not ba_gains or len(ab_gains) != len(ba_gains):
        return {
            "variant_id": variant_id,
            "status": "invalid",
            "reason_codes": ["unbalanced_ab_ba_order"],
            "evidence_refs": evidence_refs,
            "metrics": None,
        }

    med_gain = float(statistics.median(gains))
    med_ref = float(statistics.median(ref_slow))
    med_var = float(statistics.median(var_slow))
    abs_saved = med_ref - med_var
    pos_frac = sum(1 for g in gains if g > eps) / len(gains)
    ab_med = float(statistics.median(ab_gains))
    ba_med = float(statistics.median(ba_gains))
    r0_med = float(statistics.median(rank_gains[0]))
    r1_med = float(statistics.median(rank_gains[1]))
    min_rank_med = min(r0_med, r1_med)

    metrics = {
        "rounds": len(gains),
        "delta": delta,
        "min_abs_saved_us": float(min_abs_saved_us),
        "median_gain": med_gain,
        "p10_gain": float(percentile(gains, 0.10)),
        "p90_gain": float(percentile(gains, 0.90)),
        "pos_fraction": pos_frac,
        "ab_median": ab_med,
        "ba_median": ba_med,
        "per_rank_median_gain": {"0": r0_med, "1": r1_med},
        "median_ref_us": med_ref,
        "median_var_us": med_var,
        "abs_saved_us": abs_saved,
        "speedup_ratio": med_ref / med_var,
        "margin": med_gain - delta,
        "cache_hot_warning": any(r > 1 for r in repeats_seen),
    }

    reasons: list[str] = []
    if med_gain < -delta - eps or min_rank_med < -delta - eps:
        if med_gain < -delta - eps:
            reasons.append("median_gain_below_neg_delta")
        if min_rank_med < -delta - eps:
            reasons.append("single_rank_regression")
        status = "regression"
    elif (
        med_gain > delta + eps
        and pos_frac >= 0.75 - eps
        and ab_med > eps
        and ba_med > eps
        and min_rank_med >= -delta - eps
        and abs_saved >= float(min_abs_saved_us) - eps
    ):
        status = "win"
        reasons.append("net_win_above_noise")
    else:
        status = "inconclusive"
        if med_gain <= delta + eps:
            reasons.append("within_noise_band")
        if pos_frac < 0.75 - eps:
            reasons.append("low_positive_fraction")
        if ab_med <= eps or ba_med <= eps:
            reasons.append("order_effect_conflict")
        if abs_saved < float(min_abs_saved_us) - eps:
            reasons.append("below_min_abs_saved_us")

    return {
        "variant_id": variant_id,
        "status": status,
        "reason_codes": reasons,
        "evidence_refs": evidence_refs,
        "metrics": metrics,
    }
