"""Inspect Qwen3.5-35B-A3B TP2 output projections on both ranks, CANN 9.1."""

import argparse
import hashlib
import json
import tempfile
from collections import Counter, defaultdict
from decimal import Decimal
from pathlib import Path

import alignment
import catalog
import evidence
import lab
import node
from tools import l4_capture

FLAG = "qwen35_mm_allreduce_fused"
FUSED = "MatmulAllReduce"
HELPER = "MatmulAllReduceMc2AicpuKernel"
REDUCE = "hcom_allReduce_"
MATMUL = {"MatMulV2", "MatMulV3"}
GDN = "_layer_norm_fwd_1pass_kernel_npu"
ARMS = ("B0", "B1")
RANKS = ("0", "1")
COPIES = {"TensorMove", "Cast", "TransData", "Memcpy", "Contiguous"}
LAYERS = [GDN, GDN, GDN, "Mul"] * 10


def group_steps(events, rank, steps):
    """Reject rank mix-ups, missing steps, and collectives outside the recorded window."""
    groups = defaultdict(list)
    for event in events:
        step = event["Step Id"]
        if event["Device_id"] != rank:
            raise ValueError("kernel_details rank mismatch")
        if step in steps:
            if step in groups and step != next(reversed(groups)):
                raise ValueError("Interleaved kernel steps")
            groups[step].append(event)
        elif step or event["Type"] in MATMUL | {FUSED, HELPER, REDUCE}:
            raise ValueError("Unanchored step or projection")
    if list(groups) != list(steps):
        raise ValueError("Missing or shuffled kernel steps")
    return groups


def projection(row):
    return row["Type"] == FUSED or (
        row["Type"] in MATMUL and row["Input Shapes"].strip('"').split(";")[1:2] == ["2048,2048"]
    )


def check_layout(row, n):
    x = f"{n},2048"
    if (
        row["Input Shapes"].strip('"').rstrip(";").split(";") != [x, "2048,2048"]
        or row["Output Shapes"].strip('"') != x
        or row["Input Data Types"].split(";")[:2] != ["DT_BF16"] * 2
        or row["Output Data Types"] != "DT_BF16"
        or row["Input Formats"].split(";")[:2] != ["ND", "ND"]
        or row["Output Formats"] != "ND"
    ):
        raise ValueError("Unexpected projection layout or precision")


def parse_step(events, arm, n):
    """Track original, fused and uncovered reductions separately. Never count the MC2 helper twice."""
    if (
        arm not in ARMS
        or type(n) is not int
        or n < 1
        or len({(x["Device_id"], x["Step Id"]) for x in events}) != 1
    ):
        raise ValueError("Expected one arm, step and rank")
    counts = Counter(x["Type"] for x in events)
    rows = [r for r in events if r["Type"] != HELPER]
    kinds = [r["Type"] for r in rows]
    targets = [i for i, r in enumerate(rows) if projection(r)]
    if len(targets) != len(LAYERS) or (arm == "B0" and counts[FUSED]):
        raise ValueError("Expected 40 projection windows and no B0 fusion")
    if counts[HELPER] != counts[FUSED]:
        raise ValueError("Inconsistent MC2 helper count")
    windows = []
    for layer, i in enumerate(targets):
        row = rows[i]
        check_layout(row, n)
        fused = row["Type"] == FUSED
        # The HCCL row has no compute stream ID. Check its parent model and neighbors.
        end = i + 1 if fused else i + 2
        if (
            not i
            or kinds[i - 1] != LAYERS[layer]
            or kinds[end : end + 2] != ["Add", "AddRmsNormBias"]
            or (
                not fused and (kinds[i + 1] != REDUCE or rows[i + 1]["Model ID"] != row["Model ID"])
            )
            or not (rows[i - 1]["Stream ID"] == row["Stream ID"] == rows[end]["Stream ID"])
        ):
            raise ValueError(f"Unexpected copy, projection or reduction in layer {layer}")
        times = [Decimal(x["Start Time(us)"]) for x in rows[i : end + 1]]
        if not all(t.is_finite() for t in times) or times != sorted(set(times)):
            raise ValueError("Out-of-order projection events")
        us = sum(evidence.positive(float(r["Duration(us)"])) for r in rows[i:end])
        windows.append(
            {
                "layer": layer,
                "op": row["Type"],
                "task": row["Task ID"],
                "stream": row["Stream ID"],
                "us": us,
                "window_us": float(times[-1] - times[0]),
            }
        )
    non_target = Counter(
        kinds[i - 1] for i, v in enumerate(kinds) if v == REDUCE and not projection(rows[i - 1])
    )
    if non_target != {"Add": 40, "MaskedFill": 1} or counts[REDUCE] != 81 - counts[FUSED]:
        raise ValueError("Unexpected residual MoE or embedding reduction")
    hits = counts[FUSED]
    return {
        "expected": len(LAYERS),
        "hits": hits,
        "native": len(LAYERS) - hits,
        "fallback": len(LAYERS) - hits if arm == "B1" else 0,
        "allreduce": counts[REDUCE],
        "moe": non_target["Add"],
        "embedding": non_target["MaskedFill"],
        "helper": counts[HELPER],
        "copies": {name: counts[name] for name in sorted(COPIES)},
        "projection_rows": n,
        "windows": windows,
        "fusion_us": sum(w["us"] for w in windows if w["op"] == FUSED),
        "target_us": sum(w["us"] for w in windows),
    }


def inspect_arm(path, arm, *, formal):
    """Recompute step mapping before joining scheduler, kernel and graph information."""
    raw = path / "raw"
    q = lab.read(path / "plan.json")
    anchors = {r: lab.read(raw / f"anchors-{r}.json") for r in RANKS}
    alignment.validate_capture(q, anchors)
    if anchors["0"] != anchors["1"] or lab.read(raw / "step_map.json")["ranks"] != anchors:
        raise ValueError("Mismatched per-rank anchors")
    steps = {}
    details = {}
    for rank in RANKS:
        (trace,) = raw.glob(f"*_tp{rank}_*rank{rank}_*/ASCEND_PROFILER_OUTPUT/step_trace_time.csv")
        steps[rank] = trace
        mapping = anchors[rank]
        if [(x["Device_id"], x["Step"]) for x in evidence.table(trace)] != [
            (rank, k) for k in mapping
        ]:
            raise ValueError("Wrong trace step order or device")
        kernel = trace.with_name("kernel_details.csv")
        groups = group_steps(evidence.table(kernel), rank, mapping)
        checks = []
        for key, x in mapping.items():
            if x["spec_tokens"] or x["graph"] != "FULL_AND_PIECEWISE":
                raise ValueError("Unexpected graph or speculative decoding")
            if formal and (
                x["phase"] != "prefill"
                or x["tokens"] != 8192
                or x["batch"] != 8
                or x["kv_lengths"] != [0] * 8
                or x["prompt_lengths"] != [1024] * 8
            ):
                raise ValueError("Only the original 32 x 1024 first-chunk layout is supported")
            rows = groups[key]
            # In scheduling diagnostics, padding may expand the dispatched batch.
            n = (
                8192
                if formal
                else int(
                    next(r for r in rows if projection(r))["Output Shapes"].strip('"').split(",")[0]
                )
            )
            if n < x["tokens"]:
                raise ValueError("Missing scheduled input rows")
            checks.append(
                dict(
                    parse_step(rows, arm, n),
                    step=key,
                    logical=x["logical_step"],
                    phase=x["phase"],
                    valid_tokens=x["tokens"],
                    kv=x["kv_lengths"],
                )
            )
        if formal and (len(checks) != 4 or len({x["cohort_hash"] for x in mapping.values()}) != 4):
            raise ValueError("Missing first-chunk cohorts")
        totals = {
            k: sum(s[k] for s in checks)
            for k in (
                "expected",
                "native",
                "hits",
                "fallback",
                "allreduce",
                "moe",
                "embedding",
                "helper",
                "fusion_us",
                "target_us",
            )
        }
        details[rank] = {
            "source_sha256": evidence.digest(kernel),
            "steps": checks,
            "totals": totals,
        }
    recomputed = alignment.align(raw, steps)
    recomputed["mapping_sha256"] = evidence.digest(raw / "step_map.json")
    if (
        recomputed != lab.read(path / "alignment.json")
        or recomputed["status"] != "anchored"
        or recomputed["excluded"]
        or any(recomputed["unmatched"].values())
        or recomputed["matched_steps"] != len(anchors["0"])
    ):
        raise ValueError("Unmatched profile steps")
    return details


def receipt(run):
    p, rec, result = l4_capture.bound_result(run)
    arms = lab.read(run / "arms.json")
    env = p["environment"]
    cfg = Path(p["engine"]["model"]) / "config.json"
    if (
        rec["flag"] != FLAG
        or p.get("protocol") != "patch"
        or p["phase"] != "prefill"
        or (p["batch"], p["input_len"], p["output_len"]) != (32, 1024, 1)
        or p["engine"]["tensor_parallel_size"] != 2
        or p["engine"]["dtype"] != "bfloat16"
        or p["engine"]["enable_expert_parallel"]
        or p["engine"]["enable_prefix_caching"]
        or p["engine"]["max_num_batched_tokens"] != 8192
        or not p["engine"]["enable_chunked_prefill"]
        or result["mismatches"]
        or result["requests"] != 2 * p["blocks"] * p["rounds"] * p["batch"]
        or cfg.parent.name != "Qwen3.5-35B-A3B"
        or evidence.digest(cfg) != env["model_files"]["config.json"]
        or arms
        != {
            "reference": catalog.switches(),
            "B0": catalog.switches(FLAG),
            "B1": catalog.switches(FLAG, True),
        }
    ):
        raise ValueError("Wrong candidate, model, switches or workload")
    config = lab.read(cfg)["text_config"]
    if (
        config["hidden_size"] != 2048
        or config["layer_types"] != (["linear_attention"] * 3 + ["full_attention"]) * 10
    ):
        raise ValueError("Unexpected layers")
    evidence.check_measurement_arms(run, p, arms, lab.read(run / "manifest.json"))
    root = run.parent / ".l4" / run.name
    inputs = lab.read(root / "captured.json")
    ref = json.loads((run / "R0.jsonl").read_text().splitlines()[0])
    table = {}
    for arm in ARMS:
        path = root / arm
        q = l4_capture.profile_plan(p, rec, arm, arms[arm])
        if (
            evidence.digest(path / "inputs.json") != inputs[arm]
            or evidence.evidence_files(path)
            != {**lab.read(path / "inputs.json"), "inputs.json": inputs[arm]}
            or q != lab.read(path / "plan.json")
            or lab.read(path / "profile.settings.json") != arms[arm]
        ):
            raise ValueError("Capture manifest or settings do not match")
        evidence.check_launch(path, "profile", q)
        l4_capture.check_graph(run, path)
        l4_capture.check_round(ref, lab.read(path / "profile-rounds.jsonl"), q)
        table[arm] = inspect_arm(path, arm, formal=True)
    if len({b["source_sha256"] for a in table.values() for b in a.values()}) != 4:
        raise ValueError("Duplicated kernel sources")
    record = {
        "manifest_sha256": rec["manifest_sha256"],
        "flag": FLAG,
        "numerical_passed": True,
        "ranks": {},
    }
    docs = {}
    for rank in RANKS:
        off, on = (table[a][rank] for a in ARMS)
        if any(x["copies"] != y["copies"] for x, y in zip(off["steps"], on["steps"], strict=True)):
            raise ValueError("Copy or conversion count changed, inspect before attribution")
        b0, b1 = off["totals"], on["totals"]
        row = {
            "expected": 160,
            "B0": b0["hits"],
            "B1": b1["hits"],
            "fallback": b1["fallback"],
            "duration_us": b1["fusion_us"],
            "shape": [8192, 2048],
        }
        record["ranks"][rank] = dict(row, file=f"l4-rank{rank}.json")
        docs[rank] = {
            "rank": rank,
            "run_id": run.name,
            "manifest_sha256": rec["manifest_sha256"],
            "patch_sha256": rec["patch_sha256"],
            "input_sha256": inputs,
            "summary": row,
            "B0": off,
            "B1": on,
            "formal_mismatches": len(result["mismatches"]),
            "profile_vs_R0": 0,
            "prompt_sha256": ref["prompt_sha256"],
            "output_sha256": hashlib.sha256(
                json.dumps([r["tokens"] for r in ref["requests"]]).encode()
            ).hexdigest(),
        }
    return record, docs, result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=node.sanitize_id)
    parser.add_argument("--write", action="store_true")
    args = parser.parse_args()
    run = lab.RUNS / args.run
    record, docs, result = receipt(run)
    with tempfile.TemporaryDirectory() as tmp:
        stage = Path(tmp)
        for rank, row in record["ranks"].items():
            f = stage / row["file"]
            evidence.save(f, docs[rank])
            row["sha256"] = evidence.digest(f)
        evidence.assess_attribution(
            result, record, record["manifest_sha256"], FLAG, evidence_dir=stage
        )
        evidence.save(stage / "l4.json", record)
        if args.write:
            names = [r["file"] for r in record["ranks"].values()] + ["l4.json"]
            for name in names:
                if (run / name).exists() or (run / name).is_symlink():
                    raise FileExistsError(run / name)
            for name in names:
                with (run / name).open("xb") as dest:
                    dest.write((stage / name).read_bytes())
    print(json.dumps(record, indent=2))


if __name__ == "__main__":
    main()
