"""Plan or collect independent Qwen TP2 diagnostics. Preview by default."""

import argparse
import json
import math
import re
import statistics
from collections import Counter

import lab
from rsi_lab.core import alignment, dynamic_workload, node
from rsi_lab.core.evidence import (
    batch_timing,
    digest,
    positive,
    save,
    validate_files,
    validate_timing_format,
)

# (batch, prompt tokens); no automatic down-sizing when a device cannot fit the workload.
FIXED = {
    "P1": (1, 1024), "P2": (32, 1024), "P3": (8, 4096),
    "D1": (1, 1024), "D2": (8, 1024), "D3": (16, 1024), "D4": (32, 1024),
    "D5": (128, 512), "D6": (200, 512), "D7": (16, 4096),
}
DYNAMIC = {"M1": 16, "M2": 32}


def scenarios(prefix, cases, engine):
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,60}", prefix):
        raise ValueError("矩阵编号需以字母或数字起始，仅使用字母、数字、下划线、短横线，最长 61")
    if not cases or len(cases) != len(set(cases)):
        raise ValueError("场景为空或重复")
    plans = []
    for case in cases:
        row = {"case": case, "run": f"{prefix}-{case}"}
        if case in DYNAMIC:
            requests = dynamic_workload.requests_for(case)
            row.update(phase="dynamic", batch=DYNAMIC[case], trace_steps=48, requests=requests)
            longest = max(r["input_len"] + r["max_tokens"] for r in requests)
        else:
            batch, prompt = FIXED[case]
            decode = case.startswith("D")
            row.update(phase="decode" if decode else "prefill", batch=batch,
                       input_len=prompt, output_len=128 if decode else 1)
            if decode:
                row["decode_steps"] = 32
            longest = prompt + row["output_len"]
        if row["batch"] > engine["max_num_seqs"] or longest > engine["max_model_len"]:
            raise ValueError(f"{case} 超出序列数或上下文限制")
        if row["phase"] == "decode" and row["batch"] > engine["max_num_batched_tokens"]:
            raise ValueError(f"{case} 无法在一个 Decode 步调度整个批次")
        plans.append(row)
    return plans


def fixed_args(row, devices, csv, workspace=None):
    args = ["profile", row["run"], "--phase", row["phase"], "--batch", str(row["batch"]),
            "--input-len", str(row["input_len"]), "--output-len", str(row["output_len"]),
            "--devices", devices]
    if "decode_steps" in row:
        args.extend(["--decode-steps", str(row["decode_steps"])])
    if workspace:
        args.extend(["--workspace", workspace])
    if csv:
        args.append("--csv")
    return args


def observation(run):
    aligned = lab.read(run / "alignment.json")
    steps = [pair["ranks"]["0"]["anchor"] for pair in aligned["pairs"]]
    result = {
        "matched_steps": aligned["matched_steps"],
        "phase_counts": dict(Counter(s["phase"] for s in steps)),
        "scheduled_batches": sorted({s["batch"] for s in steps}),
        "scheduled_tokens": sorted({s["tokens"] for s in steps}),
        "graph": lab.read(run / "profile.graph.json"),
    }
    if (run / "prefill_coverage.json").is_file():
        result["coverage"] = lab.read(run / "prefill_coverage.json")
    return result


def fixed_observation(run, reference, plan):
    """Pool request latency, and divide total work by the sum of timed batch windows."""
    batch, length = plan["batch"], plan["output_len"]
    rows = [json.loads(line) for line in (reference / "R0.jsonl").read_text().splitlines()]
    captured = [json.loads(line) for line in (run / "profile-rounds.jsonl").read_text().splitlines()]
    if len(rows) != plan["rounds"] or len(captured) != plan["profile_rounds"]:
        raise ValueError("矩阵基线或采集轮次不完整")
    validate_timing_format(rows)
    elapsed = 0.0
    latencies = {"ttft_s": [], "e2e_s": [], "tpot_s": []}
    mismatches = []
    for i, row in enumerate(rows):
        if (row["batch"], row["round"], len(row["requests"])) != (batch, i, batch):
            raise ValueError("矩阵基线请求数或轮次错误")
        window, _ = batch_timing(row, plan)
        # The matrix requires both rates to describe exactly the same batch.
        if not math.isclose(row["output_tokens_per_s"] * plan["input_len"] / length,
                            positive(row.get("input_tokens_per_s"))):
            raise ValueError("基线吞吐不一致")
        elapsed += window
        if i < len(captured):
            other = captured[i]
            if (other["round"] != i or len(other["requests"]) != batch or not row["prompt_sha256"]
                    or other["prompt_sha256"] != row["prompt_sha256"]):
                raise ValueError("采集和基线的请求不匹配")
        for j, req in enumerate(row["requests"]):
            first, end = req["ttft_s"], positive(req.get("e2e_s"))
            tokens = req["tokens"]
            if (not isinstance(tokens, list) or len(tokens) != length
                    or any(type(t) is not int or t < 0 for t in tokens)):
                raise ValueError("基线输出 token 无效")
            if i < len(captured) and req["tokens"] != captured[i]["requests"][j]["tokens"]:
                mismatches.append([i, j])
            latencies["ttft_s"].append(first)
            latencies["e2e_s"].append(end)
            if length > 1:
                latencies["tpot_s"].append(positive(end - first) / (length - 1))
    count = batch * len(rows)
    baseline = {
        "rounds": len(rows), "requests": count, "elapsed_s": elapsed,
        "input_tokens_per_s": count * plan["input_len"] / elapsed,
        "output_tokens_per_s": count * length / elapsed,
    }
    for key, values in latencies.items():
        baseline[key] = {
            "samples": len(values), "mean": statistics.mean(values) if values else None,
            "p95": alignment.percentile(values, .95) if values else None,
            "p99": alignment.percentile(values, .99) if values else None,
        }
    result = observation(run)
    result.update(baseline=baseline, output_comparison={
        "compared_requests": len(captured) * batch, "mismatched_request_ids": mismatches,
    })
    return result


def dynamic_observation(run, row, reference=None):
    result = observation(run)
    profile = lab.read(run / "profile.requests.json")
    baseline = lab.read((reference or run) / "R0.requests.json")
    mismatches = []
    for req, a, b in zip(row["requests"], profile, baseline, strict=True):
        if not (req.items() <= a.items() and req.items() <= b.items()):
            raise ValueError("动态请求与计划不符")
        if (a["output_sha256"], a["output_len"], a["finish_reason"]) != (
            b["output_sha256"], b["output_len"], b["finish_reason"]
        ):
            mismatches.append(req["id"])
    result["output_comparison"] = {
        "mismatched_request_ids": mismatches,
        "profile_tokens": sum(r["output_len"] for r in profile),
        "R0_tokens": sum(r["output_len"] for r in baseline),
    }
    result["baseline"] = dynamic_workload.summary(baseline)
    result["baseline"]["rounds"] = 1
    result["baseline"]["input_tokens_per_s"] = sum(
        r["input_len"] for r in baseline
    ) / positive(result["baseline"]["elapsed_s"])
    result["coverage"] = {
        "mixed_observed": bool(result["phase_counts"].get("mixed")),
        "target_batch_observed": row["batch"] in result["scheduled_batches"],
        "cohorts": len({a["cohort_hash"] for a in lab.read(run / "raw/anchors-0.json").values()}),
    }
    return result


def dynamic_capture(run, row, engine, devices, parent, *, reuse_r0=False):
    lab._create_run(run)
    with lab.record_failure(run, "dynamic_profile"):
        plan = dict(row, parent=parent, mode="dynamic_profile", devices=devices, engine=engine,
                    profile_runtime=lab.profile_reuse.runtime_settings(lab.NODE_CFG),
                    baseline=lab.catalog.switches(), node=node.identity(lab.NODE_CFG))
        if parent["workspace"]:
            plan["workspace"] = parent["workspace"]
        plan["environment"] = lab.snapshot(plan)
        save(run / "plan.json", plan)
        frozen = {"plan.json": digest(run / "plan.json")}

        def check():
            validate_files(run, frozen)
            lab.profile_reuse.check_runtime(plan, lab.NODE_CFG)
            if (lab.git(lab.ENGINE, "status", "--porcelain").strip()
                    or lab.snapshot(plan) != plan["environment"]):
                raise ValueError("动态采集需保持干净基线和相同运行环境")

        owner = dict(plan["node"], scope="experiment", stage="dynamic_profile", run=run.name)
        with (
            node.workspace_guard(lab.ENGINE, lab.NODE_CFG),
            node.acquire_devices(lab._parse_tp2_devices(devices), owner, lab.NODE_CFG["locks_dir"]),
        ):
            check()
            lab.execute(run, "profile", plan)
            anchors = {r: lab.read(run / "raw" / f"anchors-{r}.json") for r in ("0", "1")}
            alignment.validate_capture(plan, anchors)
            frozen["profile.graph.json"] = digest(run / "profile.graph.json")
            check()
            if not reuse_r0:
                with lab.reference_source(plan) as source:
                    lab.execute(run, "R0", plan, source=source)
                check()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("prefix")
    parser.add_argument("--cases", nargs="+", choices=[*FIXED, *DYNAMIC], default=None)
    parser.add_argument("--devices", default=None)
    parser.add_argument("--workspace")
    parser.add_argument("--csv", action="store_true", help="跳过 MCP")
    parser.add_argument("--execute", action="store_true", help="执行采集，默认只预览")
    parser.add_argument("--reuse-profile", action="store_true", help="自动复用本机同条件的 P、D 采集，仍实测 R0")
    parser.add_argument("--reuse-r0", action="store_true", help="采集各场景后用一个干净的 R0 顺序计时")
    parser.add_argument("--resume", action="store_true", help="按原矩阵和已校验证据恢复，执行仍需 --execute")
    args = parser.parse_args(argv)
    from tools.matrix import matrix_runner

    engine = lab.engine_config()
    plans = scenarios(args.prefix, args.cases or [*FIXED, *DYNAMIC], engine)
    old = matrix_runner.previous(args)
    with lab.profile_parent(args.workspace, resume=old.get("workspace")) as parent:
        if "r11" in parent:
            raise ValueError("R11 不使用开发版矩阵，请用 lab.py r11 profile 或 screen")
        spec = matrix_runner.specification(args, engine, plans, old, parent)
        if args.execute:
            print(json.dumps({"parent": parent}), flush=True)
            return matrix_runner.execute(args.prefix, spec, resume=args.resume)
        if spec.get("reuse_profile") or spec["reuse_r0"]:
            sources, starts = matrix_runner.preview_sources(args.prefix, spec, args.resume)
        for row in spec["plans"]:
            preview = dict(row, parent=parent)
            if spec["reuse_r0"]:
                preview.update(reuse_r0=True)
            if spec.get("reuse_profile") or spec["reuse_r0"]:
                preview.update(sources.get(row["case"], {}), planned_engine_starts=starts)
            if "requests" in preview:
                requests = preview.pop("requests")
                preview.update(request_count=len(requests), lengths=sorted({r["input_len"] for r in requests}),
                               budgets=sorted({r["max_tokens"] for r in requests}))
            print(json.dumps(preview))


if __name__ == "__main__":
    main()
