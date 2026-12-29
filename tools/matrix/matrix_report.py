"""Recompute a local TP2 matrix report from manifest-bound profile and R0 evidence."""
import argparse
import csv
import re
import statistics
import tempfile
from collections import defaultdict
from pathlib import Path

import lab
from rsi_lab import hub
from rsi_lab.core import alignment
from rsi_lab.core.evidence import digest, matching_graphs, save, validate_files
from tools.matrix import profile_matrix as matrix
from tools.operator_lab.sources import capture_plan
from tools.replay import operator_replay

# These are observations on different workloads, never speedups of a patch.
CONTRASTS = [
    ("P1", "P2", "Prefill 批量"), ("P2", "P3", "等总输入，不同长度与批量"),
    ("D1", "D2", "Decode 批量"), ("D2", "D3", "Decode 批量"), ("D3", "D4", "Decode 批量"),
    ("D5", "D6", "高并发批量"), ("D3", "D7", "固定批量，改变初始 KV"),
    ("D3", "M1", "混合到达，多变量"), ("D4", "M2", "连续补入，多变量"),
]
RANK_METRICS = ("stage_us", "computing_us", "exposed_comm_us", "free_us")


def rank_summary(pairs):
    durations = [p["duration_us"] for p in pairs]
    anchors = [p["ranks"]["0"]["anchor"] for p in pairs]
    kv = [n for a in anchors for n in a.get("kv_lengths", []) if n is not None]
    return {
        "steps": len(pairs), "total_us": sum(durations),
        "p50_us": statistics.median(durations), "p95_us": alignment.percentile(durations, .95),
        "worst_step": max(pairs, key=lambda p: p["duration_us"])["logical_step"],
        "kv_range": [min(kv), max(kv)] if kv else None,
        "spec_tokens": sum(a.get("spec_tokens", 0) for a in anchors),
        "median_stage_gap_us": statistics.median(
            abs(p["ranks"]["0"]["stage_us"] - p["ranks"]["1"]["stage_us"]) for p in pairs),
        "rank_medians": {
            r: {k: statistics.median(p["ranks"][r][k] for p in pairs) for k in RANK_METRICS}
            for r in ("0", "1")
        },
    }


def projection_padding(run, manifest, pairs):
    """Measure actual BF16 projection rows. Model ID and shapes cannot prove graph replay."""
    paths = {}
    for name in manifest:
        if name.endswith("/kernel_details.csv"):
            match = re.search(r"_tp([01])_.*_rank([01])_", name)
            if not match or match[1] != match[2] or match[1] in paths:
                return None
            paths[match[1]] = name
    if set(paths) != {"0", "1"}:
        return None
    files = {name: manifest[name] for name in ("plan.json", *paths.values())}
    if "profile.command.json" in manifest:
        files["profile.command.json"] = manifest["profile.command.json"]
    validate_files(run, files)
    plan = capture_plan(run, files)
    counts = []
    for rank, name in paths.items():
        steps = {p["ranks"][rank]["step"]: p["ranks"][rank]["anchor"] for p in pairs}
        if len(steps) != len(pairs):
            return None
        try:
            counts.append(operator_replay.trace_counts(run / name, rank, steps, plan=plan))
        except (KeyError, csv.Error, UnicodeError):
            return None
    if counts[0] != counts[1] or len(counts[0]) != len(pairs):
        return None
    widths = {key: m for (key, m), n in counts[0].items() if n == operator_replay.PROJECTIONS_PER_STEP}
    if len(widths) != len(pairs):
        return None
    rows = []
    for p in pairs:
        m = widths.get(p["logical_step"])
        n = p["ranks"]["0"]["anchor"]["tokens"]
        if not m or not 0 < n <= m:
            return None
        rows.append({"logical_step": p["logical_step"], "scheduled": n, "executed": m})
    total = sum(r["executed"] for r in rows)
    extra = total - sum(r["scheduled"] for r in rows)
    return {"steps": rows, "padded_rows": extra, "executed_rows": total, "fraction": extra / total}


def bound_files(folder, sha, names, *, optional=()):
    validate_files(folder, {"inputs.json": sha})
    files = lab.read(folder / "inputs.json")
    # Legacy captures may omit these files. Once recorded, they must still exist.
    required = set(names)
    required.update(name for name in optional if name in files or (folder / name).exists())
    if not required <= files.keys():
        raise ValueError(f"{folder.name} 证据清单缺项")
    validate_files(folder, {name: files[name] for name in required})
    return files


def case_report(root, spec, row):
    case = row["case"]
    dynamic = case in matrix.DYNAMIC
    run = (root if dynamic else lab.RUNS) / row["run"]
    record = lab.read(root / f"{case}.json")
    if record["run"] != run.name:
        raise ValueError("场景编号与矩阵不一致")
    if "runner_version" in spec and record["inputs_sha256"] != lab.read(root / "progress" / case / "ready.json"):
        raise ValueError("采集摘要与恢复记录不一致")
    files = ["plan.json", "profile.graph.json", "alignment.json", "profile.json"]
    shared = spec.get("reuse_r0", False)
    if dynamic:
        files += ["raw/anchors-0.json", "profile.requests.json"]
        if not shared:
            files += ["R0.requests.json", "R0.graph.json"]
    elif "baseline_inputs_sha256" in record:
        files += ["profile-rounds.jsonl"]
    manifest = bound_files(run, record["inputs_sha256"], files,
                           optional=("inventory.json", "prefill_coverage.json"))
    plan = lab.read(run / "plan.json")
    workload = {k: v for k, v in row.items() if k not in ("case", "run")}
    if (any(plan.get(k) != v for k, v in workload.items()) or plan["engine"] != spec["engine"]
            or plan.get("parent") != spec.get("parent")
            or plan["devices"] != spec["devices"] or plan.get("workspace") != spec.get("workspace")):
        raise ValueError(f"{case} 实验计划与矩阵不一致")
    aligned = lab.read(run / "alignment.json")
    pairs = aligned["pairs"]
    if not pairs or aligned["status"] != "anchored" or len(pairs) != aligned["matched_steps"]:
        raise ValueError(f"{case} 缺少完整双卡对齐")
    if shared:
        ref = root / "baseline/shared"
        index = spec["plans"].index(row)
        if record.get("r0_index") != index:
            raise ValueError("共享 R0 场景顺序不符")
        name = "R0.requests.json" if dynamic else "R0.jsonl"
        sha = record["baseline_inputs_sha256"]
        bound_files(ref, sha, ["plan.json", "profile.graph.json", "R0.graph.json", f"{index}/{name}",
                               "R0.command.json", "R0.timing.json", "R0.settings.json"])
        if sha != lab.read(root / "progress/shared-r0.json") or not matching_graphs(
                run / "profile.graph.json", ref / "profile.graph.json", ref / "R0.graph.json"):
            raise ValueError("共享 R0 证据或图配置不一致")
        from tools.matrix.matrix_runner import run_path, shared_plan
        plans = [lab.read(run_path(root, r) / "plan.json") for r in spec["plans"]]
        if lab.read(ref / "plan.json") != shared_plan(spec["plans"], plans):
            raise ValueError("共享 R0 与采集计划不一致")
        target = ref / str(index)
        result = matrix.dynamic_observation(run, row, target) if dynamic else matrix.fixed_observation(run, target, plan)
        result.update(r0_index=index, baseline_inputs_sha256=sha)
    elif dynamic:
        ref = run
        result = matrix.dynamic_observation(run, row)
    elif "baseline_inputs_sha256" in record:
        ref = root / "baseline" / run.name
        bound_files(ref, record["baseline_inputs_sha256"],
                    ["plan.json", "profile.graph.json", "R0.graph.json", "R0.jsonl"])
        if lab.read(ref / "plan.json") != plan or lab.read(ref / "profile.graph.json") != lab.read(run / "profile.graph.json"):
            raise ValueError("独立计时与采集计划不一致")
        result = matrix.fixed_observation(run, ref, plan)
        result["baseline_inputs_sha256"] = record["baseline_inputs_sha256"]
    else:
        # Pre-baseline matrices do not contain an independent fixed-run R0.
        ref = None
        result = dict(matrix.observation(run), baseline=None)
    if ref and lab.read(ref / "R0.graph.json") != result["graph"]:
        raise ValueError(f"{case} 采集与计时的图配置不同")

    result["analysis_blocker"] = None
    if row["phase"] == "prefill":
        expected = plan["profile_rounds"] * plan["batch"] * plan["input_len"]
        observed = sum(p["ranks"]["0"]["anchor"]["tokens"] for p in pairs)
        result["prefill_tokens"] = {"planned": expected, "observed": observed}
        if expected != observed:
            result["analysis_blocker"] = f"Prefill 轨迹仅覆盖 {observed}/{expected} 个输入 token，需重新采集"
    if not result["baseline"]:
        result["analysis_blocker"] = "，".join(filter(None, [result["analysis_blocker"], "缺少独立 R0"]))
    phases = defaultdict(list)
    for p in pairs:
        phases[p["ranks"]["0"]["anchor"]["phase"]].append(p)
    profile = lab.read(run / "profile.json")
    source = run
    if "profile_source" in plan:
        lab.profile_reuse.check_binding(run, plan)
        source = lab.profile_reuse.bound_source(run, plan)
        manifest = lab.read(source / "inputs.json")
        result["profile_source"] = plan["profile_source"]
    result.update(
        run=run.name, inputs_sha256=record["inputs_sha256"], workload=workload,
        duration_source=aligned["duration_source"],
        phases={k: rank_summary(v) for k, v in phases.items()},
        projection=projection_padding(source, manifest, pairs),
        operators={r: profile["ranks"][r]["top"][:5] for r in ("0", "1")},
    )
    identity = hub.canonical_sha256([plan["environment"], plan["baseline"], result["graph"]])
    return result, identity


def metrics(case):
    b = case["baseline"]
    if b is None:
        return {}
    return {**{k: b[k] for k in ("input_tokens_per_s", "output_tokens_per_s")},
            **{k: b[k]["mean"] for k in ("ttft_s", "tpot_s", "e2e_s") if b[k]["samples"]}}


def contrasts(cases):
    rows = []
    for a, b, variable in CONTRASTS:
        if a not in cases or b not in cases:
            continue
        x, y = metrics(cases[a]), metrics(cases[b])
        ratios = {k: y[k] / x[k] for k in x if k in y and x[k] > 0}
        deltas = {}
        if not cases[a]["analysis_blocker"] and not cases[b]["analysis_blocker"]:
            for phase, left in cases[a]["phases"].items():
                right = cases[b]["phases"].get(phase)
                if right:
                    deltas[phase] = {
                        rank: {k: right["rank_medians"][rank][k] - left["rank_medians"][rank][k]
                               for k in RANK_METRICS} for rank in ("0", "1")
                    }
        rows.append(dict(left=a, right=b, variable=variable, right_over_left=ratios,
                         rank_delta_us=deltas))
    return rows


def build(prefix):
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,60}", prefix):
        raise ValueError("矩阵编号无效")
    root = lab.RUNS / ".matrix" / prefix
    spec = lab.read(root / "matrix.json")
    if "runner_version" in spec:
        validate_files(root, {"matrix.json": lab.read(root / "matrix.sha256.json")})
    plans = matrix.scenarios(prefix, [row["case"] for row in spec["plans"]], spec["engine"])
    if plans != spec["plans"]:
        raise ValueError("场景规格或目录与矩阵不一致")
    cases, missing, identities = {}, [], set()
    for row in plans:
        case = row["case"]
        if not (root / f"{case}.json").exists():
            missing.append(case)
            continue
        cases[case], identity = case_report(root, spec, row)
        identities.add(identity)
    if not cases:
        raise ValueError("没有已完成的场景")
    if len(identities) != 1:
        raise ValueError("场景间采集环境、基线或图档位不一致，禁止混合比较")
    return {
        "prefix": prefix, "matrix_sha256": digest(root / "matrix.json"),
        "reuse_r0": spec.get("reuse_r0", False),
        "environment_sha256": identities.pop(), "scope": "in_process_diagnostic",
        "acceptance_passed": None, "missing_cases": missing, "cases": cases,
        "comparisons": contrasts(cases),
    }


def markdown(report):
    def ms(x):
        return f"{x * 1000:.2f}" if x is not None else "—"

    lines = [
        f"# {report['prefix']} 双卡矩阵", "",
        "仅供进程内诊断。时延为逐请求均值 / P95 / P99，单位 ms。吞吐单位为 token/s。"
        "单 token 输出没有 TPOT。缺少独立 R0 的旧采集显示 —。",
        "计划内尚未完成的场景　" + (", ".join(report["missing_cases"]) or "无"), "",
        "|场景|请求数|输入吞吐|输出吞吐|TTFT|TPOT（有效数）|E2E|采集与 R0 输出差异数|",
        "|---|---:|---:|---:|---|---|---|---:|",
    ]
    if report.get("reuse_r0"):
        lines.insert(3, "全部场景顺序复用一个 R0 引擎。每场景重新预热，可能存在缓存及执行顺序影响。")
    reused = [f"{name} ← {case['profile_source']['run']}" for name, case in report["cases"].items()
              if case.get("profile_source")]
    if reused:
        lines.insert(3, "复用本机采集 " + "，".join(reused) + "。R0 单独计时。")
    for name, case in report["cases"].items():
        b = case["baseline"]
        if not b:
            lines.append(f"|{name}|—|—|—|—|—|—|—|")
            continue
        values = [" / ".join(ms(b[k][s]) for s in ("mean", "p95", "p99"))
                  for k in ("ttft_s", "tpot_s", "e2e_s")]
        diff = len(case["output_comparison"]["mismatched_request_ids"])
        lines.append(f"|{name}|{b['requests']}|{b['input_tokens_per_s']:.1f}|{b['output_tokens_per_s']:.1f}|"
                     f"{values[0]}|{values[1]} ({b['tpot_s']['samples']})|{values[2]}|{diff}|")
    lines += ["", "## 工况对比", "", "下表为右侧工况值除以左侧工况值。负载存在差异，不能解释为优化收益。", "",
              "|工况|变化|输入吞吐|输出吞吐|平均 TTFT|平均 TPOT|平均 E2E|", "|---|---|---:|---:|---:|---:|---:|"]
    for row in report["comparisons"]:
        ratios = row["right_over_left"]
        values = [f"{ratios[k]:.3f}" if k in ratios else "—"
                  for k in ("input_tokens_per_s", "output_tokens_per_s", "ttft_s", "tpot_s", "e2e_s")]
        lines.append(f"|{row['left']} → {row['right']}|{row['variable']}|" + "|".join(values) + "|")
    if not report["comparisons"]:
        lines.append("|当前没有可配对的工况|—|—|—|—|—|—|")
    lines += ["", "## 双卡调度窗口", "",
              "逐卡统计为中位数，单位 μs。未校时时步耗时取两卡 Stage 较大值。"
              "算子总耗时不能证明关键路径，采集与 R0 输出不同时禁止逐请求归因。", "",
              "|场景|阶段|步数|步 P50 / P95|计算 0 / 1|未重叠通信 0 / 1|空闲 0 / 1|Stage 差|",
              "|---|---|---:|---:|---:|---:|---:|---:|"]
    for name, case in report["cases"].items():
        for phase, group in case["phases"].items():
            ranks = group["rank_medians"]
            values = [f"{ranks['0'][k]:.1f} / {ranks['1'][k]:.1f}" for k in RANK_METRICS[1:]]
            lines.append(f"|{name}|{phase}|{group['steps']}|{group['p50_us']:.1f} / {group['p95_us']:.1f}|"
                         + "|".join(values) + f"|{group['median_stage_gap_us']:.1f}|")
    lines += ["", "## 覆盖与投影形状", "",
              "投影填充占比 = 额外执行行数 / 执行总行数。缺少双卡形状证据显示 —。"
              "投影形状不证明实际回放图档位。", ""]
    for name, case in report["cases"].items():
        proj = case["projection"]
        ratio = f"{proj['fraction']:.2%}" if proj else "—"
        batches = case["scheduled_batches"]
        workload = case["workload"]
        shape = (f"并发上限 {workload['batch']}" if name in matrix.DYNAMIC
                 else f"{workload['batch']} × {workload['input_len']} → {workload['output_len']}")
        detail = f"{shape}，调度批量 {min(batches)}–{max(batches)}，投影填充 {ratio}"
        if "decode" in case["phases"]:
            decode = case["phases"]["decode"]
            detail += f"，Decode KV {decode['kv_range']}，推测 token {decode['spec_tokens']}"
        if name in matrix.DYNAMIC:
            coverage = case["coverage"]
            detail += (f"，峰值在途 {case['baseline']['peak_in_flight']}，混合步 "
                       f"{case['phase_counts'].get('mixed', 0)}，"
                       f"目标批量{'已' if coverage['target_batch_observed'] else '未'}观测到")
        if case["analysis_blocker"]:
            detail += f"。跳过机会发现，{case['analysis_blocker']}"
        lines.append(f"- {name}　{detail}")
    return "\n".join(lines) + "\n"


def write(report):
    root = lab.RUNS / ".matrix" / report["prefix"]
    folder = Path(tempfile.mkdtemp(prefix="report-", dir=root))
    save(folder / "report.json", report)
    (folder / "REPORT.md").write_text(markdown(report))
    return folder


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("prefix")
    args = parser.parse_args(argv)
    print(write(build(args.prefix)) / "REPORT.md")


if __name__ == "__main__":
    main()
