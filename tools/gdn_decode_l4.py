"""Audit TP2 D4 GDN preprocess windows from a completed independent switch confirmation."""

import argparse
import collections
import json
import tempfile
from decimal import Decimal
from pathlib import Path

import alignment
import catalog
import evidence
import lab
import node
from tools import l4_capture

FLAG = evidence.GDN_DECODE
ARMS = ("B0", "B1")
RANKS = ("0", "1")
CONV = "CausalConv1d"
CORE = "RecurrentGatedDeltaRule"
FUSED = "_gdn_decode_preprocess"
GATING = "fused_gdn_gating_kernel"
ORIGINAL = ("Slice",) * 3 + ("ConcatD", GATING, "l2norm_fwd_kernel2", "l2norm_fwd_kernel2")
MARKERS = {CONV, CORE, FUSED, GATING}


def _window(rows: list[dict], arm: str) -> dict:
    conv, recur = rows[0], rows[-1]
    if (
        conv["Model ID"] != recur["Model ID"]
        or conv["Model ID"] in ("", "N/A", "4294967295")
        or conv["Output Shapes"].strip('"') != "32,4096"
        or conv["Output Data Types"] != "DT_BF16"
        or not recur["Input Shapes"].strip('"').startswith("32,8,128;32,8,128;32,16,128;32,16;")
        or not recur["Input Data Types"].startswith("DT_BF16;DT_BF16;DT_BF16;DT_BF16;")
    ):
        raise ValueError("D4 卷积与递归的模型、形状或精度不符")
    types = tuple(row["Type"] for row in rows[1:-1])
    if types not in (ORIGINAL, (FUSED,)):
        raise ValueError(f"{arm} 未知预处理路径或额外转换 {types}")
    hit = types == (FUSED,)
    if hit and arm == "B0":
        raise ValueError("B0 误入融合路径")
    start = Decimal(conv["Start Time(us)"]) + Decimal(conv["Duration(us)"])
    end = Decimal(recur["Start Time(us)"])
    times = [Decimal(row["Start Time(us)"]) for row in rows]
    durations = [evidence.positive(float(row["Duration(us)"])) for row in rows]
    if not all(t.is_finite() for t in times) or times != sorted(set(times)) or end <= start:
        raise ValueError("D4 预处理窗口时间顺序无效")
    return {
        "stream": conv["Stream ID"],
        "first_task": conv["Task ID"],
        "last_task": recur["Task ID"],
        "path": "fused" if hit else "original",
        "kernel_us": sum(durations[1:-1]),
        "window_us": float(end - start),
    }


def parse_step(rows: list[dict], arm: str, layers: int) -> dict:
    """Count every conv-to-recurrent window, preserving explicit fallbacks and gaps in μs."""
    if arm not in ARMS or layers < 1 or len({(r["Device_id"], r["Step Id"]) for r in rows}) != 1:
        raise ValueError("预处理窗口需要单卡单步记录")
    pending = {}
    windows = []
    for row in rows:
        stream, op = row["Stream ID"], row["Type"]
        if op == CONV:
            if stream in pending:
                raise ValueError("卷积与递归边界不成对")
            pending[stream] = [row]
        elif stream in pending:
            pending[stream].append(row)
            if op == CORE:
                windows.append(_window(pending.pop(stream), arm))
        elif op in MARKERS:
            raise ValueError(f"同流窗口外出现 {op}")
    if pending or len(windows) != layers:
        raise ValueError(f"{arm} 预期 {layers} 层，实际完整窗口 {len(windows)}")
    hits = sum(w["path"] == "fused" for w in windows)
    return {
        "expected_layers": layers,
        "hits": hits,
        "fallback": layers - hits if arm == "B1" else 0,
        "kernel_us": sum(w["kernel_us"] for w in windows),
        "fused_us": sum(w["kernel_us"] for w in windows if w["path"] == "fused"),
        "window_us": sum(w["window_us"] for w in windows),
        "windows": windows,
    }


def _rank(path: Path, arm: str, rank: str, anchors: dict, layers: int) -> dict:
    groups = collections.defaultdict(list)
    for row in evidence.table(path):
        if row["Device_id"] != rank:
            raise ValueError("kernel_details 来自其他 rank")
        step = row["Step Id"]
        if step in anchors:
            groups[step].append(row)
        elif step or row["Type"] in MARKERS:
            raise ValueError("存在未锚定的逻辑步或 GDN 边界")
    steps = []
    for i, (step, anchor) in enumerate(anchors.items(), 1):
        item = parse_step(groups[step], arm, layers)
        steps.append(
            dict(
                item,
                step=i,
                source_step=step,
                logical_step=anchor["logical_step"],
                kv_before=anchor["kv_lengths"],
            )
        )
    totals = {
        k: sum(x[k] for x in steps)
        for k in ("hits", "fallback", "kernel_us", "window_us", "fused_us")
    }
    totals["expected"] = len(anchors) * layers
    return {"kernel_details_sha256": evidence.digest(path), "steps": steps, "totals": totals}


def _capture(run: Path, plan: dict, rec: dict, arm: str, settings: dict, reference: dict) -> tuple:
    root = run.parent / ".l4" / run.name
    path = root / arm
    files = lab.read(path / "inputs.json")
    if evidence.evidence_files(path) != {
        **files,
        "inputs.json": evidence.digest(path / "inputs.json"),
    }:
        raise ValueError("D4 采集文件与原始清单不一致")
    q = lab.read(path / "plan.json")
    if (
        q != l4_capture.profile_plan(plan, rec, arm, settings)
        or lab.read(path / "profile.settings.json") != settings
    ):
        raise ValueError("采集与正式复验的开关或绑定不一致")
    evidence.check_launch(path, "profile", q)
    l4_capture.check_graph(run, path)
    l4_capture.check_round(reference, lab.read(path / "profile-rounds.jsonl"), q)
    return _aligned_files(path, q, arm)


def _aligned_files(path: Path, q: dict, arm: str) -> tuple:
    raw = path / "raw"
    anchors = {r: lab.read(raw / f"anchors-{r}.json") for r in RANKS}
    alignment.validate_capture(q, anchors)
    if (
        lab.read(raw / "step_map.json")["ranks"] != anchors
        or anchors["0"] != anchors["1"]
        or any(
            a["spec_tokens"] or a["graph"] != "FULL_AND_PIECEWISE" for a in anchors["0"].values()
        )
    ):
        raise ValueError("D4 需要相同的双卡非推测解码窗口")
    steps = {}
    for rank in RANKS:
        matches = list(
            raw.glob(f"*_tp{rank}_*rank{rank}_*/ASCEND_PROFILER_OUTPUT/step_trace_time.csv")
        )
        if len(matches) != 1:
            raise ValueError(f"{arm} 缺少唯一的 rank {rank} 步表")
        steps[rank] = matches[0]
        if [(x["Device_id"], x["Step"]) for x in evidence.table(matches[0])] != [
            (rank, key) for key in anchors[rank]
        ]:
            raise ValueError("D4 逐步记录与调度锚点不符")
    aligned = alignment.align(raw, steps)
    aligned["mapping_sha256"] = evidence.digest(raw / "step_map.json")
    if (
        aligned != lab.read(path / "alignment.json")
        or aligned["status"] != "anchored"
        or aligned["excluded"]
        or any(aligned["unmatched"].values())
        or aligned["matched_steps"] != q["decode_steps"]
    ):
        raise ValueError("D4 双卡采集对齐失败")
    return anchors, {r: steps[r].with_name("kernel_details.csv") for r in RANKS}


def _formal(run: Path) -> tuple:
    plan, rec, result = l4_capture.bound_result(run)
    engine = plan["engine"]
    config = Path(engine["model"]) / "config.json"
    if (
        not evidence.is_d4_decode(plan)
        or rec["flag"] != FLAG
        or plan["protocol"] != "switch"
        or engine["tensor_parallel_size"] != 2
        or engine["dtype"] != "bfloat16"
        or engine["enable_expert_parallel"]
        or config.parent.name != "Qwen3.5-35B-A3B"
        or evidence.digest(config) != plan["environment"]["model_files"]["config.json"]
    ):
        raise ValueError("仅支持 Qwen3.5-35B-A3B BF16 TP2 D4 独立开关复验")
    layers = lab.read(config)["text_config"]["layer_types"].count("linear_attention")
    arms = lab.read(run / "arms.json")
    expected = {
        "reference": catalog.switches(),
        "B0": catalog.switches(FLAG),
        "B1": catalog.switches(FLAG, True),
    }
    if layers != 30 or arms != expected or plan["baseline"] != arms["reference"]:
        raise ValueError("模型层数、开关组或环境别名与 D4 不符")
    evidence.check_measurement_arms(run, plan, arms, lab.read(run / "manifest.json"))
    return plan, rec, result, layers, arms


def build(run: Path) -> tuple[dict, dict]:
    """Return a draft attestation and independent per-rank receipts. Never change the Hub."""
    plan, rec, result, layers, arms = _formal(run)
    manifest = rec["manifest_sha256"]
    identities, numerical = evidence.gdn_rank_context(run, manifest, FLAG)
    with (run / "R0.jsonl").open() as source:
        reference = json.loads(source.readline())
    root = run.parent / ".l4" / run.name
    inputs = {a: evidence.digest(root / a / "inputs.json") for a in ARMS}
    if inputs != lab.read(root / "captured.json"):
        raise ValueError("双臂采集摘要不匹配")
    captures = {a: _capture(run, plan, rec, a, arms[a], reference) for a in ARMS}
    # Engine processes generate distinct request IDs. Compare the full KV multiset per step.
    off, on = [[sorted(v["kv_lengths"]) for v in captures[a][0]["0"].values()] for a in ARMS]
    if off != on:
        raise ValueError("B0/B1 的逐步 KV 范围不同")
    numerical.update(
        change_numerical_passed=True,
        formal_mismatches=len(result["mismatches"]),
        B0_vs_R0=0,
        B1_vs_R0=0,
        B1_vs_B0=0,
    )
    record = {"manifest_sha256": manifest, "flag": FLAG, "numerical_passed": True, "ranks": {}}
    docs = {}
    for rank in RANKS:
        blocks = {
            a: _rank(paths[rank], a, rank, anchors[rank], layers)
            for a, (anchors, paths) in captures.items()
        }
        b0, b1 = [blocks[a]["totals"] for a in ARMS]
        summary = {
            "shape": [32, 4096],
            "expected": layers * plan["decode_steps"],
            "B0": b0["hits"],
            "B1": b1["hits"],
            "fallback": b1["fallback"],
            "duration_us": b1["fused_us"],
        }
        record["ranks"][rank] = dict(summary, file=f"l4-rank{rank}.json")
        docs[rank] = dict(
            identities[int(rank)],
            numerical=numerical,
            summary=summary,
            capture_inputs_sha256=inputs,
            **blocks,
        )
    return record, docs


def emit(run: Path, record: dict, docs: dict, *, write: bool) -> None:
    """Validate both receipts before writing any file. Preserve previous evidence."""
    with tempfile.TemporaryDirectory() as tmp:
        stage = Path(tmp)
        for rank, row in record["ranks"].items():
            path = stage / row["file"]
            evidence.save(path, docs[rank])
            row["sha256"] = evidence.digest(path)
        evidence.assess_attribution(
            lab.read(run / "result.json"),
            record,
            record["manifest_sha256"],
            FLAG,
            evidence_dir=stage,
            run_dir=run,
        )
        if write:
            evidence.save(stage / "l4.json", record)
            names = [row["file"] for row in record["ranks"].values()] + ["l4.json"]
            for name in names:
                if (run / name).exists() or (run / name).is_symlink():
                    raise FileExistsError(run / name)
            for name in names:
                with (run / name).open("xb") as target:
                    target.write((stage / name).read_bytes())


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=node.sanitize_id)
    parser.add_argument("--write", action="store_true")
    args = parser.parse_args()
    run = lab.RUNS / args.run
    record, docs = build(run)
    emit(run, record, docs, write=args.write)
    print(json.dumps(record, indent=2))


if __name__ == "__main__":
    main()
