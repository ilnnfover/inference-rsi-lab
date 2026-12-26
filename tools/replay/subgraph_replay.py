"""Replay a single aligned Qwen3.5 TP2 step on synthetic tensors, without a model."""
import argparse
import csv
import json
import math
import statistics
import tempfile
import time
from pathlib import Path
from types import SimpleNamespace

import lab
from tools.replay import operator_replay

WORKER = Path(__file__).with_name("subgraph_replay_worker.py")
OPS = ("gdn", "moe_router", "rmsnorm", "rope", "attention")
FIA = "FusedInferAttentionScore"
ROPE = "split_qkv_rmsnorm_mrope_kernel"
BF = "DT_BF16"


def trace(path, rank, step, kernels):
    result = {}
    with path.open(encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            name = row["Type"]
            if row["Step Id"] != step or name not in kernels:
                continue
            if row["Device_id"] != rank:
                raise ValueError("算子所在设备与采集 rank 不一致")
            signature = {k: row[k].strip('"') for k in (
                "Input Shapes", "Input Data Types", "Input Formats", "Output Shapes", "Output Data Types")}
            signature["stride"] = row.get("Input Strides") or None
            item = result.setdefault(name, dict(signature=signature, calls=0))
            if item["signature"] != signature:
                raise ValueError(f"同一步 {name} 存在多种布局，无法选定回放形状")
            item["calls"] += 1
    if result.keys() != kernels.keys() or any(result[k]["calls"] != n for k, n in kernels.items()):
        raise ValueError("目标算子缺失或调用次数不完整")
    return result


def shape(text):
    return [int(v) for v in text.split(",")] if text else []


def workload(op, anchor, sizes, records):
    decode = anchor["phase"] == "decode"
    name = {"gdn": "RecurrentGatedDeltaRule" if decode else "ChunkGatedDeltaRule",
            "moe_router": "MoeGatingTopK", "rmsnorm": "AddRmsNormBias",
            "rope": FIA, "attention": FIA}[op]
    sig = records[name]["signature"]
    shapes = [shape(s) for s in sig["Input Shapes"].split(";")]
    types = sig["Input Data Types"].split(";")
    n = shapes[0][0]
    actual = anchor["tokens"]
    if not 0 < actual <= n <= 8192 or (n != actual and n != min((s for s in sizes if s >= actual), default=None)):
        raise ValueError("回放行数与调度或图档位不符")
    lengths = [1] * anchor["batch"] if decode else [x[1] for x in anchor["prefill_chunks"]]
    kv = anchor["kv_lengths"]
    if (sum(lengths) != actual or len(kv) != len(lengths) or anchor["spec_tokens"]
            or any(not 0 <= a < a + b <= 8192 for a, b in zip(kv, lengths, strict=True))):
        raise ValueError("仅支持无推测 token 的有效固定负载")
    case = dict(op=op, phase=anchor["phase"], rows=n, lengths=lengths, kv_lengths=kv, kernel=name)
    if op == "gdn":
        state = shapes[4][0]
        expected = [[n, 8, 128]] * 2 + [[n, 16, 128], [n, 16], [state, 16, 128, 128]]
        expected += [[n + 1], [n], [n, 16]] if decode else [[len(lengths)], [n, 16]]
        dtypes = [BF] * 4 + (["FLOAT", "INT32", "INT32", "FLOAT"] if decode else [BF, "INT32", "FLOAT"])
        if (decode and not n <= state <= 4096) or (not decode and state != len(lengths)) or n != actual:
            raise ValueError("GDN 需要完整的未填充序列与状态")
        case.update(state_rows=state)
        formats = ["NCL"] * 3 + ["ND", "NCHW"] + ["ND"] * (len(expected) - 5)
        output = f"{n},16,128;{state},16,128,128"
        output_types = BF + ";" + dtypes[4]
    elif op == "moe_router":
        expected, dtypes = [[n, 256], []], ["FLOAT", "DT_UNDEFINED"]
        formats = ["ND", "NULL"]
        output, output_types = f"{n},8;{n},8;{n},256", "FLOAT;INT32;FLOAT"
    elif op == "rmsnorm":
        expected, dtypes = [[n, 2048], [n, 2048], [2048], []], [BF] * 3 + ["DT_UNDEFINED"]
        formats = ["ND", "ND", "ND", "NULL"]
        output, output_types = f"{n},2048;{n},1;{n},2048", "DT_BF16;FLOAT;DT_BF16"
    else:
        expected, dtypes = [[n, 8, 256]], [BF] * 3
        formats = ["ND"] * 3
        output, output_types = f"{n},8,256;", "DT_BF16;FLOAT"
        if op == "rope":
            case.update(kernel=ROPE, component="query_partial_rotary", width=64, shape_source=FIA)
        else:
            if n != actual or shapes[1] != shapes[2]:
                raise ValueError("Attention 不支持填充或 K/V 不同形")
            if shapes[1] == [n, 1, 256] and not any(kv):
                case.update(paged=False)
            elif (len(shapes) > 14 and len(shapes[1]) == 3 and shapes[1][1:] == [128, 256]
                  and shapes[14] == [len(kv), 64]):
                blocks = sum(math.ceil((a + b) / 128) for a, b in zip(kv, lengths, strict=True))
                if blocks > shapes[1][0]:
                    raise ValueError("KV 块数不足")
                case.update(paged=True, compact_blocks=blocks)
            else:
                raise ValueError("不支持的 Attention KV 布局")
    if (shapes[:len(expected)] != expected or types[:len(dtypes)] != dtypes
            or sig["Input Formats"].split(";")[:len(formats)] != formats
            or sig["Output Shapes"] != output or sig["Output Data Types"] != output_types):
        raise ValueError(f"{name} 形状、格式或 dtype 不匹配")
    return case


def extract(profile, ops, step):
    files, paths, plan, graph, steps, pairs = operator_replay.profile_inputs(profile)
    engine, env = plan["engine"], plan["environment"]
    if (plan.get("mode") != "live" or plan["phase"] not in ("prefill", "decode")
            or engine["tensor_parallel_size"] != 2 or engine["dtype"] != "bfloat16"
            or engine["model"] != lab.engine_config()["model"]
            or plan["baseline"] != lab.catalog.switches(registry=lab.catalog.offline_registry(env))
            or not 1 <= step <= len(pairs) or any(len(s) != len(pairs) for s in steps.values())):
        raise ValueError("需要匹配的 Qwen3.5 BF16 TP2 基线和有效逻辑步")
    pair = pairs[step - 1]
    anchor = pair["ranks"]["0"]["anchor"]
    gdn = "RecurrentGatedDeltaRule" if plan["phase"] == "decode" else "ChunkGatedDeltaRule"
    targets = {"gdn": {gdn: 30}, "rmsnorm": {"AddRmsNormBias": 80}, "moe_router": {"MoeGatingTopK": 40},
               "rope": {ROPE: 10, FIA: 10}, "attention": {FIA: 10}}
    kernels = {key: count for op in ops for key, count in targets[op].items()}
    left, right = (trace(profile / paths[r], r, pair["ranks"][r]["step"], kernels) for r in ("0", "1"))
    if left != right:
        raise ValueError("双卡算子形状、dtype 或调用次数不一致")
    cases = [workload(op, anchor, graph["cudagraph_capture_sizes"], left) for op in ops]
    lab.validate_files(profile, files)
    return dict(profile=profile.name, sources=files, logical_step=pair["logical_step"], step=step,
                kernels=left, cases=cases, baseline=plan["baseline"], commit=env["commit"],
                native={k: v for k, v in env.get("runtime", {}).get("extensions", {}).items() if k.endswith(".so")},
                host_commit=env["host_commit"], model_config_sha256=env["model_files"]["config.json"])


def summarize(plan, reports):
    if [r["rank"] for r in reports] != [0, 1]:
        raise ValueError("缺少双卡回放结果")
    methods = ["reference", "candidate"] if plan["candidate_sha256"] else ["reference"]
    rows = []
    for case, a, b in zip(plan["cases"], *(r["results"] for r in reports), strict=True):
        if any(x["op"] != case["op"] or x["validated"] is not True for x in (a, b)):
            raise ValueError("算子数值验证不完整")
        row = dict(op=case["op"])
        for key in methods:
            samples = [x[key] for x in (a, b)]
            if any(len(s) != plan["rounds"] or any(not math.isfinite(t) or t <= 0 for t in s) for s in samples):
                raise ValueError("回放计时不完整")
            row[key + "_us"] = max(map(statistics.median, samples))
        if len(methods) == 2:
            row["speedup"] = row["reference_us"] / row["candidate_us"]
        rows.append(row)
    return dict(scope="synthetic_subgraph", acceptance_passed=None, results=rows)


def script_digests():
    return {p.name: lab.digest(p) for p in (WORKER, Path(__file__), Path(operator_replay.__file__))}


def replay_plan(profile, ops, step, *, devices, candidate_sha256, seed=42, rounds=8, warmups=3):
    return dict(extract(profile, ops, step), scope="synthetic_subgraph", acceptance_passed=None,
                devices=devices, input="synthetic_contiguous", seed=seed, rounds=rounds, warmups=warmups,
                candidate_sha256=candidate_sha256, scripts=script_digests())


def execute(profile, plan, candidate, *, timeout_s=240.0, emit=True):
    ids = lab._parse_tp2_devices(plan["devices"])
    root = lab.RUNS / ".operator-replay"
    root.mkdir(parents=True, exist_ok=True)
    folder = Path(tempfile.mkdtemp(prefix="subgraph-", dir=root)).resolve()
    if emit:
        print(folder, flush=True)
    owner = dict(lab.node.identity(lab.NODE_CFG), scope="experiment", stage="subgraph_replay", run=folder.name)
    with lab.record_failure(folder, "subgraph_replay"):
        lab.save(folder / "replay.json", plan)
        frozen = {"replay.json": lab.digest(folder / "replay.json")}
        if candidate:
            (folder / "candidate.py").write_bytes(candidate.read_bytes())
            frozen["candidate.py"] = plan["candidate_sha256"]

        def check():
            lab.validate_files(folder, frozen)
            lab.validate_files(profile, plan["sources"])
            lab.validate_files(Path(__file__).parent, plan["scripts"])
            lab.validate_files(Path(lab.engine_config()["model"]), {"config.json": plan["model_config_sha256"]})
            if not any(k.startswith("vllm_ascend_C.") for k in plan["native"]):
                raise ValueError("缺少采集时的原生扩展摘要")
            lab.validate_files(lab.ENGINE / "vllm_ascend", plan["native"])
            for source, key in ((lab.ENGINE, "commit"), (lab.HOST, "host_commit")):
                if (lab.git(source, "rev-parse", "HEAD").decode().strip() != plan[key]
                        or lab.git(source, "status", "--porcelain").strip()):
                    raise ValueError("回放需要采集时的干净引擎和宿主提交")

        with lab.node.acquire_devices(ids, owner, lab.NODE_CFG["locks_dir"]):
            start = time.monotonic()
            try:
                check()
                try:
                    operator_replay.launch(folder, SimpleNamespace(plan=plan, engine=lab.ENGINE),
                                           worker=WORKER, timeout_s=timeout_s)
                except RuntimeError as exc:
                    if any(folder.glob("rank-*.numerical")):
                        raise ValueError("回放数值检查失败，检查 rank-*.log") from exc
                    raise
                check()
            finally:
                elapsed = time.monotonic() - start
                lab.save(folder / "cost.json", dict(locked_s=elapsed, card_minutes=elapsed / 30))
        result = summarize(plan, [lab.read(folder / f"rank-{r}.json") for r in (0, 1)])
        lab.save(folder / "result.json", result)
        lab.save(folder / "manifest.json", lab.evidence_files(folder))
        if emit:
            print(json.dumps(result))
        return {"folder": str(folder), "result": result}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("profile", type=Path)
    parser.add_argument("--op", nargs="+", choices=OPS, default=list(OPS))
    parser.add_argument("--step", type=int, default=1, help="从 1 起的对齐步序号")
    parser.add_argument("--devices", default="0,1")
    parser.add_argument("--candidate", type=Path, help="可信本地 Python 文件，提供 run(case, inputs)")
    parser.add_argument("--execute", action="store_true", help="双卡执行，默认只提取并打印")
    args = parser.parse_args(argv)
    if len(set(args.op)) != len(args.op):
        parser.error("回放算子重复")
    profile = args.profile.resolve()
    plan = replay_plan(profile, args.op, args.step, devices=args.devices,
                       candidate_sha256=lab.digest(args.candidate) if args.candidate else None)
    if args.execute:
        execute(profile, plan, args.candidate)
    else:
        print(json.dumps(plan, ensure_ascii=False))


if __name__ == "__main__":
    main()
