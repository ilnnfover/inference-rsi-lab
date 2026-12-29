"""Audit the first-chunk Qwen3.5 GDN TP2 kernel chains for the documented CANN 9.1 fixture."""

import argparse
import ast
import hashlib
import itertools
import json
from collections import Counter, defaultdict
from decimal import Decimal as D
from pathlib import Path

import lab
import worker
from rsi_lab.core import alignment, catalog, evidence, node
from rsi_lab.core.evidence import digest, table
from tools.matrix import l4_capture

F = "VLLM_HUST_GDN_PREFILL_FUSED"
FLAGS = {"VLLM_HUST_GDN_PREFILL_FUSED", "qwen35_gdn_prefill_fused"}
ARMS = ("B0", "B1")
RANKS = ("0", "1")
PRE = "_gdn_prefill_preprocess_kernel"
WRITE = "_scatter_cast_ssm_persistent"
NORM = "_strided_z_rmsnorm_gated_kernel"
GATHER = "_gather_clear_cast_ssm_persistent"
EXCLUSIVE = (PRE, WRITE, NORM)
CORE = "ChunkGatedDeltaRule"
FULL = "FusedInferAttentionScore"
OLD = (
    "fused_gdn_gating_kernel",
    "_clear_ssm_states_kernel",
    "l2norm_fwd_kernel2",
    "IndexPutV2",
    "_layer_norm_fwd_1pass_kernel_npu",
)
STATE = "8,16,128,128"
CACHE = "1155,16,128,128"
OUT = "8192,16,128"
BF = "DT_BF16"
ZNAME = "aclnnInplaceZero_ZerosLikeAiCore_ZerosLike"
read = lab.read


def _require(condition: bool, message: str = "GDN Prefill L4 一致性校验失败") -> None:
    if not condition:
        raise ValueError(message)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def array_hash(items):
    return sha(json.dumps(items).encode())


def tokens(row, n):
    _require(row["round"] == n and row["batch"] == len(row["requests"]) == 32, 'row["round"] == n and row["batch"] == len(row["requests"]) == 32')
    out = [req["tokens"] for req in row["requests"]]
    _require(all(len(t) == 1 and type(t[0]) is int for t in out), 'all(len(t) == 1 and type(t[0]) is int for t in out)')
    return out


def _formal_inputs(run):
    p, rec, result = l4_capture.bound_measurement(run)
    arms = read(run / "arms.json")
    _require(rec["acceptance_passed"] is result["acceptance_passed"] is None, 'rec["acceptance_passed"] is result["acceptance_passed"] is None')
    _require(rec["requests"] == result["requests"] == 896 and not result["mismatches"] and p["blocks"] == 2, 'rec["requests"] == result["requests"] == 896 and not result["mismatches"] and p["blocks...')
    change = rec if "combination" in p else read(run / "change.json")
    if change["numerical_passed"] is not True or rec["flag"] not in FLAGS or change["flag"] != rec["flag"]:
        raise ValueError("缺少本轮 GDN 首块开关或数值检查")
    _require(p["phase"] == "prefill" and p["order"] == evidence.schedule(2, p.get("protocol", "legacy")), 'p["phase"] == "prefill" and p["order"] == evidence.schedule(2, p.get("protocol", "legac...')
    _require((p["batch"], p["input_len"], p["output_len"], p["rounds"], p["blocks"]) == (32, 1024, 1, 7, 2), '(p["batch"], p["input_len"], p["output_len"], p["rounds"], p["blocks"]) == (32, 1024, 1...')
    return p, arms, rec, result, change["numerical_passed"]


def original(run):
    p, arms, rec, result, numerical_passed = _formal_inputs(run)
    eng, env = p["engine"], p["environment"]
    _require(eng["dtype"] == "bfloat16" and eng["tensor_parallel_size"] == 2, 'eng["dtype"] == "bfloat16" and eng["tensor_parallel_size"] == 2')
    _require(not eng["enable_prefix_caching"] and eng["max_num_batched_tokens"] == 8192, 'not eng["enable_prefix_caching"] and eng["max_num_batched_tokens"] == 8192')
    devices = lab._parse_tp2_devices(p["devices"])
    mapping = env["runtime"]["logical_to_physical"]
    _require(len({mapping[d] for d in devices}) == 2, 'len({mapping[d] for d in devices}) == 2')
    patch = (run / "candidate.patch").read_bytes()
    if not patch and "combination" not in p:
        _require(p.get("protocol") == "switch" and rec["flag"] == F
                 and read(run / "change.json")["action"] == "reuse"
                 and rec["patch_sha256"] == sha(patch)
                 and rec["base_commit"] == env["commit"] == catalog.read("baseline")["development"],
                 "空补丁必须绑定当前基线的独立 A3 开关复验")
    else:
        for k in (*EXCLUSIVE, GATHER):
            _require(f"+def {k}(".encode() in patch, 'f"+def {k}(".encode() in patch')
    config = Path(eng["model"]) / "config.json"
    _require(digest(config) == env["model_files"]["config.json"], 'digest(config) == env["model_files"]["config.json"]')
    cfg = read(config)["text_config"]
    layers = cfg["layer_types"]
    _require(len(layers) == cfg["num_hidden_layers"] == 40, 'len(layers) == cfg["num_hidden_layers"] == 40')
    _require(layers.count("linear_attention") == 30 and layers.count("full_attention") == 10, 'layers.count("linear_attention") == 30 and layers.count("full_attention") == 10')
    _require(cfg["linear_num_key_heads"] == 16 and cfg["linear_num_value_heads"] == 32, 'cfg["linear_num_key_heads"] == 16 and cfg["linear_num_value_heads"] == 32')
    _require(cfg["linear_key_head_dim"] == cfg["linear_value_head_dim"] == 128, 'cfg["linear_key_head_dim"] == cfg["linear_value_head_dim"] == 128')
    flag = rec["flag"]
    _require(all(v is False for v in arms["reference"]["additional_config"].values()), 'all(v is False for v in arms["reference"]["additional_config"].values())')
    if flag.startswith("VLLM_HUST_"):
        for arm in ARMS:
            _require(arms[arm]["additional_config"] == arms["reference"]["additional_config"], 'arms[arm]["additional_config"] == arms["reference"]["additional_config"]')
            _require(arms[arm]["env"] == {**arms["reference"]["env"], flag: "1" if arm == "B1" else "0"}, 'arms[arm]["env"] == {**arms["reference"]["env"], flag: "1" if arm == "B1" else "0"}')
        _require(not any(int(v) for k, v in arms["B1"]["env"].items() if k != flag), 'not any(int(v) for k, v in arms["B1"]["env"].items() if k != flag)')
    else:
        for arm in ARMS:
            _require(arms[arm]["env"] == arms["reference"]["env"], 'arms[arm]["env"] == arms["reference"]["env"]')
            _require(arms[arm]["additional_config"] == {**arms["reference"]["additional_config"], flag: arm == "B1"}, 'arms[arm]["additional_config"] == {**arms["reference"]["additional_config"], flag: arm == ...')
        _require(not any(int(v) for v in arms["B1"]["env"].values()), 'not any(int(v) for v in arms["B1"]["env"].values())')
    prompts = [array_hash(worker.prompts(p, i)) for i in range(p["rounds"])]
    ref = None
    for label in p["order"]:
        data = [json.loads(x) for x in (run / f"{label}.jsonl").read_text().splitlines()]
        _require([x["prompt_sha256"] for x in data] == prompts, '[x["prompt_sha256"] for x in data] == prompts')
        outputs = [tokens(x, i) for i, x in enumerate(data)]
        if label == "R0":
            ref = outputs
        _require(outputs == ref, label)
    return p, arms, rec, result, layers, prompts[0], ref[0], numerical_passed


def capture(root, arm, p, settings, rec, prompt, reference):
    d = root / arm
    raw = d / "raw"
    files = read(d / "inputs.json")
    evidence.validate_files(d, files)
    _require({f.relative_to(d).as_posix() for f in d.rglob("*") if f.is_file()} == set(files) | {"inputs.json"}, '{f.relative_to(d).as_posix() for f in d.rglob("*") if f.is_file()} == set(files) | {"in...')
    q = read(d / "plan.json")
    _require(q == l4_capture.profile_plan(p, rec, arm, settings), 'q == l4_capture.profile_plan(p, rec, arm, settings)')
    evidence.check_launch(d, "profile", q)
    _require(q["environment"]["commit"] == rec["base_commit"], 'q["environment"]["commit"] == rec["base_commit"]')
    _require(read(d / "profile.settings.json") == settings, 'read(d / "profile.settings.json") == settings')
    configs = [
        ast.literal_eval(x.removeprefix("additional_config "))
        for x in (d / "profile.log").read_text().splitlines()
        if x.startswith("additional_config ")
    ]
    _require(configs == [dict(settings["additional_config"], ascend_compilation_config={"enable_npugraph_ex": False})], 'configs == [dict(settings["additional_config"], ascend_compilation_config={"enable_npug...')
    row = read(d / "profile-rounds.jsonl")
    _require(row["prompt_sha256"] == prompt and tokens(row, 0) == reference, 'row["prompt_sha256"] == prompt and tokens(row, 0) == reference')
    _require(read(d / "crosscheck.json") == {"prompt_sha256": prompt, "requests": 32, "vs_R0": [], "steps": [4, 4]}, 'read(d / "crosscheck.json") == {"prompt_sha256": prompt, "requests": 32, "vs_R0": [], "...')
    anchors = {r: read(raw / f"anchors-{r}.json") for r in RANKS}
    alignment.validate_capture(q, anchors)
    _require(anchors["0"] == anchors["1"] and read(raw / "step_map.json")["ranks"] == anchors, 'anchors["0"] == anchors["1"] and read(raw / "step_map.json")["ranks"] == anchors')
    _require(list(anchors["0"]) == ["1", "2", "3", "4"], 'list(anchors["0"]) == ["1", "2", "3", "4"]')
    _require(len({a["cohort_hash"] for a in anchors["0"].values()}) == 4, 'len({a["cohort_hash"] for a in anchors["0"].values()}) == 4')
    for a in anchors["0"].values():
        _require(a["logical_step"] == a["request_hash"] and a["phase"] == "prefill", 'a["logical_step"] == a["request_hash"] and a["phase"] == "prefill"')
        _require(a["batch"] == 8 and a["prompt_lengths"] == [1024] * 8 and a["tokens"] == 8192, 'a["batch"] == 8 and a["prompt_lengths"] == [1024] * 8 and a["tokens"] == 8192')
        _require(a["kv_lengths"] == [0] * 8 and a["spec_tokens"] == 0 and a["graph"] == "FULL_AND_PIECEWISE", 'a["kv_lengths"] == [0] * 8 and a["spec_tokens"] == 0 and a["graph"] == "FULL_AND_PIECEW...')
    steps = {}
    for rank in RANKS:
        logical = p["devices"].split(",")[int(rank)]
        (f,) = raw.glob(f"*_tp{rank}_*rank{rank}_*/ASCEND_PROFILER_OUTPUT/step_trace_time.csv")
        steps[rank] = f
        _require([(x["Device_id"], x["Step"]) for x in table(f)] == [(logical, k) for k in anchors[rank]], '[(x["Device_id"], x["Step"]) for x in table(f)] == [(logical, k) for k in anchors[rank]]')
        _require(read(raw / f"skipped-{rank}.json") == {"empty": 1}, 'read(raw / f"skipped-{rank}.json") == {"empty": 1}')
        info = read(f.parents[1] / f"profiler_info_{rank}.json")
        _require(info["rank_id"] == int(rank) and info["cann_version"] == "9.1.0", 'info["rank_id"] == int(rank) and info["cann_version"] == "9.1.0"')
    aligned = alignment.align(raw, steps)
    # evidence.analyze adds this digest after alignment.align returns.
    aligned["mapping_sha256"] = digest(raw / "step_map.json")
    _require(aligned == read(d / "alignment.json") and aligned["status"] == "anchored", 'aligned == read(d / "alignment.json") and aligned["status"] == "anchored"')
    _require(read(d / "profile.json")["alignment"] == {k: v for k, v in aligned.items() if k != "pairs"}, 'read(d / "profile.json")["alignment"] == {k: v for k, v in aligned.items() if k != "pai...')
    _require(aligned["matched_steps"] == 4 and not aligned["excluded"] and not any(aligned["unmatched"].values()), 'aligned["matched_steps"] == 4 and not aligned["excluded"] and not any(aligned["unmatche...')
    _require(aligned["clock_aligned"] is False, 'aligned["clock_aligned"] is False')
    print(arm, "input files", len(files), "anchored", len(aligned["pairs"]), "R0 differences 0/32")
    return anchors, steps, tokens(row, 0)


def shape(x, side="Input"):
    return x[side + " Shapes"].strip('"')


def tensor(x, ins, outs, itype, otype):
    _require((
        (shape(x), shape(x, "Output"), x["Input Data Types"], x["Output Data Types"]) == (
            ins,
            outs,
            itype,
            otype,
        )
    ), x)


def crosscheck(directory, rank, rows, logical):
    # Use the device task, never CPU launch counts or the name alone.
    trace = json.loads((directory / "trace_view.json").read_bytes(), parse_float=D)
    markers = [x for x in trace if x["name"].startswith("ProfilerStep#")]
    _require([x["name"] for x in markers] == [f"ProfilerStep#{k}" for k in range(1, 5)], '[x["name"] for x in markers] == [f"ProfilerStep#{k}" for k in range(1, 5)]')
    _require(all(f"_rank{rank}_{e['pid']}_" in directory.parent.name for e in markers), 'all(f"_rank{rank}_{e[\'pid\']}_" in directory.parent.name for e in markers)')
    events, tasks = {}, {}
    cores = {"AI_VECTOR_CORE", "AI_CORE", "MIX_AIC", "MIX_AIV"}
    for i, e in enumerate(trace):
        args = e.get("args", {})
        if e.get("ph") == "X" and args.get("Task Type") in cores:
            key = (str(args["Physic Stream Id"]), str(args["Task Id"]), D(e["ts"]))
            _require(key not in events, 'key not in events')
            events[key] = (i, e)
    for i, t in enumerate(table(directory / "task_time.csv"), 2):
        if t["kernel_type"] in cores:
            k = (t["stream_id"], t["task_id"], D(t["task_start(us)"]))
            _require(k not in tasks and t["Device_id"] == logical, 'k not in tasks and t["Device_id"] == logical')
            tasks[k] = (i, t)
    counts, total = Counter(), defaultdict(D)
    max_delta = D(0)
    for j, x in enumerate(rows, 2):
        x["line"] = j
        _require(x["Device_id"] == logical, 'x["Device_id"] == logical')
        if x["Accelerator Core"] == "COMMUNICATION":
            continue
        k = (x["Stream ID"], x["Task ID"], D(x["Start Time(us)"]))
        ti, t = tasks.pop(k)
        ei, e = events.pop(k)
        duration = D(x["Duration(us)"])
        _require(e["name"] == x["Name"] and e["args"]["Task Type"] == x["Accelerator Core"] == t["kernel_type"], 'e["name"] == x["Name"] and e["args"]["Task Type"] == x["Accelerator Core"] == t["kernel...')
        _require(duration > 0 and abs(duration - e["dur"]) <= D("0.0005"), 'duration > 0 and abs(duration - e["dur"]) <= D("0.0005")')
        _require(D(0) <= duration - D(t["task_time(us)"]) <= D("0.001"), 'D(0) <= duration - D(t["task_time(us)"]) <= D("0.001")')
        max_delta = max(max_delta, abs(duration - e["dur"]))
        op = x["Type"]
        if op in (*EXCLUSIVE, GATHER):
            _require((
                op == x["Name"] == t["kernel_name"]
                    and x["Block Num"] == "48"
                    and x["Accelerator Core"] == "AI_VECTOR_CORE"
            ), 'op == x["Name"] == t["kernel_name"] and x["Block Num"] == "48" and x["Accelerator Core"...')
        x.update(trace_index=ei, task_line=ti, raw_us=str(e["dur"]))
        counts[op] += 1
        total[op] += e["dur"]
    _require(not events and not tasks, 'not events and not tasks')
    stats = table(directory / "op_statistic.csv")
    _require(counts == {x["OP Type"]: int(x["Count"]) for x in stats}, 'counts == {x["OP Type"]: int(x["Count"]) for x in stats}')
    for x in stats:
        _require(x["Device_id"] == logical, 'x["Device_id"] == logical')
        _require(abs(total[x["OP Type"]] - D(x["Total Time(us)"])) <= D("0.0005"), x)
    ops = Counter(x["Name"] for x in table(directory / "operator_details.csv"))
    _require(ops["vllm::qwen_gdn_attention_core"] == ops["npu::npu_chunk_gated_delta_rule"] == counts[CORE], 'ops["vllm::qwen_gdn_attention_core"] == ops["npu::npu_chunk_gated_delta_rule"] == count...')
    for name in (PRE, WRITE, GATHER, OLD[0], OLD[1]):
        _require(ops[name] == counts[name], 'ops[name] == counts[name]')
    return {
        "device_events": counts.total(),
        "max_kernel_trace_delta_us": str(max_delta),
        "trace_steps": [m["name"] for m in markers],
        "profiler_pid": markers[0]["pid"],
        "op_statistic_counts_match": True,
        "core_cpu_calls": ops["vllm::qwen_gdn_attention_core"],
    }


# Ordered device kernels between the QKVZ in-projection and output projection.
PREFIX = ["MatMulV3", "MatMulV2", "Slice", "Slice", "ZerosLike", "Slice", "Transpose", "CausalConv1d"]
BASE = PREFIX + [
    "Slice",
    "Slice",
    "Slice",
    "ConcatD",
    OLD[0],
    "IndexCheck",
    "Index",
    OLD[1],
    OLD[2],
    OLD[2],
    "Cast",
    "Sub",
    "TensorMove",
    CORE,
    "Cast",
    "Cast",
    "IndexCheck",
    OLD[3],
    "TensorMove",
    "Slice",
    "TensorMove",
    "TensorMove",
    OLD[4],
    "MatMulV3",
]
FIRST = PREFIX + [PRE, "ZerosLike", "TensorMove", CORE, WRITE, "TensorMove", NORM, "MatMulV3"]


def check_output_norm(row, *, combination):
    if combination:
        # The current TP2 capture exposes core_attn_out, mixed_qkvz and the RMS weight.
        tensor(row, f"{OUT};8192,6144;128", "8192,2048", ";".join([BF] * 3), BF)
    else:
        # The original independent fixture only has neighboring copy/projection shapes.
        tensor(row, "N/A", "N/A", "N/A", "N/A")


def classify(rows, i, *, combination=False):
    matches = []
    for label, pattern in (("original", BASE), ("first_chunk", FIRST)):
        start = i - pattern.index(CORE)
        w = rows[start : start + len(pattern)]
        if start >= 0 and [x["Type"] for x in w] == pattern:
            matches.append((label, w))
    _require(len(matches) == 1, ("unexpected or incomplete kernel chain", rows[i]["line"]))
    label, w = matches[0]
    _require(all(x["Step Id"] == rows[i]["Step Id"] for x in w), 'all(x["Step Id"] == rows[i]["Step Id"] for x in w)')
    _require(all(x["Name"] == x["Type"] for x in w if x["Type"] in (*EXCLUSIVE, *OLD[:3], OLD[-1])), 'all(x["Name"] == x["Type"] for x in w if x["Type"] in (*EXCLUSIVE, *OLD[:3], OLD[-1]))')
    _require(all(x["Name"] == ZNAME for x in w if x["Type"] == "ZerosLike"), 'all(x["Name"] == ZNAME for x in w if x["Type"] == "ZerosLike")')
    _require(rows[i]["Name"] == "aclnnChunkGatedDeltaRule_ChunkGatedDeltaRule_ChunkGatedDeltaRule", 'rows[i]["Name"] == "aclnnChunkGatedDeltaRule_ChunkGatedDeltaRule_ChunkGatedDeltaRule"')
    tensor(w[0], "8192,2048;6144,2048", "8192,6144", BF + ";" + BF, BF)
    tensor(w[1], "8192,2048;32,2048", "8192,32", BF + ";" + BF, BF)
    for x in w[2:4]:
        tensor(x, "8192,32;2;2", "8192,16", BF + ";INT64;INT64", BF)
    tensor(w[4], OUT, OUT, BF, BF)
    tensor(w[5], "8192,6144;2;2", "8192,4096", BF + ";INT64;INT64", BF)
    _require(shape(w[7], "Output") == "8192,4096" and w[7]["Output Data Types"] == BF, 'shape(w[7], "Output") == "8192,4096" and w[7]["Output Data Types"] == BF')
    tensor(
        rows[i],
        f"8192,8,128;8192,8,128;{OUT};8192,16;{STATE};8;8192,16",
        f"{OUT};{STATE}",
        ";".join([BF] * 5 + ["INT32", "FLOAT"]),
        BF + ";" + BF,
    )
    tensor(rows[i - 1], STATE, STATE, BF, BF)
    tensor(w[-1], "8192,2048;2048,2048", "8192,2048", BF + ";" + BF, BF)
    if label == "first_chunk":
        tensor(w[8], "8192,4096;8192,16;8192,16;16;16", "N/A", f"{BF};{BF};{BF};FLOAT;{BF}", "N/A")
        tensor(w[9], STATE, STATE, BF, BF)
        tensor(w[12], STATE + ";8", CACHE, BF + ";INT32", "FLOAT")
        tensor(w[13], OUT, OUT, BF, BF)
        check_output_norm(w[14], combination=combination)
    else:
        tensor(w[14], CACHE + ";1;4;8", STATE, "FLOAT;INT64;INT64;INT32", "FLOAT")
        tensor(w[15], "8", STATE, "BOOL", "FLOAT")
        tensor(w[18], STATE, STATE, "FLOAT", BF)
        tensor(w[19], "8;8", "8", "INT32;INT32", "INT32")
        tensor(w[22], STATE, STATE, BF, "FLOAT")
        tensor(w[25], CACHE + ";" + STATE + ";1;1;8", CACHE, "FLOAT;FLOAT;INT64;INT64;INT32", "FLOAT")
        tensor(w[26], OUT, OUT, BF, BF)
    return label, w


def detail(x):
    return {
        "csv_line": x["line"],
        "task_csv_line": x["task_line"],
        "trace_index": x["trace_index"],
        "stream": x["Stream ID"],
        "task": x["Task ID"],
        "start_us": x["Start Time(us)"].strip(),
        "duration_us": x["Duration(us)"],
        "trace_duration_us": x["raw_us"],
    }


def signature(w):
    return [
        {
            "name": x["Name"],
            "op": x["Type"],
            "inputs": shape(x),
            "outputs": shape(x, "Output"),
            "in_types": x["Input Data Types"],
            "out_types": x["Output Data Types"],
        }
        for x in w
    ]


def rank_arm(root, arm, rank, anchors, step_path, layers, *, combination):
    base = step_path.parent
    d = root / arm
    source_paths = [
        d / n
        for n in (
            "inputs.json",
            "plan.json",
            "alignment.json",
            "profile.json",
            "profile.settings.json",
            "profile.command.json",
            "profile.log",
            "profile-rounds.jsonl",
            "crosscheck.json",
            "raw/step_map.json",
            f"raw/anchors-{rank}.json",
            f"raw/skipped-{rank}.json",
        )
    ]
    source_paths += [base.parent / f"profiler_info_{rank}.json"]
    source_paths += [
        base / n
        for n in (
            "step_trace_time.csv",
            "kernel_details.csv",
            "op_statistic.csv",
            "operator_details.csv",
            "task_time.csv",
            "trace_view.json",
        )
    ]
    rows = table(base / "kernel_details.csv")
    logical = read(d / "plan.json")["devices"].split(",")[int(rank)]
    checks = crosscheck(base, rank, rows, logical)
    _require(all(D(x["Start Time(us)"]) <= D(y["Start Time(us)"]) for x, y in itertools.pairwise(rows)), 'all(D(x["Start Time(us)"]) <= D(y["Start Time(us)"]) for x, y in itertools.pairwise(rows))')
    _require({x["Step Id"] for x in rows} == set(anchors) | {""}, '{x["Step Id"] for x in rows} == set(anchors) | {""}')
    nonstep = Counter((x["Type"], shape(x)) for x in rows if not x["Step Id"])
    _require(nonstep == {("Cast", "8"): 8, ("Cast", "8,248320"): 4, ("ArgMaxV2", "8,248320;"): 4}, 'nonstep == {("Cast", "8"): 8, ("Cast", "8,248320"): 4, ("ArgMaxV2", "8,248320;"): 4}')
    block = {
        "sources": {str(p.relative_to(root)): digest(p) for p in source_paths},
        "checks": checks,
        "kernel_csv_rows": len(rows),
        "excluded_unanchored": [[*key, n] for key, n in nonstep.items()],
        "signatures": {},
        "steps": [],
    }
    used = set()
    expected = layers.count("linear_attention")
    for step, anchor in anchors.items():
        subset = [x for x in rows if x["Step Id"] == step]
        boundary = [(i, x) for i, x in enumerate(rows) if x["Step Id"] == step and x["Type"] in (CORE, FULL)]
        _require([x["Type"] for _, x in boundary] == [CORE if z == "linear_attention" else FULL for z in layers], '[x["Type"] for _, x in boundary] == [CORE if z == "linear_attention" else FULL for z in...')
        records = []
        for layer, (i, x) in enumerate(boundary):
            if x["Type"] == FULL:
                continue
            label, w = classify(rows, i, combination=combination)
            occupied = {item["line"] for item in w}
            _require(not (used & occupied), 'not (used & occupied)')
            used.update(occupied)
            actual = signature(w)
            _require(block["signatures"].setdefault(label, actual) == actual, 'block["signatures"].setdefault(label, actual) == actual')
            events = {"common_core": detail(x), "common_output_zero": detail(w[4])}
            if label == "first_chunk":
                events["state_zero"] = detail(w[9])
                events.update({y["Type"]: detail(y) for y in w if y["Type"] in EXCLUSIVE})
            else:
                events.update(
                    {
                        "state_index": detail(w[14]),
                        "clear": detail(w[15]),
                        "index_put": detail(w[25]),
                        "baseline_norm": detail(w[30]),
                    }
                )
            records.append(
                {
                    "model_layer_0based": layer,
                    "gdn_ordinal_1based": len(records) + 1,
                    "csv_first": w[0]["line"],
                    "csv_last": w[-1]["line"],
                    "path": label,
                    "events": events,
                }
            )
        hits = sum(item["path"] == "first_chunk" for item in records)
        baseline = sum(item["path"] == "original" for item in records)
        _require(hits + baseline == expected, 'hits + baseline == expected')
        cnt = Counter(x["Type"] for x in subset)
        _require(cnt[CORE] == cnt["CausalConv1d"] == expected, 'cnt[CORE] == cnt["CausalConv1d"] == expected')
        _require(cnt[GATHER] == 0, 'cnt[GATHER] == 0')
        _require(all(cnt[k] == hits for k in EXCLUSIVE), 'all(cnt[k] == hits for k in EXCLUSIVE)')
        _require(all(cnt[k] == baseline * (2 if k == OLD[2] else 1) for k in OLD), 'all(cnt[k] == baseline * (2 if k == OLD[2] else 1) for k in OLD)')
        markers = {
            k: cnt[k]
            for k in (CORE, FULL, "CausalConv1d", *EXCLUSIVE, GATHER, *OLD, "ZerosLike", "Index", "Cast", "Sub")
        }
        zeros = [x for x in subset if x["Type"] == "ZerosLike"]
        _require((
            all(
                x["Name"] == ZNAME
                and x["Input Data Types"] == x["Output Data Types"] == BF
                and shape(x) == shape(x, "Output")
                for x in zeros
            )
        ), 'all( x["Name"] == ZNAME and x["Input Data Types"] == x["Output Data Types"] == BF and s...')
        markers["output_zero"] = sum(shape(x) == OUT for x in zeros)
        markers["state_zero"] = sum(shape(x) == STATE for x in zeros)
        _require(markers["output_zero"] == expected and markers["state_zero"] == hits, 'markers["output_zero"] == expected and markers["state_zero"] == hits')
        _require(cnt["ZerosLike"] == expected + hits, 'cnt["ZerosLike"] == expected + hits')
        markers["state_index"] = sum(x["Type"] == "Index" and shape(x, "Output") == STATE for x in subset)
        markers["state_cast"] = sum(x["Type"] == "Cast" and STATE in (shape(x), shape(x, "Output")) for x in subset)
        _require(markers["state_index"] == baseline and markers["state_cast"] == 2 * baseline, 'markers["state_index"] == baseline and markers["state_cast"] == 2 * baseline')
        _require((
            all(
                x["line"] in used
                for x in subset
                if x["Type"] in (*EXCLUSIVE, *OLD, "ZerosLike", CORE, "CausalConv1d")
                or STATE in (shape(x), shape(x, "Output"))
            )
        ), 'all( x["line"] in used for x in subset if x["Type"] in (*EXCLUSIVE, *OLD, "ZerosLike", ...')
        durations = {
            k: str(sum((D(item["events"][k]["duration_us"]) for item in records if k in item["events"]), D(0)))
            for k in (
                *EXCLUSIVE,
                "state_zero",
                "common_output_zero",
                "common_core",
                "state_index",
                "clear",
                "index_put",
                "baseline_norm",
            )
        }
        block["steps"].append(
            {
                "step": step,
                "anchor": anchor,
                "expected_layers": expected,
                "hits": hits,
                "original": baseline,
                "fallback": baseline if arm == "B1" else None,
                "counts": markers,
                "csv_us": durations,
                "full_attention_lines": [x["line"] for _, x in boundary if x["Type"] == FULL],
                "layers": records,
            }
        )
    st = block["steps"]
    block["totals"] = {
        "expected": sum(x["expected_layers"] for x in st),
        "hits": sum(x["hits"] for x in st),
        "original": sum(x["original"] for x in st),
        "fallback": sum(x["fallback"] for x in st) if arm == "B1" else None,
        "counts": {k: sum(x["counts"][k] for x in st) for k in st[0]["counts"]},
        "csv_us": {k: str(sum(D(x["csv_us"][k]) for x in st)) for k in st[0]["csv_us"]},
    }
    print(arm, rank, json.dumps(block["totals"], ensure_ascii=False))
    return block


def _capture_source(root, plan):
    if "combination" in plan:
        # Both capture plans and receipts must point at the same rebuilt tree.
        source = read(root / "B0/plan.json")["environment"]["source"]
        return l4_capture.relocated(plan, source), "RMS inputs and output are recorded in the kernel CSV."
    return plan, "RMS shape is bounded by neighboring output copy and projection."


def build(run):
    root = run.parent / ".l4" / run.name
    _require(read(root / "captured.json") == {k: digest(root / k / "inputs.json") for k in ARMS}, 'read(root / "captured.json") == {k: digest(root / k / "inputs.json") for k in ARMS}')
    p, arms, rec, result, layers, prompt, ref, numerical_passed = original(run)
    p, shape_basis = _capture_source(root, p)
    # Current switch-only captures expose the same explicit Z layout as combinations.
    recorded_z = "combination" in p or rec["patch_sha256"] == sha(b"")
    if recorded_z:
        shape_basis = "RMS inputs and output are recorded in the kernel CSV."
    for arm in ARMS:
        l4_capture.check_graph(run, root / arm)
    captures = {arm: capture(root, arm, p, arms[arm], rec, prompt, ref) for arm in ARMS}

    def differences(left, right):
        return sum(a != b for a, b in zip(left, right, strict=True))

    off, on = (captures[k][2] for k in ARMS)
    mismatches = {
        "B0_vs_R0": differences(off, ref),
        "B1_vs_R0": differences(on, ref),
        "B1_vs_B0": differences(on, off),
    }
    passed = (
        numerical_passed is True
        and not result["mismatches"]
        and not any(mismatches.values())
    )
    _require(passed, 'passed')
    flag = rec["flag"]
    record = {"manifest_sha256": rec["manifest_sha256"], "flag": flag, "numerical_passed": passed, "ranks": {}}
    files = {}
    for rank in RANKS:
        final = {
            "run_id": run.name,
            "submission_id": rec["submission_id"],
            "rank": int(rank),
            "physical_device": p["environment"]["runtime"]["logical_to_physical"][p["devices"].split(",")[int(rank)]],
            "flag": flag,
            "manifest_sha256": rec["manifest_sha256"],
            "result_sha256": rec["result_sha256"],
            "patch_sha256": rec["patch_sha256"],
            "workload_sha256": rec["workload_sha256"],
            "model_config_sha256": p["environment"]["model_files"]["config.json"],
            "layer_types": layers,
            "layer_numbering": "Zero-based positions in the observed ChunkGatedDeltaRule / FusedInferAttentionScore sequence, checked against config. CSV has no layer ID.",
            "event_coordinates": "CSV lines start at 1 including header. Trace index is zero-based in trace_view.json. Start and duration in us. Paths relative to the paired profiles directory.",
            "count_unit": "One complete first-chunk GDN path per anchored step and linear layer. B0 original is the control. Only B1 original would be fallback.",
            "shape_basis": "Primary shape is packed BF16 after convolution. " + shape_basis,
            "duration_basis": "Sum kernel_details.csv Duration(us) of the three exclusive Triton kernels. Common core, copies and both kinds of ZerosLike excluded.",
            "duration_ops": list(EXCLUSIVE),
            "numerical": dict(
                scope="TP2 request outputs, shared across ranks",
                formal_pairs=4,
                formal_requests=result["requests"],
                formal_mismatches=len(result["mismatches"]),
                formal_all_arms_vs_R0="same input digest and exact output tokens in each of seven rounds",
                l4_round=0,
                prompt_sha256=prompt,
                ordered_token_lists_sha256=array_hash(ref),
                requests_per_arm=len(ref),
                change_numerical_passed=numerical_passed,
                **mismatches,
            ),
            "generator_sha256": digest(Path(__file__)),
        }
        for arm, (anc, paths, _) in captures.items():
            final[arm] = rank_arm(root, arm, rank, anc[rank], paths[rank], layers, combination=recorded_z)
        b0, b1 = (final[arm]["totals"] for arm in ARMS)
        _require(b0["hits"] == 0 and b0["original"] == b0["expected"] == b1["expected"] == b1["hits"], 'b0["hits"] == 0 and b0["original"] == b0["expected"] == b1["expected"] == b1["hits"]')
        _require(b1["fallback"] == 0, 'b1["fallback"] == 0')
        (pre,) = [x for x in final["B1"]["signatures"]["first_chunk"] if x["op"] == PRE]
        packed = [int(n) for n in pre["inputs"].split(";")[0].split(",")]
        summary = {
            "shape": packed,
            "expected": b1["expected"],
            "B0": b0["hits"],
            "B1": b1["hits"],
            "fallback": b1["fallback"],
            "duration_us": float(sum(D(b1["csv_us"][k]) for k in EXCLUSIVE)),
        }
        final["summary"] = summary
        name = f"l4-rank{rank}.json"
        files[name] = (json.dumps(final, ensure_ascii=False, indent=2, allow_nan=False) + "\n").encode()
        record["ranks"][rank] = dict(summary, file=name, sha256=sha(files[name]))
    files["l4.json"] = (json.dumps(record, ensure_ascii=False, indent=2, allow_nan=False) + "\n").encode()
    return record, files, result, rec


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=node.sanitize_id)
    parser.add_argument("--write", action="store_true", help="write local rank files and l4.json once")
    opts = parser.parse_args()
    run = lab.RUNS / opts.run
    record, files, result, rec = build(run)
    print(json.dumps(record, indent=2))
    if not opts.write:
        return
    plan, current, _ = l4_capture.bound_measurement(run)
    if (
        rec != current or plan["node"] != node.identity(lab.NODE_CFG)
        or ("combination" not in plan and rec["attribution_verdict"] is not None)
        or (run / "attribution.json").exists()
        or any((run / n).exists() or (run / n).is_symlink() for n in files)
    ):
        raise ValueError("仅原实验者可生成新材料，不能覆盖已有归因或使用已变化的证据")
    for name, payload in files.items():
        with (run / name).open("xb") as out:
            out.write(payload)
    verdict, hit = evidence.assess_attribution(result, record, rec["manifest_sha256"], rec["flag"], evidence_dir=run)
    print("Local check", verdict, hit, "Review each rank before attestation or baseline advancement.")


if __name__ == "__main__":
    main()
