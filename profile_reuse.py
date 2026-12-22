"""Use a local TP2 capture as diagnostic input. Never reuse a measurement or a candidate."""

import hashlib
import json
import os
from pathlib import Path

import catalog
import node
import worker
from alignment import validate_capture
from evidence import digest, evidence_files, validate_files
from tools.quick_graphs import check_resolved

GDN_FILES = ("raw/gdn-meta-0.json", "raw/gdn-meta-1.json")
GDN_CONTEXT_FILES = (
    "plan.json",
    "profile.graph.json",
    "profile.command.json",
    "profile.settings.json",
    "alignment.json",
    "raw/anchors-0.json",
    "raw/anchors-1.json",
    "raw/step_map.json",
)
# Only these small files are needed by the worker and the matrix R0 comparison.
LOCAL = ("profile.settings.json", "profile.graph.json", "profile-rounds.jsonl")
REQUIRED = (*LOCAL, "plan.json", "profile.command.json", "alignment.json", "profile.json",
            "raw/anchors-0.json", "raw/anchors-1.json", "raw/step_map.json")

# lab.runtime_env and launch.sh replace these values. Source paths may legitimately
# differ between two clean checkouts, and the cache directory is unique per arm.
_REPLACED = {"ASCEND_QWEN_SOURCE", "ASCEND_VLLM_HOST", "ASCEND_RT_VISIBLE_DEVICES",
             "VLLM_WORKER_MULTIPROC_METHOD", "VLLM_PLUGINS", "VLLM_CACHE_ROOT"}
_RUNTIME_PREFIXES = ("VLLM_", "ASCEND_", "HCCL_", "ACL_", "TORCH_NPU_", "PYTORCH_NPU_",
                     "TORCHINDUCTOR_", "TORCHDYNAMO_", "TRITON_")


def _read(path):
    return json.loads(path.read_bytes())


def runtime_settings(cfg):
    # Fingerprint inherited switches without storing their values in plans or reports.
    inherited = {k: v for k, v in os.environ.items()
                 if (k.startswith(_RUNTIME_PREFIXES) or k in {"DYNAMIC_EPLB", "TASK_QUEUE_ENABLE"})
                 and k not in _REPLACED and not k.startswith("VLLM_HUST_")}
    env = Path(cfg["runtime_env"])
    return {"runtime_env_sha256": digest(env) if env.is_file() else None, "vllm_plugins": cfg["vllm_plugins"],
            "inherited_sha256": hashlib.sha256(json.dumps(inherited, sort_keys=True).encode()).hexdigest()}


def check_runtime(plan, cfg):
    if "profile_runtime" in plan and plan["profile_runtime"] != runtime_settings(cfg):
        raise ValueError("采集运行环境、插件或继承的环境变量发生变化")


def _capture_key(plan):
    """Exclude timing policy, owner and clean checkout path, which do not affect profile requests."""
    env = plan["environment"]
    runtime = env["runtime"]
    devices = plan["devices"].split(",")
    mapping = runtime["logical_to_physical"]
    if len(devices) != 2 or len({mapping[d] for d in devices}) != 2:
        raise ValueError("缺少双卡物理映射")
    if plan["node"]["node_id"] != runtime["node"]["node_id"]:
        raise ValueError("采集节点与实测环境不一致")
    return {
        **{k: plan[k] for k in ("phase", "batch", "input_len", "output_len", "profile_rounds",
                                "engine", "baseline", "devices")},
        "decode_steps": plan.get("decode_steps"),
        "local_parent": env.get("local_parent"),
        "profile_runtime": plan.get("profile_runtime"),
        **{k: env[k] for k in ("commit", "host_commit", "registry", "model_files", "weights_stat", "runner", "launcher")},
        "capture_code": {k: env["code"][k] for k in ("worker.py", "step_worker.py", "alignment.py")},
        "node": {k: runtime["node"][k] for k in ("node_id", "hardware_tag")},
        **{k: runtime[k] for k in ("versions", "extensions", "pin", "logical_to_physical")},
    }


def same_execution(original, current):
    """Promotion changes the local registry. Compare effective switches and measured runtime instead."""
    before, after = _capture_key(original), _capture_key(current)
    for key in (before, after):
        del key["registry"]
    return before == after


def _check_rounds(source, plan):
    rows = (source / "profile-rounds.jsonl").read_text().splitlines()
    if len(rows) != plan["profile_rounds"]:
        raise ValueError("采集批次不完整")
    for i, line in enumerate(rows):
        row = json.loads(line)
        prompt = hashlib.sha256(json.dumps(worker.prompts(plan, i)).encode()).hexdigest()
        if (row["round"] != i or row["prompt_sha256"] != prompt or row["batch"] != plan["batch"]
                or len(row["requests"]) != plan["batch"]
                or any(not isinstance(r["tokens"], list) or len(r["tokens"]) != plan["output_len"]
                       or any(type(t) is not int or t < 0 for t in r["tokens"]) for r in row["requests"])):
            raise ValueError("采集输入摘要、请求或输出与计划不一致")


def _check_layout(layout, rows):
    if not isinstance(layout, dict) or not isinstance(layout.get("dtype"), str):
        raise ValueError("GDN 输入缺少 dtype")
    for key in ("shape", "stride"):
        values = layout.get(key)
        if not isinstance(values, list) or len(values) != 2 or any(type(v) is not int or v < 1 for v in values):
            raise ValueError(f"GDN {key} 需要两个正整数")
    if layout["shape"][0] != rows:
        raise ValueError("GDN shape 与 op_rows 不一致")


def _check_gdn_record(record, tokens):
    if not isinstance(record, dict) or record.get("branch") not in ("fused", "unfused"):
        raise ValueError("GDN 预处理分支缺失")
    step, rows = record.get("logical_step"), record.get("op_rows")
    if type(rows) is not int or rows < 1 or (step is not None and step not in tokens):
        raise ValueError("GDN op_rows 或逻辑步无效")
    if record.keys() != {
        "logical_step",
        "uniform",
        "branch",
        "runtime_mode",
        "op_rows",
        "mixed_qkv_non_spec",
        "a",
        "b",
    }:
        raise ValueError("GDN 布局字段与版本不符")
    if record.get("runtime_mode") not in ("FULL", "NONE", "PIECEWISE"):
        raise ValueError("GDN 图模式无效")
    for name in ("mixed_qkv_non_spec", "a", "b"):
        _check_layout(record.get(name), rows)


def _same_json(a, b):
    # Python equality treats True and 1 as identical. Rank-local evidence must not.
    return json.dumps(a, sort_keys=True) == json.dumps(b, sort_keys=True)


def _descriptor(data):
    if not isinstance(data, dict):
        raise ValueError("GDN 图描述符缺失")
    rows, loras = data.get("num_tokens"), data.get("num_active_loras")
    if type(rows) is not int or rows < 1 or type(loras) is not int or loras < 0:
        raise ValueError("GDN 图描述符行数或 LoRA 数量无效")
    expected = dict(
        num_tokens=rows, num_reqs=rows, uniform=True, has_lora=loras > 0, num_active_loras=loras
    )
    if not _same_json(data, expected):
        raise ValueError("GDN 图描述符与单 token FULL Decode 不符")
    return rows


# The v2 mapping is scoped to this Qwen3.5-35B-A3B config, independent of the
# installation path. The digest is for config.json, not the model weights.
_QWEN35_A3B_CONFIG_SHA256 = "5e4d7f74fec2f360eb9cfbfcd6ec0c4c76e684d3a11caaed259d9fd9bfbc7944"


def _check_gdn_plan(plan, graph):
    engine = plan["engine"]
    model_config = plan["environment"].get("model_files", {}).get("config.json")
    if (
        model_config != _QWEN35_A3B_CONFIG_SHA256
        or engine.get("dtype") != "bfloat16"
        or engine.get("model_type", "qwen3_5_moe_text") != "qwen3_5_moe_text"
    ):
        raise ValueError("GDN 模型配置摘要或 dtype 与 Qwen3.5-35B-A3B BF16 不符")
    parallel = [
        engine.get("tensor_parallel_size"),
        engine.get("enable_expert_parallel"),
        engine.get("data_parallel_size", 1),
        engine.get("prefill_context_parallel_size", 1),
    ]
    if not _same_json(parallel, [2, False, 1, 1]):
        raise ValueError("GDN 映射仅适用于 TP2、EP 关闭、DP1、PCP1")
    config = engine.get("compilation_config") or {}
    max_size = "max_cudagraph_capture_size"
    if (
        config.get("cudagraph_mode") != graph["cudagraph_mode"]
        or not _same_json(config.get(max_size, graph[max_size]), graph[max_size])
        or engine.get("enforce_eager", False) is not False
    ):
        raise ValueError("GDN 启动图模式与实际图配置冲突")
    if (
        engine.get("speculative_config") is not None
        or type(engine.get("enable_lora", False)) is not bool
    ):
        raise ValueError("GDN 单 token 映射与推测配置或 LoRA 类型不符")
    limit = engine.get("max_num_seqs")
    if type(limit) is not int or limit < 128:
        raise ValueError("GDN 缺少支持 1–128 行调度的请求上限")


def _check_decode_anchors(plan, graph, pairs):
    if (
        plan.get("phase") != "decode"
        or plan.get("gdn_meta") is not True
        or type(plan["batch"]) is not int
    ):
        raise ValueError("GDN 需要开启诊断的固定 Decode 计划")
    expected = ["decode", graph["cudagraph_mode"], plan["batch"], plan["batch"], 0]
    for pair in pairs:
        for rank in ("0", "1"):
            anchor = pair["ranks"][rank]["anchor"]
            actual = [anchor.get(k) for k in ("phase", "graph", "batch", "tokens", "spec_tokens")]
            if not _same_json(actual, expected):
                raise ValueError("GDN 双卡锚点与单 token、无推测 Decode 调度不符")


def _dispatch_table(meta, plan, graph):
    table = meta.get("dispatch_map")
    if not isinstance(table, list) or len(table) != 128:
        raise ValueError("GDN 缺少完整的 1–128 行调度映射")
    engine = plan["engine"]
    _check_gdn_plan(plan, graph)
    check_resolved(engine, graph)
    sizes = graph["cudagraph_capture_sizes"]
    if (
        sizes != sorted(set(sizes))
        or sizes[0] < 1
        or sizes[-1] != graph["max_cudagraph_capture_size"]
    ):
        raise ValueError("GDN 采集图档位冲突")
    padding = [
        _check_dispatch_entry(valid, entry, engine, sizes) for valid, entry in enumerate(table, 1)
    ]
    if padding not in (list(range(1, 129)), [n + n % 2 for n in range(1, 129)]):
        raise ValueError("GDN 序列并行 padding 规则不一致")
    if len({row["descriptor"]["num_active_loras"] for row in table}) != 1:
        raise ValueError("GDN 调度映射混用不同 LoRA 条件")
    # The lookup in StepWorker does not pass LoRA state. Retain actual keys for
    # diagnostics, but no entries can prove reachability on a LoRA-enabled plan.
    return [] if engine.get("enable_lora") else table


def _check_dispatch_entry(valid, entry, engine, sizes):
    if not isinstance(entry, dict) or entry.get("runtime_mode") != "FULL":
        raise ValueError("GDN 调度映射不属于 FULL Decode")
    tokens = entry.get("dispatch_tokens")
    if type(tokens) is not int or tokens not in (valid, valid + valid % 2):
        raise ValueError("GDN TP2 调度 padding 无效")
    desc = entry.get("descriptor")
    if _descriptor(desc) != next(size for size in sizes if size >= tokens):
        raise ValueError("GDN 调度映射与生效图档位不符")
    if desc["has_lora"] and engine.get("enable_lora") is not True:
        raise ValueError("GDN LoRA 与引擎配置冲突")
    return tokens


def _check_capture_layout(layout, tokens, rows, calls):
    _check_gdn_record(layout, tokens)
    for key in ("mixed_qkv_non_spec", "a", "b"):
        pitch, inner = layout[key]["stride"]
        if inner != 1 or pitch < layout[key]["shape"][1]:
            raise ValueError(f"GDN 捕获布局 {key} 行步长不足或末维不连续")
    if (
        layout["logical_step"] is not None
        or layout["runtime_mode"] != "FULL"
        or layout["uniform"] is not True
        or layout["op_rows"] != rows
        or not calls
    ):
        raise ValueError("GDN 捕获布局与图描述符不符")


def _capture_index(meta, tokens):
    captures = meta.get("captures")
    if not isinstance(captures, list):
        raise ValueError("GDN 缺少捕获记录")
    index = {}
    for pos, capture in enumerate(captures, 1):
        if not isinstance(capture, dict) or capture.get("event") != "capture":
            raise ValueError("GDN 建图与重放事件混淆")
        instance, calls = capture.get("graph_instance"), capture.get("calls")
        if type(instance) is not int or instance != pos or type(calls) is not int or calls < 0:
            raise ValueError("GDN 图实例编号或调用数无效")
        rows = _descriptor(capture.get("descriptor"))
        layout = capture.get("layout")
        if layout is not None:
            _check_capture_layout(layout, tokens, rows, calls)
        elif calls:
            raise ValueError("GDN 捕获调用缺少布局")
        # The wrapper replaces the cached instance when the same key is recaptured.
        index[json.dumps(capture["descriptor"], sort_keys=True)] = capture
    return index


def _check_selection(event, table, desc, valid):
    _descriptor(desc)
    if event.get("runtime_mode") != "FULL":
        raise ValueError("GDN 重放模式与 FULL 图不符")
    selected = event.get("selected")
    if selected is not None and (
        not isinstance(selected, dict)
        or selected.get("runtime_mode") != "FULL"
        or not _same_json(selected.get("descriptor"), desc)
    ):
        raise ValueError("GDN 实际图与分发选择冲突")
    expected = table[valid - 1] if valid <= len(table) else None
    if expected is not None and selected is not None and not _same_json(expected, selected):
        raise ValueError("GDN 实际分发与有效 token 的调度映射不符")
    return selected, expected


def _replay_record(event, captures, table):
    step, valid = event["logical_step"], event["valid_tokens"]
    desc, instance = event.get("descriptor"), event.get("graph_instance")
    selected, expected = _check_selection(event, table, desc, valid)
    if instance is None:
        return dict(logical_step=step, event="unknown")
    capture = captures.get(json.dumps(desc, sort_keys=True))
    if type(instance) is not int or not capture or instance != capture["graph_instance"]:
        raise ValueError("GDN 重放的图实例或描述符与最近一次建图不符")
    if selected is None or capture["layout"] is None:
        return dict(logical_step=step, event="unknown")
    reachable = [n for n, row in enumerate(table, 1) if row["descriptor"] == desc]
    return dict(
        capture["layout"],
        logical_step=step,
        event="replay",
        descriptor=desc,
        graph_instance=instance,
        calls=capture["calls"],
        dispatch_tokens=selected["dispatch_tokens"],
        expected_descriptor=expected["descriptor"] if expected else None,
        reachable_tokens=reachable,
    )


def _step_record(event, captures, table):
    kind = event.get("event")
    if kind == "replay":
        allowed = {
            "event",
            "logical_step",
            "valid_tokens",
            "graph_instance",
            "runtime_mode",
            "descriptor",
            "selected",
        }
        if not event.keys() <= allowed:
            raise ValueError("GDN 重放混入直接执行记录或非法字段")
        return _replay_record(event, captures, table)
    if kind not in ("unknown", "direct"):
        raise ValueError("GDN 建图事件不能作为调度步重放")
    step = event["logical_step"]
    records = event.get("records")
    if kind == "unknown" and not records:
        return dict(logical_step=step, event=kind)
    if not isinstance(records, list) or not records or any(r != records[0] for r in records):
        raise ValueError("GDN 步内直接调用布局冲突")
    record = records[0]
    _check_gdn_record(record, {step: event["valid_tokens"]})
    if record["logical_step"] != step or record["runtime_mode"] == "FULL" or kind != "direct":
        raise ValueError("GDN 直接调用与重放混淆")
    return dict(record, event=kind, calls=len(records))


def _graph_records(meta, tokens, plan, graph):
    table = _dispatch_table(meta, plan, graph)
    captures = _capture_index(meta, tokens)
    events, tail = meta.get("events"), meta.get("tail")
    if not isinstance(events, list) or not isinstance(tail, list):
        raise ValueError("GDN 缺少逐步调度事件")
    seen = {}
    last = plan["batch"]
    for i, event in enumerate(events + tail):
        if not isinstance(event, dict):
            raise ValueError("GDN 调度事件无效")
        step, valid = event.get("logical_step"), event.get("valid_tokens")
        if (
            not isinstance(step, str)
            or not step
            or step in seen
            or type(valid) is not int
            or valid <= 0
        ):
            raise ValueError("GDN 调度步重复或无效")
        if i < len(events):
            if tokens.get(step) != valid:
                raise ValueError("GDN 逐步有效 token 与锚点不符")
        elif step in tokens or valid >= last:
            raise ValueError("GDN 收尾步与采集窗口冲突")
        else:
            last = valid
        seen[step] = _step_record(event, captures, table)
    return [seen.get(step, dict(logical_step=step, event="unknown")) for step in tokens]


def _gdn_tokens(pairs):
    tokens = {p["logical_step"]: p["ranks"]["0"]["anchor"]["tokens"] for p in pairs}
    if len(tokens) != len(pairs) or any(type(t) is not int or t < 1 for t in tokens.values()):
        raise ValueError("GDN 重复逻辑步或有效 token 无效")
    for pair in pairs:
        step = pair["logical_step"]
        for rank in ("0", "1"):
            anchor = pair["ranks"][rank]["anchor"]
            if anchor["logical_step"] != step or not _same_json(anchor["tokens"], tokens[step]):
                raise ValueError("双卡 GDN 逻辑步或 token 不一致")
    return tokens


def _gdn_ranks(source, tokens):
    ranks = []
    for rank, name in enumerate(GDN_FILES):
        meta = _read(source / name)
        if not isinstance(meta, dict) or not _same_json(meta.pop("rank", None), rank):
            raise ValueError(f"GDN 元数据 rank 不符: {name}")
        if not _same_json(meta.pop("valid_tokens", None), tokens):
            raise ValueError(f"GDN 元数据调度步不符: {name}")
        ranks.append(meta)
    meta = ranks[0]
    if not _same_json(meta, ranks[1]):
        raise ValueError("双卡 GDN 元数据冲突")
    return meta


def _check_original_anchors(source, files, pairs):
    aligned = _read(source / "alignment.json")
    mapping = _read(source / "raw/step_map.json")
    if (
        not _same_json(aligned["pairs"], pairs)
        or aligned.get("mapping_sha256") != files["raw/step_map.json"]
    ):
        raise ValueError("GDN 对齐结果与原始 step_map 摘要不符")
    if mapping.get("clock_aligned") is not False or not mapping.get("evidence"):
        raise ValueError("GDN 缺少调度锚点依据")
    ranks = {rank: _read(source / f"raw/anchors-{rank}.json") for rank in ("0", "1")}
    if not _same_json(mapping.get("ranks"), ranks):
        raise ValueError("GDN 双卡原始锚点与 step_map 不符")
    for rank, anchors in ranks.items():
        refs = [pair["ranks"][rank] for pair in pairs]
        local = {ref["step"]: ref["anchor"] for ref in refs}
        if len(local) != len(refs) or not _same_json(local, anchors):
            raise ValueError(f"GDN rank {rank} 本地步号或锚点与原始采集不符")


def _check_gdn_launch(source, plan):
    env = plan["environment"]
    command = _read(source / "profile.command.json")
    expected = dict(
        commit=env["commit"],
        source=env["source"],
        source_kind="clean",
        devices=plan["devices"],
        exit_code=0,
    )
    if not _same_json({key: command.get(key) for key in expected}, expected):
        raise ValueError("GDN 采集启动、引擎或设备与计划不符")
    if command["cmd"][-1] != "profile" or not _same_json(
        _read(source / "profile.settings.json"), plan["baseline"]
    ):
        raise ValueError("GDN 采集开关与原始计划不符")
    # Use the launch's own registry, including a private baseline overlay.
    if not env.get("registry_files"):
        raise ValueError("GDN 缺少采集时的登记表快照")
    registry = catalog.offline_registry(env)
    pin = catalog.read("baseline", registry)
    if (
        pin.get("development") != env["commit"]
        or pin.get("host") != env["host_commit"]
        or not _same_json(env["runtime"]["pin"], pin)
    ):
        raise ValueError("GDN 采集时的引擎或宿主身份冲突")


def _load_graph_records(source, files, pairs, tokens, meta):
    if not all(name in files for name in GDN_CONTEXT_FILES):
        raise ValueError("GDN 缺少原始调度、启动或图配置证据")
    validate_files(source, {name: files[name] for name in GDN_CONTEXT_FILES})
    plan = _read(source / "plan.json")
    graph = _read(source / "profile.graph.json")
    _check_original_anchors(source, files, pairs)
    _check_gdn_launch(source, plan)
    _check_decode_anchors(plan, graph, pairs)
    return _graph_records(meta, tokens, plan, graph)


def load_gdn_meta(source: Path, files: dict[str, str], pairs: list[dict]) -> list[dict]:
    """校验 TP2 摘要、调度和图身份。返回 v1 布局或 v2 逐步记录，冲突抛出 ValueError。"""
    if not all(name in files for name in GDN_FILES):
        raise ValueError("缺少双卡 GDN 元数据，请用 --gdn-meta 重新采集")
    validate_files(source, {name: files[name] for name in GDN_FILES})
    tokens = _gdn_tokens(pairs)
    meta = _gdn_ranks(source, tokens)
    version = meta.get("schema_version")
    if type(version) is not int or version not in (1, 2):
        raise ValueError("GDN 元数据版本无效")
    if version == 2:
        return _load_graph_records(source, files, pairs, tokens, meta)
    records = meta.pop("records", None)
    if (
        not isinstance(records, list)
        or not records
        or meta != dict(schema_version=1, replay_descriptor="unknown")
    ):
        raise ValueError("GDN v1 元数据缺失或版本不符")
    for record in records:
        _check_gdn_record(record, tokens)
    return records


def _check_alignment(source, files, anchors, plan, original):
    alignment = _read(source / "alignment.json")
    if (alignment["status"] != "anchored" or alignment["matched_steps"] != len(anchors["0"])
            or alignment["matched_steps"] != len(alignment["pairs"]) or alignment["excluded"]
            or any(alignment["unmatched"].values()) or alignment["mapping_sha256"] != files["raw/step_map.json"]):
        raise ValueError("原始双卡对齐不完整")
    if plan.get("gdn_meta"):
        if original.get("gdn_meta") is not True:
            raise ValueError("原始采集未开启 --gdn-meta")
        load_gdn_meta(source, files, alignment["pairs"])


def _validate(source, plan):
    if source.is_symlink() or (source / "inputs.json").is_symlink() or (source / "profile.command.json").is_symlink():
        raise ValueError("不能复用符号链接")
    seal = digest(source / "inputs.json")
    files = _read(source / "inputs.json")
    if not isinstance(files, dict) or not set(REQUIRED) <= files.keys():
        raise ValueError("缺少完整的采集清单、图配置或双卡原件")
    validate_files(source, {"plan.json": files["plan.json"]})
    original = _read(source / "plan.json")
    if original["mode"] != "live" or any(k in original for k in (
            "profile_source", "verification_of", "combination", "quick", "capture_for", "cache_probe")):
        raise ValueError("仅可引用原始开发采集")
    key, requested = _capture_key(original), _capture_key(plan)
    diff = [k for k in requested if key[k] != requested[k]]
    if diff:
        raise ValueError("采集条件不同 " + ", ".join(diff))
    validate_files(source, {k: files[k] for k in REQUIRED if not k.startswith("raw/")})
    cmd = _read(source / "profile.command.json")
    env = original["environment"]
    if (cmd["exit_code"] != 0 or cmd["source_kind"] != "clean" or cmd["cmd"][-1] != "profile"
            or Path(cmd["cmd"][-2]).name != source.name or cmd["source"] != env["source"]
            or cmd["commit"] != env["commit"] or cmd["devices"] != plan["devices"]
            or _read(source / "profile.settings.json") != plan["baseline"]):
        raise ValueError("原始启动、设备或开关不一致")
    graph = _read(source / "profile.graph.json")
    check_resolved(plan["engine"], graph)
    _check_rounds(source, plan)
    raw = source / "raw"
    expected = {k[4:]: v for k, v in files.items() if k.startswith("raw/")}
    if raw.is_symlink() or evidence_files(raw) != expected:
        raise ValueError("原始双卡证据已变化")
    anchors = {r: _read(raw / f"anchors-{r}.json") for r in ("0", "1")}
    if (_read(raw / "step_map.json")["ranks"] != anchors or
            any(step["graph"] != graph["cudagraph_mode"] for rank in anchors.values() for step in rank.values())):
        raise ValueError("双卡逻辑步、图配置与锚点不一致")
    for name in ("op_statistic.csv", "step_trace_time.csv"):
        if sum(Path(k).name == name for k in expected) != 2:
            raise ValueError(f"原始双卡证据缺少唯一的两份 {name}")
    coverage = validate_capture(plan, anchors)
    _check_alignment(source, files, anchors, plan, original)
    if coverage is not None:
        validate_files(source, {"prefill_coverage.json": files["prefill_coverage.json"]})
        if _read(source / "prefill_coverage.json") != coverage:
            raise ValueError("Prefill 覆盖不一致")
    validate_files(source, {"inputs.json": seal})
    return {"run": source.name, "inputs_sha256": seal, "captured_at": cmd["start"]}


def select(runs, plan, requested):
    """A named source must work. Only auto may fall back to a fresh launch."""
    if requested != "auto":
        sources = [runs / node.sanitize_id(requested, "采集编号")]
    else:
        sources = sorted((p.parent for p in runs.glob("*/profile.command.json")
                          if not p.parent.name.startswith(".") and (p.parent / "inputs.json").is_file()),
                         key=lambda p: (p.joinpath("inputs.json").lstat().st_mtime_ns, p.name), reverse=True)
    skipped = {}
    for source in sources:
        try:
            node.sanitize_id(source.name)
            if source.name == "auto":
                raise ValueError("编号 auto 保留给自动选择")
            return _validate(source, plan), skipped
        except (KeyError, TypeError, IndexError, AttributeError, OSError, ValueError) as exc:
            if requested != "auto":
                raise ValueError(f"无法复用 {source.name}，未启动引擎。{exc}") from exc
            skipped[source.name] = str(exc)
    return None, skipped


def bound_source(run, plan):
    ref = plan["profile_source"]
    source = run.parent / node.sanitize_id(ref["run"])
    if source == run or source.is_symlink():
        raise ValueError("无效采集来源")
    validate_files(source, {"inputs.json": ref["inputs_sha256"]})
    return source


def check_binding(run, plan):
    if "profile_source" in plan:
        source = bound_source(run, plan)
        if _validate(source, plan) != plan["profile_source"]:
            raise ValueError("复用的原始采集已变化")
        files = _read(source / "inputs.json")
        names = [*LOCAL, "alignment.json"]
        if plan["phase"] == "prefill":
            names.append("prefill_coverage.json")
        validate_files(run, {k: files[k] for k in names})


def materialize(run, plan):
    source = bound_source(run, plan)
    files = _read(source / "inputs.json")
    names = list(LOCAL)
    if plan["phase"] == "prefill":
        names.append("prefill_coverage.json")
    for name in names:
        with (run / name).open("xb") as out:
            out.write((source / name).read_bytes())
    validate_files(run, {k: files[k] for k in names})
