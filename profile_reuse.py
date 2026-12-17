"""Use a local TP2 capture as diagnostic input. Never reuse a measurement or a candidate."""

import hashlib
import json
import os
from pathlib import Path

import node
import worker
from alignment import validate_capture
from evidence import digest, evidence_files, validate_files
from tools.quick_graphs import check_resolved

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
    alignment = _read(source / "alignment.json")
    if (alignment["status"] != "anchored" or alignment["matched_steps"] != len(anchors["0"])
            or alignment["matched_steps"] != len(alignment["pairs"]) or alignment["excluded"]
            or any(alignment["unmatched"].values()) or alignment["mapping_sha256"] != files["raw/step_map.json"]):
        raise ValueError("原始双卡对齐不完整")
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
