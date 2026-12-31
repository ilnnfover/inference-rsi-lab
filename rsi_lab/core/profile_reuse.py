"""Use a local TP2 capture as diagnostic input. Never reuse a measurement or a candidate."""

import hashlib
import json
import os
from pathlib import Path

import worker
from rsi_lab.core import experiment_scope, node
from rsi_lab.core.alignment import validate_capture
from rsi_lab.core.evidence import digest, evidence_files, matching_graphs, validate_files
from rsi_lab.core.graphs import check_resolved

GDN_FILES = ("raw/gdn-meta-0.json", "raw/gdn-meta-1.json")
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
    try:
        env_sha = digest(env) if env.is_file() else None
    except OSError:
        env_sha = None
    return {"runtime_env_sha256": env_sha, "vllm_plugins": cfg["vllm_plugins"],
            "inherited_sha256": hashlib.sha256(json.dumps(inherited, sort_keys=True).encode()).hexdigest()}


def check_runtime(plan, cfg):
    if "profile_runtime" in plan and plan["profile_runtime"] != runtime_settings(cfg):
        raise ValueError("采集运行环境、插件或继承的环境变量发生变化")


def _code_digest(code, *candidates):
    for key in candidates:
        if key in code:
            return code[key]
    raise KeyError(candidates[0])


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
        "capture_code": {
            "worker.py": _code_digest(env["code"], "worker.py"),
            "step_worker.py": _code_digest(env["code"], "rsi_lab/core/step_worker.py", "step_worker.py"),
            "alignment.py": _code_digest(env["code"], "rsi_lab/core/alignment.py", "alignment.py"),
        },
        "node": {k: runtime["node"][k] for k in ("node_id", "hardware_tag")},
        **{k: runtime[k] for k in ("versions", "extensions", "pin", "logical_to_physical")},
    }


def same_execution(original, current, *, trial_pair=None):
    """Promotion changes the local registry. Compare effective switches and measured runtime instead."""
    before, after = _capture_key(original), _capture_key(current)
    for key in (before, after):
        del key["registry"]
    if before == after and trial_pair is None:
        return True
    # Only independent, promoted ABBA proofs reach this comparison. Raw captures
    # retain their exact key. Logical device ordinals can change across leases.
    for key, plan in ((before, original), (after, current)):
        scope = experiment_scope.scope(plan)
        if not all(scope[field] for field in experiment_scope.R0_FIELDS):
            return False
        key["physical"] = scope["physical"]
        del key["devices"], key["logical_to_physical"], key["node"]["node_id"]
    if trial_pair is not None:
        # Local trial only. The service measurement must cover the actual destination pair.
        if after["physical"] != trial_pair:
            return False
        del before["physical"], after["physical"]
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
    if "logical_step" not in record or "uniform" not in record:
        raise ValueError("缺少 GDN 逻辑步或图信息")
    if record.get("runtime_mode") not in ("FULL", "NONE", "PIECEWISE"):
        raise ValueError("GDN 图模式无效")
    for name in ("mixed_qkv_non_spec", "a", "b"):
        _check_layout(record.get(name), rows)


def load_gdn_meta(source: Path, files: dict[str, str], pairs: list[dict]) -> list[dict]:
    """Read a bound TP2 capture or reject missing, conflicting or unaligned GDN records."""
    if not all(name in files for name in GDN_FILES):
        raise ValueError("缺少双卡 GDN 元数据，请用 --gdn-meta 重新采集")
    validate_files(source, {name: files[name] for name in GDN_FILES})
    tokens = {p["logical_step"]: p["ranks"]["0"]["anchor"]["tokens"] for p in pairs}
    ranks = []
    for rank, name in enumerate(GDN_FILES):
        meta = _read(source / name)
        header = dict(schema_version=1, rank=rank, valid_tokens=tokens, replay_descriptor="unknown")
        records = meta.pop("records", None) if isinstance(meta, dict) else None
        if (not isinstance(records, list) or not records
                or json.dumps(meta, sort_keys=True) != json.dumps(header, sort_keys=True)):
            raise ValueError(f"GDN 元数据缺失、版本或调度步不符: {name}")
        for record in records:
            _check_gdn_record(record, tokens)
        ranks.append(records)
    if ranks[0] != ranks[1]:
        raise ValueError("双卡 GDN 元数据冲突")
    return ranks[0]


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


def local_capture_plan(plan, identity, environment):
    """Allow the original verifier to finish untimed L4 on a new private lease."""
    old = plan["environment"]
    previous, active = old["runtime"], environment["runtime"]
    expected = dict(plan["node"], node_id=identity["node_id"])
    if "identity_key" in expected:
        expected["identity_key"] = node.format_identity_key(expected)
    if (not old.get("local_parent") or not plan.get("verification_of")
            or identity != expected
            or active["node"] != identity or previous["node"] != plan["node"]
            or environment != dict(old, runtime=dict(previous, **{
                key: active[key] for key in ("node", "devices", "logical_to_physical")
            }))):
        raise ValueError("本机归因只允许原验证者更换节点和卡对")
    current = dict(plan, node=identity, environment=environment)
    pair = experiment_scope.scope(current)["physical"]
    if not pair or not same_execution(plan, current, trial_pair=pair):
        raise ValueError("归因设备或运行条件不兼容")
    return current


def l4_plan(plan, rec, arm, settings):
    return dict(
        plan,
        baseline=settings,
        profile_rounds=1,
        sweep="l4-" + rec["run_id"],
        capture_for=rec["run_id"],
        activation_arm=arm,
        purpose="only post-measurement per-rank attribution, never an ABBA sample",
        original_manifest_sha256=rec["manifest_sha256"],
        original_result_sha256=rec["result_sha256"],
    )


def local_l4_pair(run, plan, rec, arms, checksum, current):
    """Bind a private trial to both untimed captures on the destination lease."""
    root = run.parent / ".l4" / run.name
    if root.is_symlink() or root.parent.is_symlink():
        raise ValueError("归因目录不可重定向")
    validate_files(root, {"captured.json": checksum})
    captures = _read(root / "captured.json")
    if set(captures) != {"B0", "B1"}:
        raise ValueError("换卡归因需要两组采集")
    active = None
    for arm in ("B0", "B1"):
        path = root / arm
        if path.is_symlink():
            raise ValueError("归因目录不可重定向")
        validate_files(path, {"inputs.json": captures[arm]})
        files = _read(path / "inputs.json")
        if not {"plan.json", "profile.settings.json", "profile.graph.json", "crosscheck.json"} <= files.keys():
            raise ValueError("换卡归因清单缺项")
        validate_files(path, files)
        q = _read(path / "plan.json")
        if active is None:
            active = local_capture_plan(plan, q["node"], q["environment"])
        if (q != l4_plan(active, rec, arm, arms[arm])
                or not matching_graphs(run / "R0.graph.json", path / "profile.graph.json")
                or _read(path / "profile.settings.json") != arms[arm]
                or _read(path / "crosscheck.json")["vs_R0"] != []):
            raise ValueError("换卡归因与复验或开关不匹配")
    if active["node"] != current["node"]:
        raise ValueError("当前节点与归因不一致")
    return experiment_scope.scope(active)["physical"]


def bind_local_capture(run, plan, record, identity):
    """Seal a relocated L4 before writing attribution. Keep same-device receipts unchanged."""
    root = run.parent / ".l4" / run.name
    if not root.exists() and "local_capture_sha256" not in record and identity == plan["node"]:
        return record
    checksum = digest(root / "captured.json")
    if record.get("local_capture_sha256", checksum) != checksum:
        raise ValueError("归因对应的采集清单已变化")
    rec = dict(run_id=run.name, manifest_sha256=digest(run / "manifest.json"),
               result_sha256=digest(run / "result.json"))
    local_l4_pair(run, plan, rec, _read(run / "arms.json"), checksum, {"node": identity})
    if _read(root / "B0/plan.json")["environment"] == plan["environment"]:
        return record
    return dict(record, local_capture_sha256=checksum)
