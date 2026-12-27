"""Hub record formats, workload contracts and evidence validation.

These helpers use explicit paths or values and never select the active Hub.
"""

import datetime as dt
import hashlib
import json
import math
import re
import sys
from pathlib import Path

from rsi_lab.core import experiment_scope, node
from rsi_lab.core.evidence import candidate as _is_candidate_arm
from rsi_lab.core.evidence import schedule as _arm_schedule
from rsi_lab.core.graphs import DEFAULT as _GRAPH_DEFAULT
from rsi_lab.core.graphs import compact_sizes as _compact_graph_sizes
from rsi_lab.core.workload import WORKLOAD_KEYS as WORKLOAD_KEYS
from rsi_lab.core.workload import canonical_bytes as canonical_bytes
from rsi_lab.core.workload import canonical_sha256 as canonical_sha256
from rsi_lab.core.workload import canonical_workload as canonical_workload
from rsi_lab.core.workload import scenario as scenario
from rsi_lab.core.workload import workload_sha256 as workload_sha256
from rsi_lab.paths import ROOT
from rsi_lab.runs import MIN_CONFIRM_BLOCKS, SCREEN_BLOCKS, digest, review_parent

OPP_PRIORITIES = ("high", "medium", "low")
SUBMISSION_DOCUMENTS = ("diagnosis", "change", "review")
CANDIDATE_FILES = ("plan.json", "diagnosis.json", "change.json", "review.json", "inputs.json")


def _read_json(path):
    return json.loads(path.read_text())


def _write_atomic(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


def _iter_json(directory):
    if not directory.is_dir():
        return []
    return [(_read_json(p), p) for p in sorted(directory.glob("*.json"))]


def confirmation(workload, settings=None):
    wl = canonical_workload(workload)
    wl["blocks"] = max(MIN_CONFIRM_BLOCKS, wl["blocks"])
    for key in ("blocks", "rounds", "noise_floor"):
        if (settings or {}).get(key) is not None:
            wl[key] = settings[key]
    wl = canonical_workload(wl)
    if wl["blocks"] < MIN_CONFIRM_BLOCKS:
        raise ValueError(f"正式复验需预先指定至少 {MIN_CONFIRM_BLOCKS} 组 ABBA")
    return wl


def check_phase(phase, workload_phase, source):
    if workload_phase not in ("prefill", "decode") or phase not in ("both", workload_phase):
        raise ValueError(f"声明阶段 {phase} 与{source}阶段 {workload_phase} 不一致")


def assert_workload_matches(task, candidate_workload, *, context="实验", formal=False):
    """Enforce exact workload equality on locked (competitive) tasks."""
    check_phase(task["phase"], candidate_workload["phase"], context)
    if not task.get("workload_locked"):
        return canonical_workload(candidate_workload)
    if workload_sha256(task["workload"]) != task["workload_sha256"]:
        raise ValueError("已锁定 Workload 哈希校验失败")
    expected = canonical_workload(task["workload"])
    if formal:
        expected = confirmation(expected, task.get("confirmation"))
    actual = canonical_workload(candidate_workload)
    diffs = {k: {"expected": expected[k], "actual": actual[k]} for k in WORKLOAD_KEYS if expected[k] != actual[k]}
    if diffs:
        detail = ", ".join(f"{k}: 预期 {v['expected']!r} != 实际 {v['actual']!r}" for k, v in diffs.items())
        raise ValueError(f"竞争任务 {task['task_id']} 已锁定 Workload，{context}参数不一致: {detail}")
    return actual


def collect_evidence_digests(run, manifest=None):
    """Build a compact cryptographic digest snapshot of all key run files and per-arm JSONLs."""
    run = Path(run)
    files = {}
    for name in (
        "plan.json",
        "arms.json",
        "inputs.json",
        "profile.json",
        "alignment.json",
        "diagnosis.json",
        "change.json",
        "review.json",
        "candidate.patch",
        "result.json",
        "manifest.json",
    ):
        p = run / name
        if p.is_file():
            sha = digest(p)
            if manifest is not None and name != "manifest.json" and name in manifest and manifest[name] != sha:
                raise ValueError(f"证据文件 {name} 与 manifest.json 摘要不一致")
            files[name] = sha
    arm_jsonl = {}
    for p in sorted(run.glob("*.jsonl")):
        if p.name in ("failures.jsonl", "post-failures.jsonl", "profile-rounds.jsonl"):
            continue
        sha = digest(p)
        if manifest is not None and manifest.get(p.name) != sha:
            raise ValueError(f"计时记录 {p.name} 未在 manifest.json 登记或摘要不一致")
        arm_jsonl[p.name] = sha
    return {"files": files, "arm_jsonl": arm_jsonl}


def _parse_ts(text):
    return dt.datetime.fromisoformat(text)


def is_claim_expired(claim, *, now=None):
    expires = claim.get("expires_at")
    if not expires:
        return False
    ref = now or dt.datetime.now(dt.UTC)
    return ref >= _parse_ts(expires)


def _build_workload(phase, workload, original=None):
    original = original or {}
    workload = workload or {}
    if original:
        check_phase(phase, original["phase"], "原始计划")
    actual = workload.get("phase") or original.get("phase") or ("decode" if phase == "both" else phase)
    check_phase(phase, actual, "Workload")
    if original and actual != original["phase"]:
        raise ValueError(f"原始计划阶段 {original['phase']} 与 Workload 阶段 {actual} 不一致")
    values = {
        "phase": actual,
        "batch": 32,
        "input_len": 1024,
        "output_len": 1 if actual == "prefill" else 64,
        "decode_steps": None if actual == "prefill" else 32,
        "primary": "ttft_s" if actual == "prefill" else "tpot_s",
        "rounds": 7,
        "blocks": SCREEN_BLOCKS,
        "noise_floor": 0.01,
    }
    for source in (original, workload):
        values.update({k: v for k, v in source.items() if v is not None})
    return canonical_workload(values)


def _normalize_identity(ident):
    if not ident:
        return None
    out = dict(ident)
    out.setdefault("node_id", "unknown")
    out.setdefault("agent_id", "unknown")
    out.setdefault("hardware_tag", "")
    out.setdefault("model_provider", "")
    out.setdefault("model_name", "")
    out.setdefault("agent_harness", "")
    out["model_declared"] = bool(str(out.get("model_name", "")).strip())
    out["identity_key"] = node.format_identity_key(out)
    return out


def validate_submission_change(change):
    if change.get("numerical_passed") is not True:
        raise ValueError("数值测试未通过（numerical_passed != true），禁止提交")
    if not all(isinstance(change.get(k), str) and change[k].strip() for k in ("change", "test")):
        raise ValueError("提交前需完整记录 change 和 test")


def quick_e2e_floor(value):
    if type(value) not in (int, float) or not 0 <= value < 1:
        raise ValueError("Quick 整请求降幅门槛必须在 [0, 1) 内，如 0.03")
    return value


def _validate_quick_screening(quick, workload, files, patch_sha):
    """Verify the portable summary against the submitted workload and candidate files."""
    if not isinstance(quick, dict):
        raise ValueError("Quick 预筛摘要格式错误")
    if "mean_e2e" in quick:
        latency = quick["mean_e2e"]
        if not isinstance(latency, dict) or any(
            type(latency.get(k)) not in (int, float) or not math.isfinite(latency[k])
            for k in ("r0_s", "b1_s", "gain")
        ):
            raise ValueError("Quick 整请求耗时摘要缺失或无效")
        if (min(latency["r0_s"], latency["b1_s"]) <= 0
                or latency["gain"] != 1 - latency["b1_s"] / latency["r0_s"]):
            raise ValueError("Quick 整请求耗时与降幅不一致")
        if "min_gain" in latency and latency["gain"] <= quick_e2e_floor(latency["min_gain"]) + 1e-12:
            raise ValueError("Quick 整请求降幅未超过预设门槛")
    binding = {name: files.get(name) for name in CANDIDATE_FILES}
    binding["patch_sha256"] = patch_sha
    if (not all(binding.values()) or quick.get("candidate_sha256") != canonical_sha256(binding)):
        raise ValueError("提交内容与 Quick 预筛不一致")
    trial = node.sanitize_id(quick.get("trial"), "trial")
    gain = quick.get("gain_vs_R0")
    if "overlap_model_info" in quick and (
        quick["overlap_model_info"] is not True or quick.get("fast_start") is not True
    ):
        raise ValueError("并行检查模型描述需要快速预筛")
    if "compact_graphs" in quick:
        # The exact union depends on the local control workloads. The portable
        # record must at least cover the source batch, including its mixed tail.
        sizes = quick["compact_graphs"]
        if (quick.get("fast_start") is not True or not isinstance(sizes, list) or not sizes
                or any(type(n) is not int or n not in _GRAPH_DEFAULT for n in sizes)
                or sizes != sorted(set(sizes)) or sizes == _GRAPH_DEFAULT
                or not set(_compact_graph_sizes([workload])).issubset(sizes)):
            raise ValueError("Quick 精简图档位与快速预筛配置不符")
    if (not trial.startswith("trial-") or not re.fullmatch(r"[0-9a-f]{64}", str(quick.get("manifest_sha256")))
            or quick.get("primary") != workload["primary"] or quick.get("noise_floor") != workload["noise_floor"]
            or type(gain) not in (int, float) or not math.isfinite(gain) or gain <= workload["noise_floor"] + 1e-12
            or type(quick.get("cases")) is not int or quick["cases"] < 1
            or type(quick.get("fast_start")) is not bool or quick.get("acceptance_passed", False) is not None):
        raise ValueError("Quick 预筛摘要缺失或与提交负载不一致")


def development_verdict(result, evidence):
    if result:
        return result["verdict"]
    return "quick_screen" if isinstance(evidence, dict) and evidence.get("quick_screening") else "pre_verify"


def validate_serving_smoke(smoke):
    """Validate the portable serving-smoke summary attached to a verification record."""
    if not isinstance(smoke, dict):
        raise ValueError("Serving Smoke 摘要格式错误")
    trial = node.sanitize_id(smoke.get("trial"), "trial")
    status = smoke.get("status")
    mismatches = smoke.get("mismatches_count")
    requests = smoke.get("requests")
    max_reg = smoke.get("max_regression")
    if (
        not trial.startswith("smoke-")
        or status not in ("pass", "fail")
        or not re.fullmatch(r"[0-9a-f]{64}", str(smoke.get("smoke_sha256")))
        or not re.fullmatch(r"[0-9a-f]{64}", str(smoke.get("manifest_sha256")))
        or type(requests) is not int or requests < 1
        or type(mismatches) is not int or mismatches < 0
        or type(max_reg) not in (int, float) or not math.isfinite(max_reg) or not 0 < max_reg < 1
    ):
        raise ValueError("Serving Smoke 摘要字段缺失或格式无效")
    if mismatches > 0 and status != "fail":
        raise ValueError("Serving Smoke 存在 token 不一致时状态必须为 fail")


def _declared_scope(record):
    return {
        "node": record["verifier"]["node_id"], "hardware": record["hardware_tag"],
        "base": record["base_commit"], "host": record["host_commit"],
        "candidate": record["patch_sha256"], "workload": canonical_sha256(scenario(record["workload"])),
    }


def _bound_execution(record, scope):
    plan_sha = record["evidence_digests"]["files"].get("plan.json")
    if (not isinstance(plan_sha, str) or not re.fullmatch("[0-9a-f]{64}", plan_sha)
            or record["hardware_tag"] != record["verifier"].get("hardware_tag")):
        raise ValueError("复验工况缺少计划摘要或硬件不一致")
    experiment_scope.validate(scope)
    return canonical_sha256([scope, plan_sha, record["environment_sha256"], record["devices"],
                             record["runtime_versions"], record["workload_sha256"]])


def _verified_scope(plan, record):
    scope = experiment_scope.scope(plan)
    declared = _declared_scope(record)
    if any(scope[k] is not None and scope[k] != v for k, v in declared.items()):
        raise ValueError("复验工况与提交、验证者或负载不一致")
    if not all(scope[k] for k in declared):
        return {}  # Historical callers with no measured node cannot certify the device group.
    if plan["node"].get("agent_id") != record["verifier"]["agent_id"]:
        raise ValueError("复验计划与验证者身份不一致")
    if (plan.get("devices") != record["devices"]
            or canonical_sha256(plan["environment"]) != record["environment_sha256"]
            or plan["environment"]["runtime"].get("versions", {}) != record["runtime_versions"]
            or workload_sha256(plan) != record["workload_sha256"]):
        raise ValueError("本机计划与复验工况冲突")
    return scope


def verification_execution(plan, record):
    """New plans use evidence.save's exact JSON format. Legacy reads verify the original bytes."""
    scope = _verified_scope(plan, record)
    if not scope:
        return {}
    saved = json.dumps(plan, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    if hashlib.sha256(saved.encode()).hexdigest() != record["evidence_digests"]["files"].get("plan.json"):
        raise ValueError("新复验工况与计划摘要不符")
    declared = _declared_scope(record)
    return dict(schema_version=5, execution={k: v for k, v in scope.items() if k not in declared},
                execution_sha256=_bound_execution(record, scope))


def _default_runs_dir(base: Path) -> Path:
    hub_mod = sys.modules.get("rsi_lab.hub")
    root = hub_mod.ROOT if hub_mod is not None else ROOT
    if base == root / "hub":
        return Path(node.load_config()["runs_dir"])
    return base.parent / "runs"


def verification_scope(record, base, *, runs_dir=None):
    """Read a validated verification. Never infer an old mapping from today's node."""
    if "execution" in record:
        return dict(_declared_scope(record), **record["execution"])
    files = (record.get("evidence_digests") or {}).get("files", {})
    if not files.get("plan.json") or ".local-hubs" in base.parts:
        return {}
    runs = Path(runs_dir) if runs_dir is not None else _default_runs_dir(base)
    run = runs / node.sanitize_id(record["run_id"], "run")
    plan_path = run / "plan.json"
    if (runs.is_symlink() or run.is_symlink() or plan_path.is_symlink() or not plan_path.is_file()
            or ((run / "scope.json").exists() and review_parent(run, {}))):
        return {}
    # Another node may have used the same run name. Require the original bytes.
    raw = plan_path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != files["plan.json"]:
        manifest = run / "manifest.json"
        if manifest.is_file() and not manifest.is_symlink() and digest(manifest) == files.get("manifest.json"):
            raise ValueError("复验原件的计划摘要不一致")
        return {}
    plan = json.loads(raw)
    if review_parent(run, plan):
        return {}
    if plan.get("verification_of") != record["submission_id"]:
        raise ValueError("本机计划与复验提交编号冲突")
    return _verified_scope(plan, record)


def validate_verification_record(record, submission):
    if record["submission_id"] != submission["submission_id"]:
        raise ValueError("验证记录与提交编号不匹配")
    if record["patch_sha256"] != submission["patch_sha256"]:
        raise ValueError(f"验证记录 {record['verify_id']} 的补丁哈希与提交不一致")
    if record.get("schema_version", 1) >= 2 and workload_sha256(record["workload"]) != record["workload_sha256"]:
        raise ValueError(f"验证记录 {record['verify_id']} 的 Workload 哈希校验失败")
    if record.get("schema_version", 1) >= 3:
        if any(record[k] != submission[k] for k in ("task_id", "base_commit", "host_commit", "flag")):
            raise ValueError("验证记录与提交的任务、基线或开关不一致")
        author = submission["author"]
        verifier = record["verifier"]
        expected_indep = (verifier["node_id"] != author["node_id"]) or (
            verifier["agent_id"] != author["agent_id"]
        )
        if record.get("independent") is not expected_indep:
            raise ValueError(f"验证记录 {record['verify_id']} 的 independent 标记与作者/验证者身份不符")
        ev = record.get("evidence_digests") or {}
        if (
            ev.get("files", {}).get("candidate.patch") != record["patch_sha256"]
            or ev.get("files", {}).get("result.json") != record["result_sha256"]
            or ev.get("files", {}).get("manifest.json") != record["manifest_sha256"]
            or not ev.get("arm_jsonl")
        ):
            raise ValueError(f"验证记录 {record['verify_id']} 的证据摘要链不完整或不一致")
        if record.get("attribution_verdict") is not None and not record.get("attribution_sha256"):
            raise ValueError(f"验证记录 {record['verify_id']} 缺少 L4 归因摘要 attribution_sha256")
    if record.get("schema_version", 1) >= 5 or "execution" in record or "execution_sha256" in record:
        extra = record.get("execution")
        declared = _declared_scope(record)
        if (record.get("schema_version") != 5 or not isinstance(extra, dict)
                or extra.keys() & declared.keys()
                or record.get("execution_sha256") != _bound_execution(record, dict(declared, **extra))):
            raise ValueError("复验工况摘要不一致")
    if record.get("serving_smoke") is not None:
        smoke = record["serving_smoke"]
        validate_serving_smoke(smoke)
        if smoke.get("patch_sha256") not in (None, submission["patch_sha256"]):
            raise ValueError(f"验证记录 {record['verify_id']} 的 Serving Smoke 补丁摘要与提交不一致")


_HARD_VERDICTS = ("reject_tokens", "regression", "patch_regression", "patch_tokens")
_INSTABILITY_VERDICTS = ("unstable_reference", "unstable_baseline")


def _expected_mismatch_verdict(stopped_at, protocol, blocks):
    if (
        not isinstance(stopped_at, str)
        or protocol not in ("legacy", "patch", "switch")
        or type(blocks) is not int
        or blocks < 1
    ):
        return None
    try:
        arms = _arm_schedule(blocks, protocol)
    except ValueError:
        return None
    if stopped_at not in arms[1:]:
        return None
    if _is_candidate_arm(stopped_at):
        return "reject_tokens"
    if stopped_at == "R1":
        return "unstable_reference"
    if stopped_at == "AA0" or (protocol == "patch" and stopped_at == "00-0-B0"):
        return "patch_tokens"
    return "unstable_baseline"


def classify_result(record, *, protocol=None, blocks=None, action=None):
    """Classify a run/verification record as ok, baseline_instability, or candidate_failure.

    Fail closed: candidate hard vetoes always win, and missing, unknown, or
    contradictory mismatch evidence falls back to candidate_failure.
    """
    if not isinstance(record, dict) or not record:
        return "ok"
    verdict = record.get("verdict")
    if (
        verdict in _HARD_VERDICTS
        or record.get("attribution_verdict") in ("correctness_failed", "not_activated")
        or (record.get("serving_smoke") or {}).get("status") == "fail"
    ):
        return "candidate_failure"
    mismatches = record.get("mismatches_count")
    if verdict in _INSTABILITY_VERDICTS:
        if type(mismatches) is not int or mismatches <= 0:
            return "candidate_failure"
        proto = protocol if protocol is not None else record.get("protocol")
        if (action == "reuse" and proto == "patch") or (action not in (None, "reuse") and proto == "switch"):
            return "candidate_failure"
        if blocks is None:
            blocks = (record.get("workload") or {}).get("blocks")
        if _expected_mismatch_verdict(record.get("stopped_at"), proto, blocks) == verdict:
            return "baseline_instability"
        return "candidate_failure"
    if mismatches:
        return "candidate_failure"
    return "ok"


def _failed(v, *, protocol=None, blocks=None, action=None):
    return classify_result(v, protocol=protocol, blocks=blocks, action=action) == "candidate_failure"


def _opportunity_key(opp):
    def norm(value):
        return " ".join(value.casefold().split())

    return (opp["phase"], norm(opp["target"]).removeprefix("vllm_ascend/"),
            norm(opp.get("method", "")), norm(opp["hypothesis"]), canonical_sha256(scenario(opp["workload"])), opp.get("baseline_commit"))


def _preferred_opportunities(opps):
    # Offline publication can race. Prefer a linked task, then choose one stable winner.
    preferred = {}
    for o in sorted(opps, key=lambda o: (not o.get("linked_task_id"), o["created_at"], o["opportunity_id"])):
        if o["status"] != "dismissed":
            preferred.setdefault(_opportunity_key(o), o)
    return preferred


def validate_review_record(record, submission):
    if record["submission_id"] != submission["submission_id"]:
        raise ValueError("审查记录与提交编号不匹配")
    if record["patch_sha256"] != submission["patch_sha256"]:
        raise ValueError(f"审查记录 {record['review_id']} 的补丁哈希与提交不一致")
