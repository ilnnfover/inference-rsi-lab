"""Hub record formats, workload contracts and evidence validation.

These helpers use explicit paths or values and never select the active Hub.
"""

import datetime as dt
import hashlib
import json
import math
import re
from pathlib import Path

from rsi_lab.core import node
from rsi_lab.runs import MIN_CONFIRM_BLOCKS, SCREEN_BLOCKS, digest

OPP_PRIORITIES = ("high", "medium", "low")
# Earlier records remain readable but cannot establish an Agent stage timeline.
TIMED_SUBMISSION_VERSION = 5
TIMED_VERIFICATION_VERSION = 4
SUBMISSION_DOCUMENTS = ("diagnosis", "change", "review")
CANDIDATE_FILES = ("plan.json", "diagnosis.json", "change.json", "review.json", "inputs.json")
WORKLOAD_KEYS = (
    "phase",
    "batch",
    "input_len",
    "output_len",
    "decode_steps",
    "primary",
    "rounds",
    "blocks",
    "noise_floor",
)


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


def canonical_bytes(obj):
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False).encode()


def canonical_sha256(obj):
    return hashlib.sha256(canonical_bytes(obj)).hexdigest()


def canonical_workload(data):
    """Normalize and validate all comparable workload contract fields."""
    phase = data.get("phase")
    if phase not in ("prefill", "decode"):
        raise ValueError(f"Workload 阶段必须为 prefill 或 decode，实际为 {phase!r}")
    out = {
        "phase": phase,
        "batch": int(data["batch"]),
        "input_len": int(data["input_len"]),
        "output_len": int(data["output_len"]),
        "decode_steps": None if phase == "prefill" else int(data["decode_steps"]),
        "primary": str(data["primary"]),
        "rounds": int(data["rounds"]),
        "blocks": int(data["blocks"]),
        "noise_floor": float(data["noise_floor"]),
    }
    valid_primaries = (
        {"ttft_s", "input_tokens_per_s"} if phase == "prefill" else {"tpot_s", "output_tokens_per_s"}
    )
    if out["primary"] not in valid_primaries:
        raise ValueError(f"Workload 主指标 {out['primary']!r} 与阶段 {phase} 不一致")
    if (
        out["batch"] < 1
        or out["input_len"] < 1
        or out["output_len"] < 1
        or out["rounds"] < 3
        or out["blocks"] < 1
        or not 0 <= out["noise_floor"] < 1
    ):
        raise ValueError(f"无效 Workload 参数: {out}")
    if phase == "prefill" and out["primary"] == "input_tokens_per_s" and out["output_len"] != 1:
        raise ValueError("Prefill 以 input_tokens_per_s 为主指标时要求 output_len=1")
    if phase == "decode" and (out["output_len"] < 2 or not 1 <= out["decode_steps"] < out["output_len"]):
        raise ValueError(f"Decode workload 要求 output_len>=2 且 1 <= decode_steps < output_len: {out}")
    return out


def workload_sha256(workload):
    return canonical_sha256(canonical_workload(workload))


def scenario(workload):
    """Identity of the inference problem. Keep the full hash for immutable run evidence."""
    wl = canonical_workload(workload)
    return {k: v for k, v in wl.items() if k not in ("blocks", "rounds", "noise_floor")}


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


def submission_binding_sha256(meta):
    """Cryptographically bind patch, commits, contributors, workload, env, evidence digests, and dev_result."""
    payload = {
        "submission_id": meta["submission_id"],
        "task_id": meta["task_id"],
        "submission_kind": meta["submission_kind"],
        "base_commit": meta["base_commit"],
        "host_commit": meta["host_commit"],
        "patch_sha256": meta["patch_sha256"],
        "patch_bytes": meta["patch_bytes"],
        "flag": meta["flag"],
        "action": meta["action"],
        "target": meta["target"],
        "method": meta["method"],
        "author": meta["author"],
        "contributors": meta.get("contributors"),
        "workload_sha256": meta["workload_sha256"],
        "plan_sha256": meta["plan_sha256"],
        "environment_sha256": meta["environment_sha256"],
        "review_sha256": meta["review_sha256"],
        "change_sha256": meta["change_sha256"],
        "diagnosis_sha256": meta["diagnosis_sha256"],
        "evidence_digests": meta["evidence_digests"],
        "dev_result": meta["dev_result"],
    }
    if meta.get("schema_version", 1) >= TIMED_SUBMISSION_VERSION:
        payload.update(schema_version=meta["schema_version"], source_run=meta["source_run"],
                       submitted_at=meta["submitted_at"])
    return canonical_sha256(payload)


def _inline_sha256(meta):
    return canonical_sha256({name: meta[name] for name in SUBMISSION_DOCUMENTS})


def _matches_legacy_document(document, expected):
    # Old submissions bind file bytes. Try common writer formats, but require
    # an exact digest match even when the original file was edited by hand.
    for options in ({"indent": 2}, {"separators": (",", ":")}, {}, {"indent": 4}):
        for ascii_only in (False, True):
            raw = json.dumps(document, ensure_ascii=ascii_only, allow_nan=False, **options).encode()
            for suffix in (b"\n", b"", b"\r\n"):
                if hashlib.sha256(raw + suffix).hexdigest() == expected:
                    return True
    return False


def _validate_submission_documents(meta):
    evidence = meta["evidence_digests"]
    for name in SUBMISSION_DOCUMENTS:
        expected = meta[f"{name}_sha256"]
        if not isinstance(meta.get(name), dict) or evidence["files"].get(f"{name}.json") != expected:
            raise ValueError(f"提交 {name} 证据校验失败")
        if "inline_sha256" not in evidence and not _matches_legacy_document(meta[name], expected):
            raise ValueError(f"提交 {name} 内容校验失败，无法还原旧版文件摘要，请用原始实验文件重新提交")
    if "inline_sha256" in evidence and _inline_sha256(meta) != evidence["inline_sha256"]:
        raise ValueError("提交内嵌证据校验失败")


def review_binding_sha256(record):
    payload = {
        "schema_version": record["schema_version"],
        "review_id": record["review_id"],
        "submission_id": record["submission_id"],
        "task_id": record["task_id"],
        "patch_sha256": record["patch_sha256"],
        "reviewer": record["reviewer"],
        "independent": record["independent"],
        "verdict": record["verdict"],
        "summary": record["summary"],
        "findings": record["findings"],
        "correctness_risk": record["correctness_risk"],
        "guard_check": record["guard_check"],
    }
    return canonical_sha256(payload)


def verification_binding_sha256(record):
    """Cryptographically bind a verification outcome to patch, verifier, workload, env, and all evidence."""
    payload = {
        "verify_id": record["verify_id"],
        "submission_id": record["submission_id"],
        "task_id": record["task_id"],
        "patch_sha256": record["patch_sha256"],
        "base_commit": record["base_commit"],
        "host_commit": record["host_commit"],
        "flag": record["flag"],
        "verifier": record["verifier"],
        "independent": record["independent"],
        "workload_sha256": record["workload_sha256"],
        "environment_sha256": record["environment_sha256"],
        "manifest_sha256": record["manifest_sha256"],
        "result_sha256": record["result_sha256"],
        "evidence_digests": record["evidence_digests"],
        "verdict": record["verdict"],
        "primary": record["primary"],
        "gains": record["gains"],
        "median": record["median"],
        "noise": record["noise"],
        "block_gains": record["block_gains"],
        "baseline_check_verdict": record["baseline_check_verdict"],
        "sign_test_p": record["sign_test_p"],
        "mismatches_count": record["mismatches_count"],
        "requests": record["requests"],
    }
    if record.get("schema_version", 1) >= TIMED_VERIFICATION_VERSION:
        payload.update(schema_version=record["schema_version"], run_id=record["run_id"],
                       verified_at=record["verified_at"])
    return canonical_sha256(payload)


def attribution_binding_sha256(record):
    """Cryptographically bind post-measurement L4 attribution verdict to the verified run."""
    payload = {
        "verify_id": record["verify_id"],
        "submission_id": record["submission_id"],
        "patch_sha256": record["patch_sha256"],
        "manifest_sha256": record["manifest_sha256"],
        "result_sha256": record["result_sha256"],
        "attribution_verdict": record["attribution_verdict"],
        "attribution_sha256": record["attribution_sha256"],
    }
    return canonical_sha256(payload)


def _parse_ts(text):
    return dt.datetime.fromisoformat(text)


def is_claim_expired(claim, *, now=None):
    expires = claim.get("expires_at")
    if not expires:
        return False
    ref = now or dt.datetime.now(dt.timezone.utc)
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
        from tools.quick.quick_graphs import DEFAULT, compact_sizes

        # The exact union depends on the local control workloads. The portable
        # record must at least cover the source batch, including its mixed tail.
        sizes = quick["compact_graphs"]
        if (quick.get("fast_start") is not True or not isinstance(sizes, list) or not sizes
                or any(type(n) is not int or n not in DEFAULT for n in sizes)
                or sizes != sorted(set(sizes)) or sizes == DEFAULT
                or not set(compact_sizes([workload])).issubset(sizes)):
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
        if record.get("binding_sha256") != verification_binding_sha256(record):
            raise ValueError(f"验证记录 {record['verify_id']} 绑定校验失败（疑似结果被篡改）")
        if record.get("attribution_verdict") is not None and (
            not record.get("attribution_sha256")
            or record.get("attribution_binding_sha256") != attribution_binding_sha256(record)
        ):
            raise ValueError(f"验证记录 {record['verify_id']} 的 L4 归因绑定校验失败（疑似归因被篡改）")


def _failed(v):
    return (bool(v.get("mismatches_count"))
            or v.get("verdict") in ("reject_tokens", "regression", "patch_regression", "patch_tokens")
            or v.get("attribution_verdict") in ("correctness_failed", "not_activated"))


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
    if record.get("review_binding_sha256") != review_binding_sha256(record):
        raise ValueError(f"审查记录 {record['review_id']} 绑定校验失败（疑似被篡改）")
