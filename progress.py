"""Read-only local experiment guidance and opt-in failure notes."""

import json
import shlex
from pathlib import Path

import node
from evidence import digest, save, validate_files


def _read(path):
    if not path.is_file():
        return {}
    data = json.loads(path.read_text())
    if not isinstance(data, dict):
        raise TypeError(f"记录格式错误 {path.name}")
    return data


def _last_error(run):
    path = run / "failures.jsonl"
    last = {}
    if path.is_file():
        with path.open() as log:
            for line in log:
                try:
                    row = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if isinstance(row, dict):
                    last = row
    return last


def _device_owner(plan, locks_dir):
    # Advisory snapshot only. Never create, acquire or release locks during inspection.
    for device in plan.get("devices", "").split(","):
        if not device.isdecimal():
            continue
        path = Path(locks_dir) / f"npu-{device}.lock"
        try:
            info = json.loads(path.read_text())
            if (isinstance(info, dict) and isinstance(info.get("pid"), int)
                    and Path(f"/proc/{info['pid']}").exists()):
                return info
        except (OSError, ValueError):
            continue
    return {}


def _retry_command(run, plan):
    name = run.name[:52] + "-retry"
    index = 1
    while (run.parent / name).exists():
        index += 1
        name = f"{run.name[:52]}-retry{index}"
    if plan.get("verification_of"):
        return ["verify-submission", plan["verification_of"], "--run", name]
    if plan.get("combination"):
        return ["combine", *[p["id"] for p in plan["combination"]], "--run", name]
    args = ["profile", name]
    for key in ("phase", "batch", "input_len", "output_len", "decode_steps", "primary", "rounds",
                "blocks", "noise_floor", "devices", "workspace"):
        if plan.get(key) is not None:
            args.extend(["--" + key.replace("_", "-"), str(plan[key])])
    if plan.get("phase") == "prefill" and plan.get("profile_rounds"):
        args.extend(["--profile-rounds", str(plan["profile_rounds"])])
    if plan.get("task_id"):
        args.extend(["--task", plan["task_id"]])
    return args


def measurement_started(run):
    markers = ("arms.json", "R0.settings.json", "R0.jsonl", "R0.log", "result.json", "manifest.json")
    return any((run / name).exists() for name in markers)


def _next(run, locks_dir, verifications):
    plan = _read(run / "plan.json")
    change = _read(run / "change.json")
    diagnosis = _read(run / "diagnosis.json")
    workspace = ["--workspace", plan["workspace"]] if plan.get("workspace") else []

    parent = plan.get("environment", {}).get("local_parent")
    prefix = ["local", node.sanitize_id(parent)] if parent else []

    def step(stage, reason, args=None, npu=False):
        return {
            "run": run.name, "stage": stage, "reason": reason, "needs_npu": npu,
            "command": shlex.join(["python", "lab.py", *prefix, *args]) if args else None,
        }

    if plan.get("mode") == "replay":
        return step("done", "离线回放结束")
    if (run / "manifest.json").exists():
        manifest = _read(run / "manifest.json")
        validate_files(run, {name: manifest[name] for name in ("plan.json", "result.json")})
        result = _read(run / "result.json")
        verdict = result["verdict"]
        if verdict != "review_signal":
            return step("done", f"已判定 {verdict}，可生成本地复盘草稿", ["learn", run.name, "--draft"])
        record = verifications.get((plan.get("verification_of"), run.name), {})
        if record and record["manifest_sha256"] != digest(run / "manifest.json"):
            return step("inspect", "复验记录与本地证据不一致")
        attribution = _read(run / "attribution.json")
        if attribution and attribution.get("evidence", {}).get("manifest_sha256") != digest(run / "manifest.json"):
            return step("inspect", "归因记录与本地证据不一致")
        if attribution or record.get("attribution_verdict"):
            decision = attribution.get("verdict") or record["attribution_verdict"]
            draft = ["learn", run.name, "--draft"] if decision in ("not_activated", "correctness_failed") else None
            return step("done", f"归因已完成 {decision}", draft)
        p = result.get("sign_test_p")
        if type(p) not in (int, float) or not 0 <= p <= 1:
            return step("inspect", "缺少有效的符号检验结果")
        if p > 0.05 or plan.get("blocks", 0) < 5:
            return step("retest", "初筛信号未达确认门槛，归因不能确认提速。先检查噪声，再用新编号预设至少五组复验")
        if plan.get("combination"):
            return step("attest", "复核各开关的双卡证据后用 advance-baseline 确认新工作区")
        return step("attest", "准备双卡归因文件后执行，已有证据可直接使用",
                    ["attest", run.name, "--evidence", str(run / "l4.json")])
    holder = _device_owner(plan, locks_dir)
    if holder.get("run") == run.name:
        return step("running", "本轮正在占用设备，等待当前进程结束")
    if measurement_started(run):
        return step("interrupted", "计时已开始但缺少完整结案记录，保留现场并使用新编号",
                    _retry_command(run, plan), True)
    if plan.get("verification_of") or plan.get("combination"):
        return step("retry", "隔离工作区实验未进入计时，用新编号重试", _retry_command(run, plan), True)
    if not (run / "inputs.json").is_file() and plan:
        return step("retry", "尚未完成采集交接，检查运行环境并保留原始数据", _retry_command(run, plan), True)
    if not plan and not (run / "ask-msagent.md").is_file():
        return step("inspect", "实验计划未生成，检查失败记录", ["learn", run.name, "--draft"])
    if not diagnosis.get("target"):
        if diagnosis.get("missing") or diagnosis.get("observation"):
            return step("diagnose", "补充缺失的诊断证据并填写目标")
        return step("diagnose", "分析采集数据，或手动填写 diagnosis.json", ["diagnose", run.name, *workspace])
    if not plan:
        return step("done", "离线分析完成")
    if not (run / "review.json").is_file():
        return step("check", "填写 change.json 的开关、动作与查重说明后检查", ["check", run.name, *workspace])
    if change.get("numerical_passed") is not True or not all(
        str(change.get(key) or "").strip() for key in ("change", "test")
    ):
        return step("implement", "完成候选实现与数值测试，记录 change、test 和 numerical_passed")
    command = ["verify", run.name, *workspace]
    if holder:
        return step("waiting", "设备占用记录显示其他实验仍在运行，释放后重试", command, True)
    return step("verify", "完成前置检查，可使用原编号开始计时", command, True)


def next_runs(root, name, locks_dir, records):
    paths = [root / node.sanitize_id(name, "run")] if name else sorted(root.glob("*"))
    verifications = {(v.get("submission_id"), v["run_id"]): v for v in records if v.get("run_id")}
    rows = []
    for run in paths:
        if run.is_symlink() or not run.is_dir() or run.name.startswith("."):
            continue
        if not any((run / f).is_file() for f in ("plan.json", "ask-msagent.md", "failures.jsonl")):
            continue
        try:
            rows.append(_next(run, locks_dir, verifications))
        except (OSError, ValueError, TypeError, KeyError) as exc:
            rows.append({"run": run.name, "stage": "inspect", "reason": str(exc),
                         "needs_npu": False, "command": None})
    if name and not rows:
        raise ValueError(f"未找到实验 {name}")
    return rows


def draft_lesson(run):
    """Keep one editable note outside the run's immutable manifest."""
    dest = run.parent / ".drafts" / f"{run.name}.json"
    if dest.exists():
        return dest
    plan = _read(run / "plan.json")
    diagnosis = _read(run / "diagnosis.json")
    result = _read(run / "result.json")
    change = _read(run / "change.json")
    attribution = _read(run / "attribution.json")
    facts = []
    if result:
        facts.append({"kind": result["verdict"], "source": "result.json",
                      "mismatches": len(result.get("mismatches", [])), "arm": result.get("stopped_at")})
    if change.get("numerical_passed") is False:
        facts.append({"kind": "correctness_failed", "source": "change.json"})
    if attribution:
        facts.append({"kind": attribution["verdict"], "source": "attribution.json"})
        for rank, counts in attribution.get("evidence", {}).get("ranks", {}).items():
            if counts.get("fallback"):
                facts.append({"kind": "fallback", "rank": rank, "count": counts["fallback"],
                              "source": "attribution.json"})
    error = _last_error(run)
    if error:
        message = str(error.get("error", ""))
        if "占用" in message or "抢锁" in message:
            kind = "device_busy"
        elif "NPU 不可用" in message or "npu-smi" in message or "缺卡" in message:
            kind = "device_unavailable"
        else:
            kind = "execution_error"
        facts.append({"kind": kind, "stage": error.get("stage"), "source": "failures.jsonl"})
    if not facts:
        raise ValueError("没有可复盘的结果或失败记录")
    draft = {
        "run": run.name, "phase": plan.get("phase"), "target": diagnosis.get("target", ""),
        "evidence_dir": str(run), "observations": facts, "cause": "",
        "applies_when": "", "retry_when": "",
    }
    dest.parent.mkdir(exist_ok=True)
    try:
        save(dest, draft)
    except FileExistsError:
        pass
    return dest
