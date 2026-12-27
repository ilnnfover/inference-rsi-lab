"""只读解释冻结的 Decode TPOT 门槛。端点估算不参与正式判定。"""

import argparse
import json
import math
import re
from pathlib import Path
from statistics import mean, median

import lab
from rsi_lab.core import evidence
from rsi_lab.core.alignment import percentile

# This worker resumes once per batch after enqueue (one warmup, then N rounds).
# A different runner needs its own proof. elapsed_s also exists on the per-request path.
_BATCH_WORKER = "977becc22472400f44966f1a0bc9dd4149984f498fdf9d30198f1030595acec8"
_TOL = 4 * math.ulp(1.0)
_STAGES = ("首 token 错开", "全员活跃", "收尾")
_HINTS = ("先查混合调度", "核对匹配窗口的逐卡跟踪", "核对末批完成时序")


def _field(value):
    return str(value) if value is not None and re.fullmatch(r"[\w.+-]+", str(value)) else "缺证"


def _scope(run, plan, labels, files):
    env = plan.get("environment", {})
    engine = plan.get("engine", {})
    independent = plan.get("confirmation_decision", {}).get("independent")
    role = "独立复验" if independent is True else "自验" if independent is False else "身份缺证"
    mapping = env.get("runtime", {}).get("logical_to_physical", {})
    devices = plan.get("devices", "")
    cards = ", ".join(f"{k}→{_field(mapping.get(k))}" for k in devices.split(",") if k.isdigit())
    lines = [
        f"父提交 {_field(env.get('commit'))} · 宿主 {_field(env.get('host_commit'))} · {role}",
        f"{_field(Path(engine.get('model', '')).name)} {_field(engine.get('dtype'))} "
        f"TP{_field(engine.get('tensor_parallel_size'))} · {plan['batch']} × "
        f"{_field(plan['input_len'])} → {plan['output_len']} · 逻辑→物理卡 {cards or '缺证'}",
    ]
    required = {"arms.json", "change.json"}
    for label in labels:
        required.update((f"{label}.settings.json", f"{label}.command.json"))
    if not required <= files or not env.get("commit"):
        return [*lines, "实测启动配置、目标开关及命中缺证"], False
    arms = lab.read(run / "arms.json")
    if arms["reference"] != plan.get("baseline", arms["reference"]):
        raise ValueError("干净参考与计划冲突")
    for label in labels:
        cmd = lab.read(run / f"{label}.command.json")
        key = "reference" if label in ("R0", "R1") else "B1" if evidence.candidate(label) else "B0"
        if (cmd["devices"] != devices or cmd["commit"] != env["commit"] or cmd["exit_code"] != 0
                or cmd["cmd"][3] != label or lab.read(run / f"{label}.settings.json") != arms[key]):
            raise ValueError("启动记录与冻结条件冲突")
    enabled = {}
    for key in ("reference", "B0", "B1"):
        options = arms[key]
        enabled[key] = {k for k, v in options["env"].items()
                        if v == "1" and re.fullmatch(r"VLLM_HUST_[A-Z0-9_]+", k)}
        enabled[key].update(k for k, v in options["additional_config"].items()
                            if v is True and re.fullmatch(r"[a-z][a-z0-9_]*", k))
    flag = lab.read(run / "change.json").get("flag")
    if (not isinstance(flag, str) or enabled["B1"] - enabled["B0"] != {flag}
            or enabled["B0"] - enabled["B1"]):
        flag = "缺证"
    settings = " · ".join(f"{k}={','.join(sorted(v)) or '无'}" for k, v in enabled.items())
    lines.append(f"开启 {settings} · 唯一目标 {flag} · 命中缺证")
    return lines, True


def _intervals(run, plan, labels, files):
    env = plan.get("environment", {})
    if (plan["batch"] < 2 or env.get("runner") != _BATCH_WORKER
            or env.get("code", {}).get("worker.py") != _BATCH_WORKER):
        return {}, "多请求共用计时起点缺证，核对 worker 版本"
    stages = {}
    for label in labels:
        log = f"{label}.log"
        if log not in files or re.findall(
            r"\[scheduler\.py:\d+\] setting pause state to (\w+)", (run / log).read_text()
        ) != ["PAUSED_ALL", "UNPAUSED"] * (plan["rounds"] + 1):
            return {}, f"{label} 共用计时起点缺证，核对预热及各轮暂停和恢复日志"
        for i, line in enumerate((run / f"{label}.jsonl").read_text().splitlines()):
            requests = json.loads(line)["requests"]
            f = [r["ttft_s"] for r in requests]
            e = [r["e2e_s"] for r in requests]
            if min(e) <= max(f):
                return {}, f"{label} 第{i+1}轮无共同活跃区间"
            terms = max(f) - mean(f), min(e) - max(f), mean(e) - min(e)
            n = plan["output_len"] - 1
            tpot = mean((r["e2e_s"] - r["ttft_s"]) / n for r in requests)
            if not math.isclose(sum(terms), tpot * n, rel_tol=1e-12):
                raise ValueError("区间无法还原 TPOT")
            stages[label, i] = terms
    return stages, ""


def _p95(ratios, pairs, rounds):
    # Keep the original round index even when multiple deviations are equal.
    ordered = sorted(range(len(ratios)), key=lambda i: abs(ratios[i] - 1))
    position = (len(ordered) - 1) * .95
    points = []
    for index in range(math.floor(position), math.ceil(position) + 1):
        i = ordered[index]
        block, row = divmod(i, rounds)
        points.append((*pairs[block], row, ratios[i] - 1, 1 - abs(position - index)))
    return percentile([abs(x - 1) for x in ratios], .95), points


def _contributions(points, stages, threshold):
    parts = [0., 0., 0.]
    for left, right, i, _, weight in points:
        a, b = stages[left, i], stages[right, i]
        delta = sum(b) - sum(a)
        if not delta:
            continue
        scale = math.copysign(weight, delta) / sum(a)
        for j in range(3):
            parts[j] += scale * (b[j] - a[j])
    if not math.isclose(sum(parts), threshold, abs_tol=1e-12):
        raise ValueError("贡献无法还原正式噪声")
    return parts


def _middle(stages, groups, result, plan):
    def ratios(left, right):
        return [stages[right, i][1] / stages[left, i][1] for i in range(plan["rounds"])]

    def gain(a, b):
        return 1 - median(ratios(a, b))

    floor = plan["noise_floor"]
    noise = {key: percentile([abs(r - 1) for a, b in pairs for r in ratios(a, b)], .95)
             for key, pairs in groups.items()}
    effect = median(gain(p["baseline"], p["candidate"]) for p in result["pairs"])
    lines = [f"中段估算收益 {effect:+.5%} · 自身噪声 {max(floor, *noise.values()):.5%} · "
             + " · ".join(f"{k} P95 {v:.5%}" for k, v in noise.items()) + " · 调度步数缺证"]
    if "R0/R1" in groups:
        off = groups["OFF/OFF"]
        shifts = gain("R0", off[0][0]), gain("R1", off[-1][1])
        limit = max(floor, noise["R0/R1"])
        if any(abs(d) - limit > _TOL for d in shifts):
            lines.append(f"中段参考一致性警告，首末 OFF 相对参考 {shifts[0]:+.5%}、"
                         f"{shifts[1]:+.5%}，界线 {limit:.5%}，保留原判定")
    return lines


def explain(run: Path) -> str:
    """复核已完成的本机复验，返回人可读摘要。原件冲突或中止时禁止展示收益。"""
    result = lab.validate_result(run)
    plan, files = lab.read(run / "plan.json"), lab.read(run / "manifest.json").keys()
    if (plan["mode"] != "live" or plan["phase"] != "decode" or "pairs" not in result
            or plan["output_len"] < 2):
        raise SystemExit(f"缺少完整 Decode 配对，原判定 {result['verdict']}，停止解释")
    protocol = plan.get("protocol", "legacy")
    labels = lab.schedule(plan["blocks"], protocol)
    required = {"plan.json", "result.json", *(f"{k}.jsonl" for k in labels)}
    if protocol != "legacy":
        required.update(("change.json", "candidate.patch", "arms.json"))
    if not required <= files:
        raise ValueError("正式原件未绑定")
    lines, complete = _scope(run, plan, labels, files)
    stages, hint = (_intervals(run, plan, labels, files) if complete
                    else ({}, "启动记录缺证，核对逐臂配置"))
    off = [p["baseline"] for p in result["pairs"]]
    groups = {} if protocol == "switch" else {"R0/R1": [("R0", "R1")]}
    groups["OFF/OFF"] = ([("AA0", "AA1")] if protocol == "legacy"
                         else list(zip(off[::2], off[1::2], strict=True)))
    floor, threshold = plan["noise_floor"], result["noise"]["tpot_s"]
    lines.append(f"{protocol} · {result['verdict']} · TPOT 收益 {result['gains']['tpot_s']:+.5%} "
                 f"· 下限 {floor:.5%} · 正式噪声 {threshold:.5%}")
    used = ["下限"] if threshold - floor <= _TOL else []
    hints = []
    for key, pairs in groups.items():
        source = "reference" if key == "R0/R1" else "off"
        ratios = result["baseline_check"][source + "_calibration"]["tpot_s"]
        value, points = _p95(ratios, pairs, plan["rounds"])
        lines.append(f"{key} {len(ratios)} 对 P95 {value:.5%} · " + " + ".join(
            f"{a}/{b} 第{i + 1}轮 {d:+.5%} × {100 * w:.6g}%" for a, b, i, d, w in points))
        if abs(value - threshold) <= _TOL:
            used.append(key)
            if stages and "下限" not in used:
                parts = _contributions(points, stages, threshold)
                lines.append(f"{key} 贡献（百分点） " + " · ".join(
                    f"{k} {100*v:+.5f}" for k, v in zip(_STAGES, parts, strict=True)))
                hints.append(f"{key} {_HINTS[parts.index(max(parts))]}")
    lines.append("采用 " + "、".join(used) + ("（并列，不相加）" if len(used) > 1 else ""))
    if stages:
        lines.extend(_middle(stages, groups, result, plan))
    if "下限" in used:
        hint = "实测未越过下限，不分摊" + (f"，{hint}" if not stages else "")
    return "\n".join([*lines, "排查 · " + " · ".join(hints or [hint])])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path, help="本机原件目录，校验失败或无完整配对时非零退出")
    try:
        print(explain(parser.parse_args().run))
    except (OSError, ValueError, KeyError, TypeError, IndexError, AttributeError, ArithmeticError):
        parser.error("复算失败，请核对原件清单、逐臂记录及冻结结果")
