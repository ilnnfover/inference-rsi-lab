"""Local, file-based handoff between msAgent, Coding Agent and the experiment runner."""

import argparse
import datetime as dt
import json
import os
import re
import shutil
import subprocess
from pathlib import Path

from evidence import analyze, compare, digest, save

ROOT = Path(__file__).resolve().parent
RUNS = ROOT / "runs"
SKILL = ROOT / ".agents/skills/ascend-inference-loop"
EXAMPLE = ROOT / "examples/prefill"
HOST = Path("/root/npu-stack/git/vllm-partial")
ENGINE = Path(os.environ.get("ASCEND_QWEN_SOURCE", ROOT / "engine")).resolve()
MCP = Path(os.environ.get("MSPROF_PYTHON", "/root/.venvs/msprof-mcp/bin/python"))


def read(path):
    return json.loads(path.read_text())


def now():
    return dt.datetime.now(dt.timezone.utc).isoformat()


def git(repo, *args):
    return subprocess.check_output(["git", "-C", repo, *args])


def snapshot(plan):
    if git(ENGINE, "ls-files", "--others", "--exclude-standard").strip():
        raise ValueError("请先用 git add -N 标记引擎新增文件，使其进入补丁")
    model = Path(plan["engine"]["model"])
    weights = {p.name: [p.stat().st_size, p.stat().st_mtime_ns] for p in model.glob("*.safetensors")}
    if not weights:
        raise ValueError("缺少模型权重")
    return {
        "source": str(ENGINE),
        "commit": git(ENGINE, "rev-parse", "HEAD").decode().strip(),
        "host_commit": git(HOST, "rev-parse", "HEAD").decode().strip(),
        "model_files": {
            n: digest(model / n) for n in ["config.json", "tokenizer.json", "chat_template.jinja"]
        },
        "weights_stat": weights,
        "runner": digest(ROOT / "worker.py"),
        "launcher": digest(ROOT / "launch.sh"),
    }


def execute(run, arm, plan):
    devices = plan["devices"].split(",")
    if len(set(devices)) != 2 or len(devices) != 2 or not all(x.isdecimal() for x in devices):
        raise ValueError("TP2 需要两个不同的设备编号")
    env = dict(os.environ, ASCEND_QWEN_SOURCE=str(ENGINE), ASCEND_RT_VISIBLE_DEVICES=plan["devices"])
    cmd = ["bash", str(ROOT / "launch.sh"), str(run), arm]
    start = now()
    with (run / (arm + ".log")).open("x") as log:
        check = subprocess.run(
            ["npu-smi", "info"], stdout=log, stderr=subprocess.STDOUT, check=False, timeout=45
        )
        if check.returncode or any(not Path("/dev/davinci" + d).exists() for d in devices):
            raise RuntimeError(f"NPU 不可用，请检查 {log.name}")
        proc = subprocess.run(cmd, env=env, stdout=log, stderr=subprocess.STDOUT, check=False)
    save(
        run / (arm + ".command.json"),
        {"cmd": cmd, "start": start, "end": now(), "exit_code": proc.returncode},
    )
    proc.check_returncode()


def handoff(run, raw, csv_only):
    analyze(raw, run, None if csv_only else MCP)
    (run / "ask-msagent.md").write_text(
        f"请按 {ROOT}/AGENTS.md 的 msAgent 分工分析 {run} 下的 profile.json，"
        f"原始性能数据位于 {raw.resolve()}。读两卡数据并逐项核实范围、耗时和关键路径。"
        "提供一个可证伪的假设，注明缺失证据，按 diagnosis.json 字段返回 JSON。"
        f"引擎源码位于 {ENGINE}，只读。\n"
    )
    save(
        run / "diagnosis.json",
        dict.fromkeys(["author", "observation", "hypothesis", "falsifier", "target"], ""),
    )


def start(run, args):
    replay = args.cmd == "demo"
    phase = "prefill" if replay else args.phase
    plan = {
        "mode": "replay" if replay else "live",
        "phase": phase,
        "batch": args.batch,
        "rounds": args.rounds,
        "input_len": 1024 if phase == "prefill" else 1,
        "output_len": 1 if phase == "prefill" else 64,
    }
    if replay:
        raw = EXAMPLE
        plan.update(batch=2, rounds=3, source="双卡采集表 + 合成 A/B 测试，非模型实测")
    else:
        plan.update(
            engine=read(ROOT / "qwen35.json"), devices=os.environ.get("ASCEND_RT_VISIBLE_DEVICES", "0,1")
        )
        if not 1 <= plan["batch"] <= plan["engine"]["max_num_seqs"] or plan["rounds"] < 3:
            raise ValueError("batch 或 rounds 超出范围")
        if git(ENGINE, "status", "--porcelain").strip():
            raise ValueError("请从干净的引擎提交开始 Profiling")
        plan["environment"] = snapshot(plan)
        raw = run / "raw"
    save(run / "plan.json", plan)
    if replay:
        analyze(raw, run, None if args.csv else MCP)
        for name in ("B0.jsonl", "B1.jsonl", "diagnosis.json", "change.json"):
            shutil.copyfile(EXAMPLE / name, run / name)
        finish(run, plan)
    else:
        execute(run, "profile", plan)
        handoff(run, raw, args.csv)
        save(run / "change.json", dict.fromkeys(["flag", "change", "test"], ""))
        save(run / "inputs.json", {f: digest(run / f) for f in ["plan.json", "profile.json"]})
        print("请按 AGENTS.md 依次填写 diagnosis.json、实现代码并填写 change.json，再运行 verify", run.name)


def verify(run):
    plan = read(run / "plan.json")
    for name, sha in read(run / "inputs.json").items():
        if digest(run / name) != sha:
            raise ValueError("输入被修改，请重新采集")
    if plan["mode"] != "live" or (run / "B0.log").exists():
        raise ValueError("仅可验证未执行的实机轮次")
    diagnosis, change = read(run / "diagnosis.json"), read(run / "change.json")
    for obj, fields in [
        (diagnosis, ("author", "observation", "hypothesis", "falsifier", "target")),
        (change, ("flag", "change", "test")),
    ]:
        if not all(isinstance(obj.get(k), str) and obj[k].strip() for k in fields):
            raise ValueError("先完成分析与研发交接")
    target = (ENGINE / diagnosis["target"]).resolve()
    if not target.is_relative_to(ENGINE / "vllm_ascend") or not target.is_file():
        raise ValueError("未定位到引擎源码文件")
    flag = change["flag"]
    config = (ENGINE / "vllm_ascend/ascend_config.py").read_text()
    if not re.fullmatch(r"qwen35_\w+", flag) or not re.search(
        rf"^\s*{flag}:\s*bool\s*=\s*False\b", config, re.MULTILINE
    ):
        raise ValueError("要求单个默认关闭的 Qwen 开关")
    patch = git(ENGINE, "diff", "--binary", "HEAD")
    (run / "candidate.patch").write_bytes(patch)
    save(run / "arms.json", {"B0": {flag: False}, "B1": {flag: True}})
    frozen = {n: digest(run / n) for n in ["plan.json", "diagnosis.json", "change.json"]}

    def check():
        if (
            snapshot(plan) != plan["environment"]
            or git(ENGINE, "diff", "--binary", "HEAD") != patch
            or any(digest(run / n) != h for n, h in frozen.items())
        ):
            raise ValueError("环境或补丁发生变化，终止配对")

    check()
    execute(run, "B0", plan)
    check()
    execute(run, "B1", plan)
    check()
    finish(run, plan)


def finish(run, plan):
    result = compare(run / "B0.jsonl", run / "B1.jsonl", plan)
    save(run / "result.json", result)
    save(run / "manifest.json", {p.name: digest(p) for p in sorted(run.iterdir()) if p.is_file()})
    lesson = summarize(run, plan, result)
    (run / "lesson.md").write_text(lesson)
    print(lesson)


def summarize(run, plan, result):
    verdict = result["verdict"]
    summary = f"{plan['mode']} · {plan['phase']} · batch {plan['batch']} · {verdict}"
    count = len(result["mismatches"])
    rule = {
        "reject_tokens": "停止性能判定。先做同提交 B0/B0 重复性检查，再逐请求定位首个 token 分歧。",
        "review_signal": "仅有诊断信号。复核两卡实际调用、回退和噪声后再独立复测。",
        "no_signal": "保留负结果。检查目标路径是否命中，再评估程序开销和波动。",
    }[verdict]
    return (
        f"## {summary}\n\n输出不同的请求数为 {count}/{result['requests']}。{rule}\n\n"
        f"适用范围仅限本次进程内诊断。保持默认关闭，未进行服务验收。\n\n"
        f"证据为 runs/{run.name}/manifest.json，SHA256 为 `{digest(run / 'manifest.json')}`。\n"
    )


def learn(run, rule):
    manifest = read(run / "manifest.json")
    if any(digest(run / n) != sha for n, sha in manifest.items()):
        raise ValueError("证据已变化，无法更新 Skill")
    plan = read(run / "plan.json")
    result = compare(run / "B0.jsonl", run / "B1.jsonl", plan)
    if result != read(run / "result.json"):
        raise ValueError("复算不一致")
    if not rule or not rule.strip() or "\n" in rule:
        raise ValueError("需填写一条复核后的可迁移诊断建议")
    dest = SKILL / "references" / (run.name + ".md")
    with dest.open("x") as out:
        out.write(summarize(run, plan, result) + "\n复核建议（仅供诊断）\n\n" + rule.strip() + "\n")
    print(dest)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cmd", choices=["demo", "analyze", "profile", "verify", "learn"])
    parser.add_argument("name", help="唯一实验编号")
    parser.add_argument("--raw", type=Path)
    parser.add_argument("--csv", action="store_true", help="跳过 MCP，直接读取算子表")
    parser.add_argument("--phase", choices=["prefill", "decode"], default="prefill")
    parser.add_argument("--batch", type=int, default=32)
    parser.add_argument("--rounds", type=int, default=7)
    parser.add_argument("--rule", help="已复核的诊断建议")
    args = parser.parse_args()
    if not re.fullmatch("[a-zA-Z0-9][a-zA-Z0-9_-]*", args.name):
        parser.error("无效实验编号")
    run = RUNS / args.name
    if args.cmd == "learn":
        learn(run, args.rule)
        return
    if args.cmd == "verify":
        if not (run / "inputs.json").exists():
            parser.error("verify 需要 profile 产生的实机轮次")
    else:
        if args.cmd == "analyze" and not args.raw:
            parser.error("analyze 需要 --raw")
        if run.exists():
            parser.error("已有该编号，请使用新编号以保留原始记录")
        run.mkdir(parents=True, exist_ok=False)
    print(run, flush=True)
    try:
        if args.cmd == "analyze":
            handoff(run, args.raw, args.csv)
        elif args.cmd == "verify":
            verify(run)
        else:
            start(run, args)
    except Exception as e:
        with (run / "failures.jsonl").open("a") as out:
            print(
                json.dumps({"time": now(), "stage": args.cmd, "error": str(e)}, ensure_ascii=False),
                file=out,
            )
        raise


if __name__ == "__main__":
    main()
