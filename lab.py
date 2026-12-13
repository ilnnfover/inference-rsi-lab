"""Local, file-based handoff between msAgent, Coding Agent and the experiment runner."""

import argparse
import datetime as dt
import json
import os
import re
import shutil
import subprocess
import tempfile
from contextlib import contextmanager
from pathlib import Path

import analyst
import catalog
from alignment import validate_capture
from evidence import (
    analyze,
    baseline_check,
    candidate,
    compare,
    digest,
    evaluate,
    evidence_files,
    positive,
    save,
    schedule,
    validate_files,
)

ROOT = Path(__file__).resolve().parent
RUNS = ROOT / "runs"
SKILL = ROOT / ".agents/skills/ascend-inference-loop"
EXAMPLE = ROOT / "examples/prefill"
HOST = Path("/root/npu-stack/git/vllm-partial")
ENGINE = Path(os.environ.get("ASCEND_QWEN_SOURCE", ROOT / "engine")).resolve()
DEFAULT_MCP = Path("/root/.venvs/msprof-mcp/bin/python")
MCP = Path(
    os.environ.get(
        "MSPROF_PYTHON", DEFAULT_MCP if DEFAULT_MCP.is_file() else ROOT / ".msagent-venv/bin/python"
    )
)


def read(path):
    return json.loads(path.read_text())


def now():
    return dt.datetime.now(dt.timezone.utc).isoformat()


def git(repo, *args):
    return subprocess.check_output(["git", "-C", repo, *args])


def device_map():
    """ASCEND_RT_VISIBLE_DEVICES uses device logic IDs, /dev uses physical IDs."""
    if not any(Path("/dev").glob("davinci[0-9]*")):
        return {}
    rows = subprocess.check_output(["npu-smi", "info", "-m"], text=True, timeout=45)
    return {
        fields[2]: fields[0]
        for line in rows.splitlines()
        if len(fields := line.split()) >= 4 and all(v.isdecimal() for v in fields[:3])
    }


def doctor():
    rows = catalog.audit(ENGINE, HOST)
    runtime = Path("/root/.venvs/vllm-ascend-npu/bin/python")
    versions = json.loads(
        subprocess.check_output(
            [
                runtime,
                "-c",
                "import json,importlib.metadata as m;print(json.dumps({n:m.version(n) for n in ['vllm','vllm-ascend','torch','torch-npu','triton-ascend']}))",
            ]
        )
    )
    if versions["triton-ascend"] != catalog.read("baseline")["triton-ascend"]:
        raise ValueError("Triton Ascend 与固定基线不匹配")
    pkg = ENGINE / "vllm_ascend"
    files = [pkg / "_version.py", pkg / "libvllm_ascend_kernels.so", *pkg.glob("vllm_ascend_C*.so")]
    if len(files) < 3:
        raise ValueError("未发现原生扩展")
    return {
        "pin": catalog.read("baseline"),
        "versions": versions,
        "registered": len(rows),
        "extensions": {p.name: digest(p) for p in files},
        "runtime_verified": None,
        "msagent": analyst.binary(),
        "devices": sorted(str(p) for p in Path("/dev").glob("davinci[0-9]*")),
        "logical_to_physical": device_map(),
    }


def snapshot(plan):
    if git(ENGINE, "ls-files", "--others", "--exclude-standard").strip():
        raise ValueError("请先用 git add -N 标记引擎新增文件，使其进入补丁")
    if git(HOST, "status", "--porcelain").strip():
        raise ValueError("宿主 vLLM 工作树存在改动")
    model = Path(plan["engine"]["model"])
    weights = {p.name: [p.stat().st_size, p.stat().st_mtime_ns] for p in model.glob("*.safetensors")}
    if not weights:
        raise ValueError("缺少模型权重")
    return {
        "source": str(ENGINE),
        "runtime": doctor(),
        "registry": catalog.fingerprint(),
        "code": {p.name: digest(p) for p in ROOT.glob("*.py")},
        "commit": git(ENGINE, "rev-parse", "HEAD").decode().strip(),
        "host_commit": git(HOST, "rev-parse", "HEAD").decode().strip(),
        "model_files": {
            n: digest(model / n) for n in ["config.json", "tokenizer.json", "chat_template.jinja"]
        },
        "weights_stat": weights,
        "runner": digest(ROOT / "worker.py"),
        "launcher": digest(ROOT / "launch.sh"),
    }


@contextmanager
def reference_source(plan):
    """Use the exact profiled Git tree, including no staged or local candidate files."""
    environment = plan["environment"]
    commit = environment["commit"]
    with tempfile.TemporaryDirectory(prefix=".engine-ref-", dir=ROOT) as temp:
        source = Path(temp)
        subprocess.run(
            ["git", "clone", "--quiet", "--no-local", "--no-checkout", ENGINE, source], check=True
        )
        git(source, "checkout", "--quiet", "--detach", commit)
        extensions = environment["runtime"]["extensions"]
        for name in extensions:
            shutil.copy2(ENGINE / "vllm_ascend" / name, source / "vllm_ascend" / name)

        def check():
            if (
                git(source, "rev-parse", "HEAD").decode().strip() != commit
                or git(source, "status", "--porcelain").strip()
                or any(digest(source / "vllm_ascend" / name) != sha for name, sha in extensions.items())
            ):
                raise ValueError("无补丁源码或原生扩展已变化")

        check()
        yield source
        check()


def execute(run, arm, plan, *, source=None):
    devices = plan["devices"].split(",")
    if len(set(devices)) != 2 or len(devices) != 2 or not all(x.isdecimal() for x in devices):
        raise ValueError("TP2 需要两个不同的设备编号")
    is_ref = arm in ("R0", "R1")
    if is_ref != (source is not None) or (is_ref and source.resolve() == ENGINE.resolve()):
        raise ValueError("无补丁对照必须独立加载")
    source = source or ENGINE
    env = dict(os.environ, ASCEND_QWEN_SOURCE=str(source), ASCEND_RT_VISIBLE_DEVICES=plan["devices"])
    for key in list(env):
        if key.startswith("VLLM_HUST_"):
            del env[key]
    settings = (
        plan["baseline"]
        if arm == "profile" or is_ref
        else read(run / "arms.json")["B1" if candidate(arm) else "B0"]
    )
    save(run / f"{arm}.settings.json", settings)
    env.update(settings["env"])
    cmd = ["bash", str(ROOT / "launch.sh"), str(run), arm]
    start = now()
    with (run / (arm + ".log")).open("x") as log:
        check = subprocess.run(
            ["npu-smi", "info"], stdout=log, stderr=subprocess.STDOUT, check=False, timeout=45
        )
        mapping = plan.get("environment", {}).get("runtime", {}).get("logical_to_physical", {})
        if (
            check.returncode
            or any(not Path("/dev/davinci" + mapping.get(d, d)).exists() for d in devices)
            or (mapping and not set(devices) <= mapping.keys())
        ):
            raise RuntimeError(f"NPU 不可用，请检查 {log.name}")
        proc = subprocess.run(cmd, env=env, stdout=log, stderr=subprocess.STDOUT, check=False)
    save(
        run / (arm + ".command.json"),
        {
            "cmd": cmd,
            "start": start,
            "end": now(),
            "exit_code": proc.returncode,
            "source": str(source),
            "source_kind": "clean" if is_ref or arm == "profile" else "candidate",
            "commit": plan.get("environment", {}).get("commit"),
        },
    )
    proc.check_returncode()


def handoff(run, raw, csv_only):
    if raw == run / "raw":
        anchors = {str(i): read(raw / f"anchors-{i}.json") for i in range(2)}
        validate_capture(read(run / "plan.json"), anchors)
        save(
            raw / "step_map.json",
            {
                "clock_aligned": False,
                "ranks": anchors,
                "evidence": "ProfilerStep# + scheduler request/progress/count hash, graph is configured mode only",
            },
        )
    analyze(raw, run, None if csv_only else MCP)
    if raw == run / "raw":
        alignment = read(run / "alignment.json")
        if alignment["status"] != "anchored" or alignment["matched_steps"] != len(anchors["0"]):
            raise ValueError("双卡采集未完整映射到逻辑步")
    analyst.prepare(run, ENGINE)


def start(run, args):
    replay = args.cmd == "demo"
    phase = "prefill" if replay else args.phase
    plan = {
        "mode": "replay" if replay else "live",
        "phase": phase,
        "batch": args.batch,
        "rounds": args.rounds,
        "input_len": 1024 if phase == "prefill" else args.kv_len,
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
        if phase == "decode":
            plan["decode_steps"] = args.decode_steps
            if (
                not 1 <= plan["decode_steps"] < plan["output_len"]
                or not 1 <= plan["input_len"] <= plan["engine"]["max_model_len"] - plan["output_len"]
            ):
                raise ValueError("Decode KV 长度或窗口超出上下文范围")
        if git(ENGINE, "status", "--porcelain").strip():
            raise ValueError("请从干净的引擎提交开始 Profiling")
        primary = args.primary or ("ttft_s" if phase == "prefill" else "tpot_s")
        if primary not in (
            {"ttft_s", "input_tokens_per_s"} if phase == "prefill" else {"tpot_s", "output_tokens_per_s"}
        ):
            raise ValueError("主指标与阶段不一致")
        if args.blocks < 1 or args.profile_rounds < 1 or not 0 <= args.noise_floor < 1:
            raise ValueError("blocks/profile-rounds 需为正数，噪声下限范围 [0,1)")
        plan.update(
            primary=primary,
            blocks=args.blocks,
            noise_floor=args.noise_floor,
            profile_rounds=args.profile_rounds,
            baseline=catalog.switches(),
            order=schedule(args.blocks),
        )
        save(run / "inventory.json", catalog.audit(ENGINE, HOST))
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
        inputs = evidence_files(run)
        save(run / "inputs.json", {k: v for k, v in inputs.items() if k != "diagnosis.json"})
        save(
            run / "change.json",
            dict.fromkeys(["flag", "action", "review", "change", "test"], "") | {"numerical_passed": None},
        )
        print("按 AGENTS.md 完成诊断、填写候选并运行 check，研发测试后运行 verify", run.name)


def proposal(run):
    plan = read(run / "plan.json")
    inputs = read(run / "inputs.json")
    validate_files(run, inputs)
    if any(p.is_file() and p.relative_to(run).as_posix() not in inputs for p in (run / "raw").rglob("*")):
        raise ValueError("原始采集目录出现新增证据")
    if plan["mode"] != "live" or (run / "arms.json").exists():
        raise ValueError("需要未执行的实机轮次")
    alignment = read(run / "alignment.json")
    if alignment["status"] != "anchored" or not any(
        g["context"][0] == plan["phase"] for g in alignment["groups"]
    ):
        raise ValueError("缺少目标阶段的双卡调度锚点，先重新采集")
    if snapshot(plan) != plan["environment"]:
        raise ValueError("基线提交、依赖或清单发生变化")
    decision = catalog.review(
        ENGINE, read(run / "diagnosis.json"), read(run / "change.json"), plan["phase"]
    )
    decision["diagnosis_sha256"] = digest(run / "diagnosis.json")
    decision["inputs_sha256"] = digest(run / "inputs.json")
    decision["agent_files"] = {
        f"{d.name}/{k}": v
        for d in sorted(run.glob("msagent-*"))
        if d.is_dir()
        for k, v in evidence_files(d).items()
    }
    return decision


def preflight(run):
    review = proposal(run)
    if git(ENGINE, "status", "--porcelain").strip():
        raise ValueError("先查重再修改引擎")
    path = run / "review.json"
    if not path.exists():
        save(path, review)
    elif read(path) != review:
        raise ValueError("已冻结其他候选，请使用新编号")
    print(json.dumps(review, ensure_ascii=False, indent=2))


def verify(run):
    plan = read(run / "plan.json")
    review = proposal(run)
    if not (run / "review.json").exists() or review != read(run / "review.json"):
        raise ValueError("请先在干净基线上执行 check，保持候选与诊断一致")
    change = read(run / "change.json")
    if not all(isinstance(change.get(k), str) and change[k].strip() for k in ("change", "test")):
        raise ValueError("未记录改动及测试结果")
    if change.get("numerical_passed") is not True:
        raise ValueError("数值测试未通过或未确认，停止计时")
    flag = change["flag"]
    if flag.startswith("qwen35_"):
        config = (ENGINE / "vllm_ascend/ascend_config.py").read_text()
        if not re.search(rf"^\s*{re.escape(flag)}:\s*bool\s*=\s*False\b", config, re.MULTILINE):
            raise ValueError("要求单个默认关闭的 Qwen 开关")
    patch = git(ENGINE, "diff", "--binary", "HEAD")
    if bool(patch) == (change["action"] == "reuse"):
        raise ValueError("复用要求空补丁，新实现或增强需要实际补丁")

    (run / "candidate.patch").write_bytes(patch)
    arms = {
        "reference": plan["baseline"],
        "B0": catalog.switches(flag, False),
        "B1": catalog.switches(flag, True),
    }
    save(run / "arms.json", arms)
    frozen = {
        n: digest(run / n)
        for n in [
            "plan.json",
            "diagnosis.json",
            "change.json",
            "review.json",
            "arms.json",
            "inputs.json",
            "candidate.patch",
        ]
    }

    def check():
        if (
            snapshot(plan) != plan["environment"]
            or git(ENGINE, "diff", "--binary", "HEAD") != patch
            or any(digest(run / n) != h for n, h in frozen.items())
        ):
            raise ValueError("环境或补丁发生变化，终止配对")

    if plan["order"] != schedule(plan["blocks"]):
        raise ValueError("缺少未打补丁的基线测量，请重新采集")
    check()
    with reference_source(plan) as source:
        for label in plan["order"]:
            if label in ("R0", "R1"):
                execute(run, label, plan, source=source)
            else:
                execute(run, label, plan)
            check()
            if label != "R0" and compare(run / "R0.jsonl", run / f"{label}.jsonl", plan)["mismatches"]:
                break
            if label == "R1" and baseline_check(run, plan)["verdict"] != "within_noise":
                break
    validate_files(run, read(run / "inputs.json"))
    validate_files(run, review["agent_files"])
    finish(run, plan)


def finish(run, plan):
    result = evaluate(run, plan)
    save(run / "result.json", result)
    save(run / "manifest.json", evidence_files(run))
    lesson = summarize(run, plan, result)
    (run / "lesson.md").write_text(lesson)
    print(lesson)


def summarize(run, plan, result):
    verdict = result["verdict"]
    summary = f"{plan['mode']} · {plan['phase']} · batch {plan['batch']} · {verdict}"
    if plan["phase"] == "decode":
        summary += f" · 初始 KV {plan['input_len']}"
    count = len(result["mismatches"])
    rule = {
        "reject_tokens": "停止性能判定。先复核无补丁对照和关闭路径，再逐请求定位首个 token 分歧。",
        "review_signal": "仅有诊断信号。复核两卡实际调用、回退和噪声后再独立复测。",
        "within_noise": "主指标在本次 A/A 波动带内，不计收益。",
        "regression": "至少一项指标超过退化护栏，检查分轮明细。",
        "needs_retest": "顺序敏感或缺少配对证据，需复测。",
        "unstable_reference": "无补丁源码重复测量输出不稳定，停止判定。",
        "patch_tokens": "开关关闭的输出与无补丁源码不一致，先排查基线稳定性与关闭路径。",
        "patch_regression": "开关关闭时相对无补丁源码出现性能退化，停止开关实验。",
        "patch_inconclusive": "无补丁对照和关闭路径的两对结果不一致，停止并复测。",
        "patch_shift": "开关关闭时性能已发生变化，先核实补丁影响与环境漂移。",
        "unstable_baseline": "开关关闭时输出不稳定，不归因于候选。",
    }[verdict]
    return (
        f"## {summary}\n\n输出不同的请求数为 {count}/{result['requests']}。{rule}\n\n"
        f"适用范围仅限本次进程内诊断。保持默认关闭，未进行服务验收。\n\n"
        f"证据为 runs/{run.name}/manifest.json，SHA256 为 `{digest(run / 'manifest.json')}`。\n"
    )


def validate_result(run):
    manifest = read(run / "manifest.json")
    validate_files(run, manifest)
    # New post-measurement attribution files may live beside the manifest.
    # The raw and agent evidence directories are sealed, including membership.
    for path in run.rglob("*"):
        name = path.relative_to(run).as_posix()
        if (
            name.startswith(("raw/", "msagent-"))
            and name not in manifest
            and (path.is_symlink() or path.is_file())
        ):
            raise ValueError(f"采集证据出现未登记文件 {name}")
    plan = read(run / "plan.json")
    result = evaluate(run, plan)
    if result != read(run / "result.json"):
        raise ValueError("复算不一致")
    return result


def learn(run, rule):
    result = validate_result(run)
    plan = read(run / "plan.json")
    if not rule or not rule.strip() or "\n" in rule:
        raise ValueError("需填写一条复核后的可迁移诊断建议")
    dest = SKILL / "references" / (run.name + ".md")
    with dest.open("x") as out:
        out.write(summarize(run, plan, result) + "\n复核建议（仅供诊断）\n\n" + rule.strip() + "\n")
    print(dest)


def attest(run, file):
    """Independent, post-measurement L4 attestation. Never change the original verdict."""
    result = validate_result(run)
    if result["mode"] != "live" or result["mismatches"]:
        raise ValueError("未得到有效实机测量")
    record = read(file)
    if (
        record["manifest_sha256"] != digest(run / "manifest.json")
        or record["flag"] != read(run / "change.json")["flag"]
    ):
        raise ValueError("归因证据不属于本次测量")
    if set(record["ranks"]) != {"0", "1"}:
        raise ValueError("需要两卡证据")
    hit = True
    for r in record["ranks"].values():
        if (
            not isinstance(r["shape"], list)
            or not r["shape"]
            or any(type(v) is not int or v < 1 for v in r["shape"])
            or any(type(r[k]) is not int or r[k] < 0 for k in ("expected", "B0", "B1", "fallback"))
            or r["expected"] == 0
            or digest(file.parent / r["file"]) != r["sha256"]
        ):
            raise ValueError("无效归因证据")
        if r["B1"]:
            positive(r["duration_us"])
        hit &= r["B0"] == 0 and r["B1"] == r["expected"] and r["fallback"] == 0
    verdict = result["verdict"] if hit else "not_activated"
    if verdict == "review_signal":
        verdict = (
            "verified_faster"
            if result["sign_test_p"] <= 0.05 and record["numerical_passed"] is True
            else "needs_retest"
        )
    if record["numerical_passed"] is not True:
        verdict = "correctness_failed"
    save(run / "attribution.json", {"verdict": verdict, "evidence": record, "acceptance_passed": None})
    print(verdict)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "cmd",
        choices=[
            "demo",
            "analyze",
            "profile",
            "verify",
            "learn",
            "check",
            "doctor",
            "inventory",
            "diagnose",
            "attest",
        ],
    )
    parser.add_argument("name", nargs="?", help="唯一实验编号")
    parser.add_argument("--raw", type=Path)
    parser.add_argument("--csv", action="store_true", help="跳过 MCP，直接读取算子表")
    parser.add_argument("--phase", choices=["prefill", "decode"], default="prefill")
    parser.add_argument("--batch", type=int, default=32)
    parser.add_argument("--rounds", type=int, default=7)
    parser.add_argument("--rule", help="已复核的诊断建议")
    parser.add_argument("--profile-rounds", type=int, help="Prefill 采集请求批次，默认 5")
    parser.add_argument(
        "--kv-lens", type=int, nargs="+", help="Decode 初始 KV 长度，默认 128 1024 4096，各自独立编号"
    )
    parser.add_argument("--decode-steps", type=int, help="单批连续 Decode 采集步数，默认 32")
    parser.add_argument("--blocks", type=int, default=2, help="ABBA 重复组数")
    parser.add_argument("--noise-floor", type=float, default=0.01)
    parser.add_argument(
        "--primary", choices=["ttft_s", "tpot_s", "input_tokens_per_s", "output_tokens_per_s"]
    )
    parser.add_argument("--msagent", action="store_true", help="采集分析后调用已配置的 msAgent Profiler")
    parser.add_argument("--evidence", type=Path, help="逐卡归因 JSON")
    args = parser.parse_args()
    if args.cmd in ("doctor", "inventory"):
        print(
            json.dumps(
                doctor() if args.cmd == "doctor" else catalog.audit(ENGINE, HOST),
                ensure_ascii=False,
                indent=2,
            )
        )
        return
    if not args.name:
        parser.error("缺少轮次编号")
    if args.msagent and args.cmd not in ("profile", "analyze"):
        parser.error("--msagent 仅用于 profile 或 analyze")
    if not re.fullmatch("[a-zA-Z0-9][a-zA-Z0-9_-]*", args.name):
        parser.error("无效实验编号")
    if args.cmd == "profile":
        if args.phase == "decode":
            if args.profile_rounds is not None:
                parser.error("Decode 使用单批连续窗口，请用 --decode-steps")
            args.decode_steps = 32 if args.decode_steps is None else args.decode_steps
            args.profile_rounds = 1
            lengths = args.kv_lens or [128, 1024, 4096]
            limit = read(ROOT / "qwen35.json")["max_model_len"] - 64
            if (
                len(set(lengths)) != len(lengths)
                or any(n < 1 or n > limit for n in lengths)
                or not 1 <= args.decode_steps <= 63
            ):
                parser.error(f"KV 长度必须唯一且在 1 到 {limit} 之间，采集步数为 1 到 63")
            runs = [(args.name if len(lengths) == 1 else f"{args.name}-kv{n}", n) for n in lengths]
            if any((RUNS / name).exists() for name, _ in runs):
                parser.error("已有该编号，请使用新编号")
            for name, n in runs:
                dispatch(parser, argparse.Namespace(**(vars(args) | {"kv_len": n, "name": name})))
            return
        args.profile_rounds = 5 if args.profile_rounds is None else args.profile_rounds
    if args.kv_lens is not None or args.decode_steps is not None:
        parser.error("KV 长度和 Decode 采集步数仅适用于 profile --phase decode")
    dispatch(parser, args)


def dispatch(parser, args):
    run = RUNS / args.name
    if args.cmd == "learn":
        learn(run, args.rule)
        return
    if args.cmd == "diagnose" and not (run / "ask-msagent.md").exists():
        parser.error("diagnose 需要已有采集")
    if args.cmd == "attest":
        if not args.evidence:
            parser.error("缺少 --evidence")
        attest(run, args.evidence)
        return
    if args.cmd in ("verify", "check"):
        if not (run / "inputs.json").exists():
            parser.error("check 和 verify 需要 profile 产生的实机轮次")
    elif args.cmd != "diagnose":
        if args.cmd == "analyze" and not args.raw:
            parser.error("analyze 需要 --raw")
        if run.exists():
            parser.error("已有该编号，请使用新编号以保留原始记录")
        run.mkdir(parents=True, exist_ok=False)
    print(run, flush=True)
    try:
        if args.cmd == "diagnose":
            analyst.diagnose(run, ENGINE)
        elif args.cmd == "analyze":
            handoff(run, args.raw, args.csv)
        elif args.cmd == "check":
            preflight(run)
        elif args.cmd == "verify":
            verify(run)
        else:
            start(run, args)
        if args.msagent:
            analyst.diagnose(run, ENGINE)
    except Exception as e:
        log = "post-failures.jsonl" if (run / "manifest.json").exists() else "failures.jsonl"
        with (run / log).open("a") as out:
            print(
                json.dumps(
                    {"time": now(), "stage": args.cmd, "error": str(e), "status": "invalid_experiment"},
                    ensure_ascii=False,
                ),
                file=out,
            )
        raise


if __name__ == "__main__":
    main()
