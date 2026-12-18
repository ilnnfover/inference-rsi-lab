"""Local and multi-server orchestrator for msAgent, Coding Agent, and paired NPU experiments."""

import argparse
import datetime as dt
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
from contextlib import ExitStack, contextmanager, nullcontext
from pathlib import Path

import analyst
import catalog
import experience
import hub
import node
import profile_reuse
import progress
import report as report_mod
import split_batch
from alignment import validate_capture
from evidence import (
    SCREEN_BLOCKS,
    analyze,
    assess_attribution,
    baseline_check,
    candidate,
    compare,
    confirmation_signal,
    digest,
    evaluate,
    evidence_files,
    gain,
    save,
    schedule,
    validate_files,
)

ROOT = Path(__file__).resolve().parent
NODE_CFG = node.load_config()
RUNS = Path(NODE_CFG["runs_dir"])
SKILL = ROOT / ".agents/skills/ascend-inference-loop"
EXAMPLE = ROOT / "examples/prefill"
HOST = Path(NODE_CFG["host_vllm"])
ENGINE = Path(os.environ.get("ASCEND_QWEN_SOURCE", ROOT / "engine")).resolve()
DEFAULT_MCP = Path(NODE_CFG["mcp_python"])
MCP = node.resolve_mcp_python(NODE_CFG, ROOT)

HUB_COMMANDS = {
    "node",
    "workspace",
    "opp",
    "task",
    "submit",
    "verify-submission",
    "combine",
    "advance-baseline",
    "checkout-baseline",
    "review",
    "report",
    "capabilities",
    "note",
    "board",
    "explore",
    "evidence",
    "host",
    "delivery",
    "sync",
}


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


def doctor(engine=None, host=None, cfg=None):
    cfg = cfg or NODE_CFG
    engine = Path(engine) if engine else ENGINE
    host = Path(host) if host else HOST
    rows = catalog.audit(engine, host)
    runtime = Path(cfg["runtime_python"])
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
    pkg = engine / "vllm_ascend"
    files = [pkg / "_version.py", pkg / "libvllm_ascend_kernels.so", *pkg.glob("vllm_ascend_C*.so")]
    if len(files) < 3:
        raise ValueError("未发现原生扩展")
    return {
        "node": node.identity(cfg),
        "pin": catalog.read("baseline"),
        "versions": versions,
        "registered": len(rows),
        "extensions": {p.name: digest(p) for p in files},
        "runtime_verified": None,
        "msagent": analyst.binary(),
        "devices": sorted(str(p) for p in Path("/dev").glob("davinci[0-9]*")),
        "logical_to_physical": device_map(),
    }


def snapshot(plan, engine=None, host=None):
    engine = Path(engine) if engine else ENGINE
    host = Path(host) if host else HOST
    if git(engine, "ls-files", "--others", "--exclude-standard").strip():
        raise ValueError("请先用 git add -N 标记引擎新增文件，使其进入补丁")
    if git(host, "status", "--porcelain").strip():
        raise ValueError("宿主 vLLM 工作树存在改动")
    model = Path(plan["engine"]["model"])
    weights = {p.name: [p.stat().st_size, p.stat().st_mtime_ns] for p in model.glob("*.safetensors")}
    if not weights:
        raise ValueError("缺少模型权重")
    registry = catalog.registry_snapshot()
    return {
        **({"local_parent": NODE_CFG["local_parent"]} if NODE_CFG.get("local_parent") else {}),
        "source": str(engine),
        "runtime": doctor(engine=engine, host=host),
        "registry": catalog.fingerprint(registry),
        "registry_files": registry,
        "code": {p.name: digest(p) for p in ROOT.glob("*.py")},
        "commit": git(engine, "rev-parse", "HEAD").decode().strip(),
        "host_commit": git(host, "rev-parse", "HEAD").decode().strip(),
        "model_files": {
            n: digest(model / n) for n in ["config.json", "tokenizer.json", "chat_template.jinja"]
        },
        "weights_stat": weights,
        "runner": digest(ROOT / "worker.py"),
        "launcher": digest(ROOT / "launch.sh"),
    }


@contextmanager
def reference_source(plan, engine=None):
    """Use the exact profiled Git tree, including no staged or local candidate files."""
    base_engine = Path(engine) if engine else ENGINE
    environment = plan["environment"]
    commit = environment["commit"]
    with (
        node.workspace_guard(base_engine, NODE_CFG),
        tempfile.TemporaryDirectory(prefix=".engine-ref-", dir=ROOT) as temp,
    ):
        source = Path(temp)
        subprocess.run(
            ["git", "clone", "--quiet", "--no-local", "--no-checkout", base_engine, source], check=True
        )
        git(source, "checkout", "--quiet", "--detach", commit)
        extensions = environment["runtime"]["extensions"]
        for name in extensions:
            shutil.copy2(base_engine / "vllm_ascend" / name, source / "vllm_ascend" / name)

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


def _parse_tp2_devices(devices_str):
    devices = devices_str.split(",")
    if len(set(devices)) != 2 or len(devices) != 2 or not all(x.isdecimal() for x in devices):
        raise ValueError("TP2 需要两个不同的设备编号")
    return devices


def runtime_env(plan, source):
    env = dict(
        os.environ,
        ASCEND_QWEN_SOURCE=str(source),
        ASCEND_VLLM_HOST=str(HOST),
        ASCEND_RT_VISIBLE_DEVICES=plan["devices"],
        RSI_RUNTIME_ENV=NODE_CFG["runtime_env"],
        RSI_VLLM_PLUGINS=NODE_CFG["vllm_plugins"],
    )
    for key in list(env):
        if key.startswith("VLLM_HUST_"):
            del env[key]
    return env


def execute(run, arm, plan, *, source=None, engine=None, probe_cache=None):
    profile_reuse.check_runtime(plan, NODE_CFG)
    devices = _parse_tp2_devices(plan["devices"])
    active_engine = Path(engine) if engine else ENGINE
    is_ref = arm in ("R0", "R1")
    if is_ref != (source is not None) or (is_ref and source.resolve() == active_engine.resolve()):
        raise ValueError("无补丁对照必须独立加载")
    source = source or active_engine
    env = runtime_env(plan, source)
    settings = (
        plan["baseline"]
        if arm == "profile" or is_ref
        else read(run / "arms.json")["B1" if candidate(arm) else "B0"]
    )
    save(run / f"{arm}.settings.json", settings)
    env.update(settings["env"])
    cmd = ["bash", str(ROOT / "launch.sh"), str(run), arm]
    if probe_cache is not None:
        if not plan.get("cache_probe") or arm not in plan["order"] or is_ref or arm == "profile":
            raise ValueError("缓存复用仅限独立探测")
        cmd.extend(["--cache-probe", str(probe_cache)])
    owner = {
        "node_id": plan.get("node", {}).get("node_id", NODE_CFG["node_id"]),
        "agent_id": plan.get("node", {}).get("agent_id", NODE_CFG["agent_id"]),
        "run": run.name,
        "arm": arm,
    }
    if plan.get("sweep"):
        owner["sweep"] = plan["sweep"]
    with (
        node.workspace_guard(active_engine, NODE_CFG),
        node.acquire_devices(devices, owner, NODE_CFG["locks_dir"]),
    ):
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
            launched = time.perf_counter()
            proc = subprocess.run(cmd, env=env, stdout=log, stderr=subprocess.STDOUT, check=False)
            elapsed = time.perf_counter() - launched
        save(
            run / (arm + ".command.json"),
            {
                "cmd": cmd,
                "start": start,
                "end": now(),
                "exit_code": proc.returncode,
                "process_s": elapsed,
                "source": str(source),
                "source_kind": "clean" if is_ref or (arm == "profile" and not plan.get("capture_for")) else "candidate",
                "commit": plan.get("environment", {}).get("commit"),
                "devices": plan["devices"],
            },
        )
        proc.check_returncode()


def align_profile(run, raw, csv_only, engine):
    if raw == run / "raw":
        anchors = {str(i): read(raw / f"anchors-{i}.json") for i in range(2)}
        plan = read(run / "plan.json")
        coverage = validate_capture(plan, anchors)
        if len(list(raw.rglob("op_statistic.csv"))) < 2:
            env = runtime_env(plan, engine)
            env.update(plan["baseline"]["env"])
            with node.workspace_guard(engine, NODE_CFG), (run / "export.log").open("x") as log:
                subprocess.run(
                    ["bash", str(ROOT / "launch.sh"), str(run), "export"],
                    env=env, stdout=log, stderr=subprocess.STDOUT, check=True,
                )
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
        if coverage is not None:
            save(run / "prefill_coverage.json", coverage)


def handoff(run, raw, csv_only):
    align_profile(run, raw, csv_only, ENGINE)
    analyst.prepare(run, ENGINE)


def engine_config():
    cfg = read(ROOT / "qwen35.json")
    if NODE_CFG.get("model_path"):
        cfg["model"] = NODE_CFG["model_path"]
    return cfg


def _profile_plan(args):
    replay = args.cmd == "demo"
    phase = "prefill" if replay else args.phase
    default_in = 1024 if phase == "prefill" else getattr(args, "kv_len", 1024)
    default_out = 1 if phase == "prefill" else 64
    input_len = getattr(args, "input_len", None)
    output_len = getattr(args, "output_len", None)
    plan = {
        "mode": "replay" if replay else "live",
        "phase": phase,
        "batch": args.batch,
        "rounds": args.rounds,
        "input_len": default_in if input_len is None else input_len,
        "output_len": default_out if output_len is None else output_len,
    }
    if replay:
        plan.update(batch=2, rounds=3, source="双卡采集表 + 合成 A/B 测试，非模型实测")
    else:
        devices = getattr(args, "devices", None) or os.environ.get("ASCEND_RT_VISIBLE_DEVICES", "0,1")
        plan.update(engine=engine_config(), devices=devices)
        agent_name = getattr(args, "agent", None)
        plan["node"] = node.identity(NODE_CFG, agent=agent_name)
        if getattr(args, "sweep", None):
            plan["sweep"] = args.sweep
        task = None
        if getattr(args, "task", None):
            task = hub.get_task(args.task)
            hub.check_task_owner(task, plan["node"], claim_id=args.claim_id)
            plan["task_id"] = args.task
        if getattr(args, "workspace", None):
            plan["workspace"] = args.workspace
        if not 1 <= plan["batch"] <= plan["engine"]["max_num_seqs"] or plan["rounds"] < 3:
            raise ValueError("batch 或 rounds 超出范围")
        if (
            plan["input_len"] < 1
            or plan["output_len"] < 1
            or plan["input_len"] + plan["output_len"] > plan["engine"]["max_model_len"]
        ):
            raise ValueError("input_len + output_len 超出上下文范围")
        if phase == "decode":
            plan["decode_steps"] = args.decode_steps
            if plan["output_len"] < 2 or not 1 <= plan["decode_steps"] < plan["output_len"]:
                raise ValueError("Decode output_len 需 >= 2 且 1 <= decode_steps < output_len")
        if git(ENGINE, "status", "--porcelain").strip():
            raise ValueError("请从干净的引擎提交开始 Profiling")
        primary = args.primary or ("ttft_s" if phase == "prefill" else "tpot_s")
        if primary not in (
            {"ttft_s", "input_tokens_per_s"} if phase == "prefill" else {"tpot_s", "output_tokens_per_s"}
        ):
            raise ValueError("主指标与阶段不一致")
        if phase == "prefill" and primary == "input_tokens_per_s" and plan["output_len"] != 1:
            raise ValueError("Prefill 以 input_tokens_per_s 为主指标时要求 output_len=1")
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
        if task is not None:
            hub.assert_workload_matches(task, plan, context="profile")
        _parse_tp2_devices(devices)
        plan["profile_runtime"] = profile_reuse.runtime_settings(NODE_CFG)
        plan["environment"] = snapshot(plan)
    return plan


def _plan_profile_request(args):
    plan = _profile_plan(args)
    source, skipped = profile_reuse.select(RUNS, plan, args.reuse_profile) if args.reuse_profile else (None, {})
    if source:
        plan["profile_source"] = source
    preview = {"run": args.name, "phase": args.phase, "input_len": plan["input_len"], "profile_source": source,
               "planned_engine_starts": int(not source), "skipped": skipped}
    if not args.preview:
        print(json.dumps(preview, ensure_ascii=False), flush=True)
    return plan, preview


def start(run, args, *, capture_only=False, prepared=None):
    plan = prepared or _profile_plan(args)
    if plan["mode"] == "live":
        save(run / "inventory.json", catalog.audit(ENGINE, HOST))
    save(run / "plan.json", plan)
    if plan["mode"] == "replay":
        analyze(EXAMPLE, run, None if args.csv else MCP)
        for name in ("B0.jsonl", "B1.jsonl", "diagnosis.json", "change.json"):
            shutil.copyfile(EXAMPLE / name, run / name)
        finish(run, plan)
        return
    if "profile_source" in plan:
        profile_reuse.materialize(run, plan)
    else:
        exp_owner = {
            "node_id": plan["node"]["node_id"],
            "agent_id": plan["node"]["agent_id"],
            "run": run.name,
            "scope": "experiment",
            "stage": "profile",
        }
        if plan.get("sweep"):
            exp_owner["sweep"] = plan["sweep"]
        with node.acquire_devices(_parse_tp2_devices(plan["devices"]), exp_owner, NODE_CFG["locks_dir"]):
            execute(run, "profile", plan)
    if not capture_only:
        complete_profile(run, args.csv)


def complete_profile(run, csv_only):
    plan = read(run / "plan.json")
    source = profile_reuse.bound_source(run, plan) if "profile_source" in plan else run
    handoff(run, source / "raw", csv_only)
    profile_reuse.check_binding(run, plan)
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
    profile_reuse.check_binding(run, plan)
    if any(p.is_file() and p.relative_to(run).as_posix() not in inputs for p in (run / "raw").rglob("*")):
        raise ValueError("原始采集目录出现新增证据")
    if plan["mode"] != "live" or progress.measurement_started(run):
        raise ValueError("需要未执行的实机轮次")
    alignment = read(run / "alignment.json")
    if alignment["status"] != "anchored" or not any(
        g["context"][0] == plan["phase"] for g in alignment["groups"]
    ):
        raise ValueError("缺少目标阶段的双卡调度锚点，先重新采集")
    profile_reuse.check_runtime(plan, NODE_CFG)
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


def quick_screen(run):
    root = run.parent / ".quick" / run.name
    root.mkdir(parents=True, exist_ok=True)
    output = Path(tempfile.mkdtemp(prefix="trial-", dir=root))
    print(output, flush=True)
    with record_failure(output, "quick"):
        verify(run, screen=output)
    return output


def checked_candidate(run):
    """One admission check for development Quick, staged screening and ordinary verify."""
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

    if plan["order"] != schedule(plan["blocks"]):
        raise ValueError("缺少未打补丁的基线测量，请重新采集")
    frozen = {name: digest(run / name) for name in hub.CANDIDATE_FILES}

    return plan, review, patch, frozen


def verify(run, *, screen=None, expected=None):
    plan, review, patch, frozen = checked_candidate(run)
    if expected is not None and expected != dict(frozen, patch_sha256=hashlib.sha256(patch).hexdigest()):
        raise ValueError("候选已变化，请重新预筛")
    flag = review["flag"]

    def check():
        if (
            snapshot(plan) != plan["environment"]
            or git(ENGINE, "diff", "--binary", "HEAD") != patch
            or any(digest(run / n) != h for n, h in frozen.items())
        ):
            raise ValueError("环境或补丁发生变化，终止配对")

    exp_owner = {
        "node_id": plan.get("node", {}).get("node_id", NODE_CFG["node_id"]),
        "agent_id": plan.get("node", {}).get("agent_id", NODE_CFG["agent_id"]),
        "run": screen.name if screen else run.name,
        "scope": "experiment",
        "stage": "quick" if screen else "verify",
    }
    with (
        node.acquire_devices(_parse_tp2_devices(plan["devices"]), exp_owner, NODE_CFG["locks_dir"]),
        reference_source(plan) as source,
    ):
        if progress.measurement_started(run) or read(run / "plan.json") != plan:
            raise ValueError("实验已开始或计划已变化")
        check()
        arms = {
            "reference": plan["baseline"],
            "B0": catalog.switches(flag, False),
            "B1": catalog.switches(flag, True),
        }
        if screen:
            return _screen_pair(screen, run, plan, arms, patch, source, check, review)
        (run / "candidate.patch").write_bytes(patch)
        save(run / "arms.json", arms)
        frozen["arms.json"] = digest(run / "arms.json")
        frozen["candidate.patch"] = digest(run / "candidate.patch")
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
    profile_reuse.check_binding(run, plan)
    finish(run, plan)


def _screen_pair(output, run, plan, arms, patch, source, check, review):
    order = ["R0", "00-0-B1"]
    save(output / "plan.json", dict(plan, order=order, quick=True))
    save(output / "arms.json", arms)
    (output / "candidate.patch").write_bytes(patch)
    frozen = evidence_files(output)
    started = time.monotonic()
    for arm in order:
        execute(output, arm, plan, source=source if arm == "R0" else None)
        check()
        validate_files(output, frozen)
    elapsed = time.monotonic() - started
    validate_files(run, read(run / "inputs.json"))
    validate_files(run, review["agent_files"])
    pair = compare(output / "R0.jsonl", output / "00-0-B1.jsonl", plan)
    primary = plan["primary"]
    summary = {
        "scope": "quick_screen",
        "acceptance_passed": None,
        "order": order,
        "primary": primary,
        "gain_vs_R0": None if pair["mismatches"] else gain(primary, pair["median"][primary]),
        "requests": pair["requests"],
        "planned": pair["planned"],
        "mismatches": pair["mismatches"],
        "next": "inspect_tokens" if pair["mismatches"] else "needs_full_verify",
        "pair_wall_s": elapsed,
        "pair_card_minutes": elapsed * 2 / 60,
    }
    save(output / "quick.json", summary)
    experience.remember(run, quick=(output, summary), parent=NODE_CFG.get("local_parent"))
    _print_json(summary)


def _apply_patch(engine_dir, patch_path, expected_sha):
    patch_bytes = Path(patch_path).read_bytes()
    if hashlib.sha256(patch_bytes).hexdigest() != expected_sha:
        raise ValueError("提交补丁哈希校验失败")
    if not patch_bytes:
        return b""
    subprocess.run(["git", "-C", engine_dir, "apply", "--check", str(patch_path)], check=True)
    subprocess.run(["git", "-C", engine_dir, "apply", str(patch_path)], check=True)
    untracked = [
        line
        for line in git(engine_dir, "ls-files", "--others", "--exclude-standard").decode().splitlines()
        if line
    ]
    if untracked:
        subprocess.run(["git", "-C", engine_dir, "add", "-N", "--", *untracked], check=True)
    applied = git(engine_dir, "diff", "--binary", "HEAD")
    if hashlib.sha256(applied).hexdigest() != expected_sha:
        raise ValueError("应用补丁后的工作树 diff 与提交补丁 SHA256 不一致")
    return applied


def _measure_candidate(run, plan, ws_engine, patch):
    frozen = {
        n: digest(run / n)
        for n in ["plan.json", "diagnosis.json", "change.json", "review.json", "arms.json", "candidate.patch"]
    }

    def check():
        if (
            snapshot(plan, engine=ws_engine, host=HOST) != plan["environment"]
            or git(ws_engine, "diff", "--binary", "HEAD") != patch
            or any(digest(run / n) != h for n, h in frozen.items())
        ):
            raise ValueError("独立验证期间环境或补丁发生变化，终止配对")

    exp_owner = dict(plan["node"], run=run.name, scope="experiment",
                     stage="combine" if "combination" in plan else "verify-submission",
                     submission_id=plan.get("verification_of"))
    check()
    with (
        node.acquire_devices(_parse_tp2_devices(plan["devices"]), exp_owner, NODE_CFG["locks_dir"]),
        reference_source(plan, engine=ws_engine) as clean_src,
    ):
        for label in plan["order"]:
            if label in ("R0", "R1"):
                execute(run, label, plan, source=clean_src, engine=ws_engine)
            else:
                execute(run, label, plan, engine=ws_engine)
            check()
            if label != "R0" and compare(run / "R0.jsonl", run / f"{label}.jsonl", plan)["mismatches"]:
                break
            if label == "R1" and baseline_check(run, plan)["verdict"] != "within_noise":
                break
    finish(run, plan)
    return validate_result(run)


def _combination(ids, hub_root, *, local_only=False):
    if not ids or len(set(ids)) != len(ids):
        raise ValueError("需要至少一个提交，且不得重复")
    pin = catalog.read("baseline")
    local = catalog.promotions()
    parts, patches, used = [], [], set()
    workload = None
    for sid in ids:
        item = local.get(sid, {})
        allow_self = local_only and len(ids) == 1
        sub, task, passed, path = hub.promotion_evidence(sid, hub_root, allow_self=allow_self, runs_dir=RUNS)
        independent = [v for v in passed if v["independent"]]
        passed = independent or [v for v in passed if v["verifier"]["node_id"] == NODE_CFG["node_id"]]
        flag = sub["flag"]
        if (task.get("promoted_submission") != sid or not item.get("patch_only")
                or item.get("submission_id") != sid or item.get("workload_sha256") != sub["workload_sha256"]
                or item.get("patch_sha256") != sub["patch_sha256"] or item["flags"] != [flag]
                or sub["base_commit"] != pin["development"] or sub["host_commit"] != pin["host"]
                or not any(v["verify_id"] in item["verifications"] for v in passed)):
            raise ValueError(f"{sid} 未晋升或基线、复验证据不匹配")
        if workload is not None and hub.scenario(workload) != hub.scenario(sub["workload"]):
            raise ValueError("组合必须使用相同 Workload 场景")
        # Freeze a single conservative protocol for this new experiment.
        workload = workload or hub.confirmation(sub["workload"])
        for key in ("blocks", "rounds", "noise_floor"):
            workload[key] = max(workload[key], sub["workload"][key], *(v["workload"][key] for v in passed))
        upstream = next((x for x in catalog.read("upstream") if flag in x["flags"]), None)
        owner = upstream or item
        if owner["id"] in used or owner["id"] in pin["enabled"]:
            raise ValueError(f"重复或已启用开关 {flag}")
        used.add(owner["id"])
        parts.append({"id": sid, "flag": flag, "owner": owner["id"], "patch_sha256": sub["patch_sha256"]})
        patches.append(path)
    return parts, patches, workload


def _apply_combination(engine, parts, patches):
    for part, path in zip(parts, patches):
        data = path.read_bytes()
        if hashlib.sha256(data).hexdigest() != part["patch_sha256"]:
            raise ValueError("组合补丁已变化")
        if data:
            subprocess.run(["git", "-C", engine, "apply", "--index", "-"], input=data, check=True)
    config = (engine / "vllm_ascend/ascend_config.py").read_text()
    for part in parts:
        flag = part["flag"]
        if flag.startswith("qwen35_") and not re.search(
            rf"^\s*{re.escape(flag)}:\s*bool\s*=\s*False\b", config, re.MULTILINE
        ):
            raise ValueError(f"缺少默认关闭的开关 {flag}")
    return git(engine, "diff", "--binary", "HEAD")


def _create_run(run):
    # Snapshotting the environment can fail before plan.json exists.
    run.mkdir(parents=True, exist_ok=False)
    save(run / "scope.json", {"local_parent": NODE_CFG.get("local_parent")})


def combine(ids, run_name, devices=None, *, hub_root=None):
    parts, patches, wl = _combination(ids, hub_root, local_only=True)
    run = RUNS / node.sanitize_id(run_name, "run")
    _create_run(run)
    flags = [p["flag"] for p in parts]
    plan = dict(wl, mode="live", combination=parts, engine=engine_config(), node=node.identity(NODE_CFG),
                devices=devices or os.environ.get("ASCEND_RT_VISIBLE_DEVICES", "0,1"),
                baseline=catalog.switches(), order=schedule(wl["blocks"]))
    with tempfile.TemporaryDirectory() as root:
        engine = node.prepare_workspace("combo", catalog.read("baseline"),
                                        cfg=dict(NODE_CFG, workspaces_dir=root), seed_repo=ENGINE)
        save(run / "inventory.json", catalog.audit(engine, HOST))
        plan["environment"] = snapshot(plan, engine=engine, host=HOST)
        save(run / "plan.json", plan)
        patch = _apply_combination(engine, parts, patches)
        (run / "candidate.patch").write_bytes(patch)
        save(run / "diagnosis.json", {"submissions": ids})
        save(run / "change.json", {"flags": flags})
        save(run / "review.json", {"combination": parts})
        save(
            run / "arms.json",
            {"reference": plan["baseline"], "B0": catalog.switches(flags), "B1": catalog.switches(flags, True)},
        )
        return _measure_candidate(run, plan, engine, patch)


def advance_baseline(run, workspace, evidence, *, confirm=False, share=None, hub_root=None):
    if not confirm:
        raise ValueError("需人工确认 --confirm")
    result = validate_result(run)
    plan = read(run / "plan.json")
    parts, _, wl = _combination(
        [p["id"] for p in plan.get("combination", [])], hub_root, local_only=share is None
    )
    flags = [p["flag"] for p in parts]
    arms = read(run / "arms.json")
    if (plan["combination"] != parts or hub.workload_sha256(plan) != hub.workload_sha256(wl)
            or plan["baseline"] != catalog.switches() or plan["order"] != schedule(plan["blocks"])
            or plan["environment"]["registry"] != catalog.fingerprint()
            or arms != {"reference": catalog.switches(), "B0": catalog.switches(flags), "B1": catalog.switches(flags, True)}
            or not confirmation_signal(result, plan["blocks"])):
        raise ValueError("组合未通过验证或基线已变化")
    records = {}
    for file in evidence:
        record = read(file)
        flag = record["flag"]
        if flag not in flags or _attribution_verdict(run, file, result, record, flag) != "verified_faster":
            raise ValueError(f"组合归因未通过 {flag}")
        records[flag] = record
    if set(records) != set(flags):
        raise ValueError("需要每个开关的组合双卡归因")
    recipe = {
        "version": share,
        "parent": catalog.read("baseline").get("version"),
        "base_commit": plan["environment"]["commit"],
        "host": plan["environment"]["host_commit"],
        "parts": parts,
        "run": run.name,
        "manifest": digest(run / "manifest.json"),
        "patch_sha256": digest(run / "candidate.patch"),
        "switches_sha256": hub.canonical_sha256(arms["B1"]),
        "attribution_sha256": hub.canonical_sha256(records),
    }
    return _materialize(workspace, [recipe], hub_root, publish=share, evidence=records)


def _version_path(version, hub_root):
    return Path(hub_root or hub.HUB) / "baselines" / (node.sanitize_id(version, "version") + ".json")


def _read_version(version, hub_root=None):
    data = read(_version_path(version, hub_root))
    checksum = data.pop("sha256")
    if data["version"] != version or checksum != hub.canonical_sha256(data):
        raise ValueError("共享基线清单校验失败")
    return data


def checkout_baseline(version, workspace, hub_root=None):
    chain, seen = [], set()
    while version is not None:
        if version in seen:
            raise ValueError("基线版本循环引用")
        seen.add(version)
        entry = _read_version(version, hub_root)
        chain.append(entry)
        version = entry["parent"]
    return _materialize(workspace, list(reversed(chain)), hub_root)


def _install_layer(engine, entry, overlay, hub_root):
    pin = catalog.read("baseline")
    if (entry["parent"] != pin.get("version") or entry["base_commit"] != pin["development"]
            or entry["host"] != pin["host"]):
        raise ValueError("共享基线父版本或宿主不匹配")
    parts, patches, _ = _combination(
        [p["id"] for p in entry["parts"]], hub_root, local_only=entry["version"] is None
    )
    if parts != entry["parts"]:
        raise ValueError("组合提交与共享基线不一致")
    patch = _apply_combination(engine, parts, patches)
    if hashlib.sha256(patch).hexdigest() != entry["patch_sha256"]:
        raise ValueError("重建的组合与实测补丁不同")
    # Stable author, timestamp, parent, tree and message give every node the same commit ID.
    env = dict(os.environ)
    for role in ("AUTHOR", "COMMITTER"):
        env.update({f"GIT_{role}_NAME": "RSI Lab", f"GIT_{role}_EMAIL": "lab@localhost",
                    f"GIT_{role}_DATE": "2000-01-01T00:00:00Z"})
    tree = git(engine, "write-tree").decode().strip()
    commit = subprocess.check_output(
        ["git", "-C", engine, "commit-tree", tree, "-p", pin["development"],
         "-m", f"RSI baseline {entry['version']} {entry['manifest']}"], env=env, text=True).strip()
    if entry.get("development", commit) != commit or entry.get("tree", tree) != tree:
        raise ValueError("重建的基线源码与共享版本不一致")
    git(engine, "update-ref", "HEAD", commit, pin["development"])
    entry.update(development=commit, tree=tree)
    pin.update(development=commit, version=entry["version"])
    overlay.mkdir()
    local, upstream = catalog.read("local"), catalog.read("upstream")
    for part in parts:
        pin["enabled"].append(part["owner"])
        if not any(x["id"] == part["owner"] for x in upstream):
            next(x for x in local if x["id"] == part["owner"])["patch_only"] = False
        else:
            local = [x for x in local if part["flag"] not in x["flags"]]
            keys = next(x for x in upstream if x["id"] == part["owner"])["flags"]
            keys.insert(0, keys.pop(keys.index(part["flag"])))
    for name, data in (("baseline", pin), ("local", local), ("upstream", upstream),
                       ("rejected", catalog.read("rejected"))):
        save(overlay / f"{name}.json", data)
    catalog.REGISTRY = overlay
    catalog.audit(engine, HOST)
    if hub.canonical_sha256(catalog.switches()) != entry["switches_sha256"]:
        raise ValueError("新基线开关与实测组合不一致")
    return pin


def _materialize(workspace, chain, hub_root, *, publish=None, evidence=None):
    original = catalog.REGISTRY
    pin = catalog.read("baseline")
    if publish is not None:
        path = _version_path(publish, hub_root)
        if path.exists():
            raise ValueError(f"共享版本已存在 {publish}")
        if original.parent.name == ".git" and not pin.get("version"):
            raise ValueError("本机私有基线不能作为共享父版本")
    dest = node.workspace_engine(workspace, NODE_CFG).parent
    dest.mkdir(parents=True, exist_ok=False)
    try:
        with node.new_checkout(dest, pin, cfg=NODE_CFG, seed_repo=ENGINE) as checkout:
            engine = checkout.engine
            for index, entry in enumerate(chain):
                name = "registry" if index == len(chain) - 1 else f"registry-{index}"
                pin = _install_layer(engine, entry, engine / ".git" / name, hub_root)
            save(dest / "baseline-source.json", {"source": chain[-1], "evidence": evidence})
            if publish:
                path.parent.mkdir(parents=True, exist_ok=True)
                save(path, dict(chain[-1], sha256=hub.canonical_sha256(chain[-1])))
            checkout.keep = True
            return {
                "workspace": workspace,
                "version": pin["version"],
                "development": pin["development"],
                "enabled": pin["enabled"],
            }
    finally:
        catalog.REGISTRY = original


@contextmanager
def local_parent(workspace):
    """Scope all task and submission state to a verified private parent, for one CLI invocation."""
    global ENGINE, NODE_CFG
    previous = ENGINE, NODE_CFG, catalog.REGISTRY, hub.HUB
    try:
        engine = node.workspace_engine(workspace, NODE_CFG)
        overlay = engine / ".git/registry"
        if not (overlay / "baseline.json").is_file() or not (engine.parent / "baseline-source.json").is_file():
            raise ValueError("local 需要 advance-baseline 创建的本机父工作区")
        pin = read(overlay / "baseline.json")
        source = read(engine.parent / "baseline-source.json")["source"]
        if (pin.get("version") is not None or source["version"] is not None
                or pin["development"] != source["development"] or pin["host"] != source["host"]
                or git(engine, "rev-parse", "HEAD").decode().strip() != pin["development"]
                or git(HOST, "rev-parse", "HEAD").decode().strip() != pin["host"]):
            raise ValueError("本机父工作区与来源提交或宿主不一致")
        ENGINE = engine
        catalog.REGISTRY = overlay
        if hub.canonical_sha256(catalog.switches()) != source["switches_sha256"]:
            raise ValueError("本机父工作区的开关与实测不一致")
        NODE_CFG = dict(NODE_CFG, local_parent=workspace)
        hub.HUB = RUNS / ".local-hubs" / workspace / pin["development"]
        yield
    finally:
        ENGINE, NODE_CFG, catalog.REGISTRY, hub.HUB = previous


def _select_workspace(workspace, *, preview_stack=None):
    global ENGINE
    if NODE_CFG.get("local_parent") and workspace != NODE_CFG["local_parent"]:
        raise ValueError("不能切换到其他父工作区")
    ENGINE = node.workspace_engine(workspace, NODE_CFG)
    overlay = ENGINE / ".git/registry"
    if not overlay.is_dir():
        return
    pin = read(overlay / "baseline.json")
    if pin.get("version"):
        recipe = _read_version(pin["version"])
        if recipe["development"] != pin["development"]:
            raise ValueError("工作区版本与共享清单不匹配")
        # Include newer promotions made on this version without changing enabled switches.
        local = read(overlay / "local.json")
        merged = {item["id"]: item for item in local}
        for item in catalog.read("local"):
            if item.get("base_commit") == pin["development"] and item.get("patch_only"):
                merged[item["id"]] = item
        if list(merged.values()) != local:
            if preview_stack is not None:
                # Evaluate the same registry that execution would materialize,
                # without refreshing the caller's saved workspace during preview.
                temp = Path(preview_stack.enter_context(tempfile.TemporaryDirectory()))
                for path in overlay.glob("*.json"):
                    shutil.copyfile(path, temp / path.name)
                overlay = temp
            hub._write_atomic(overlay / "local.json", list(merged.values()))
    catalog.REGISTRY = overlay
    if pin.get("version") and hub.canonical_sha256(catalog.switches()) != recipe["switches_sha256"]:
        raise ValueError("工作区开关与共享基线不一致")


def _verification_plan(
    submission_id,
    *,
    run_name=None,
    devices=None,
    blocks=None,
    rounds=None,
    agent=None,
    hub_root=None,
    lease_id=None,
    parallel=False,
    batches=None,
    audit=False,
):
    """Read the same inputs for previews, pre-lease and post-lease checks."""
    _parse_tp2_devices(devices or os.environ.get("ASCEND_RT_VISIBLE_DEVICES", "0,1"))
    sub, patch_path = hub.load_submission(submission_id, hub_root)
    task = hub.get_task(sub["task_id"], hub_root)
    pin = catalog.read("baseline")
    if sub["base_commit"] != pin["development"] or sub["host_commit"] != pin["host"]:
        raise ValueError(
            f"提交基线与当前仓库锁定基线不一致: sub=({sub['base_commit']},{sub['host_commit']})"
        )
    hub.check_baseline(task)
    wl = hub.confirmation(sub["workload"], task.get("confirmation"))
    if task.get("workload_locked"):
        hub.assert_workload_matches(task, sub["workload"], context="提交")
        if blocks is not None and blocks != wl["blocks"]:
            raise ValueError(
                f"竞争任务 {task['task_id']} 已锁定 Workload，禁止覆盖 --blocks（锁定值 {wl['blocks']}）"
            )
        if rounds is not None and rounds != wl["rounds"]:
            raise ValueError(
                f"竞争任务 {task['task_id']} 已锁定 Workload，禁止覆盖 --rounds（锁定值 {wl['rounds']}）"
            )
    # Validate actual overrides before creating a lease, run or workspace, even for solo tasks.
    wl = hub.confirmation(wl, {"blocks": blocks, "rounds": rounds})
    verifier = node.identity(NODE_CFG, agent=agent)
    default = f"v-{verifier['node_id']}-{verifier['agent_id']}-{submission_id}"
    if len(default) > 64:
        default = default[:47] + "-" + hashlib.sha256(default.encode()).hexdigest()[:16]
    verify_id = node.sanitize_id(run_name or default, "verify_id")
    run = RUNS / verify_id
    if run.exists() or run.is_symlink():
        raise ValueError(f"本地实验目录已存在，请用 --run 指定新编号: {run}")
    hub.available_verification_path(submission_id, verify_id, verify_id, hub_root)
    status = hub.verification_status(sub, task, verifier, runs_dir=RUNS, hub_root=hub_root,
                                     lease_id=lease_id, parallel=parallel, formal_workload=wl)
    rows = []
    if batches is not None:
        from tools.pipeline import confirmation_rows

        rows = confirmation_rows(submission_id, batches, devices or os.environ.get("ASCEND_RT_VISIBLE_DEVICES", "0,1"),
                                 hub_root=hub_root)
    budget = hub.confirmation_budget(status, wl, rows, audit=audit)
    return (sub, patch_path, task, pin, wl, verifier, verify_id, run), dict(status, observations=rows, **budget)


def _preflight_verification(submission_id, *, recheck_reason=None, **kwargs):
    inputs, status = _verification_plan(submission_id, **kwargs)
    # Only an inconclusive vote or repeated noise is open to a manual retest.
    if recheck_reason is not None and (not recheck_reason.strip() or not kwargs.get("run_name")):
        raise ValueError("人工复测须指定新的 --run 和非空 --recheck-reason")
    manual = (recheck_reason and status["stage"] in ("paused", "inspect")
              and not status["failures"] and not status["token_alerts"]
              and not status["observations"] and not status["audit"])
    if not status["eligible"] and not manual:
        raise ValueError(f"当前复验阶段为 {status['stage']}，本次不启动，请用 pipeline confirm --preview 查看原因")
    if not manual and status["recommendation"] == "blocked":
        raise ValueError(f"预筛不可比或已有失败证据 {status['blocked_by']}，请用 pipeline confirm --preview 排查")
    if not manual and not status["planned_starts"]:
        raise ValueError(f"暂缓正式复验 ({status['defer_reason']})，可补充 --quick-batch 或显式抽检 --audit")
    return (*inputs, status)


def verify_submission(
    submission_id,
    *,
    run_name=None,
    devices=None,
    blocks=None,
    rounds=None,
    agent=None,
    keep_workspace=False,
    hub_root=None,
    lease_id=None,
    parallel=False,
    recheck_reason=None,
    batches=None,
    audit=False,
):
    """Mode C: independently verify a portable submission on this server's own NPUs and clean baseline."""
    sub, patch_path, task, pin, wl, verifier, verify_id, run, decision = _preflight_verification(
        submission_id,
        run_name=run_name,
        devices=devices,
        blocks=blocks,
        rounds=rounds,
        agent=agent,
        hub_root=hub_root,
        lease_id=lease_id,
        parallel=parallel,
        recheck_reason=recheck_reason,
        batches=batches,
        audit=audit,
    )
    _create_run(run)

    with (
        record_failure(run, "verify-submission"),
        node.temporary_workspace(f"verify-{verify_id[:40]}-", pin, cfg=NODE_CFG,
                                 seed_repo=ENGINE, keep=keep_workspace) as ws,
    ):
        ws_engine = ws.engine
        chosen_blocks = wl["blocks"]
        chosen_rounds = wl["rounds"]
        chosen_devices = devices or os.environ.get("ASCEND_RT_VISIBLE_DEVICES", "0,1")
        plan = {
            "mode": "live",
            "phase": wl["phase"],
            "batch": wl["batch"],
            "rounds": chosen_rounds,
            "input_len": wl["input_len"],
            "output_len": wl["output_len"],
            "primary": wl["primary"],
            "blocks": chosen_blocks,
            "noise_floor": wl["noise_floor"],
            "profile_rounds": wl.get("profile_rounds", 1 if wl["phase"] == "decode" else 5),
            "engine": engine_config(),
            "devices": chosen_devices,
            "node": verifier,
            "task_id": sub["task_id"],
            "verification_of": sub["submission_id"],
            "workspace": ws_engine.parent.name,
            "submission_patch_sha256": sub["patch_sha256"],
            "baseline": catalog.switches(),
            "order": schedule(chosen_blocks),
        }
        if decision["eligible"]:
            plan["confirmation_decision"] = decision
        if recheck_reason:
            plan["recheck_reason"] = recheck_reason.strip()
        if wl.get("decode_steps") is not None:
            plan["decode_steps"] = wl["decode_steps"]
        hub.assert_workload_matches(task, plan, context="独立验证", formal=True)
        save(run / "inventory.json", catalog.audit(ws_engine, HOST))
        plan["environment"] = snapshot(plan, engine=ws_engine, host=HOST)
        save(run / "plan.json", plan)
        save(run / "diagnosis.json", sub["diagnosis"])
        save(run / "change.json", sub["change"])

        already_promoted = any(
            item.get("submission_id") == sub["submission_id"]
            and item.get("patch_sha256") == sub["patch_sha256"]
            for item in catalog.promotions().values()
        )
        if already_promoted:
            review = dict(sub["review"], reverify_promoted=True)
        else:
            review = catalog.review(
                ws_engine, sub["diagnosis"], sub["change"], plan["phase"],
                verification_patch_sha256=sub["patch_sha256"] if sub.get("patch_bytes") else None,
            )
        save(run / "review.json", review)

        patch = _apply_patch(ws_engine, patch_path, sub["patch_sha256"])
        flag = sub["flag"]
        if flag.startswith("qwen35_"):
            config = (ws_engine / "vllm_ascend/ascend_config.py").read_text()
            if not re.search(rf"^\s*{re.escape(flag)}:\s*bool\s*=\s*False\b", config, re.MULTILINE):
                raise ValueError("应用补丁后未找到默认关闭的 qwen35_* 开关")
        (run / "candidate.patch").write_bytes(patch)
        arms = {
            "reference": plan["baseline"],
            "B0": catalog.switches(flag, False),
            "B1": catalog.switches(flag, True),
        }
        save(run / "arms.json", arms)
        result = _measure_candidate(run, plan, ws_engine, patch)
        if confirmation_signal(result, chosen_blocks):
            ws.keep = True
            print("已为 L4 归因保留复验工作区", ws_engine.parent)
        manifest = read(run / "manifest.json")
        ev_digests = hub.collect_evidence_digests(run, manifest=manifest)
        record = hub.record_verification(
            sub,
            verify_id=verify_id,
            run_id=run.name,
            verifier=verifier,
            plan=plan,
            result=result,
            manifest_sha256=digest(run / "manifest.json"),
            result_sha256=digest(run / "result.json"),
            evidence_digests=ev_digests,
            manifest_patch_sha256=manifest.get("candidate.patch"),
            hub_root=hub_root,
        )
        experience.remember(run, result=result, hub_root=hub_root, parent=NODE_CFG.get("local_parent"))
        return record


def finish(run, plan):
    result = evaluate(run, plan)
    save(run / "result.json", result)
    save(run / "manifest.json", evidence_files(run))
    lesson = summarize(run, plan, result)
    (run / "lesson.md").write_text(lesson)
    print(lesson)
    if not plan.get("verification_of"):
        experience.remember(run, result=result, parent=NODE_CFG.get("local_parent"))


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
    for path in run.rglob("*"):
        name = path.relative_to(run).as_posix()
        if (
            name.startswith(("raw/", "msagent-"))
            and name not in manifest
            and (path.is_symlink() or path.is_file())
        ):
            raise ValueError(f"采集证据出现未登记文件 {name}")
    plan = read(run / "plan.json")
    profile_reuse.check_binding(run, plan)
    result = evaluate(run, plan)
    if result != read(run / "result.json"):
        raise ValueError("复算不一致")
    return result


def learn(run, rule, *, share_note=False, note_kind="insight", task_id="", agent=None, hub_root=None):
    result = validate_result(run)
    plan = read(run / "plan.json")
    if not rule or not rule.strip() or "\n" in rule:
        raise ValueError("需填写一条复核后的可迁移诊断建议")
    parent = plan.get("environment", {}).get("local_parent")
    if parent != NODE_CFG.get("local_parent"):
        raise ValueError("复盘须在原实验的本机父工作区执行")
    references = (hub.HUB if parent else SKILL) / "references"
    if parent:
        references.mkdir(parents=True, exist_ok=True)
    dest = references / (run.name + ".md")
    with dest.open("x") as out:
        out.write(summarize(run, plan, result) + "\n复核建议（仅供诊断）\n\n" + rule.strip() + "\n")
    print(dest)
    if share_note:
        diag = read(run / "diagnosis.json") if (run / "diagnosis.json").is_file() else {}
        hub.add_note(
            f"learn-{run.name}",
            kind=note_kind,
            title=f"[{result['verdict']}] {plan['phase']} batch={plan['batch']} ({run.name})",
            body=rule.strip(),
            phase=plan["phase"],
            target=diag.get("target", ""),
            task_id=task_id or plan.get("task_id", ""),
            run_id=run.name,
            tags=[result["verdict"], plan["phase"]],
            evidence_refs=[f"runs/{run.name}/manifest.json#{digest(run / 'manifest.json')}"],
            author=node.identity(NODE_CFG, agent=agent),
            hub_root=hub_root,
        )


def _attribution_verdict(run, file, result, record, flag):
    verdict, _ = assess_attribution(
        result, record, digest(run / "manifest.json"), flag, evidence_dir=file.parent, run_dir=run
    )
    return verdict


def attest(run, file, *, hub_root=None):
    """Independent, post-measurement L4 attestation. Never change the original verdict."""
    plan = read(run / "plan.json") if (run / "plan.json").exists() else {}
    env = plan.get("environment", {})
    parent = env.get("local_parent")
    if parent != NODE_CFG.get("local_parent") or (parent and env["commit"] != catalog.read("baseline")["development"]):
        raise ValueError("归因须在原实验的本机父工作区执行")
    result = validate_result(run)
    record = read(file)
    change = read(run / "change.json")
    if "flags" in change:
        raise ValueError("组合归因请使用 advance-baseline --evidence")
    verdict = _attribution_verdict(run, file, result, record, change["flag"])
    path = run / "attribution.json"
    payload = {"verdict": verdict, "evidence": record, "acceptance_passed": None}
    if path.is_symlink() or (path.exists() and read(path) != payload):
        raise ValueError("已有不同的本机归因，拒绝覆盖")
    if not path.exists():
        save(path, payload)
    if plan.get("verification_of"):
        hub.attach_attribution(
            plan["verification_of"], run.name, verdict, digest(path), hub_root=hub_root,
            expected={"manifest_sha256": digest(run / "manifest.json"), "result_sha256": digest(run / "result.json"),
                      "patch_sha256": digest(run / "candidate.patch"), "verifier": plan["node"]},
        )
    experience.remember(run, result=result, attribution=verdict, hub_root=hub_root, parent=parent)
    print(verdict)


def submit_run(
    run_name,
    *,
    task_id,
    submission_id=None,
    approach="",
    claim_id=None,
    agent=None,
    model_provider=None,
    model_name=None,
    agent_harness=None,
    contributors=None,
    engine=None,
    pre_verify=False,
    from_quick=False,
    failed_attempts=None,
    design_notes="",
    takeaways="",
    limitations="",
    hub_root=None,
):
    """Publish a cryptographically bound candidate bundle + Agent Research Report."""
    run = RUNS / run_name
    active_engine = Path(engine) if engine else ENGINE
    plan = read(run / "plan.json")
    pin = catalog.read("baseline")
    if pin.get("version") and (git(active_engine, "rev-parse", "HEAD").decode().strip() != pin["development"]
                               or plan.get("environment", {}).get("commit") != pin["development"]):
        raise ValueError("工作区与实验的共享基线不一致")
    private = NODE_CFG.get("local_parent")
    if private:
        env = plan["environment"]
        if (active_engine != ENGINE or env.get("local_parent") != private or env["commit"] != pin["development"]
                or env["host_commit"] != pin["host"] or plan.get("baseline") != catalog.switches()
                or Path(hub_root or hub.HUB) != RUNS / ".local-hubs" / private / pin["development"]):
            raise ValueError("本机实验与父工作区或隔离 Hub 不匹配")
    private_run = plan.get("environment", {}).get("local_parent")
    private_engine = (active_engine / ".git/registry").is_dir() and not pin.get("version")
    if plan.get("combination") or (not private and (private_run or private_engine)):
        raise ValueError("组合和本机研发基线实验不能作为原始基线单项提交")
    change = read(run / "change.json")
    author = node.identity(
        NODE_CFG,
        agent=agent,
        model_provider=model_provider,
        model_name=model_name,
        agent_harness=agent_harness,
    )
    sid = submission_id or f"{author['node_id']}-{run_name}"
    quick_screening = None
    publication = nullcontext()
    if from_quick:
        from tools import pipeline

        if pre_verify or active_engine != ENGINE:
            raise ValueError("轻量提交需使用原实验工作区，且不可同时指定 --pre-verify")
        patch_bytes, quick_screening = pipeline.handoff(run_name)
        publication = pipeline.publishing_handoff(run_name, quick_screening)
    elif pre_verify:
        flag = change["flag"]
        if flag.startswith("qwen35_"):
            config = (active_engine / "vllm_ascend/ascend_config.py").read_text()
            if not re.search(rf"^\s*{re.escape(flag)}:\s*bool\s*=\s*False\b", config, re.MULTILINE):
                raise ValueError("要求单个默认关闭的 Qwen 开关")
        if git(active_engine, "ls-files", "--others", "--exclude-standard").strip():
            raise ValueError("请先用 git add -N 标记引擎新增文件，使其进入补丁")
        patch_bytes = git(active_engine, "diff", "--binary", "HEAD")
    else:
        if not (run / "candidate.patch").is_file():
            raise ValueError(
                f"提交补丁必须绑定已完成的 verify 实验结果（缺少 {run / 'candidate.patch'}）；"
                "轻量流程请用 pipeline screen 预筛，达标后为 submit 加 --from-quick，跳过开发 ABBA"
            )
        patch_bytes = (run / "candidate.patch").read_bytes()

    with publication:
        record = hub.publish_submission(
            run,
            submission_id=sid,
            task_id=task_id,
            approach=approach,
            patch_bytes=patch_bytes,
            claim_id=claim_id,
            author=author,
            contributors=contributors,
            engine_commit=plan.get("environment", {}).get("commit"),
            host_commit=plan.get("environment", {}).get("host_commit"),
            pre_verify=pre_verify or from_quick,
            quick_screening=quick_screening,
            validate_run_fn=validate_result,
            hub_root=hub_root,
        )
    # Auto-load optional run-local research_notes.json if caller did not supply fields
    merged_failed = list(failed_attempts or [])
    if (run / "research_notes.json").is_file():
        notes_data = read(run / "research_notes.json")
        if not merged_failed and notes_data.get("failed_attempts"):
            merged_failed = notes_data["failed_attempts"]
        design_notes = design_notes or notes_data.get("design_notes", "")
        takeaways = takeaways or notes_data.get("takeaways", "")
        limitations = limitations or notes_data.get("limitations", "")

    _, patch_path = hub.load_submission(record["submission_id"], hub_root)
    rep = report_mod.generate_report(
        record,
        patch_path,
        run_dir=run,
        failed_attempts=merged_failed,
        design_notes=design_notes,
        takeaways=takeaways,
        limitations=limitations,
        hub_root=hub_root,
    )
    record = dict(
        record,
        report_md=f"hub/submissions/{record['submission_id']}/REPORT.md",
        report_binding_sha256=rep["report_binding_sha256"],
    )
    if claim_id:
        hub.update_claim(
            task_id, claim_id, status="submitted", author=author,
            note=f"submission={record['submission_id']}", hub_root=hub_root,
        )
    else:
        for c in hub.list_claims(task_id, hub_root, active_only=True):
            if (c["owner"]["node_id"], c["owner"]["agent_id"]) == (author["node_id"], author["agent_id"]):
                hub.update_claim(
                    task_id,
                    c["claim_id"],
                    status="submitted",
                    author=author,
                    note=f"submission={record['submission_id']}",
                    hub_root=hub_root,
                )
    return record


def _print_json(data):
    print(json.dumps(data, ensure_ascii=False, indent=2))


def _add_identity_args(p):
    p.add_argument("--agent", help="Agent 角色名")
    p.add_argument("--model-provider", help="真实模型提供方，如 openai/anthropic/google/deepseek")
    p.add_argument("--model-name", help="真实模型标识，如 gpt-5.4/deepseek-v4.1-flash")
    p.add_argument("--agent-harness", help="运行框架，如 codex/codebuddy/antigravity/msagent")


def _ident_from_args(args):
    return node.identity(
        NODE_CFG,
        agent=getattr(args, "agent", None),
        model_provider=getattr(args, "model_provider", None),
        model_name=getattr(args, "model_name", None),
        agent_harness=getattr(args, "agent_harness", None),
    )


def _dispatch_hub(argv):
    parser = argparse.ArgumentParser(prog="lab.py")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_node = sub.add_parser("node", help="管理本机服务器配置与本地 NPU 占用")
    node_sub = p_node.add_subparsers(dest="action", required=True)
    p_ninit = node_sub.add_parser("init", help="写入本机 node.local.json（已 gitignore）")
    p_ninit.add_argument("--node-id")
    p_ninit.add_argument("--agent-id")
    p_ninit.add_argument("--model-provider")
    p_ninit.add_argument("--model-name")
    p_ninit.add_argument("--agent-harness")
    p_ninit.add_argument("--host-vllm")
    p_ninit.add_argument("--va-base")
    p_ninit.add_argument("--runtime-python")
    p_ninit.add_argument("--runtime-env")
    p_ninit.add_argument("--model-path")
    p_ninit.add_argument("--mcp-python")
    p_ninit.add_argument("--runs-dir")
    p_ninit.add_argument("--evidence-dir")
    p_ninit.add_argument("--history-hub", dest="history_hubs", action="append",
                         help="额外只读历史 Hub 目录，可重复传入，替换本机来源列表")
    p_ninit.add_argument("--clear-history-hubs", dest="history_hubs", action="store_const", const=[])
    p_ninit.add_argument("--workspaces-dir")
    p_ninit.add_argument("--locks-dir")
    p_ninit.add_argument("--vllm-plugins")
    p_ninit.add_argument("--hardware-tag")
    p_ninit.add_argument("--npu-slots", nargs="+", help="本机可用 TP2 卡组，例如 0,1 2,3 4,5 6,7")
    node_sub.add_parser("show", help="查看当前生效的本机节点配置")
    node_sub.add_parser("slots", help="查看本机 NPU 映射与本地锁占用状态")

    p_ws = sub.add_parser("workspace", help="管理每 Agent 独立的 vllm-ascend 引擎工作区")
    ws_sub = p_ws.add_subparsers(dest="action", required=True)
    p_wsc = ws_sub.add_parser("create", help="创建干净基线工作区")
    p_wsc.add_argument("name")
    p_wsc.add_argument("--replace", action="store_true")
    ws_sub.add_parser("list", help="列出本机隔离工作区")
    p_wsr = ws_sub.add_parser("remove", help="删除隔离工作区")
    p_wsr.add_argument("name")
    p_wsr.add_argument("--force", action="store_true")

    p_opp = sub.add_parser("opp", help="优化机会池：Profiling Agent 批量发布机会，其他 Agent 浏览、认领与接手")
    opp_sub = p_opp.add_subparsers(dest="action", required=True)
    p_oa = opp_sub.add_parser("add", help="发布单个基于 Profiling 证据的优化机会")
    p_oa.add_argument("opportunity_id")
    p_oa.add_argument("--title", required=True)
    p_oa.add_argument("--phase", choices=["prefill", "decode", "both"], required=True)
    p_oa.add_argument("--target", required=True)
    p_oa.add_argument("--observation", required=True)
    p_oa.add_argument("--hypothesis", required=True)
    p_oa.add_argument("--falsifier", required=True)
    p_oa.add_argument("--method", default="")
    p_oa.add_argument("--priority", choices=hub.OPP_PRIORITIES, default="medium")
    p_oa.add_argument("--ops", nargs="*", default=[])
    p_oa.add_argument("--expected-impact", default="")
    p_oa.add_argument("--mode", choices=hub.TASK_MODES, default="solo")
    p_oa.add_argument("--run", help="关联本地 runs/<run_id> 自动提取 profile/alignment 证据摘要与 Workload")
    p_oa.add_argument("--batch", type=int)
    p_oa.add_argument("--input-len", type=int)
    p_oa.add_argument("--output-len", type=int)
    p_oa.add_argument("--decode-steps", type=int)
    p_oa.add_argument("--primary", choices=["ttft_s", "tpot_s", "input_tokens_per_s", "output_tokens_per_s"])
    p_oa.add_argument("--rounds", type=int)
    p_oa.add_argument("--blocks", type=int)
    p_oa.add_argument("--noise-floor", type=float)
    p_oa.add_argument("--tags", nargs="*", default=[])
    _add_identity_args(p_oa)

    p_ob = opp_sub.add_parser("publish-batch", help="一次 Profiling 分析批量发布多个优化机会（JSON 列表，附带原始 Workload）")
    p_ob.add_argument("--file", type=Path, required=True)
    p_ob.add_argument("--run", help="提取原始 Workload 与轻量摘要的本地 runs/<run_id>（不推送原始大文件）")
    _add_identity_args(p_ob)

    p_odisc = opp_sub.add_parser("discover", help="调用 msAgent Profiler 自动发现多个优化机会并附带原始 Workload 发布至机会池")
    p_odisc.add_argument("run_name", help="已完成 profile 或 analyze 的 runs/<run_name>")
    p_odisc.add_argument("--max", dest="max_opps", type=int, default=5)
    p_odisc.add_argument("--no-publish", action="store_true", help="仅保存 runs/<run>/opportunities.json，不发布到 hub")
    p_odisc.add_argument("--workspace")
    _add_identity_args(p_odisc)

    p_ol = opp_sub.add_parser("list", help="浏览并筛选优化机会池")
    p_ol.add_argument("--status", choices=hub.OPP_STATUSES)
    p_ol.add_argument("--phase", choices=["prefill", "decode"])
    p_ol.add_argument("--priority", choices=hub.OPP_PRIORITIES)
    p_ol.add_argument("--target")
    p_ol.add_argument("--op")
    p_ol.add_argument("--query")

    p_os = opp_sub.add_parser("show", help="查看优化机会详情及关联任务")
    p_os.add_argument("opportunity_id")

    p_oc = opp_sub.add_parser("claim", help="认领优化机会（自动创建或加入关联任务，默认跨机原子推送）")
    p_oc.add_argument("opportunity_id")
    p_oc.add_argument("--task-id")
    p_oc.add_argument("--mode", choices=hub.TASK_MODES)
    p_oc.add_argument("--approach", default="")
    p_oc.add_argument("--claim-id")
    p_oc.add_argument("--workspace", default="")
    p_oc.add_argument("--devices", default="")
    p_oc.add_argument("--lease-hours", type=float, default=hub.DEFAULT_LEASE_HOURS)
    p_oc.add_argument("--local-only", action="store_true")
    p_oc.add_argument("--remote", default="origin")
    p_oc.add_argument("--branch")
    p_oc.add_argument("--agent")

    p_od = opp_sub.add_parser("dismiss", help="驳回无效/已覆盖的优化机会")
    p_od.add_argument("opportunity_id")
    p_od.add_argument("--reason", required=True)
    p_od.add_argument("--dead-end", action="store_true", help="同步写入 hub/notes dead_end 防止重复探索")
    p_od.add_argument("--agent")

    p_task = sub.add_parser("task", help="管理共享任务（模式 A 并行 / 模式 B 竞争 / 晋升）")
    task_sub = p_task.add_subparsers(dest="action", required=True)
    p_tc = task_sub.add_parser("create", help="创建共享优化任务")
    p_tc.add_argument("task_id")
    p_tc.add_argument("--title", required=True)
    p_tc.add_argument("--mode", choices=hub.TASK_MODES, default="solo", help="solo=模式A, competitive=模式B")
    p_tc.add_argument("--phase", choices=["prefill", "decode", "both"], required=True)
    p_tc.add_argument("--target", default="")
    p_tc.add_argument("--method", default="")
    p_tc.add_argument("--hypothesis", default="")
    p_tc.add_argument("--acceptance", default="")
    p_tc.add_argument("--batch", type=int)
    p_tc.add_argument("--input-len", type=int)
    p_tc.add_argument("--output-len", type=int)
    p_tc.add_argument("--decode-steps", type=int)
    p_tc.add_argument("--primary", choices=["ttft_s", "tpot_s", "input_tokens_per_s", "output_tokens_per_s"])
    p_tc.add_argument("--rounds", type=int)
    p_tc.add_argument("--blocks", type=int, help="初筛 ABBA 组数（默认 1）")
    p_tc.add_argument("--noise-floor", type=float)
    p_tc.add_argument("--confirm-blocks", type=int, help="复验 ABBA 组数（至少 2）")
    p_tc.add_argument("--confirm-rounds", type=int)
    p_tc.add_argument("--confirm-noise-floor", type=float)
    p_tc.add_argument("--lock-workload", action="store_true", help="即使为 solo 任务也锁定 Workload")
    p_tc.add_argument("--tags", nargs="*", default=[])
    p_tc.add_argument("--agent")

    p_tl = task_sub.add_parser("list", help="列出任务")
    p_tl.add_argument("--status", choices=hub.TASK_STATUSES)
    p_tl.add_argument("--mode", choices=hub.TASK_MODES)
    p_tl.add_argument("--phase", choices=["prefill", "decode"])

    p_ts = task_sub.add_parser("show", help="查看任务详情、认领与提交")
    p_ts.add_argument("task_id")

    p_tcl = task_sub.add_parser("claim", help="认领任务（默认跨服务器原子抢锁，离线调试可加 --local-only）")
    p_tcl.add_argument("task_id")
    p_tcl.add_argument("--approach", default="")
    p_tcl.add_argument("--claim-id")
    p_tcl.add_argument("--workspace", default="")
    p_tcl.add_argument("--devices", default="")
    p_tcl.add_argument("--lease-hours", type=float, default=hub.DEFAULT_LEASE_HOURS)
    p_tcl.add_argument("--atomic", action="store_true", default=True, help="默认开启：通过 fetch + commit + push 原子抢锁")
    p_tcl.add_argument("--local-only", action="store_true", help="仅限离线单机调试：跳过远端原子推送（不防跨机竞态）")
    p_tcl.add_argument("--remote", default="origin")
    p_tcl.add_argument("--branch")
    p_tcl.add_argument("--agent")

    p_ttr = task_sub.add_parser("transfer", help="无缝转交活跃认领给另一 Agent/服务器并保留身份交接链（默认原子推送）")
    p_ttr.add_argument("task_id")
    p_ttr.add_argument("--from-claim", required=True, help="当前活跃认领的 claim_id")
    p_ttr.add_argument("--to-node", required=True, help="接手方服务器 node_id")
    p_ttr.add_argument("--to-agent", required=True, help="接手方 Agent 标识 agent_id")
    p_ttr.add_argument("--to-hardware", default="", help="接手方硬件标签（可选）")
    p_ttr.add_argument("--to-claim", help="接手方新 claim_id（默认 <to-node>-<to-agent>）")
    p_ttr.add_argument("--workspace", default="")
    p_ttr.add_argument("--devices", default="")
    p_ttr.add_argument("--approach", default="", help="默认继承原认领的 approach")
    p_ttr.add_argument("--lease-hours", type=float, default=hub.DEFAULT_LEASE_HOURS)
    p_ttr.add_argument("--note", default="", help="交接说明（已定位线索、下一步建议等）")
    p_ttr.add_argument("--local-only", action="store_true", help="仅限离线调试：跳过远端原子推送")
    p_ttr.add_argument("--remote", default="origin")
    p_ttr.add_argument("--branch")

    p_tren = task_sub.add_parser("renew", help="为活跃且未过期的认领续期（已过期认领禁止续期）")
    p_tren.add_argument("task_id")
    p_tren.add_argument("--claim-id", required=True)
    p_tren.add_argument("--lease-hours", type=float, default=hub.DEFAULT_LEASE_HOURS)

    p_trel = task_sub.add_parser("release", help="释放或放弃任务认领")
    p_trel.add_argument("task_id")
    p_trel.add_argument("--claim-id", required=True)
    p_trel.add_argument("--agent", help="认领时使用的 Agent 标识")
    p_trel.add_argument("--status", choices=["released", "abandoned", "submitted"], default="released")
    p_trel.add_argument("--note", default="")

    task_sub.add_parser("conflicts", help="检查跨服务器合并后的认领冲突及确定性胜出者")

    p_tcmp = task_sub.add_parser("compare", help="模式B/C：横向对比某任务的全部提交与独立验证结果")
    p_tcmp.add_argument("task_id")

    counter = task_sub.add_parser("counterexample", help="确认同一补丁的数值反例，阻止晋升与宿主交付")
    counter.add_argument("submission_id")
    counter.add_argument("--note", required=True)

    p_tpro = task_sub.add_parser("promote", help="将通过独立验证的胜出提交晋升至 registry/local.json")
    p_tpro.add_argument("submission_id")
    p_tpro.add_argument("--allow-self", action="store_true")
    p_tpro.add_argument("--require-l4", action="store_true", help="兼容旧命令，默认要求 L4 归因")
    p_tpro.add_argument("--guard", default="")
    p_tpro.add_argument("--reject-others", action="store_true")
    p_tpro.add_argument("--reason", default="")
    p_tpro.add_argument("--merged", action="store_true")

    p_sub = sub.add_parser("submit", help="打包本地实验的补丁、强绑定证据与自动生成的研发报告")
    p_sub.add_argument("run_name")
    p_sub.add_argument("--task", required=True)
    p_sub.add_argument("--id", dest="submission_id")
    p_sub.add_argument("--approach", default="")
    p_sub.add_argument("--claim-id")
    p_sub.add_argument("--workspace")
    _add_identity_args(p_sub)
    p_sub.add_argument("--designer-agent", help="若方案设计由另一 Agent 完成，指定其 agent_id")
    p_sub.add_argument("--designer-node", help="方案设计者所在 node_id")
    p_sub.add_argument("--designer-provider", help="方案设计者模型 provider")
    p_sub.add_argument("--designer-model", help="方案设计者真实模型名")
    p_sub.add_argument("--designer-harness", help="方案设计者 harness")
    route = p_sub.add_mutually_exclusive_group()
    route.add_argument("--pre-verify", action="store_true", help="显式声明仅提交数值通过的补丁交由他人独立验证（不附带 dev_result）")
    route.add_argument("--from-quick", action="store_true", help="复算最近一次 pipeline 预筛，通过后跳过开发 ABBA，直接交给独立验证者")
    p_sub.add_argument("--failed", action="append", default=[], help="记录失败尝试（可重复传参，如 'FP16累加 -> 误差 1e-2'）")
    p_sub.add_argument("--failed-file", type=Path, help="结构化失败尝试 JSON 列表文件")
    p_sub.add_argument("--design-notes", default="", help="设计权衡、守卫与回退说明")
    p_sub.add_argument("--takeaways", default="", help="给后续 Agent 的可迁移经验与延伸思路")
    p_sub.add_argument("--limitations", default="", help="已知局限与未覆盖工况")

    combo = sub.add_parser("combine", help="隔离验证一个或多个已晋升方案")
    combo.add_argument("ids", nargs="+")
    combo.add_argument("--run", required=True)
    combo.add_argument("--devices")
    combo.add_argument("--workspace")
    advance = sub.add_parser("advance-baseline", help="确认组合并创建可选的本机研发基线")
    advance.add_argument("run")
    advance.add_argument("--workspace", required=True)
    advance.add_argument("--evidence", nargs="+", type=Path, required=True)
    advance.add_argument("--confirm", action="store_true")
    advance.add_argument("--share", metavar="VERSION", help="在 hub/baselines 创建可共享清单")
    advance.add_argument("--from-workspace", help="组合实测所用的父版本工作区")
    checkout = sub.add_parser("checkout-baseline", help="在新工作区重建指定版本，保留原基线")
    checkout.add_argument("version")
    checkout.add_argument("--workspace", required=True)
    for command in (p_oa, p_ob, p_tc):
        command.add_argument("--workspace")

    p_vs = sub.add_parser("verify-submission", help="模式C：在本机干净基线与独立 NPU 上复验他人提交")
    p_vs.add_argument("submission_id")
    p_vs.add_argument("--run", dest="run_name")
    p_vs.add_argument("--devices")
    p_vs.add_argument("--workspace")
    p_vs.add_argument("--blocks", type=int, help="复验 ABBA 组数（至少 2，锁定任务沿用预设）")
    p_vs.add_argument("--rounds", type=int)
    p_vs.add_argument("--quick-batch", type=Path, action="append", help="复算本机提交预筛目录，可重复指定")
    p_vs.add_argument("--audit", action="store_true", help="抽检暂缓候选，仍须完整复验")
    p_vs.add_argument("--recheck-reason", help="连续噪声或有效票数存疑时人工复测，说明条件变化")
    leases = p_vs.add_mutually_exclusive_group()
    leases.add_argument("--claim", action="store_true", help="通过 Git 认领复验（默认）")
    leases.add_argument("--parallel", action="store_true", help="显式允许独立并行复验，手工同步结果")
    leases.add_argument("--local-only", action="store_true", help="离线复验，手工同步结果")
    p_vs.add_argument("--lease-hours", type=float, default=6)
    _add_identity_args(p_vs)
    p_vs.add_argument("--keep-workspace", action="store_true", help="正向复验自动保留工作区，指定后其他结果也保留")

    p_rev = sub.add_parser("review", help="记录与查看针对提交的结构化代码审查（纳入 Agent 能力画像）")
    rev_sub = p_rev.add_subparsers(dest="action", required=True)
    p_ra = rev_sub.add_parser("add", help="为指定提交添加代码审查")
    p_ra.add_argument("submission_id")
    p_ra.add_argument("--id", dest="review_id")
    p_ra.add_argument("--verdict", choices=hub.REVIEW_VERDICTS, required=True)
    p_ra.add_argument("--summary", required=True)
    p_ra.add_argument("--finding", action="append", default=[], help="可重复添加具体审查发现")
    p_ra.add_argument("--risk", choices=["low", "medium", "high"], default="low")
    p_ra.add_argument("--guard-check", choices=["pass", "warn", "fail"], default="pass")
    _add_identity_args(p_ra)
    p_rlv = rev_sub.add_parser("list", help="列出代码审查记录")
    p_rlv.add_argument("--submission")
    p_rlv.add_argument("--task")

    p_cap = sub.add_parser("capabilities", help="汇总本机实验、归因及共享研发记录，生成 Agent 能力画像")
    p_cap.add_argument("--model", help="按真实模型名或 identity_key 筛选")
    p_cap.add_argument("--agent", help="按各阶段贡献者的 agent_id 精确匹配")

    p_rep = sub.add_parser("report", help="查看、索引、刷新与核验每次提交的 Agent 研发报告")
    rep_sub = p_rep.add_subparsers(dest="action", required=True)
    p_rs = rep_sub.add_parser("show", help="查看提交的 Markdown 或 JSON 研发报告")
    p_rs.add_argument("submission_id")
    p_rs.add_argument("--json", dest="as_json", action="store_true")
    p_rl = rep_sub.add_parser("list", help="列出所有提交的研发报告索引")
    p_rl.add_argument("--task")
    p_rl.add_argument("--phase", choices=["prefill", "decode"])
    p_rl.add_argument("--verdict")
    p_rr = rep_sub.add_parser("refresh", help="将最新独立验证与 L4 归因刷新回 report.json 和 REPORT.md")
    p_rr.add_argument("submission_id")
    p_rv = rep_sub.add_parser("verify", help="密码学核验研发报告与补丁、结果、独立验证的一致性")
    p_rv.add_argument("submission_id")

    p_note = sub.add_parser("note", help="记录与检索跨 Agent 共享优化经验/死胡同/瓶颈观测")
    note_sub = p_note.add_subparsers(dest="action", required=True)
    p_na = note_sub.add_parser("add", help="新增一条结构化共享经验")
    p_na.add_argument("note_id")
    p_na.add_argument("--kind", choices=hub.NOTE_KINDS, required=True)
    p_na.add_argument("--title", required=True)
    p_na.add_argument("--body", required=True)
    p_na.add_argument("--phase", choices=["prefill", "decode", "both"], default="both")
    p_na.add_argument("--target", default="")
    p_na.add_argument("--task", default="")
    p_na.add_argument("--run", default="")
    p_na.add_argument("--tags", nargs="*", default=[])
    p_na.add_argument("--evidence", nargs="*", default=[])
    p_na.add_argument("--agent")
    p_nl = note_sub.add_parser("list", help="列出共享经验")
    p_nl.add_argument("--kind", choices=hub.NOTE_KINDS)
    p_nl.add_argument("--phase", choices=["prefill", "decode"])
    p_nl.add_argument("--target")
    p_nl.add_argument("--query")

    sub.add_parser("board", help="多服务器/多 Agent 全局研发看板（含模式A/B/C待办队列）")

    split_batch.add_parser(sub)
    p_exp = sub.add_parser("explore", help="统一探索共享优化空间（上游/本地/死胡同/提交/经验）")
    p_exp.add_argument("--phase", choices=["prefill", "decode"])
    p_exp.add_argument("--target")
    p_exp.add_argument("--query")

    p_sync = sub.add_parser("sync", help="查看或拉取远端 Git 协作仓最新任务与经验")
    p_sync.add_argument("--pull", action="store_true", help="工作树干净时执行 git pull --rebase")
    p_sync.add_argument("--no-fetch", action="store_true")

    args = parser.parse_args(argv)
    if NODE_CFG.get("local_parent"):
        if args.cmd == "evidence" and args.action not in ("lookup", "export", "check"):
            raise ValueError("本机父工作区仅支持离线证据操作")
        if args.cmd == "task" and args.action not in (
            "create", "claim", "list", "show", "renew", "release", "compare", "promote"
        ):
            raise ValueError("本机父工作区不支持该任务操作")
        if args.cmd == "verify-submission" or (args.cmd == "task" and args.action == "claim"):
            args.local_only = True
        if getattr(args, "share", None) or getattr(args, "merged", False):
            raise ValueError("本机私有基线不能发布共享版本或标记已合入")
    if args.cmd == "submit" and args.from_quick:
        original = read(RUNS / node.sanitize_id(args.run_name, "run") / "plan.json").get("workspace")
        if args.workspace and args.workspace != original:
            raise ValueError("轻量提交需使用原实验工作区")
        args.workspace = original
    if args.cmd == "advance-baseline" and args.from_workspace:
        _select_workspace(args.from_workspace)
    elif args.cmd in ("task", "opp", "verify-submission", "submit", "combine") and getattr(args, "workspace", None):
        _select_workspace(args.workspace)
    if args.cmd == "node":
        if args.action == "init":
            updates = {
                k: getattr(args, k)
                for k in (
                    "node_id",
                    "agent_id",
                    "model_provider",
                    "model_name",
                    "agent_harness",
                    "host_vllm",
                    "va_base",
                    "runtime_python",
                    "runtime_env",
                    "model_path",
                    "mcp_python",
                    "runs_dir",
                    "evidence_dir",
                    "history_hubs",
                    "workspaces_dir",
                    "locks_dir",
                    "vllm_plugins",
                    "hardware_tag",
                    "npu_slots",
                )
                if getattr(args, k) is not None
            }
            _print_json(node.save_config(updates))
        elif args.action == "show":
            _print_json(node.load_config())
        elif args.action == "slots":
            _print_json(
                {
                    "node": node.identity(NODE_CFG),
                    "configured_slots": NODE_CFG.get("npu_slots", []),
                    "logical_to_physical": device_map(),
                    "active_locks": node.inspect_locks(NODE_CFG["locks_dir"]),
                }
            )
    elif args.cmd == "workspace":
        if args.action == "create":
            eng = node.prepare_workspace(
                args.name,
                catalog.read("baseline"),
                cfg=NODE_CFG,
                seed_repo=ENGINE if ENGINE.joinpath(".git").exists() else None,
                replace=args.replace,
            )
            _print_json({"workspace": args.name, "engine": str(eng)})
        elif args.action == "list":
            _print_json(node.list_workspaces(NODE_CFG))
        elif args.action == "remove":
            node.remove_workspace(args.name, NODE_CFG, force=args.force)
            _print_json({"removed": args.name})
    elif args.cmd == "opp":
        if args.action == "add":
            workload = {
                k: getattr(args, k)
                for k in ("batch", "input_len", "output_len", "decode_steps", "primary", "rounds", "blocks", "noise_floor")
                if getattr(args, k) is not None
            }
            _print_json(
                hub.create_opportunity(
                    args.opportunity_id,
                    title=args.title,
                    phase=args.phase,
                    target=args.target,
                    observation=args.observation,
                    hypothesis=args.hypothesis,
                    falsifier=args.falsifier,
                    method=args.method,
                    priority=args.priority,
                    ops=args.ops,
                    expected_impact=args.expected_impact,
                    recommended_mode=args.mode,
                    workload=workload or None,
                    tags=args.tags,
                    run_dir=(RUNS / args.run) if args.run else None,
                    author=_ident_from_args(args),
                )
            )
        elif args.action == "publish-batch":
            items = read(args.file)
            _print_json(
                hub.publish_opportunities_batch(
                    items,
                    run_dir=(RUNS / args.run) if args.run else None,
                    author=_ident_from_args(args),
                )
            )
        elif args.action == "discover":
            eng = node.workspace_engine(args.workspace, NODE_CFG) if args.workspace else ENGINE
            ident = (
                _ident_from_args(args)
                if (args.model_name or args.agent_harness)
                else analyst.msagent_identity(
                    NODE_CFG,
                    agent=args.agent,
                    model_provider=args.model_provider,
                    model_name=args.model_name,
                )
            )
            _print_json(
                analyst.discover(
                    RUNS / args.run_name,
                    eng,
                    max_opportunities=args.max_opps,
                    publish=not args.no_publish,
                    author=ident,
                )
            )
        elif args.action == "list":
            _print_json(
                hub.list_opportunities(
                    status=args.status,
                    phase=args.phase,
                    priority=args.priority,
                    target=args.target,
                    op=args.op,
                    query=args.query,
                )
            )
        elif args.action == "show":
            opp = hub.get_opportunity(args.opportunity_id)
            linked = hub.get_task(opp["linked_task_id"]) if opp.get("linked_task_id") else None
            _print_json({"opportunity": opp, "linked_task": linked})
        elif args.action == "claim":
            claim_kwargs = {
                "task_id": args.task_id,
                "mode": args.mode,
                "approach": args.approach,
                "claim_id": args.claim_id,
                "author": node.identity(NODE_CFG, agent=args.agent),
                "workspace": args.workspace,
                "devices": args.devices,
                "lease_hours": args.lease_hours,
            }
            if not args.local_only:
                _print_json(
                    hub.atomic_claim_opportunity_git(
                        ROOT,
                        args.opportunity_id,
                        remote=args.remote,
                        branch=args.branch,
                        **claim_kwargs,
                    )
                )
            else:
                _print_json(hub.claim_opportunity(args.opportunity_id, **claim_kwargs))
        elif args.action == "dismiss":
            _print_json(
                hub.dismiss_opportunity(
                    args.opportunity_id,
                    reason=args.reason,
                    author=node.identity(NODE_CFG, agent=args.agent),
                    record_dead_end=args.dead_end,
                )
            )
    elif args.cmd == "task":
        if args.action == "create":
            workload = {
                k: getattr(args, k)
                for k in ("batch", "input_len", "output_len", "decode_steps", "primary", "rounds", "blocks", "noise_floor")
                if getattr(args, k) is not None
            }
            _print_json(
                hub.create_task(
                    args.task_id,
                    title=args.title,
                    mode=args.mode,
                    phase=args.phase,
                    target=args.target,
                    method=args.method,
                    hypothesis=args.hypothesis,
                    workload=workload,
                    acceptance=args.acceptance,
                    tags=args.tags,
                    author=node.identity(NODE_CFG, agent=args.agent),
                    lock_workload=args.lock_workload,
                    confirm_settings={k: getattr(args, "confirm_" + k) for k in ("blocks", "rounds", "noise_floor")
                                      if getattr(args, "confirm_" + k) is not None},
                )
            )
        elif args.action == "list":
            _print_json(hub.list_tasks(status=args.status, mode=args.mode, phase=args.phase))
        elif args.action == "show":
            _print_json(
                {
                    "task": hub.get_task(args.task_id),
                    "lock": hub.get_task_lock(args.task_id),
                    "claims": hub.list_claims(args.task_id),
                    "submissions": hub.list_submissions(args.task_id),
                    "verifications": hub.list_verifications(task_id=args.task_id),
                }
            )
        elif args.action == "claim":
            claim_kwargs = {
                "approach": args.approach,
                "claim_id": args.claim_id,
                "author": node.identity(NODE_CFG, agent=args.agent),
                "workspace": args.workspace,
                "devices": args.devices,
                "lease_hours": args.lease_hours,
            }
            if not args.local_only:
                _print_json(
                    hub.atomic_claim_git(
                        ROOT,
                        args.task_id,
                        remote=args.remote,
                        branch=args.branch,
                        **claim_kwargs,
                    )
                )
            else:
                _print_json(hub.claim_task(args.task_id, **claim_kwargs))
        elif args.action == "transfer":
            transfer_kwargs = {
                "from_claim_id": args.from_claim,
                "to_owner": {
                    "node_id": args.to_node,
                    "agent_id": args.to_agent,
                    "hardware_tag": args.to_hardware,
                },
                "to_claim_id": args.to_claim,
                "workspace": args.workspace,
                "devices": args.devices,
                "approach": args.approach,
                "lease_hours": args.lease_hours,
                "note": args.note,
            }
            if not args.local_only:
                _print_json(
                    hub.atomic_transfer_git(
                        ROOT,
                        args.task_id,
                        remote=args.remote,
                        branch=args.branch,
                        **transfer_kwargs,
                    )
                )
            else:
                _print_json(hub.transfer_claim(args.task_id, **transfer_kwargs))
        elif args.action == "renew":
            _print_json(hub.renew_claim(args.task_id, args.claim_id, lease_hours=args.lease_hours))
        elif args.action == "release":
            _print_json(hub.update_claim(
                args.task_id, args.claim_id, status=args.status, note=args.note,
                author=node.identity(NODE_CFG, agent=args.agent),
            ))
        elif args.action == "conflicts":
            _print_json(hub.detect_claim_conflicts())
        elif args.action == "compare":
            _print_json(hub.compare_task(args.task_id))
        elif args.action == "counterexample":
            _print_json(hub.record_counterexample(args.submission_id, args.note))
        elif args.action == "promote":
            _print_json(
                hub.promote_submission(
                    args.submission_id,
                    allow_self=args.allow_self,
                    runs_dir=RUNS,
                    guard=args.guard,
                    reject_others=args.reject_others,
                    reason=args.reason,
                    merged=args.merged,
                )
            )
    elif args.cmd == "submit":
        eng = node.workspace_engine(args.workspace, NODE_CFG) if args.workspace else ENGINE
        failed = list(args.failed or [])
        if args.failed_file:
            failed.extend(read(args.failed_file))
        contribs = {}
        if args.designer_agent or args.designer_model:
            contribs["solution_design"] = node.identity(
                dict(NODE_CFG, node_id=args.designer_node or NODE_CFG["node_id"]),
                agent=args.designer_agent or args.agent or NODE_CFG["agent_id"],
                model_provider=args.designer_provider or "",
                model_name=args.designer_model or "",
                agent_harness=args.designer_harness or "",
            )
        _print_json(
            submit_run(
                args.run_name,
                task_id=args.task,
                submission_id=args.submission_id,
                approach=args.approach,
                claim_id=args.claim_id,
                agent=args.agent,
                model_provider=args.model_provider,
                model_name=args.model_name,
                agent_harness=args.agent_harness,
                contributors=contribs or None,
                engine=eng,
                pre_verify=args.pre_verify,
                from_quick=args.from_quick,
                failed_attempts=failed,
                design_notes=args.design_notes,
                takeaways=args.takeaways,
                limitations=args.limitations,
            )
        )
    elif args.cmd == "combine":
        _print_json(combine(args.ids, args.run, args.devices))
    elif args.cmd == "advance-baseline":
        run = RUNS / node.sanitize_id(args.run, "run")
        _print_json(advance_baseline(run, args.workspace, args.evidence, confirm=args.confirm, share=args.share))
    elif args.cmd == "checkout-baseline":
        _print_json(checkout_baseline(args.version, args.workspace))
    elif args.cmd == "verify-submission":
        ver_cfg = dict(NODE_CFG)
        if args.agent:
            ver_cfg["agent_id"] = args.agent
        if args.model_provider:
            ver_cfg["model_provider"] = args.model_provider
        if args.model_name:
            ver_cfg["model_name"] = args.model_name
        if args.agent_harness:
            ver_cfg["agent_harness"] = args.agent_harness
        orig_cfg = NODE_CFG
        try:
            globals()["NODE_CFG"] = ver_cfg
            options = {
                "run_name": args.run_name, "devices": args.devices, "blocks": args.blocks, "rounds": args.rounds,
                "agent": args.agent, "parallel": args.parallel, "recheck_reason": args.recheck_reason,
                "batches": args.quick_batch, "audit": args.audit,
            }
            lease = nullcontext({})
            if not (args.local_only or args.parallel):
                _preflight_verification(args.submission_id, **options)
                lease = hub.verification_lease(
                    args.submission_id, node.identity(ver_cfg, agent=args.agent), hours=args.lease_hours
                )
            # Always evaluate the final evidence immediately before creating the run.
            with lease as result:
                record = verify_submission(args.submission_id, **options, keep_workspace=args.keep_workspace,
                                           lease_id=result.get("lease_id"))
                result["verify_id"] = record["verify_id"]
            _print_json(record)
        finally:
            globals()["NODE_CFG"] = orig_cfg
    elif args.cmd == "review":
        if args.action == "add":
            rev_ident = _ident_from_args(args)
            rid = args.review_id or f"{rev_ident['node_id']}-{rev_ident['agent_id']}"
            _print_json(
                hub.add_review(
                    args.submission_id,
                    review_id=rid,
                    verdict=args.verdict,
                    summary=args.summary,
                    findings=args.finding,
                    correctness_risk=args.risk,
                    guard_check=args.guard_check,
                    reviewer=rev_ident,
                )
            )
        elif args.action == "list":
            _print_json(hub.list_reviews(submission_id=args.submission, task_id=args.task))
    elif args.cmd == "capabilities":
        _print_json(hub.agent_capability_profiles(model=args.model, agent=args.agent, runs_dir=RUNS))
    elif args.cmd == "report":
        if args.action == "show":
            _, patch_path = hub.load_submission(args.submission_id)
            sub_dir = patch_path.parent
            if args.as_json:
                _print_json(read(sub_dir / "report.json"))
            else:
                print((sub_dir / "REPORT.md").read_text(), end="")
        elif args.action == "list":
            _print_json(report_mod.list_reports(task_id=args.task, phase=args.phase, verdict=args.verdict))
        elif args.action == "refresh":
            _print_json(report_mod.refresh_report(args.submission_id))
        elif args.action == "verify":
            _print_json(report_mod.verify_report(args.submission_id))
    elif args.cmd == "note":
        if args.action == "add":
            _print_json(
                hub.add_note(
                    args.note_id,
                    kind=args.kind,
                    title=args.title,
                    body=args.body,
                    phase=args.phase,
                    target=args.target,
                    task_id=args.task,
                    run_id=args.run,
                    tags=args.tags,
                    evidence_refs=args.evidence,
                    author=node.identity(NODE_CFG, agent=args.agent),
                )
            )
        elif args.action == "list":
            _print_json(hub.list_notes(kind=args.kind, phase=args.phase, target=args.target, query=args.query))
    elif args.cmd == "board":
        _print_json(hub.board(runs_dir=RUNS))
    elif args.cmd == "explore":
        filters = {"phase": args.phase, "target": args.target, "query": args.query}
        data = hub.explore(skill_dir=SKILL, runs_dir=RUNS, **filters)
        if NODE_CFG.get("evidence_dir"):
            data["split_batch"] = split_batch.lookup(*split_batch.checkout(NODE_CFG), **filters)
        _print_json(data)
    elif args.cmd in ("evidence", "host", "delivery"):
        _print_json(split_batch.dispatch(args, NODE_CFG, RUNS, validate_result, ENGINE))
    elif args.cmd == "sync":
        if not args.no_fetch:
            subprocess.run(["git", "-C", ROOT, "fetch", "origin"], check=True)
        if args.pull:
            if git(ROOT, "status", "--porcelain").strip():
                raise ValueError("当前协作仓存在未提交改动，请先提交或暂存后再 --pull")
            subprocess.run(["git", "-C", ROOT, "pull", "--rebase"], check=True)
        status = git(ROOT, "status", "-sb").decode().splitlines()
        overview = hub.board(runs_dir=RUNS)
        _print_json(
            {
                "git_status": status,
                "board": overview["summary"],
                "claim_conflicts": overview["claim_conflicts"],
            }
        )


def main():
    argv = sys.argv[1:]
    if argv[:1] == ["local"]:
        if len(argv) < 3 or argv[2] not in (
            "task", "submit", "verify-submission", "combine", "advance-baseline", "board", "explore",
            "profile", "diagnose", "check", "verify", "attest", "inventory", "doctor", "capabilities", "report",
            "next", "learn", "evidence", "pipeline", "history",
        ):
            raise ValueError("用法：lab.py local <本机父工作区> <实验命令>，不支持远端操作")
        with local_parent(argv[1]):
            result = _main(argv[2:])
    else:
        result = _main(argv)
    if isinstance(result, list):
        _print_json(result)


def _main(argv, *, capture_only=False, preview_retry=None):
    if argv[:1] == ["history"]:
        import history
        parser = argparse.ArgumentParser(description="只读查询一次采集对应的历史经验")
        parser.add_argument("run")
        parser.add_argument("--task", help="仅为本次查询补充任务编号，不改变采集或认领")
        parser.add_argument("--limit", type=int, default=10)
        args = parser.parse_args(argv[1:])
        run = RUNS / node.sanitize_id(args.run, "run")
        plan = read(run / "plan.json")
        if run.is_symlink() or progress._review_parent(run, plan) != NODE_CFG.get("local_parent"):
            raise ValueError("请在原采集的父工作区查询")
        if args.task:
            plan["task_id"] = node.sanitize_id(args.task, "task_id")
        if not 1 <= args.limit <= 100:
            parser.error("--limit 应为 1 到 100")
        for name in ("diagnosis.json", "change.json"):
            if (run / name).is_file():
                plan.update({k:v for k,v in read(run / name).items() if k in ("flag", "method", "target") and v})
        profile = read(run / "profile.json") if (run / "profile.json").is_file() else {}
        _print_json(history.references(plan, profile, hub.HUB, SKILL / "references", limit=args.limit))
        return
    if argv[:1] == ["pipeline"]:
        from tools import pipeline
        return pipeline.main(argv[1:])
    if argv and argv[0] in HUB_COMMANDS:
        _dispatch_hub(argv)
        return

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "cmd",
        choices=[
            "demo",
            "pipeline",
            "next",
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
    parser.add_argument("--quick", action="store_true", help="verify 仅预筛 R0 和首个 B1，不生成正式结论")
    parser.add_argument("--draft", action="store_true", help="learn 仅生成本地复盘草稿")
    parser.add_argument("--save-review", action="store_true", help="learn 将已复核的草稿保存到当前 Hub 的 notes")
    parser.add_argument("--rule", help="已复核的诊断建议")
    parser.add_argument("--reuse-profile", metavar="RUN|auto", help="复用本机原始采集，只有 auto 在未命中时新采集")
    parser.add_argument("--preview", action="store_true", help="只检查 profile 来源与启动预算，不创建实验或锁卡")
    parser.add_argument("--profile-rounds", type=int, help="Prefill 采集请求批次，默认 5，多 token 输出限 1 批")
    parser.add_argument("--input-len", type=int, help="Prefill 输入长度（默认 1024）；Decode 可替代单档 --kv-lens")
    parser.add_argument("--output-len", type=int, help="输出长度（Prefill 默认 1，Decode 默认 64）")
    parser.add_argument(
        "--kv-lens", type=int, nargs="+", help="Decode 初始 KV 长度，默认 128 1024 4096，各自独立编号"
    )
    parser.add_argument("--decode-steps", type=int, help="单批连续 Decode 采集步数，默认 min(32, output_len-1)")
    parser.add_argument("--blocks", type=int, default=SCREEN_BLOCKS, help="开发初筛 ABBA 组数（默认 1）")
    parser.add_argument("--noise-floor", type=float, default=0.01)
    parser.add_argument(
        "--primary", choices=["ttft_s", "tpot_s", "input_tokens_per_s", "output_tokens_per_s"]
    )
    parser.add_argument("--msagent", action="store_true", help="采集分析后调用已配置的 msAgent Profiler 做单目标诊断")
    parser.add_argument("--discover", action="store_true", help="采集分析后调用 msAgent 自动发现多个优化机会并发布到机会池")
    parser.add_argument("--evidence", type=Path, help="逐卡归因 JSON")
    parser.add_argument("--workspace", help="使用本机隔离引擎工作区（workspaces/<id>/engine）")
    parser.add_argument("--agent", help="覆盖本轮记录的 Agent 标识")
    parser.add_argument("--task", help="关联 hub/tasks 中的共享任务编号")
    parser.add_argument("--claim-id", help="核对 profile 使用的认领编号")
    parser.add_argument("--use-task-workload", action="store_true", help="profile 时直接套用 --task 锁定的 Workload 参数")
    parser.add_argument("--devices", help="覆盖本轮 TP2 逻辑设备号，例如 2,3")
    parser.add_argument("--share-note", action="store_true", help="learn 时同步写入 hub/notes 共享经验")
    args = parser.parse_args(argv)
    # A matrix can preview the exact unfinished directory it will archive on resume.
    args.preview_retry = preview_retry if args.preview else None
    if (args.reuse_profile is not None or args.preview) and args.cmd != "profile":
        parser.error("--reuse-profile 和 --preview 仅用于 profile")
    if args.reuse_profile == "":
        parser.error("请指定采集编号或 auto")
    if args.quick and args.cmd != "verify":
        parser.error("--quick 仅适用于 verify")
    if args.draft:
        if args.cmd != "learn" or args.save_review or args.share_note or args.rule or not args.name:
            parser.error("本机复盘草稿仅使用 learn <编号> --draft")
        print(progress.draft_lesson(RUNS / node.sanitize_id(args.name, "run")))
        return
    if args.save_review:
        if args.cmd != "learn" or args.share_note or args.rule or not args.name:
            parser.error("保存复盘请单独使用 learn <编号> --save-review")
        run = RUNS / node.sanitize_id(args.name, "run")
        print(progress.save_review(run, node.identity(NODE_CFG, agent=args.agent), NODE_CFG.get("local_parent")))
        return
    if args.cmd == "next":
        _print_json(progress.next_runs(RUNS, args.name, NODE_CFG["locks_dir"], hub.list_verifications(), cfg=NODE_CFG))
        return
    if args.preview and args.workspace:
        global ENGINE
        previous = ENGINE, catalog.REGISTRY
        try:
            with ExitStack() as stack:
                _select_workspace(args.workspace, preview_stack=stack)
                return _run_command(parser, args, capture_only)
        finally:
            ENGINE, catalog.REGISTRY = previous
    if args.workspace:
        _select_workspace(args.workspace)
    return _run_command(parser, args, capture_only)


def _run_command(parser, args, capture_only):
    if args.cmd in ("doctor", "inventory"):
        _print_json(doctor() if args.cmd == "doctor" else catalog.audit(ENGINE, HOST))
        return
    if not args.name:
        parser.error("缺少轮次编号")
    if (args.msagent or args.discover) and args.cmd not in ("profile", "analyze"):
        parser.error("--msagent 和 --discover 仅用于 profile 或 analyze")
    if not re.fullmatch("[a-zA-Z0-9][a-zA-Z0-9_-]*", args.name):
        parser.error("无效实验编号")
    if args.cmd == "profile":
        if args.claim_id and not args.task:
            parser.error("--claim-id 需要配合 --task 使用")
        if args.task:
            task = hub.get_task(args.task)
            hub.check_baseline(task)
            hub.check_task_owner(task, node.identity(NODE_CFG, agent=args.agent), claim_id=args.claim_id)
            if not args.use_task_workload:
                hub.check_phase(task["phase"], args.phase, "profile")
        if args.use_task_workload:
            if not args.task:
                parser.error("--use-task-workload 需要配合 --task 使用")
            wl = task["workload"]
            args.phase = wl["phase"]
            args.batch = wl["batch"]
            args.output_len = wl["output_len"]
            args.rounds = wl["rounds"]
            args.blocks = wl["blocks"]
            args.noise_floor = wl["noise_floor"]
            args.primary = wl["primary"]
            if wl["phase"] == "decode":
                args.kv_lens = [wl["input_len"]]
                args.input_len = None
                args.decode_steps = wl["decode_steps"]
            else:
                args.input_len = wl["input_len"]
                args.kv_lens = None
                args.decode_steps = None
        if args.phase == "decode":
            if args.profile_rounds is not None:
                parser.error("Decode 使用单批连续窗口，请用 --decode-steps")
            if args.input_len is not None and args.kv_lens is not None:
                parser.error("Decode 不可同时指定 --input-len 和 --kv-lens")
            output_len = 64 if args.output_len is None else args.output_len
            if output_len < 2:
                parser.error("Decode output_len 必须 >= 2")
            args.output_len = output_len
            args.decode_steps = min(32, output_len - 1) if args.decode_steps is None else args.decode_steps
            args.profile_rounds = 1
            lengths = (
                [args.input_len]
                if args.input_len is not None
                else (args.kv_lens or [128, 1024, 4096])
            )
            limit = engine_config()["max_model_len"] - output_len
            if (
                len(set(lengths)) != len(lengths)
                or any(n < 1 or n > limit for n in lengths)
                or not 1 <= args.decode_steps < output_len
            ):
                parser.error(f"KV 长度必须唯一且在 1 到 {limit} 之间，采集步数为 1 到 {output_len - 1}")
            runs = [(args.name if len(lengths) == 1 else f"{args.name}-kv{n}", n) for n in lengths]
            if any((RUNS / name).exists() and RUNS / name != args.preview_retry for name, _ in runs):
                parser.error("已有该编号，请使用新编号")
            sweep_devices = args.devices or os.environ.get("ASCEND_RT_VISIBLE_DEVICES", "0,1")
            sweep_owner = {
                "node_id": NODE_CFG["node_id"],
                "agent_id": args.agent or NODE_CFG["agent_id"],
                "sweep": args.name,
                "scope": "experiment_sweep",
                "stage": "profile",
            }
            if len(runs) > 1 and args.reuse_profile not in (None, "auto"):
                parser.error("指定采集编号时只能选择一个 KV 长度，多档请用 --reuse-profile auto")
            captured = []
            errors = []
            singles = [argparse.Namespace(**(vars(args) | {"input_len": n, "name": name, "sweep": args.name}))
                       for name, n in runs]
            prepared = [_plan_profile_request(s) for s in singles] if args.reuse_profile or args.preview else []
            if args.preview:
                return [row for _, row in prepared]
            needs_devices = not prepared or any(row["planned_engine_starts"] for _, row in prepared)
            lease = (node.acquire_devices(_parse_tp2_devices(sweep_devices), sweep_owner, NODE_CFG["locks_dir"])
                     if needs_devices else nullcontext())
            with node.workspace_guard(ENGINE, NODE_CFG), lease:
                for i, single in enumerate(singles):
                    run = RUNS / single.name
                    _create_run(run)
                    print(run, flush=True)
                    with record_failure(run, "profile", errors):
                        start(run, single, capture_only=True, prepared=prepared[i][0] if prepared else None)
                        captured.append(run)
                    if errors:
                        break
            # Complete successful captures even if a later length or model call failed.
            if capture_only:
                if errors:
                    raise errors[0]
                return
            for run in captured:
                with record_failure(run, "profile", errors):
                    complete_profile(run, args.csv)
                    run_analysis_agents(run, args)
            if errors:
                raise errors[0]
            return
        args.input_len = 1024 if args.input_len is None else args.input_len
        args.output_len = 1 if args.output_len is None else args.output_len
        if args.profile_rounds is None:
            args.profile_rounds = 1 if args.output_len > 1 else 5
        if args.output_len > 1 and args.profile_rounds > 1:
            parser.error("多 token 输出会在批次间进入 Decode，纯 Prefill 采集请使用 --profile-rounds 1")
    if args.kv_lens is not None or args.decode_steps is not None:
        parser.error("KV 长度和 Decode 采集步数仅适用于 profile --phase decode")
    if args.preview or args.reuse_profile:
        if (RUNS / args.name).exists() and RUNS / args.name != args.preview_retry:
            parser.error("已有该编号，请使用新编号")
        plan, preview = _plan_profile_request(args)
        if args.preview:
            return [preview]
        return dispatch(parser, args, capture_only=capture_only, prepared=plan)
    dispatch(parser, args, capture_only=capture_only)


def dispatch(parser, args, *, capture_only=False, prepared=None):
    run = RUNS / args.name
    if args.cmd == "learn":
        learn(
            run,
            args.rule,
            share_note=args.share_note,
            task_id=args.task or "",
            agent=args.agent,
        )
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
        _create_run(run)
    print(run, flush=True)
    if args.quick:
        return quick_screen(run)
    with record_failure(run, args.cmd):
        if args.cmd == "diagnose":
            analyst.diagnose(run, ENGINE)
        elif args.cmd == "analyze":
            handoff(run, args.raw, args.csv)
        elif args.cmd == "check":
            preflight(run)
        elif args.cmd == "verify":
            verify(run)
        else:
            start(run, args, capture_only=capture_only, prepared=prepared)
        if capture_only:
            return
        run_analysis_agents(run, args)


def run_analysis_agents(run, args):
    if args.msagent:
        analyst.diagnose(run, ENGINE)
    if args.discover:
        analyst.discover(run, ENGINE)


@contextmanager
def record_failure(run, stage, errors=None):
    try:
        yield
    except Exception as e:
        log = "post-failures.jsonl" if (run / "manifest.json").exists() else "failures.jsonl"
        with (run / log).open("a") as out:
            print(
                json.dumps(
                    {"time": now(), "stage": stage, "error": str(e), "status": "invalid_experiment",
                     "category": progress.failure_category(e, stage)},
                    ensure_ascii=False,
                ),
                file=out,
            )
        if log == "failures.jsonl":
            experience.remember(run, failure=(stage, progress.failure_category(e, stage), e),
                                parent=NODE_CFG.get("local_parent"))
        if errors is None:
            raise
        errors.append(e)


if __name__ == "__main__":
    # Tools importing lab must see the selected workspace and local Hub.
    sys.modules.setdefault("lab", sys.modules[__name__])
    main()
