"""Profile, run and validate paired experiments."""

import hashlib
import json
import os
import re
import shutil
import signal
import subprocess
import tempfile
import time
from argparse import Namespace
from contextlib import contextmanager
from pathlib import Path
from types import ModuleType

import analyst
import catalog
import experience
import hub
import node
import profile_reuse
import progress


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


def doctor(lab, engine=None, host=None, cfg=None):
    cfg = cfg or lab.NODE_CFG
    engine = Path(engine) if engine else lab.ENGINE
    host = Path(host) if host else lab.HOST
    rows = catalog.audit(engine, host)
    runtime = Path(cfg["runtime_python"])
    probe = (
        "import json,importlib.metadata as m;print(json.dumps({n:m.version(n) for n in "
        "['vllm','vllm-ascend','torch','torch-npu','triton-ascend']}))"
    )
    versions = json.loads(subprocess.check_output([runtime, "-c", probe]))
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
        "extensions": {p.name: lab.digest(p) for p in files},
        "runtime_verified": None,
        "msagent": analyst.binary(),
        "devices": sorted(str(p) for p in Path("/dev").glob("davinci[0-9]*")),
        "logical_to_physical": lab.device_map(),
    }


def snapshot(lab, plan, engine=None, host=None):
    engine = Path(engine) if engine else lab.ENGINE
    host = Path(host) if host else lab.HOST
    if lab.git(engine, "ls-files", "--others", "--exclude-standard").strip():
        raise ValueError("请先用 git add -N 标记引擎新增文件，使其进入补丁")
    if lab.git(host, "status", "--porcelain").strip():
        raise ValueError("宿主 vLLM 工作树存在改动")
    model = Path(plan["engine"]["model"])
    weights = {p.name: [p.stat().st_size, p.stat().st_mtime_ns] for p in model.glob("*.safetensors")}
    if not weights:
        raise ValueError("缺少模型权重")
    registry = catalog.registry_snapshot()
    return {
        **({"local_parent": lab.NODE_CFG["local_parent"]} if lab.NODE_CFG.get("local_parent") else {}),
        "source": str(engine),
        "runtime": lab.doctor(engine=engine, host=host),
        "registry": catalog.fingerprint(registry),
        "registry_files": registry,
        "code": {
            str(p.relative_to(lab.ROOT)): lab.digest(p)
            for pattern in ("*.py", "rsi_lab/**/*.py")
            for p in lab.ROOT.glob(pattern)
        },
        "commit": lab.git(engine, "rev-parse", "HEAD").decode().strip(),
        "host_commit": lab.git(host, "rev-parse", "HEAD").decode().strip(),
        "model_files": {
            n: lab.digest(model / n) for n in ["config.json", "tokenizer.json", "chat_template.jinja"]
        },
        "weights_stat": weights,
        "runner": lab.digest(lab.ROOT / "worker.py"),
        "launcher": lab.digest(lab.ROOT / "launch.sh"),
    }


@contextmanager
def reference_source(lab, plan, engine=None):
    """Use the exact profiled Git tree, including no staged or local candidate files."""
    base_engine = Path(engine) if engine else lab.ENGINE
    environment = plan["environment"]
    commit = environment["commit"]
    with (
        node.workspace_guard(base_engine, lab.NODE_CFG),
        tempfile.TemporaryDirectory(prefix=".engine-ref-", dir=lab.ROOT) as temp,
    ):
        source = Path(temp)
        subprocess.run(
            ["git", "clone", "--quiet", "--no-local", "--no-checkout", base_engine, source], check=True
        )
        lab.git(source, "checkout", "--quiet", "--detach", commit)
        extensions = environment["runtime"]["extensions"]
        for name in extensions:
            shutil.copy2(base_engine / "vllm_ascend" / name, source / "vllm_ascend" / name)

        def check():
            if (
                lab.git(source, "rev-parse", "HEAD").decode().strip() != commit
                or lab.git(source, "status", "--porcelain").strip()
                or any(lab.digest(source / "vllm_ascend" / name) != sha for name, sha in extensions.items())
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


def runtime_env(lab, plan, source):
    env = dict(
        os.environ,
        ASCEND_QWEN_SOURCE=str(source),
        ASCEND_VLLM_HOST=str(lab.HOST),
        ASCEND_RT_VISIBLE_DEVICES=plan["devices"],
        RSI_RUNTIME_ENV=lab.NODE_CFG["runtime_env"],
        RSI_VLLM_PLUGINS=lab.NODE_CFG["vllm_plugins"],
    )
    for key in list(env):
        if key.startswith("VLLM_HUST_"):
            del env[key]
    return env


def _remaining(deadline):
    if deadline is None:
        return 45
    seconds = deadline - time.monotonic()
    if seconds <= 0:
        raise TimeoutError("采集预算已耗尽")
    return seconds


def _launch(cmd, env, log, deadline):
    if deadline is None:
        return subprocess.run(cmd, env=env, stdout=log, stderr=subprocess.STDOUT, check=False)
    _remaining(deadline)
    # The launcher is a shell. Terminate its private group, including worker processes.
    with subprocess.Popen(
        cmd, env=env, stdout=log, stderr=subprocess.STDOUT, start_new_session=True
    ) as child:
        try:
            child.wait(timeout=_remaining(deadline))
        except BaseException:
            try:
                os.killpg(child.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            child.wait()
            raise
        return subprocess.CompletedProcess(cmd, child.returncode)


def _check_devices(plan, devices, log, deadline):
    check = subprocess.run(
        ["npu-smi", "info"],
        stdout=log,
        stderr=subprocess.STDOUT,
        check=False,
        timeout=min(45, _remaining(deadline)),
    )
    mapping = plan.get("environment", {}).get("runtime", {}).get("logical_to_physical", {})
    if (
        check.returncode
        or any(not Path("/dev/davinci" + mapping.get(d, d)).exists() for d in devices)
        or (mapping and not set(devices) <= mapping.keys())
    ):
        raise RuntimeError(f"NPU 不可用，请检查 {log.name}")


def execute(
    lab: ModuleType,
    run: Path,
    arm: str,
    plan: dict,
    *,
    source: Path | None = None,
    engine: Path | None = None,
    probe_cache: Path | None = None,
) -> None:
    """Run one locked TP2 arm. Keep logs and propagate nonzero exits or capture timeouts."""
    profile_reuse.check_runtime(plan, lab.NODE_CFG)
    devices = lab._parse_tp2_devices(plan["devices"])
    active_engine = Path(engine) if engine else lab.ENGINE
    is_ref = arm in ("R0", "R1")
    if is_ref != (source is not None) or (is_ref and source.resolve() == active_engine.resolve()):
        raise ValueError("无补丁对照必须独立加载")
    source = source or active_engine
    env = lab.runtime_env(plan, source)
    settings = (
        plan["baseline"]
        if arm == "profile" or is_ref
        else lab.read(run / "arms.json")["B1" if lab.candidate(arm) else "B0"]
    )
    lab.save(run / f"{arm}.settings.json", settings)
    env.update(settings["env"])
    cmd = ["bash", str(lab.ROOT / "launch.sh"), str(run), arm]
    if probe_cache is not None:
        if not plan.get("cache_probe") or arm not in plan["order"] or is_ref or arm == "profile":
            raise ValueError("缓存复用仅限独立探测")
        cmd.extend(["--cache-probe", str(probe_cache)])
    owner = {
        "node_id": plan.get("node", {}).get("node_id", lab.NODE_CFG["node_id"]),
        "agent_id": plan.get("node", {}).get("agent_id", lab.NODE_CFG["agent_id"]),
        "run": run.name,
        "arm": arm,
    }
    if plan.get("sweep"):
        owner["sweep"] = plan["sweep"]
    with (
        node.workspace_guard(active_engine, lab.NODE_CFG),
        node.acquire_devices(devices, owner, lab.NODE_CFG["locks_dir"]),
    ):
        start = lab.now()
        with (run / (arm + ".log")).open("x") as log:
            deadline = lab.NODE_CFG.get("profile_deadline")
            _check_devices(plan, devices, log, deadline)
            launched = time.perf_counter()
            proc = _launch(cmd, env, log, deadline)
            elapsed = time.perf_counter() - launched
        lab.save(
            run / (arm + ".command.json"),
            {
                "cmd": cmd,
                "start": start,
                "end": lab.now(),
                "exit_code": proc.returncode,
                "process_s": elapsed,
                "source": str(source),
                "source_kind": "clean" if is_ref or (arm == "profile" and not plan.get("capture_for")) else "candidate",
                "commit": plan.get("environment", {}).get("commit"),
                "devices": plan["devices"],
            },
        )
        proc.check_returncode()


def align_profile(lab, run, raw, csv_only, engine):
    if raw == run / "raw":
        anchors = {str(i): lab.read(raw / f"anchors-{i}.json") for i in range(2)}
        plan = lab.read(run / "plan.json")
        coverage = lab.validate_capture(plan, anchors)
        if len(list(raw.rglob("op_statistic.csv"))) < 2:
            env = lab.runtime_env(plan, engine)
            env.update(plan["baseline"]["env"])
            with node.workspace_guard(engine, lab.NODE_CFG), (run / "export.log").open("x") as log:
                subprocess.run(
                    ["bash", str(lab.ROOT / "launch.sh"), str(run), "export"],
                    env=env, stdout=log, stderr=subprocess.STDOUT, check=True,
                )
        lab.save(
            raw / "step_map.json",
            {
                "clock_aligned": False,
                "ranks": anchors,
                "evidence": "ProfilerStep# + scheduler request/progress/count hash, graph is configured mode only",
            },
        )
    lab.analyze(raw, run, None if csv_only else lab.MCP)
    if raw == run / "raw":
        alignment = lab.read(run / "alignment.json")
        if alignment["status"] != "anchored" or alignment["matched_steps"] != len(anchors["0"]):
            raise ValueError("双卡采集未完整映射到逻辑步")
        if coverage is not None:
            lab.save(run / "prefill_coverage.json", coverage)


def handoff(lab, run, raw, csv_only):
    lab.align_profile(run, raw, csv_only, lab.ENGINE)
    analyst.prepare(run, lab.ENGINE)


def engine_config(lab):
    cfg = lab.read(lab.ROOT / "qwen35.json")
    if lab.NODE_CFG.get("model_path"):
        cfg["model"] = lab.NODE_CFG["model_path"]
    return cfg


def _decode_options(plan, args):
    if not 1 <= plan["batch"] <= plan["engine"]["max_num_seqs"] or plan["rounds"] < 3:
        raise ValueError("batch 或 rounds 超出范围")
    if (
        plan["input_len"] < 1
        or plan["output_len"] < 1
        or plan["input_len"] + plan["output_len"] > plan["engine"]["max_model_len"]
    ):
        raise ValueError("input_len + output_len 超出上下文范围")
    meta = getattr(args, "gdn_meta", False)
    if plan["phase"] != "decode":
        if meta:
            raise ValueError("--gdn-meta 仅用于 Decode 采集")
        return {}
    if plan["output_len"] < 2 or not 1 <= args.decode_steps < plan["output_len"]:
        raise ValueError("Decode output_len 需 >= 2 且 1 <= decode_steps < output_len")
    options = {"decode_steps": args.decode_steps}
    if meta:
        options["gdn_meta"] = True
    return options


def _profile_plan(lab, args):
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
        plan.update(engine=lab.engine_config(), devices=devices)
        agent_name = getattr(args, "agent", None)
        plan["node"] = node.identity(lab.NODE_CFG, agent=agent_name)
        if getattr(args, "sweep", None):
            plan["sweep"] = args.sweep
        task = None
        if getattr(args, "task", None):
            task = hub.get_task(args.task)
            hub.check_task_owner(task, plan["node"], claim_id=args.claim_id)
            plan["task_id"] = args.task
        if getattr(args, "workspace", None):
            plan["workspace"] = args.workspace
        plan.update(_decode_options(plan, args))
        if lab.git(lab.ENGINE, "status", "--porcelain").strip():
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
            order=lab.schedule(args.blocks),
        )
        if task is not None:
            hub.assert_workload_matches(task, plan, context="profile")
        lab._parse_tp2_devices(devices)
        plan["profile_runtime"] = profile_reuse.runtime_settings(lab.NODE_CFG)
        plan["environment"] = lab.snapshot(plan)
    return plan


def _plan_profile_request(lab, args):
    plan = lab._profile_plan(args)
    source, skipped = profile_reuse.select(lab.RUNS, plan, args.reuse_profile) if args.reuse_profile else (None, {})
    if source:
        plan["profile_source"] = source
    preview = {"run": args.name, "phase": args.phase, "input_len": plan["input_len"], "profile_source": source,
               "planned_engine_starts": int(not source), "skipped": skipped}
    if not args.preview:
        print(json.dumps(preview, ensure_ascii=False), flush=True)
    return plan, preview


@contextmanager
def _profile_devices(lab, plan, owner):
    devices = lab._parse_tp2_devices(plan["devices"])
    cfg = lab.NODE_CFG
    budget = cfg.get("profile_budget")
    started = time.monotonic()
    with node.acquire_devices(devices, owner, cfg["locks_dir"]):
        if not budget:
            yield
            return
        cfg["profile_deadline"] = started + budget["seconds"]
        try:
            _remaining(cfg["profile_deadline"])
            yield
            _remaining(cfg["profile_deadline"])
        finally:
            cfg.pop("profile_deadline")
            budget["elapsed"] = time.monotonic() - started


def start(
    lab: ModuleType,
    run: Path,
    args: Namespace,
    *,
    capture_only: bool = False,
    prepared: dict | None = None,
) -> None:
    """Write a fresh profile plan, then reuse or capture under the device lock.

    Preparation runs outside this lock. Failures propagate with partial inputs retained.
    """
    plan = prepared or lab._profile_plan(args)
    if plan["mode"] == "live":
        lab.save(run / "inventory.json", catalog.audit(lab.ENGINE, lab.HOST))
    lab.save(run / "plan.json", plan)
    if plan["mode"] == "replay":
        lab.analyze(lab.EXAMPLE, run, None if args.csv else lab.MCP)
        for name in ("B0.jsonl", "B1.jsonl", "diagnosis.json", "change.json"):
            shutil.copyfile(lab.EXAMPLE / name, run / name)
        lab.finish(run, plan)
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
        with _profile_devices(lab, plan, exp_owner):
            lab.execute(run, "profile", plan)
    if not capture_only:
        lab.complete_profile(run, args.csv)


def complete_profile(lab: ModuleType, run: Path, csv_only: bool) -> None:
    """Check the source and TP2 metadata before binding the finished capture in inputs.json."""
    plan = lab.read(run / "plan.json")
    source = profile_reuse.bound_source(run, plan) if "profile_source" in plan else run
    lab.handoff(run, source / "raw", csv_only)
    profile_reuse.check_binding(run, plan)
    inputs = lab.evidence_files(run)
    if plan.get("gdn_meta") and source == run:
        profile_reuse.load_gdn_meta(run, inputs, lab.read(run / "alignment.json")["pairs"])
    lab.save(run / "inputs.json", {k: v for k, v in inputs.items() if k != "diagnosis.json"})
    lab.save(
        run / "change.json",
        dict.fromkeys(["flag", "action", "review", "change", "test"], "") | {"numerical_passed": None},
    )
    print("按 AGENTS.md 完成诊断、填写候选并运行 check，研发测试后运行 verify", run.name)


def proposal(lab, run):
    plan = lab.read(run / "plan.json")
    inputs = lab.read(run / "inputs.json")
    lab.validate_files(run, inputs)
    profile_reuse.check_binding(run, plan)
    if any(p.is_file() and p.relative_to(run).as_posix() not in inputs for p in (run / "raw").rglob("*")):
        raise ValueError("原始采集目录出现新增证据")
    if plan["mode"] != "live" or progress.measurement_started(run):
        raise ValueError("需要未执行的实机轮次")
    alignment = lab.read(run / "alignment.json")
    if alignment["status"] != "anchored" or not any(
        g["context"][0] == plan["phase"] for g in alignment["groups"]
    ):
        raise ValueError("缺少目标阶段的双卡调度锚点，先重新采集")
    profile_reuse.check_runtime(plan, lab.NODE_CFG)
    if lab.snapshot(plan) != plan["environment"]:
        raise ValueError("基线提交、依赖或清单发生变化")
    decision = catalog.review(
        lab.ENGINE, lab.read(run / "diagnosis.json"), lab.read(run / "change.json"), plan["phase"]
    )
    decision["diagnosis_sha256"] = lab.digest(run / "diagnosis.json")
    decision["inputs_sha256"] = lab.digest(run / "inputs.json")
    decision["agent_files"] = {
        f"{d.name}/{k}": v
        for d in sorted(run.glob("msagent-*"))
        if d.is_dir()
        for k, v in lab.evidence_files(d).items()
    }
    return decision


def preflight(lab, run):
    review = lab.proposal(run)
    if lab.git(lab.ENGINE, "status", "--porcelain").strip():
        raise ValueError("先查重再修改引擎")
    path = run / "review.json"
    if not path.exists():
        lab.save(path, review)
    elif lab.read(path) != review:
        raise ValueError("已冻结其他候选，请使用新编号")
    print(json.dumps(review, ensure_ascii=False, indent=2))


def quick_screen(lab, run):
    root = run.parent / ".quick" / run.name
    root.mkdir(parents=True, exist_ok=True)
    output = Path(tempfile.mkdtemp(prefix="trial-", dir=root))
    print(output, flush=True)
    with lab.record_failure(output, "quick"):
        lab.verify(run, screen=output)
    return output


def checked_candidate(lab, run):
    """One admission check for development Quick, staged screening and ordinary verify."""
    plan = lab.read(run / "plan.json")
    review = lab.proposal(run)
    if not (run / "review.json").exists() or review != lab.read(run / "review.json"):
        raise ValueError("请先在干净基线上执行 check，保持候选与诊断一致")
    change = lab.read(run / "change.json")
    if not all(isinstance(change.get(k), str) and change[k].strip() for k in ("change", "test")):
        raise ValueError("未记录改动及测试结果")
    if change.get("numerical_passed") is not True:
        raise ValueError("数值测试未通过或未确认，停止计时")
    flag = change["flag"]
    if flag.startswith("qwen35_"):
        config = (lab.ENGINE / "vllm_ascend/ascend_config.py").read_text()
        if not re.search(rf"^\s*{re.escape(flag)}:\s*bool\s*=\s*False\b", config, re.MULTILINE):
            raise ValueError("要求单个默认关闭的 Qwen 开关")
    patch = lab.git(lab.ENGINE, "diff", "--binary", "HEAD")
    if bool(patch) == (change["action"] == "reuse"):
        raise ValueError("复用要求空补丁，新实现或增强需要实际补丁")

    if plan["order"] != lab.schedule(plan["blocks"]):
        raise ValueError("缺少未打补丁的基线测量，请重新采集")
    frozen = {name: lab.digest(run / name) for name in hub.CANDIDATE_FILES}

    return plan, review, patch, frozen


def verify(lab, run, *, screen=None, expected=None):
    plan, review, patch, frozen = lab.checked_candidate(run)
    if expected is not None and expected != dict(frozen, patch_sha256=hashlib.sha256(patch).hexdigest()):
        raise ValueError("候选已变化，请重新预筛")
    flag = review["flag"]

    def check():
        if (
            lab.snapshot(plan) != plan["environment"]
            or lab.git(lab.ENGINE, "diff", "--binary", "HEAD") != patch
            or any(lab.digest(run / n) != h for n, h in frozen.items())
        ):
            raise ValueError("环境或补丁发生变化，终止配对")

    exp_owner = {
        "node_id": plan.get("node", {}).get("node_id", lab.NODE_CFG["node_id"]),
        "agent_id": plan.get("node", {}).get("agent_id", lab.NODE_CFG["agent_id"]),
        "run": screen.name if screen else run.name,
        "scope": "experiment",
        "stage": "quick" if screen else "verify",
    }
    with (
        node.acquire_devices(lab._parse_tp2_devices(plan["devices"]), exp_owner, lab.NODE_CFG["locks_dir"]),
        lab.reference_source(plan) as source,
    ):
        if progress.measurement_started(run) or lab.read(run / "plan.json") != plan:
            raise ValueError("实验已开始或计划已变化")
        check()
        arms = {
            "reference": plan["baseline"],
            "B0": catalog.switches(flag, False),
            "B1": catalog.switches(flag, True),
        }
        if screen:
            return lab._screen_pair(screen, run, plan, arms, patch, source, check, review)
        (run / "candidate.patch").write_bytes(patch)
        lab.save(run / "arms.json", arms)
        frozen["arms.json"] = lab.digest(run / "arms.json")
        frozen["candidate.patch"] = lab.digest(run / "candidate.patch")
        for label in plan["order"]:
            if label in ("R0", "R1"):
                lab.execute(run, label, plan, source=source)
            else:
                lab.execute(run, label, plan)
            check()
            if label != "R0" and lab.compare(run / "R0.jsonl", run / f"{label}.jsonl", plan)["mismatches"]:
                break
            if label == "R1" and lab.baseline_check(run, plan)["verdict"] != "within_noise":
                break
    lab.validate_files(run, lab.read(run / "inputs.json"))
    lab.validate_files(run, review["agent_files"])
    profile_reuse.check_binding(run, plan)
    lab.finish(run, plan)


def _screen_pair(lab, output, run, plan, arms, patch, source, check, review):
    order = ["R0", "00-0-B1"]
    lab.save(output / "plan.json", dict(plan, order=order, quick=True))
    lab.save(output / "arms.json", arms)
    (output / "candidate.patch").write_bytes(patch)
    frozen = lab.evidence_files(output)
    started = time.monotonic()
    for arm in order:
        lab.execute(output, arm, plan, source=source if arm == "R0" else None)
        check()
        lab.validate_files(output, frozen)
    elapsed = time.monotonic() - started
    lab.validate_files(run, lab.read(run / "inputs.json"))
    lab.validate_files(run, review["agent_files"])
    pair = lab.compare(output / "R0.jsonl", output / "00-0-B1.jsonl", plan)
    primary = plan["primary"]
    summary = {
        "scope": "quick_screen",
        "acceptance_passed": None,
        "order": order,
        "primary": primary,
        "gain_vs_R0": None if pair["mismatches"] else lab.gain(primary, pair["median"][primary]),
        "requests": pair["requests"],
        "planned": pair["planned"],
        "mismatches": pair["mismatches"],
        "next": "inspect_tokens" if pair["mismatches"] else "needs_full_verify",
        "pair_wall_s": elapsed,
        "pair_card_minutes": elapsed * 2 / 60,
    }
    lab.save(output / "quick.json", summary)
    experience.remember(run, quick=(output, summary), parent=lab.NODE_CFG.get("local_parent"))
    lab._print_json(summary)


def finish(lab, run, plan):
    result = lab.evaluate(run, plan)
    lab.save(run / "result.json", result)
    lab.save(run / "manifest.json", lab.evidence_files(run))
    lesson = lab.summarize(run, plan, result)
    (run / "lesson.md").write_text(lesson)
    print(lesson)
    if not plan.get("verification_of"):
        experience.remember(run, result=result, parent=lab.NODE_CFG.get("local_parent"))


def summarize(lab, run, plan, result):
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
        f"证据为 runs/{run.name}/manifest.json，SHA256 为 `{lab.digest(run / 'manifest.json')}`。\n"
    )


def validate_result(lab, run):
    manifest = lab.read(run / "manifest.json")
    lab.validate_files(run, manifest)
    for path in run.rglob("*"):
        name = path.relative_to(run).as_posix()
        if (
            name.startswith(("raw/", "msagent-"))
            and name not in manifest
            and (path.is_symlink() or path.is_file())
        ):
            raise ValueError(f"采集证据出现未登记文件 {name}")
    plan = lab.read(run / "plan.json")
    profile_reuse.check_binding(run, plan)
    result = lab.evaluate(run, plan)
    if result != lab.read(run / "result.json"):
        raise ValueError("复算不一致")
    return result


def learn(lab, run, rule, *, share_note=False, note_kind="insight", task_id="", agent=None, hub_root=None):
    result = lab.validate_result(run)
    plan = lab.read(run / "plan.json")
    if not rule or not rule.strip() or "\n" in rule:
        raise ValueError("需填写一条复核后的可迁移诊断建议")
    parent = plan.get("environment", {}).get("local_parent")
    if parent != lab.NODE_CFG.get("local_parent"):
        raise ValueError("复盘须在原实验的本机父工作区执行")
    references = (hub.HUB if parent else lab.SKILL) / "references"
    if parent:
        references.mkdir(parents=True, exist_ok=True)
    dest = references / (run.name + ".md")
    with dest.open("x") as out:
        out.write(lab.summarize(run, plan, result) + "\n复核建议（仅供诊断）\n\n" + rule.strip() + "\n")
    print(dest)
    if share_note:
        diag = lab.read(run / "diagnosis.json") if (run / "diagnosis.json").is_file() else {}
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
            evidence_refs=[f"runs/{run.name}/manifest.json#{lab.digest(run / 'manifest.json')}"],
            author=node.identity(lab.NODE_CFG, agent=agent),
            hub_root=hub_root,
        )
