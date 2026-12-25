"""Isolated TP2 full-engine comparison for one-shot spawn preloading."""

import argparse
import os
import shutil
import signal
import subprocess
import sys
import tempfile
import time
from contextlib import suppress
from pathlib import Path

import lab
import worker
from tools.probes import spawn_entry, startup

ENTRY = Path(spawn_entry.__file__).resolve()
ORDER = (("record", "R0"), ("early", "R0"), ("early", "R1"), ("serial", "R1"))
EXPECTED = {spawn_entry.CORE, *spawn_entry.RANKS}


def launch(dest, arm, mode, plan, source, timeout=600):
    env = lab.runtime_env(plan, source)
    env.update(plan["baseline"]["env"])
    shell = """
        set -eo pipefail
        source "$RSI_RUNTIME_ENV"
        cd /tmp
        export PYTHONPATH="$ASCEND_QWEN_SOURCE:$ASCEND_VLLM_HOST:$1:${PYTHONPATH:-}"
        export VLLM_WORKER_MULTIPROC_METHOD=spawn OMP_NUM_THREADS=1 VLLM_PLUGINS="$RSI_VLLM_PLUGINS"
        export VLLM_CACHE_ROOT="$2"
        exec python -u "$3" "$4" "$5" "$6"
    """
    with tempfile.TemporaryDirectory(prefix="spawn-cache-") as cache, (dest / f"{arm}.log").open("xb") as log:
        start = time.monotonic()
        process = subprocess.Popen(
            ["bash", "-c", shell, "spawn-probe", str(lab.ROOT), cache, str(ENTRY), str(dest), arm, mode],
            env=env, start_new_session=True, stdout=log, stderr=subprocess.STDOUT,
        )
        try:
            if process.wait(timeout=timeout):
                raise RuntimeError(f"引擎启动失败，检查 {dest.name}/{arm}.log")
        except BaseException:
            with suppress(ProcessLookupError):
                os.killpg(process.pid, signal.SIGKILL)
            process.wait()
            raise
        finally:
            elapsed = time.monotonic() - start
            lab.save(dest / f"{arm}.command.json", {"process_s": elapsed, "exit_code": process.returncode})
    return elapsed


def analyze(dest, arm, mode, plan, baseline, elapsed):
    log = dest / f"{arm}.log"
    status = startup.parse_log(log)
    timing = lab.read(dest / f"{arm}.timing.json")
    if startup.arm_status(0, elapsed, timing, plan["rounds"]) != "complete":
        raise ValueError("启动测量缺失或不完整")
    # EngineCore decorates stdout with its name and PID.
    lines = startup.ANSI.sub("", log.read_text(errors="replace")).splitlines()
    used = [line.split()[-1] for line in lines if "RSI spawn prepared " in line]
    fallback = [line for line in lines if "RSI spawn fallback " in line]
    comparisons = []
    for i, workload in enumerate(plan["screen_workloads"]):
        pair = lab.compare(baseline / str(i) / "R0.jsonl", dest / str(i) / f"{arm}.jsonl",
                           dict(workload, mode="live"))
        if pair["mismatches"]:
            lab.save(dest / "mismatch.json", pair)
            raise ValueError(f"{dest.name} 逐请求 token 分歧")
        comparisons.append(pair["median"][workload["primary"]] - 1)
    row = {"mode": mode, "arm": arm, "process_s": elapsed, "model_info_hit": status["model_info_hit"],
           "before_engine_s": timing["before_engine_s"], "engine_init_s": timing["engine_init_s"],
           "measurement_s": timing["measurement_s"], "prepared": used, "fallback": fallback,
           "primary_drift": comparisons}
    lab.save(dest / "analysis.json", row)
    return row


def summarize(rows, workloads):
    if [(r["mode"], r["arm"]) for r in rows] != list(ORDER):
        raise ValueError("需完整的四次独立启动")
    reasons = []
    for row in rows:
        if row["model_info_hit"] is not (row["arm"] == "R1"):
            reasons.append("model_info")
        expected = sorted(EXPECTED) if row["mode"] == "early" else []
        if sorted(row["prepared"]) != expected or row["fallback"]:
            reasons.append("spawn_fallback")
    for drift, wl in zip(rows[-1]["primary_drift"], workloads, strict=True):
        if abs(drift) > wl["noise_floor"]:
            reasons.append("reference_drift")
    return {"scope": "spawn_probe", "acceptance_passed": None, "rows": rows,
            "incomparable": sorted(set(reasons)),
            "process_saved_s": None if reasons else {
                "miss": rows[0]["process_s"] - rows[1]["process_s"],
                "hit": rows[3]["process_s"] - rows[2]["process_s"],
            }}


def prepare(dest, arm, baseline, common):
    dest.mkdir()
    plan = dict(common, order=[arm])
    lab.save(dest / "plan.json", plan)
    lab.save(dest / f"{arm}.settings.json", plan["baseline"])
    if arm == "R1":
        (dest / "R0.modelinfo.json").write_bytes(worker.read_model_info(baseline / "R0.modelinfo.json"))
    for i in range(len(plan["screen_workloads"])):
        (dest / str(i)).mkdir()
        if arm == "R1":
            shutil.copyfile(baseline / str(i) / "R0.jsonl", dest / str(i) / "R0.jsonl")
    return plan


def load_workloads(engine, profiles, tasks):
    if bool(profiles) == bool(tasks):
        raise ValueError("请提供两个采集目录或用 --tasks 指定两个任务")
    workloads = []
    for tid in tasks:
        task = lab.hub.get_task(tid)
        lab.hub.check_baseline(task)
        wl = lab.hub.canonical_workload(task["workload"])
        if lab.hub.workload_sha256(wl) != task["workload_sha256"]:
            raise ValueError(f"任务负载哈希不符 {tid}")
        workloads.append(wl)
    for folder in profiles:
        lab.validate_files(folder, {"plan.json": lab.read(folder / "inputs.json")["plan.json"]})
        profile = lab.read(folder / "plan.json")
        if profile["mode"] != "live" or profile["engine"] != engine or profile["baseline"] != lab.catalog.switches():
            raise ValueError("需要固定配置的 live 采集")
        workloads.append(lab.hub.canonical_workload(profile))
    if [w["phase"] for w in workloads] != ["prefill", "decode"]:
        raise ValueError("需要依次提供 Prefill、Decode 负载")
    return workloads


def run(devices, profiles, tasks=()):
    if sys.platform != "linux" or sys.version_info[:2] != (3, 12):
        raise RuntimeError("该独立实验仅支持 Linux CPython 3.12")
    ids = lab._parse_tp2_devices(devices)
    engine = lab.engine_config()
    workloads = load_workloads(engine, profiles, tasks)
    cfg = lab.NODE_CFG
    plan = {"mode": "spawn_probe", "devices": devices, "engine": dict(engine, language_model_only=True),
            "quick": True, "reuse_model_info": True, "shared_reference": True,
            "baseline": lab.catalog.switches(), "rounds": sum(w["rounds"] for w in workloads),
            "screen_workloads": workloads, "source_tasks": list(tasks)}
    plan["environment"] = lab.snapshot(plan)
    mapping = plan["environment"]["runtime"]["logical_to_physical"]
    if not all(i in mapping and Path("/dev/davinci" + mapping[i]).exists() for i in ids):
        raise RuntimeError("当前节点未分配实验所需的两张 NPU")
    scripts = [Path(__file__), ENTRY, ENTRY.with_name("early_spawn.py"), ENTRY.with_name("import_workers.py"),
               Path(cfg["runtime_env"]), Path(startup.__file__)]
    digests = {path: lab.digest(path) for path in scripts}

    def check():
        if lab.snapshot(plan) != plan["environment"] or any(lab.digest(p) != sha for p, sha in digests.items()):
            raise ValueError("运行环境、脚本或源码发生变化")

    root = lab.RUNS / ".spawn-probe"
    root.mkdir(parents=True, exist_ok=True)
    out = Path(tempfile.mkdtemp(prefix="trial-", dir=root)).resolve()
    print(out, flush=True)
    lab.save(out / "probe.json", dict(plan, order=ORDER, scripts={p.name: sha for p, sha in digests.items()}))
    baseline = out / "0-record"
    owner = dict(lab.node.identity(cfg), run=out.name, stage="spawn-probe", scope="experiment")
    rows = []
    with lab.record_failure(out, "spawn-probe"), lab.reference_source(plan) as source:
        with lab.node.acquire_devices(ids, owner, cfg["locks_dir"]):
            start = time.monotonic()
            try:
                frozen = lab.evidence_files(out)
                for i, (mode, arm) in enumerate(ORDER):
                    dest = out / f"{i}-{mode}"
                    check()
                    lab.validate_files(out, frozen)
                    variant = prepare(dest, arm, baseline, plan)
                    elapsed = launch(dest, arm, mode, variant, source)
                    check()
                    lab.validate_files(out, frozen)
                    rows.append(analyze(dest, arm, mode, variant, baseline, elapsed))
                    print(dest.name, rows[-1], flush=True)
                    frozen = lab.evidence_files(out)
            finally:
                locked = time.monotonic() - start
                lab.save(out / "cost.json", {"locked_s": locked, "card_minutes": locked / 30})
        summary = summarize(rows, workloads)
    lab.save(out / "summary.json", summary)
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--devices", required=True)
    parser.add_argument("profiles", type=Path, nargs="*", help="live Prefill and Decode directories")
    parser.add_argument("--tasks", nargs=2, metavar=("PREFILL", "DECODE"), default=(),
                        help="read the two workloads from the hub without local captures")
    args = parser.parse_args()
    run(args.devices, args.profiles, args.tasks)
