"""Measure the import part of the TP2 spawn chain without loading a model."""

import argparse
import os
import signal
import statistics
import subprocess
import tempfile
import time
from contextlib import suppress
from pathlib import Path

import lab
from tools.probes.import_workers import STAGES

WORKER = Path(__file__).with_name("import_workers.py").resolve()
ORDER = ("serial", "overlap", "overlap", "serial")


def launch(folder, label, env, timeout=180):
    script = """
        set -eo pipefail
        source "$RSI_RUNTIME_ENV"
        cd /tmp
        export PYTHONPATH="$ASCEND_QWEN_SOURCE:$ASCEND_VLLM_HOST:${PYTHONPATH:-}"
        export VLLM_WORKER_MULTIPROC_METHOD=spawn OMP_NUM_THREADS=1 VLLM_PLUGINS="$RSI_VLLM_PLUGINS"
        export VLLM_CACHE_ROOT="$4"
        exec python -B "$1" "$2" "$3"
    """
    path = folder / f"{label}.json"
    mode = label.split("-", 1)[1]
    with tempfile.TemporaryDirectory(prefix="import-cache-") as cache, (folder / f"{label}.log").open("xb") as log:
        proc = subprocess.Popen(
            ["bash", "-c", script, "import-probe", str(WORKER), mode, str(path), cache],
            stdout=log, stderr=subprocess.STDOUT, env=env, start_new_session=True,
        )
        try:
            if proc.wait(timeout=timeout):
                raise RuntimeError(f"导入失败，检查 {label}.log")
        except BaseException:
            with suppress(ProcessLookupError):
                os.killpg(proc.pid, signal.SIGKILL)
            proc.wait()
            raise
    return lab.read(path)


def summarize(reports):
    if tuple(r["mode"] for r in reports) != ORDER:
        raise ValueError("需要完整首尾对照")
    arms = []
    for report in reports:
        roles = report["roles"]
        if set(roles) != {r for stage in STAGES for r in stage} or len({r["pid"] for r in roles.values()}) != 4:
            raise ValueError("需要四个独立进程")
        boundary = 0
        for stage in STAGES:
            for role in stage:
                row = roles[role]
                times = [row[k] for k in ("created", "started", "imported", "released", "plugins", "ready")]
                if (not all(0 <= x <= report["ready_s"] <= report["wall_s"] for x in times)
                        or sorted(times) != times or row["released"] < boundary
                        or (report["mode"] == "serial" and row["created"] < boundary)):
                    raise ValueError("进程时间顺序或父进程依赖错误")
            boundary = max(roles[r]["ready"] for r in stage)
        arms.append({"mode": report["mode"], "ready_s": report["ready_s"], "wall_s": report["wall_s"],
                     "cpu_s": sum(r["cpu_s"] for r in roles.values()),
                     "pss_mib": sum(r["pss_kib"] for r in roles.values()) / 1024})
    gains = [arms[a]["ready_s"] - arms[b]["ready_s"] for a, b in ((0, 1), (3, 2))]
    return {"scope": "imports_only", "acceptance_passed": None, "arms": arms,
            "paired_ready_saved_s": gains, "mean_ready_saved_s": statistics.mean(gains)}


def run(devices):
    ids = lab._parse_tp2_devices(devices)
    cfg = lab.NODE_CFG
    root = lab.RUNS / ".import-probe"
    root.mkdir(parents=True, exist_ok=True)
    folder = Path(tempfile.mkdtemp(prefix="trial-", dir=root)).resolve()
    print(folder, flush=True)
    with lab.record_failure(folder, "import-probe"):
        plan = {"devices": devices, "engine": lab.engine_config(), "baseline": lab.catalog.switches(),
                "order": ORDER, "scope": "imports_only", "worker_sha256": lab.digest(WORKER),
                "runtime_env_sha256": lab.digest(Path(cfg["runtime_env"]))}
        plan["environment"] = lab.snapshot(plan)
        lab.save(folder / "probe.json", plan)
        owner = dict(lab.node.identity(cfg), run=folder.name, stage="import-probe", scope="experiment")
        with lab.reference_source(plan) as engine:
            env = lab.runtime_env(plan, engine)
            env.update(plan["baseline"]["env"])
            reports = []
            with lab.node.acquire_devices(ids, owner, cfg["locks_dir"]):
                start = time.monotonic()
                try:
                    for i, mode in enumerate(ORDER):
                        if (lab.digest(WORKER) != plan["worker_sha256"]
                                or lab.digest(Path(cfg["runtime_env"])) != plan["runtime_env_sha256"]):
                            raise ValueError("导入脚本或运行环境发生变化")
                        reports.append(launch(folder, f"{i}-{mode}", env))
                        print(i, mode, reports[-1]["ready_s"], flush=True)
                finally:
                    elapsed = time.monotonic() - start
                    lab.save(folder / "cost.json", {"locked_s": elapsed, "card_minutes": elapsed / 30})
        if lab.snapshot(plan) != plan["environment"]:
            raise ValueError("运行环境发生变化")
        lab.save(folder / "summary.json", summarize(reports))
    return folder


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--devices", required=True)
    run(parser.parse_args().devices)
