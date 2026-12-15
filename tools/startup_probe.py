"""Compare compilation and checkpoint loading on fresh, unpatched Quick engines."""

import argparse
import json
import tempfile
import time
from contextlib import nullcontext
from pathlib import Path

import lab
from tools import quick_submissions as quick
from tools import startup


def variants(engine, threads, shards=None):
    if engine.get("enforce_eager") or engine.get("enable_prefix_caching"):
        raise ValueError("探测需要图编译和关闭前缀缓存")
    if engine.get("safetensors_load_strategy") or engine.get("model_loader_extra_config"):
        raise ValueError("探测需要默认权重加载配置")
    if not 0 <= threads <= 8:
        raise ValueError("权重读取线程数须为 0 到 8")
    base = dict(engine, language_model_only=True)
    lazy = dict(base, safetensors_load_strategy="lazy")
    if shards is not None:
        if threads:
            raise ValueError("TP2 分片与多线程探测不能同时启用")
        reuse = dict(base, model_weights=str(shards.root), load_format="sharded_state")
        yield "start", "aot", lazy
        yield "fill", "aot", dict(lazy, worker_cls="tools.tp2_export.ExportWorker")
        yield "reuse-1", "aot", reuse
        yield "reuse-2", "aot", reuse
        yield "end", "aot", lazy
        return
    yield "start", "aot", base
    yield "lazy", "aot", lazy
    if threads:
        extra = {"enable_multithread_load": True, "num_threads": threads}
        yield "threaded", "aot", dict(base, model_loader_extra_config=extra)
    yield "jit-lazy", "jit", lazy
    yield "jit", "jit", base
    yield "end", "aot", base


def metrics(trial, first):
    arm, = startup.single_report(trial.folder)["arms"]
    if arm["status"] != "complete" or arm["compile_cache_enabled"] is not False or not arm["capture_s"]:
        raise ValueError("缺少完整轮次、关闭编译缓存或图捕获的证据")
    # The pinned host includes the initial profiling pass in the JIT timer only.
    if trial.plan["startup_compiler"] == "aot":
        if arm["compile_s"] is None or arm["initial_run_s"] is None:
            raise ValueError("缺少 AOT 编译或首次运行计时")
        combined = arm["compile_s"] + arm["initial_run_s"]
    else:
        combined = arm["compile_with_initial_run_s"]
    if combined is None or arm["load_model_s"] is None or arm["weights_s"] is None:
        raise ValueError("缺少编译或加载计时")
    pairs = []
    for i, wl in enumerate(first.workloads):
        path = Path(str(i)) / "R0.jsonl"
        pair = quick.compare_files(first.folder / path, trial.folder / path, wl)
        if pair["requests"] != pair["planned"] or pair["mismatches"]:
            raise ValueError(f"{trial.folder.name} {wl['phase']} 请求未完成或输出分歧，停止探测")
        pairs.append({"phase": wl["phase"], "requests": pair["requests"],
                      "tokens": pair["requests"] * wl["output_len"],
                      "primary": wl["primary"], "ratio": pair["median"][wl["primary"]]})
    return dict(arm, variant=trial.folder.name, compile_and_first_run_s=combined, workloads=pairs)


def probe(source, devices, threads=0, *, tp2_shards=False):
    """Inherit only canonical workloads, never settings or code, from a Quick plan."""
    ids = lab._parse_tp2_devices(devices)
    original = lab.read(source / "plan.json")
    if not original.get("quick") or not original.get("screen_workloads"):
        raise ValueError("请指定包含多负载 Quick 计划的目录")
    workloads = [lab.hub.canonical_workload(w) for w in original["screen_workloads"]]
    engine = lab.engine_config()
    if tp2_shards:
        from tools.tp2_cache import temporary_shards

        with temporary_shards(engine) as shards:
            return run(engine, workloads, ids, devices, threads, shards)
    return run(engine, workloads, ids, devices, threads, None)


def run(engine, workloads, ids, devices, threads, shards):
    conditions = list(variants(engine, threads, shards))
    env = lab.snapshot({"engine": engine})
    pin = lab.catalog.read("baseline")
    if env["commit"] != pin["development"] or env["host_commit"] != pin["host"]:
        raise ValueError("未使用当前固定基线")
    cfg = lab.NODE_CFG
    root = lab.RUNS / ".startup-probes"
    root.mkdir(parents=True, exist_ok=True)
    folder = Path(tempfile.mkdtemp(dir=root, prefix="trial-"))
    print(folder, flush=True)
    common = {
        "mode": "live", "quick": True, "node": lab.node.identity(cfg), "devices": devices,
        "sweep": folder.name, "baseline": lab.catalog.switches(), "quick_compile_cache": False,
        "screen_script_sha256": lab.digest(Path(quick.__file__)),
        "runtime_env_sha256": lab.digest(Path(cfg["runtime_env"])),
    }
    scripts = [Path(__file__), Path(startup.__file__)]
    if shards is not None:
        scripts.extend(Path(__file__).with_name(name) for name in ("tp2_cache.py", "tp2_export.py"))
    hashes = {p.name: lab.digest(p) for p in scripts}
    lab.save(folder / "probe.json", {"order": [name for name, _, _ in conditions],
                                     "scripts": hashes, "workloads": workloads})
    rows = []
    owner = dict(common["node"], run=folder.name, sweep=folder.name, stage="startup-probe", scope="experiment")
    with lab.record_failure(folder, "startup-probe"), lab.reference_source({"environment": env}) as clean:
        trials = [
            quick.reference(folder / name, dict(common, engine=config, startup_compiler=mode),
                            clean, workloads, ["R0"])
            for name, mode, config in conditions
        ]
        frozen = lab.evidence_files(folder)

        def check(trial):
            if trial.plan["environment"] != dict(env, source=str(clean)) or any(
                lab.digest(p) != hashes[p.name] for p in scripts
            ):
                raise ValueError("探测环境或脚本发生变化")
            trial.check()
            lab.validate_files(folder, frozen)

        with lab.node.acquire_devices(ids, owner, cfg["locks_dir"]):
            started = time.monotonic()
            for trial in trials:
                check(trial)
                print(lab.now(), trial.folder.name, flush=True)
                fill = trial.folder.name == "fill"
                reuse = trial.folder.name.startswith("reuse-")
                if reuse:
                    shards.check()
                with shards.exporting() if fill else nullcontext():
                    lab.execute(trial.folder, "R0", trial.plan, source=clean)
                log = trial.folder / "R0.log"
                if fill:
                    stats = shards.seal(log)
                if reuse:
                    shards.check()
                    if "[sharded_state_loader.py:" not in log.read_text(errors="replace"):
                        raise ValueError("缺少 sharded_state 分片加载证据")
                check(trial)
                row = metrics(trial, trials[0])
                if fill:
                    row["shards"] = stats
                rows.append(row)
                lab.save(trial.folder / "metrics.json", row)
                frozen.update({f"{trial.folder.name}/{k}": v for k, v in lab.evidence_files(trial.folder).items()})
                print(json.dumps(row), flush=True)
            elapsed = time.monotonic() - started
    lab.save(folder / "summary.json", {"scope": "startup_probe", "acceptance_passed": None,
                                       "wall_s": elapsed, "card_minutes": elapsed / 30, "arms": rows})
    return folder


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="Quick plan directory, e.g. a shared batch's baseline/")
    parser.add_argument("--devices", required=True)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--threads", type=int, default=0, help="also test a threaded safetensors loader per rank")
    group.add_argument("--tp2-shards", action="store_true", help="probe sealed, temporary TP2 checkpoints")
    args = parser.parse_args()
    probe(args.source, args.devices, args.threads, tp2_shards=args.tp2_shards)
