"""Bounded cache reuse experiment. Never import or publish an existing cache."""

import argparse
import hashlib
import json
import os
import platform
import shutil
import subprocess
import tempfile
import time
from pathlib import Path

from rsi_lab import hub
import lab
from tools.probes import cache_audit
from tools.replay import subgraphs


def stack(runtime):
    """Complement lab.snapshot with local versions and shell configuration."""
    cann = Path("/usr/local/Ascend/cann") / f"{platform.machine()}-linux/ascend_toolkit_install.info"
    versions = {}
    for layer, path in (("driver", Path("/usr/local/Ascend/driver/version.info")), ("cann", cann)):
        version = None
        if path.is_file():
            for line in path.read_text(errors="replace").splitlines():
                if line.lower().startswith("version="):
                    version = line.split("=", 1)[1]
                    break
        versions[layer] = version
    env = {k: v for k, v in os.environ.items() if k.startswith(("VLLM_", "ASCEND_", "TORCH", "TRITON_"))}
    return {
        **versions,
        "runtime_sha256": lab.digest(runtime),
        "environment_sha256": hub.canonical_sha256(env),
        "plugins": lab.NODE_CFG["vllm_plugins"],
    }


def cache_key(plan, kind, settings, patch, versions):
    return hub.canonical_sha256({
        "plan": plan,
        "arm": kind,
        "settings": settings,
        "patch_sha256": hashlib.sha256(patch).hexdigest(),
        "stack": versions,
    })


def check_log(log, cache=None, artifacts=()):
    row = cache_audit.inspect_log(log)
    if any(e["kind"] == "index_error" for e in row["events"]):
        raise RuntimeError("Triton kernel_idx 或 constant_args_idx 异常，停止复用")
    if cache is not None:
        roots = []
        loaded = []
        for event in row["events"]:
            if "path" not in event:
                continue
            path = Path(event["path"]).resolve()
            if event["kind"] == "root":
                roots.append(path)
            elif not path.is_relative_to(cache / "torch_compile_cache"):
                raise ValueError(f"编译缓存路径不符 {path}")
            elif event["kind"] in cache_audit.LOADS:
                name = path.relative_to(cache).as_posix()
                if name in artifacts:
                    loaded.append(name)
        if roots != [cache]:
            raise ValueError("启动器没有确认指定的缓存目录")
        row["loads_from_fill"] = loaded
    return row


def savings(rows):
    result = {}
    for kind in ("B0", "B1"):
        by_mode = {r["mode"]: r for r in rows if r["arm"].endswith(kind)}
        isolated, fill, reuse = (by_mode[m] for m in ("isolated", "fill", "reuse"))
        if "skipped" in reuse:
            result[kind] = {"skipped": reuse["skipped"]}
            continue
        base = isolated["process_s"]
        checks = fill["inventory_s"] + reuse["inventory_s"]
        result[kind] = {
            "observed_fill_load": bool(reuse["loads_from_fill"]),
            "process_saved_s": base - reuse["process_s"],
            "compile_saved_s": (
                isolated["compile_s"] - reuse["compile_s"]
                if None not in (isolated["compile_s"], reuse["compile_s"]) else None
            ),
            "estimated_two_start_net_s": 2 * base - fill["process_s"] - reuse["process_s"] - checks,
        }
    return result


def probe(run, *, reverse=False, trace_arm=None):
    if trace_arm is not None and (reverse or trace_arm not in ("B0", "B1")):
        raise ValueError("子图诊断限单个隔离臂")
    plan = lab.read(run / "plan.json")
    if plan["mode"] != "live" or lab.validate_result(run)["mismatches"]:
        raise ValueError("需要 token 一致的完整实机对照")
    patch = (run / "candidate.patch").read_bytes()
    arms = lab.read(run / "arms.json")
    order = lab.schedule(plan["blocks"], plan.get("protocol", "legacy"))
    if not all((run / f"{label}.jsonl").is_file() for label in order):
        raise ValueError("原实验未完成全部对照")
    runtime = Path(lab.NODE_CFG["runtime_env"])
    versions = stack(runtime)

    def check():
        if (lab.snapshot(plan) != plan["environment"] or stack(runtime) != versions
                or lab.git(lab.ENGINE, "diff", "--binary", "HEAD") != patch):
            raise ValueError("运行环境或补丁发生变化")

    check()
    root = run.parent / ".cache-probes"
    root.mkdir(exist_ok=True)
    output = Path(tempfile.mkdtemp(dir=root, prefix=run.name + "-"))
    print(output, flush=True)
    kinds = ("B1", "B0") if reverse else ("B0", "B1")
    order = [f"{i:02}-0-{kind}" for i, pair in enumerate((kinds, kinds[::-1], kinds)) for kind in pair]
    if trace_arm:
        order = ["00-0-" + trace_arm]
        engine = dict(plan["engine"], worker_cls="tools.replay.subgraph_worker.SubgraphWorker")
        trial = dict(plan, engine=engine, order=order, subgraph_probe=True)
    else:
        trial = dict(plan, cache_probe=True, order=order)
    lab.save(output / "plan.json", trial)
    lab.save(output / "arms.json", arms)
    lab.save(output / "stack.json", versions)
    shutil.copyfile(run / "R0.jsonl", output / "R0.jsonl")
    frozen = lab.evidence_files(output)
    owner = {"run": output.name, "scope": "experiment", "stage": "cache_probe"}
    rows = []
    fills = {}

    def launch(arm, cache, mode):
        check()
        lab.validate_files(output, frozen)
        kind = arm[-2:]
        log = output / f"{arm}.log"
        key = cache_key(trial, kind, arms[kind], patch, versions)
        artifacts = []
        if mode == "reuse":
            fill = fills[kind]
            if fill["blocked"]:
                raise RuntimeError("编译产物包含进程内 Triton kernel_idx 引用，停止复用")
            artifacts = fill["artifacts"]
            if not artifacts:
                return {"arm": arm, "mode": mode, "skipped": "no_compiled_artifact"}
            start = time.perf_counter()
            if key != fill["key"] or cache_audit.inventory(cache) != fill["files"]:
                raise ValueError("编译缓存或配置发生变化")
            elapsed = time.perf_counter() - start
        try:
            lab.execute(output, arm, trial, probe_cache=cache)
        except subprocess.CalledProcessError:
            check_log(log)
            raise
        check()
        lab.validate_files(output, frozen)
        row = check_log(log, cache, artifacts)
        if row["process_s"] is None:
            raise ValueError("缺少进程耗时")
        pair = lab.compare(output / "R0.jsonl", output / f"{arm}.jsonl", plan)
        if pair["mismatches"]:
            raise ValueError(f"{arm} token 分歧，停止复用")
        if mode == "fill":
            start = time.perf_counter()
            files = cache_audit.inventory(cache)
            summary = cache_audit.summarize(files)
            fills[kind] = {"key": key, "files": files, **summary}
            lab.save(output / f"{kind}.inventory.json", fills[kind])
            row["cache_counts"] = summary["counts"]
            elapsed = time.perf_counter() - start
        if cache is not None:
            row["inventory_s"] = elapsed
        return {"arm": arm, "mode": mode, "key": key, **row}

    def record(row):
        rows.append(row)
        lab.save(output / (row["arm"] + ".cache.json"), row)
        fields = ("arm", "mode", "process_s", "compile_s", "cache_hit_log", "skipped")
        print(json.dumps({k: row[k] for k in fields if k in row}), flush=True)

    with (
        lab.record_failure(output, "cache_probe"),
        lab.node.acquire_devices(lab._parse_tp2_devices(plan["devices"]), owner, lab.NODE_CFG["locks_dir"]),
        tempfile.TemporaryDirectory(prefix="lab-cache-") as temp,
    ):
        if trace_arm:
            arm = order[0]
            record(launch(arm, None, "isolated"))
            report = subgraphs.report(output / f"{arm}.log", ranks=(0, 1))
            lab.save(output / "subgraphs.json", report)
            print(json.dumps(report["groups"]), flush=True)
            return output
        for i, arm in enumerate(order):
            kind = arm[-2:]
            mode = ("isolated", "fill", "reuse")[i // 2]
            # Never share a directory between OFF and ON or across probe invocations.
            cache = Path(temp).resolve() / kind if mode != "isolated" else None
            if mode == "fill":
                cache.mkdir()
            try:
                row = launch(arm, cache, mode)
            except (RuntimeError, ValueError, subprocess.CalledProcessError, OSError) as error:
                if mode == "reuse":
                    # Preserve the failure even when the isolated retry succeeds.
                    lab.save(output / "reuse_failure.json", {"arm": arm, "error": str(error)})
                    record(launch("03-0-" + kind, None, "retry"))
                raise
            record(row)
    lab.save(output / "cache.json", rows)
    lab.save(output / "summary.json", savings(rows))
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--workspace")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--reverse", action="store_true", help="start with B1 instead of B0")
    mode.add_argument("--subgraphs", choices=("B0", "B1"), help="trace a single isolated arm instead of reuse")
    args = parser.parse_args()
    if args.workspace:
        lab._select_workspace(args.workspace)
    probe(args.run.resolve(strict=True), reverse=args.reverse, trace_arm=args.subgraphs)
