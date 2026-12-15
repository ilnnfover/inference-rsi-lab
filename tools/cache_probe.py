"""Bounded cache reuse experiment. Never import or publish an existing cache."""

import argparse
import json
import re
import shutil
import subprocess
import tempfile
from pathlib import Path

import lab


def signals(log):
    with log.open(errors="replace") as lines:
        hit = False
        for line in lines:
            if re.search(r"kernel_idx|kernel index .*not found in id_to_kernel", line, re.I):
                raise RuntimeError("Triton kernel_idx 异常，停止复用")
            if re.search(r"load(?:ed|ing) .*graph.*from .*cache|compile cache hit", line, re.I):
                hit = True
    return hit or None


def probe(run):
    plan = lab.read(run / "plan.json")
    if plan["mode"] != "live" or lab.validate_result(run)["mismatches"]:
        raise ValueError("需要 token 一致的完整实机对照")
    patch = (run / "candidate.patch").read_bytes()
    arms = lab.read(run / "arms.json")
    if not all((run / f"{label}.jsonl").is_file() for label in lab.schedule(plan["blocks"])):
        raise ValueError("原实验未完成全部对照")
    runtime = Path(lab.NODE_CFG["runtime_env"])
    env_hash = lab.digest(runtime)

    def check():
        if (lab.snapshot(plan) != plan["environment"] or lab.digest(runtime) != env_hash
                or lab.git(lab.ENGINE, "diff", "--binary", "HEAD") != patch):
            raise ValueError("运行环境或补丁发生变化")

    check()
    root = run.parent / ".cache-probes"
    root.mkdir(exist_ok=True)
    output = Path(tempfile.mkdtemp(dir=root, prefix=run.name + "-"))
    print(output, flush=True)
    order = ["00-0-B0", "00-0-B1", "01-0-B1", "01-0-B0", "02-0-B0", "02-0-B1"]
    trial = dict(plan, cache_probe=True, order=order)
    lab.save(output / "plan.json", trial)
    lab.save(output / "arms.json", arms)
    shutil.copyfile(run / "R0.jsonl", output / "R0.jsonl")
    frozen = lab.evidence_files(output)
    owner = {"run": output.name, "scope": "experiment", "stage": "cache_probe"}
    rows = []

    def launch(arm, cache):
        check()
        lab.validate_files(output, frozen)
        try:
            lab.execute(output, arm, trial, probe_cache=cache)
        except subprocess.CalledProcessError:
            signals(output / f"{arm}.log")
            raise
        check()
        lab.validate_files(output, frozen)
        hit = signals(output / f"{arm}.log")
        pair = lab.compare(output / "R0.jsonl", output / f"{arm}.jsonl", plan)
        if pair["mismatches"]:
            raise ValueError(f"{arm} token 分歧，停止复用")
        return hit

    with (
        lab.record_failure(output, "cache_probe"),
        lab.node.acquire_devices(lab._parse_tp2_devices(plan["devices"]), owner, lab.NODE_CFG["locks_dir"]),
        tempfile.TemporaryDirectory(prefix="lab-cache-") as temp,
    ):
        for i, arm in enumerate(order):
            kind = arm[-2:]
            mode = ("isolated", "fill", "reuse")[i // 2]
            # Never share a directory between OFF and ON or across probe invocations.
            cache = Path(temp) / kind if mode != "isolated" else None
            if mode == "fill":
                cache.mkdir()
            try:
                hit = launch(arm, cache)
            except (RuntimeError, ValueError, subprocess.CalledProcessError) as error:
                if mode == "reuse":
                    # Preserve the failure even when the isolated retry succeeds.
                    lab.save(output / "reuse_failure.json", {"arm": arm, "error": str(error)})
                    launch("03-0-" + kind, None)
                raise
            elapsed = lab.read(output / f"{arm}.command.json")["process_s"]
            row = {"arm": arm, "mode": mode, "process_s": elapsed, "cache_hit_log": hit}
            rows.append(row)
            print(json.dumps(row), flush=True)
    lab.save(output / "cache.json", rows)
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--workspace")
    args = parser.parse_args()
    if args.workspace:
        lab._select_workspace(args.workspace)
    probe(args.run.resolve(strict=True))
