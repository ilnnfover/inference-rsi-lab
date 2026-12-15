"""Compare an existing NFS checkpoint with its manually staged local copy."""

import argparse
import json
import math
import os
import statistics
import tempfile
import time
from pathlib import Path

import lab
from tools.startup import report


def mount_id(path):
    # OverlayFS may give a regular file and its parent different st_dev
    # values. Compare Linux mounts, including nested bind mounts, instead.
    fd = os.open(path, os.O_PATH | os.O_NOFOLLOW)
    try:
        for line in Path(f"/proc/self/fdinfo/{fd}").read_text().splitlines():
            if line.startswith("mnt_id:"):
                return int(line.split()[1])
        raise ValueError(f"无法核对副本挂载点 {path}")
    finally:
        os.close(fd)


def check_copy(source, local):
    source_files = {p.name for p in source.glob("*.safetensors")}
    required = {"config.json", "tokenizer.json", "chat_template.jinja"}
    index = "model.safetensors.index.json"
    if (source / index).is_file():
        shards = set(lab.read(source / index)["weight_map"].values())
        if shards != source_files:
            raise ValueError("分片索引与权重不一致")
    if not source_files:
        raise ValueError("未找到模型分片")
    suffixes = (".json", ".jinja", ".model", ".txt", ".safetensors", ".py")
    files = {p.name for p in source.iterdir() if p.name.endswith(suffixes)}
    if files != {p.name for p in local.iterdir() if p.name.endswith(suffixes)} or not required <= files:
        raise ValueError("配置或分片清单不一致")
    local_mount = mount_id(local)
    total = 0
    for name in sorted(files):
        a, b = source / name, local / name
        if b.is_symlink() or not b.is_file() or mount_id(b) != local_mount:
            raise ValueError(f"副本未实际落盘 {name}")
        if a.stat().st_size != b.stat().st_size or lab.digest(a) != lab.digest(b):
            raise ValueError(f"副本校验失败 {name}")
        total += b.stat().st_size
    return total


def costs(rows, setup_s):
    times = {kind: [row["process_s"] for row in rows if row["storage"] == kind]
             for kind in ("source", "local")}
    delta = statistics.median(times["source"][1:]) - statistics.median(times["local"][1:])
    first_delta = times["source"][0] - times["local"][0]
    remaining = setup_s - first_delta
    recover = 1 if remaining <= 0 else (1 + math.ceil(remaining / delta) if delta > 0 else None)
    return {"first_saved_s": first_delta, "repeat_median_saved_s": delta,
            "estimated_break_even_starts": recover}


def probe(run, local, copy_s, pairs):
    if pairs < 3 or copy_s < 0 or not math.isfinite(copy_s):
        raise ValueError("至少三对启动，复制秒数应为非负有限数")
    plan = lab.read(run / "plan.json")
    if plan["mode"] != "live" or plan["engine"]["tensor_parallel_size"] != 2:
        raise ValueError("需要实机 TP2 计划")
    source = Path(plan["engine"]["model"])
    local = local.resolve(strict=True)
    if source.stat().st_dev == local.stat().st_dev:
        raise ValueError("需要两个不同文件系统上的模型目录")
    start = time.monotonic()
    size = check_copy(source, local)
    verify_s = time.monotonic() - start
    plans = {"source": plan, "local": dict(plan, engine=dict(plan["engine"], model=str(local)))}
    for kind, variant in plans.items():
        env = lab.snapshot(variant)
        expected = plan["environment"]
        if kind == "local":
            expected = dict(expected, weights_stat=env["weights_stat"])
        if env != expected:
            raise ValueError("实机环境与计划不一致")
        plans[kind] = dict(variant, environment=env, order=["R0"])

    root = run.parent / ".storage"
    root.mkdir(exist_ok=True)
    output = Path(tempfile.mkdtemp(prefix=run.name + "-", dir=root))
    print(output, flush=True)
    rows = []
    owner = {"run": run.name, "stage": "storage", "scope": "experiment", "sweep": output.name}
    with (
        lab.record_failure(output, "storage"),
        lab.node.acquire_devices(lab._parse_tp2_devices(plan["devices"]), owner, lab.NODE_CFG["locks_dir"]),
        lab.reference_source(plan) as clean,
    ):
        for i in range(pairs):
            for kind in (("local", "source") if i % 2 else ("source", "local")):
                variant = dict(plans[kind], sweep=output.name)
                folder = output / f"{len(rows):03d}-{kind}"
                folder.mkdir()
                lab.save(folder / "plan.json", variant)
                if lab.snapshot(variant) != variant["environment"]:
                    raise ValueError("模型或环境漂移")
                lab.execute(folder, "R0", variant, source=clean)
                if lab.snapshot(variant) != variant["environment"]:
                    raise ValueError("模型或环境漂移")
                if not rows:
                    reference = folder / "R0.jsonl"
                pair = lab.compare(reference, folder / "R0.jsonl", variant)
                if pair["mismatches"]:
                    raise ValueError(f"token 分歧 {folder.name}")
                row = report(folder)["arms"][0]
                if row["status"] != "complete":
                    raise ValueError(f"计时不完整 {folder.name}")
                rows.append(dict(row, storage=kind, pair=i))
    result = {"copy_s": copy_s, "verify_s": verify_s, "bytes": size, "rows": rows,
              **costs(rows, copy_s + verify_s)}
    lab.save(output / "storage.json", result)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("local", type=Path)
    parser.add_argument("--copy-s", type=float, required=True)
    parser.add_argument("--pairs", type=int, default=3)
    parser.add_argument("--workspace")
    args = parser.parse_args()
    if args.workspace:
        lab._select_workspace(args.workspace)
    probe(args.run.resolve(strict=True), args.local, args.copy_s, args.pairs)
