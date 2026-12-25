"""Compare an existing NFS checkpoint with its manually staged local copy."""

import argparse
import json
import math
import os
import re
import statistics
import subprocess
import tempfile
import time
from contextlib import contextmanager
from pathlib import Path

import lab
from tools.probes.startup import report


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


def model_files(folder):
    suffixes = (".json", ".jinja", ".model", ".txt", ".safetensors", ".py")
    return {p.name for p in folder.iterdir() if p.name.endswith(suffixes)}


def checkpoint_files(source):
    source_files = {p.name for p in source.glob("*.safetensors")}
    required = {"config.json", "tokenizer.json", "chat_template.jinja"}
    index = "model.safetensors.index.json"
    if (source / index).is_file():
        shards = set(lab.read(source / index)["weight_map"].values())
        if shards != source_files:
            raise ValueError("分片索引与权重不一致")
    if not source_files:
        raise ValueError("未找到模型分片")
    files = model_files(source)
    if not required <= files or not all((source / name).is_file() for name in files):
        raise ValueError("配置或分片清单不一致")
    return files


def copy_layout(source, local):
    files = checkpoint_files(source)
    local_files = model_files(local)
    # Some staged copies include a transfer receipt. It is not a model input.
    # Keep every source file in the hash check and reject other extra files.
    receipt = local / ".checkpoint-receipt.json"
    if receipt.name not in files and receipt.is_file() and not receipt.is_symlink():
        local_files.discard(receipt.name)
    if files != local_files:
        raise ValueError("配置或分片清单不一致")
    local_mount = mount_id(local)
    for name in sorted(files):
        a, b = source / name, local / name
        if b.is_symlink() or not b.is_file() or mount_id(b) != local_mount:
            raise ValueError(f"副本未实际落盘 {name}")
        if a.stat().st_size != b.stat().st_size:
            raise ValueError(f"副本大小校验失败 {name}")
    return files


def check_copy(source, local):
    total = 0
    for name in sorted(copy_layout(source, local)):
        a, b = source / name, local / name
        if lab.digest(a) != lab.digest(b):
            raise ValueError(f"副本校验失败 {name}")
        total += b.stat().st_size
    return total


def residency(folder):
    """Estimate cached checkpoint bytes without reading weights or retaining file names."""
    paths = sorted(folder.glob("*.safetensors"))
    try:
        if not paths:
            raise ValueError("empty checkpoint")
        output = subprocess.run(["fincore", "--bytes", "--noheadings", "-o", "RES,SIZE", "--", *paths],
                                check=True, capture_output=True, text=True, timeout=30).stdout
        rows = [tuple(map(int, line.split())) for line in output.splitlines()]
        page = os.sysconf("SC_PAGE_SIZE")
        total = resident = 0
        for path, (cached, size) in zip(paths, rows, strict=True):
            if size != path.stat().st_size or size <= 0 or not 0 <= cached < size + page:
                raise ValueError("invalid fincore counters")
            # The final page can extend past EOF.
            total += size
            resident += min(cached, size)
        return {"bytes": total, "resident_bytes": resident, "fraction": resident / total}
    except (OSError, ValueError, subprocess.SubprocessError) as exc:
        return {"fraction": None, "error": type(exc).__name__}


def pcie_nvme(device):
    """Require positive evidence for every backing disk, including LVM stripes."""
    block = device.resolve(strict=True)
    if (block / "partition").exists():
        block = block.parent
    slaves = block / "slaves"
    backing = list(slaves.iterdir()) if slaves.is_dir() else []
    if backing:
        return all(pcie_nvme(part) for part in backing)
    return (re.fullmatch(r"nvme\d+n\d+", block.name) is not None
            and (block.parent / "transport").read_text().strip() == "pcie")


def storage(path):
    """Report only mount properties, without publishing host or volume identifiers."""
    mount = str(mount_id(path))
    for line in Path("/proc/self/mountinfo").read_text().splitlines():
        fields = line.split()
        if fields[0] != mount:
            continue
        sep = fields.index("-")
        fs, source = fields[sep + 1:sep + 3]
        kind = "unconfirmed"
        if fs in ("nfs", "nfs4"):
            kind = "nfs"
        elif source.startswith("/dev/longhorn/"):
            kind = "longhorn"
        elif fs in ("ext4", "xfs"):
            try:
                if pcie_nvme(Path("/sys/dev/block") / fields[2]):
                    kind = "pcie_nvme"
            except OSError:
                pass  # Containers may hide some or all of the backing devices.
        stat = os.statvfs(path)
        return {"filesystem": fs, "backing": kind, "read_only": bool(stat.f_flag & os.ST_RDONLY),
                "available_bytes": stat.f_bavail * stat.f_frsize}
    raise ValueError("未找到目标挂载点")


def preflight(source, local):
    """Inspect a prospective path or a staged copy without reading tensor payloads."""
    source = source.resolve(strict=True)
    if local.is_symlink() and not local.exists():
        raise ValueError("副本目录软链接失效")
    existing = local.exists()
    target = (local if existing else local.parent).resolve(strict=True)
    if not target.is_dir():
        raise ValueError("需要目录或已有父目录的新路径")
    src, dst = storage(source), storage(target)
    files = checkpoint_files(source)
    shards = [source / name for name in files if name.endswith(".safetensors")]
    size = sum((source / name).stat().st_size for name in files)
    issues = []
    if src["backing"] != "nfs":
        issues.append("source_not_nfs")
    elif src["filesystem"] != "nfs4":
        issues.append("source_not_nfs4")
    source_mount = mount_id(source)
    if any(mount_id(p.resolve()) != source_mount for p in shards):
        issues.append("source_shards_on_other_mount")
    if source.stat().st_dev == target.stat().st_dev:
        issues.append("same_filesystem")
    if dst["backing"] != "pcie_nvme":
        issues.append("pcie_nvme_unconfirmed")
    if existing:
        copy_layout(source, target)
    else:
        if dst["read_only"] or not os.access(target, os.W_OK | os.X_OK):
            issues.append("not_writable")
        if dst["available_bytes"] < size:
            issues.append("insufficient_space")
    return {"scope": "storage_preflight", "existing": existing, "source": src, "target": dst,
            "files": len(files), "shards": len(shards), "required_bytes": size,
            "issues": issues, "hashes_checked": False}


def costs(rows, setup_s):
    times = {kind: [row["process_s"] for row in rows if row["storage"] == kind]
             for kind in ("source", "local")}
    delta = statistics.median(times["source"][1:]) - statistics.median(times["local"][1:])
    first_delta = times["source"][0] - times["local"][0]
    recover = None
    if setup_s is not None:
        remaining = setup_s - first_delta
        recover = 1 if remaining <= 0 else (1 + math.ceil(remaining / delta) if delta > 0 else None)
    return {"first_saved_s": first_delta, "repeat_median_saved_s": delta,
            "estimated_break_even_starts": recover}


def stage_stats(rows):
    stats = {}
    for kind in ("source", "local"):
        samples = [r for r in rows if r["storage"] == kind]
        stats[kind] = {}
        for key in ("weights_s", "load_model_s", "process_s", "process_card_min"):
            values = [r[key] for r in samples if r.get(key) is not None]
            stats[kind][key] = {"n": len(values)}
            if values:
                stats[kind][key].update(min=min(values), median=statistics.median(values), max=max(values))
    return stats


@contextmanager
def track_cost(output, copy_s, verify_s, copy_occupied):
    start = time.monotonic()
    minutes = copy_s / 30 if copy_s is not None else None
    cost = {"copy_s": copy_s, "verify_s": verify_s,
            "copy_card_minutes": {"yes": minutes, "no": 0, "unknown": None}[copy_occupied]}
    try:
        yield cost
    finally:
        locked = time.monotonic() - start
        cost.update(locked_s=locked, locked_card_minutes=locked / 30)
        lab.save(output / "cost.json", cost)


def task_plan(task_id, devices):
    """Bind the canonical workload to this node, never inherit a foreign profile."""
    lab._parse_tp2_devices(devices)
    task = lab.hub.get_task(task_id)
    lab.hub.check_baseline(task)
    workload = lab.hub.canonical_workload(task["workload"])
    if lab.hub.workload_sha256(workload) != task["workload_sha256"]:
        raise ValueError("任务负载摘要不匹配")
    plan = dict(workload, mode="live", engine=lab.engine_config(), devices=devices,
                node=lab.node.identity(lab.NODE_CFG), baseline=lab.catalog.switches(),
                source_task=task_id, workload_sha256=task["workload_sha256"], order=["R0"])
    env = lab.snapshot(plan)
    pin = lab.catalog.read("baseline")
    if env["commit"] != pin["development"] or env["host_commit"] != pin["host"]:
        raise ValueError("未使用当前固定基线")
    return dict(plan, environment=env)


def probe(run, local, copy_s, pairs, copy_occupied="unknown", *, task=None, devices=None, page_cache=False):
    if pairs < 3 or (copy_s is not None and (copy_s < 0 or not math.isfinite(copy_s))):
        raise ValueError("至少三对启动，复制秒数应为非负有限数")
    if (run is None) == (task is None) or bool(task) != bool(devices):
        raise ValueError("指定采集目录，或同时指定 --task 和 --devices")
    plan = task_plan(task, devices) if task else lab.read(run / "plan.json")
    if plan["mode"] != "live" or plan["engine"]["tensor_parallel_size"] != 2:
        raise ValueError("需要实机 TP2 计划")
    source = Path(plan["engine"]["model"]).resolve(strict=True)
    local = local.resolve(strict=True)
    if source.stat().st_dev == local.stat().st_dev:
        raise ValueError("需要两个不同文件系统上的模型目录")
    layout = preflight(source, local)
    if layout["issues"]:
        raise ValueError(f"NFS4 与 NVMe 对照条件不满足 {layout['issues']}")
    samples = {}

    def sample(label):
        if page_cache:
            then = time.monotonic()
            samples[label] = {"source": residency(source), "local": residency(local),
                              "sample_s": time.monotonic() - then}

    sample("before_hash")
    start = time.monotonic()
    size = check_copy(source, local)
    verify_s = time.monotonic() - start
    sample("after_hash")
    plans = {"source": plan, "local": dict(plan, engine=dict(plan["engine"], model=str(local)))}
    for kind, variant in plans.items():
        env = lab.snapshot(variant)
        expected = plan["environment"]
        if kind == "local":
            expected = dict(expected, weights_stat=env["weights_stat"])
        if env != expected:
            raise ValueError("实机环境与计划不一致")
        plans[kind] = dict(variant, environment=env, order=["R0"])

    root = (lab.RUNS if task else run.parent) / ".storage"
    root.mkdir(exist_ok=True)
    name = task or run.name
    output = Path(tempfile.mkdtemp(prefix=name + "-", dir=root))
    print(output, flush=True)
    rows = []
    owner = {"run": name, "stage": "storage", "scope": "experiment", "sweep": output.name}
    with (
        lab.record_failure(output, "storage"),
        lab.node.acquire_devices(lab._parse_tp2_devices(plan["devices"]), owner, lab.NODE_CFG["locks_dir"]),
        track_cost(output, copy_s, verify_s, copy_occupied) as cost,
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
    sample("after_runs")
    result = {**cost, "bytes": size, "rows": rows, "stage_stats": stage_stats(rows),
              "storage_check": dict(layout, hashes_checked=True),
              **costs(rows, None if copy_s is None else copy_s + verify_s)}
    if samples:
        result["page_cache"] = samples
    lab.save(output / "storage.json", result)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path, nargs="?", help="live profile directory, optional for --preflight")
    parser.add_argument("local", type=Path)
    parser.add_argument("--task", help="registered workload instead of a live profile directory")
    parser.add_argument("--devices", help="two logical NPU IDs for --task, e.g. 0,1")
    parser.add_argument("--preflight", action="store_true", help="read-only check of destination before staging")
    copy = parser.add_mutually_exclusive_group()
    copy.add_argument("--copy-s", type=float)
    copy.add_argument("--existing-copy", action="store_true", help="use an existing copy of unknown staging duration")
    parser.add_argument("--copy-occupied", choices=("yes", "no", "unknown"), default="unknown",
                        help="whether the manual copy held both devices")
    parser.add_argument("--pairs", type=int, default=3)
    parser.add_argument("--page-cache", action="store_true", help="sample weight residency with fincore outside locks")
    parser.add_argument("--workspace")
    args = parser.parse_args()
    if bool(args.task) != bool(args.devices) or (args.task and args.run):
        parser.error("指定采集目录，或同时指定 --task 和 --devices")
    if args.workspace:
        lab._select_workspace(args.workspace)
    if args.preflight:
        if args.page_cache:
            parser.error("--page-cache 仅用于实机对照")
        if args.task:
            engine = task_plan(args.task, args.devices)["engine"]
        else:
            engine = lab.read(args.run / "plan.json")["engine"] if args.run else lab.engine_config()
        result = preflight(Path(engine["model"]), args.local)
        print(json.dumps(result, indent=2))
        if result["issues"]:
            raise SystemExit(1)
    else:
        if not (args.run or args.task) or (args.copy_s is None and not args.existing_copy):
            parser.error("实机对照需指定负载来源和 --copy-s 或 --existing-copy")
        probe(args.run.resolve(strict=True) if args.run else None, args.local, args.copy_s, args.pairs,
              args.copy_occupied, task=args.task, devices=args.devices, page_cache=args.page_cache)
