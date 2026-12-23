"""Explicit developer probe. Run a matched TP2 pair under a single budget and lock."""

import argparse
import json
import subprocess
import tempfile
import time
from pathlib import Path

import catalog
import lab
import node
from rsi_lab.lab import execution
from rsi_lab.lab.baseline_range import compare, switches

HERE = Path(__file__).resolve().parent
PROBE = "d63bff153772322b18a3a1ff6897726d71f179bb7999475dbd4d3651fb4eb312"
LAUNCH = [
    "bash",
    "-ec",
    'source "$RSI_RUNTIME_ENV"; cd /tmp; '
    'export PYTHONPATH="$ASCEND_QWEN_SOURCE:$ASCEND_VLLM_HOST:$OUT:$JOINT:${PYTHONPATH:-}" '
    'VLLM_PLUGINS="$RSI_VLLM_PLUGINS" VLLM_WORKER_MULTIPROC_METHOD=spawn OMP_NUM_THREADS=1 '
    'VLLM_CACHE_ROOT="$SCOPE_CACHE"; exec python -u "$OUT/scope_engine.py" "$SCOPE_CAPTURE"',
]


def arguments(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("name", help="本机诊断编号前缀，禁止覆盖")
    parser.add_argument("--workspace", required=True)
    parser.add_argument("--devices", required=True)
    parser.add_argument("--graph-source", required=True, type=Path, help="包含 #152 探针的可信检出")
    parser.add_argument("--variant", required=True, choices=["both", "gdn", "moe"])
    parser.add_argument(
        "--max-card-minutes", required=True, type=int, help="本次两次启动共用的卡分钟上限"
    )
    return parser.parse_args(argv)


def fixed(name, batch, inp, out, n=1):
    return [name, [inp] * batch, [out] * batch, n]


def diagnostics():
    fixed_cases = [
        fixed("one", 1, 1, 8),
        fixed("d1", 1, 1024, 12),
        ["tail", [4096, 4097], [1, 8], 1],
        ["tail2", [8191, 2], [1, 6], 1],
        ["mixed", [4096, 4097], [6, 6], 1],
        fixed("two", 2, 1024, 6),
    ]
    fixed_cases += [
        fixed("k" + str(n), n, 1024, 5)
        for n in (8, 16, 24, 25, 26, 27, 28, 29, 30, 31, 32, 33, 40, 64)
    ]
    fixed_cases += [fixed("wide" + str(n), n, 512, 4) for n in (127, 128, 129, 200)]
    fixed_cases += [fixed("n" + str(n), n, 8, 3) for n in range(1, 130)]
    return fixed_cases


def _code(source):
    if lab.digest(source / "step_worker.py") != PROBE:
        raise ValueError("需使用 #152 已核对版本的图探针")
    for name in ("worker.py", "alignment.py"):
        if lab.digest(source / name) != lab.digest(lab.ROOT / name):
            raise ValueError("采集器与调度锚点不匹配")
    files = [
        *HERE.glob("*.py"),
        source / "step_worker.py",
        source / "worker.py",
        source / "alignment.py",
    ]
    return {str(p): lab.digest(p) for p in files}


def _source(engine):
    patch = lab.ROOT / "hub/submissions/opt02-d1-moe-sparse-gmm/candidate.patch"
    if (
        engine.resolve() != engine
        or lab.git(engine, "diff", "--binary", "HEAD") != patch.read_bytes()
    ):
        raise ValueError("工作区必须只含已发布的单行 MoE 补丁")
    return lab.digest(patch)


def prepare(args, engine):
    plan = dict(
        trace=True,
        cases=diagnostics(),
        engine=lab.engine_config(),
        devices=args.devices,
        node=node.identity(lab.NODE_CFG),
        patch_sha256=_source(engine),
        scope="diagnostic",
        acceptance_passed=None,
        code=_code(args.graph_source.resolve()),
    )
    pin = catalog.read("baseline")
    env = lab.snapshot(plan, engine=engine)
    if env["commit"] != pin["development"] or env["host_commit"] != pin["host"] or pin["enabled"]:
        raise ValueError("仅支持登记的原始引擎与宿主")
    return dict(plan, environment=env)


def _idle(run, plan, deadline):
    mapping = plan["environment"]["runtime"]["logical_to_physical"]
    status = subprocess.check_output(
        ["npu-smi", "info"], text=True, timeout=min(30, execution._remaining(deadline))
    )
    (run / "devices.txt").write_text(status)
    if not all(
        "No running processes found in NPU " + mapping[d] + " " in status
        for d in plan["devices"].split(",")
    ):
        raise ValueError("双卡未空闲，停止采集")


def _check_source(plan, args, engine):
    env = plan["environment"]
    if (
        _source(engine) != plan["patch_sha256"]
        or _code(args.graph_source.resolve()) != plan["code"]
        or lab.git(engine, "rev-parse", "HEAD").decode().strip() != env["commit"]
        or lab.git(engine, "ls-files", "--others", "--exclude-standard").strip()
        or lab.git(lab.HOST, "rev-parse", "HEAD").decode().strip() != env["host_commit"]
        or lab.git(lab.HOST, "status", "--porcelain").strip()
        or catalog.fingerprint() != env["registry"]
    ):
        raise ValueError("采集时源码或环境变化")


def measure(run, plan, args, engine, deadline):
    _check_source(plan, args, engine)
    lab.save(run / "plan.json", plan)
    _idle(run, plan, deadline)
    env = lab.runtime_env(plan, engine)
    env.update(plan["settings"]["env"])
    lab.save(run / "launch.json", dict(cmd=LAUNCH, source=str(engine), host=str(lab.HOST)))
    with (
        tempfile.TemporaryDirectory(prefix="scope-") as cache,
        (run / "output.log").open("x") as log,
    ):
        env.update(
            OUT=str(HERE),
            JOINT=str(args.graph_source.resolve()),
            SCOPE_CAPTURE=str(run),
            SCOPE_CACHE=cache,
            PYTHONDONTWRITEBYTECODE="1",
        )
        execution._launch(LAUNCH, env, log, deadline).check_returncode()
    _check_source(plan, args, engine)
    execution._remaining(deadline)
    lab.save(
        run / "manifest.json",
        {p.name: lab.digest(p) for p in run.iterdir() if p.name != "reservation.json"},
    )


def _arm(path, plan, args, engine, deadline):
    start = time.monotonic()
    if start >= deadline:
        raise TimeoutError("本轮采集预算已耗尽")
    mapping = plan["environment"]["runtime"]["logical_to_physical"]
    devices = lab._parse_tp2_devices(args.devices)
    if execution._remaining(deadline) < 45:
        raise TimeoutError("剩余时间不足以完成设备核对")
    if lab.device_map() != mapping or len({mapping[d] for d in devices}) != 2:
        raise ValueError("设备映射缺失或变化")
    path.mkdir(parents=True)
    receipt = dict(start=lab.now(), name=path.name, status="failed", devices=mapping)
    lab.save(path / "reservation.json", receipt)
    try:
        measure(path, plan, args, engine, deadline)
        receipt["status"] = "complete"
    finally:
        receipt.update(end=lab.now(), seconds=time.monotonic() - start)
        lab.save(path / "reservation.tmp", receipt)
        (path / "reservation.tmp").replace(path / "reservation.json")


def run_pair(args):
    """Collect both arms or stop on the first error. Never reuse a partial run."""
    if args.max_card_minutes < 1:
        raise ValueError("必须指定正数卡分钟预算")
    variants = ("off", args.variant)
    paths = [lab.RUNS / node.sanitize_id(f"{args.name}-{v}", "run") for v in variants]
    if any(p.exists() or p.is_symlink() for p in paths):
        raise FileExistsError("诊断编号已存在")
    devices = lab._parse_tp2_devices(args.devices)
    engine = node.workspace_engine(args.workspace, lab.NODE_CFG)
    owner = dict(node.identity(lab.NODE_CFG), run=args.name, stage="diagnostic")
    with node.workspace_guard(engine, lab.NODE_CFG):
        common = prepare(args, engine)
        with node.acquire_devices(devices, owner, lab.NODE_CFG["locks_dir"]):
            deadline = time.monotonic() + args.max_card_minutes * 30 - 15
            for path, v in zip(paths, variants, strict=True):
                _arm(path, dict(common, variant=v, settings=switches(v)), args, engine, deadline)
        try:
            if prepare(args, engine) != common:
                raise ValueError("采集后复核发现运行环境变化")
        except Exception:
            # Keep the second arm unpaired on a failed postflight.
            last = paths[1]
            record = lab.read(last / "reservation.json")
            lab.save(last / "reservation.tmp", dict(record, status="failed"))
            (last / "reservation.tmp").replace(last / "reservation.json")
            raise
    return compare(lab, paths[0].name, paths[1].name)


if __name__ == "__main__":
    print(json.dumps(run_pair(arguments()), ensure_ascii=False, indent=2))
