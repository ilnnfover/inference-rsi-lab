"""Personal R11 profiling, single-MOD comparisons and local research handoff."""

import argparse
import datetime as dt
import hashlib
import json
import os
import subprocess
import sys
import tempfile
from contextlib import contextmanager
from pathlib import Path

sys.modules.setdefault("lab", sys.modules[__name__])

from rsi_lab.core import catalog, node, profile_reuse, r11
from rsi_lab.core.evidence import digest, evaluate, validate_files
from rsi_lab.core.evidence import evidence_files as evidence_files
from rsi_lab.core.evidence import save as save
from rsi_lab.core.evidence import schedule as schedule
from rsi_lab.paths import ROOT

NODE_CFG = node.load_config()
RUNS = Path(NODE_CFG["runs_dir"])
HOST = Path(NODE_CFG["host_vllm"])
ENGINE = Path(os.environ.get("ASCEND_QWEN_SOURCE", ROOT / "engine")).resolve()


@contextmanager
def profile_parent(workspace, *, select=False):
    """Require the selected R11 identity. Commit a new selection only after validation."""
    path = RUNS / ".profile-parent/current.json"
    saved = None
    if path.parent.is_symlink() or path.is_symlink():
        raise ValueError("不接受链接的工作区记录")
    if workspace is None:
        if not path.is_file():
            raise ValueError("请先运行 workspace select 选择 R11 工作区")
        saved = read(path)
        if not isinstance(saved, dict) or not isinstance(saved.get("workspace"), str):
            raise ValueError("工作区记录无效")
        workspace = saved["workspace"]
    folder = node.workspace_engine(workspace, NODE_CFG).parent
    if (folder / "engine").exists():
        raise ValueError("R11 工作区不能包含开发版引擎")
    parent = dict(workspace=workspace, r11=r11.identity(folder))
    record = dict(parent, path=str(folder))
    if saved is not None and saved != record:
        raise ValueError("选中组合已变化，请复核并重新选择")
    if select:
        path.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=path.parent) as temp:
            temporary = Path(temp) / "selection"
            temporary.write_text(json.dumps(record, ensure_ascii=False, indent=2))
            temporary.replace(path)
    yield dict(parent, source="default" if saved else "explicit")


def _main(argv):
    from rsi_lab.delivery.r11 import report
    from rsi_lab.lab import r11_run

    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    ws = sub.add_parser("workspace", help="选择或检查本机 R11 组合")
    ws.add_argument("action", choices=["select", "show"])
    ws.add_argument("workspace", nargs="?")
    sub.add_parser("r11", help="inspect 查重、profile 采集、plan 规划预算、screen 预筛")
    sub.add_parser("optimize", help="预览或运行限时 DeepSeek 优化")
    if argv[:1] == ["optimize"]:
        from rsi_lab.lab import optimize

        result = optimize.main(argv[1:])
    elif argv[:1] == ["r11"]:
        result = r11_run.main(argv[1:])
    else:
        delivery = sub.add_parser("delivery", help="只读复核与 RSI Ops 交接，pack 仅生成本机研究包")
        delivery.add_argument("action", choices=["status", "handoff", "pack"])
        delivery.add_argument("workspace")
        delivery.add_argument("--r11", action="store_true", help="兼容已有 R11 命令")
        delivery.add_argument("--screen", nargs=3, metavar=("CONTROL", "OFF_RUN", "ON_RUN"))
        delivery.add_argument("--out", type=Path, help="pack 专用，写入新目录")
        evidence = delivery.add_mutually_exclusive_group()
        evidence.add_argument(
            "--component", type=Path, metavar="FILE", help="pack 专用，新单内核的双卡组件记录"
        )
        evidence.add_argument(
            "--replay",
            nargs=2,
            type=Path,
            metavar=("INPUTS", "RESULT"),
            help="pack 专用，GDN 输入目录与回放结果",
        )
        history = sub.add_parser("history", help="只读检索本机实验摘要")
        history.add_argument("query")
        sub.add_parser("locks", help="查看本机设备锁")
        args = parser.parse_args(argv)
        if args.command == "workspace":
            select = args.action == "select"
            if select != bool(args.workspace):
                parser.error("select 需要工作区名，show 只读当前选择")
            with profile_parent(args.workspace, select=select) as result:
                pass
        elif args.command == "history":
            from rsi_lab.runs import history as lookup

            result = lookup(RUNS, args.query)
        elif args.command == "locks":
            result = node.inspect_locks(NODE_CFG["locks_dir"])
        else:
            result = report(args, NODE_CFG)
    print(json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False))
    return result


@contextmanager
def record_failure(run, stage):
    try:
        yield
    except Exception as exc:
        with (run / "failures.jsonl").open("a") as log:
            print(json.dumps(dict(time=now(), stage=stage, error=str(exc))), file=log)
        raise


def read(path):
    return json.loads(path.read_text())


def now():
    return dt.datetime.now(dt.UTC).isoformat()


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
        "extensions": {p.name: digest(p) for p in files},
        "runtime_verified": None,
        "devices": sorted(str(p) for p in Path("/dev").glob("davinci[0-9]*")),
        "logical_to_physical": device_map(),
    }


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


def engine_config():
    cfg = read(ROOT / "qwen35.json")
    if NODE_CFG.get("model_path"):
        cfg["model"] = NODE_CFG["model_path"]
    return cfg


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
        for line in git(engine_dir, "ls-files", "--others", "--exclude-standard")
        .decode()
        .splitlines()
        if line
    ]
    if untracked:
        subprocess.run(["git", "-C", engine_dir, "add", "-N", "--", *untracked], check=True)
    applied = git(engine_dir, "diff", "--binary", "HEAD")
    if hashlib.sha256(applied).hexdigest() != expected_sha:
        raise ValueError("应用补丁后的工作树 diff 与提交补丁 SHA256 不一致")
    return applied


if __name__ == "__main__":
    try:
        _main(sys.argv[1:])
    except (ValueError, OSError, RuntimeError, KeyError, subprocess.CalledProcessError) as exc:
        sys.exit(str(exc))
