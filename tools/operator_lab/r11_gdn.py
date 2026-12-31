"""Replay one trusted R11 layer. Diagnostic windows never become timing controls."""

import json
import os
import re
import subprocess
from pathlib import Path

from rsi_lab.core import node, r11, r11_window
from rsi_lab.paths import ROOT
from rsi_lab.runs import digest

PROBE = "org.vllm-hust.rsi-r11-inputs"
GDN = "org.vllm-hust.rsi-r11-gdn"


def files(root):
    result = {}
    for rows in (24, 3):
        names = [f"rank{rank}-{rows}.safetensors" for rank in (0, 1)]
        for name in names:
            path = root / name
            if path.is_symlink() or not path.is_file():
                raise ValueError(f"缺少双卡输入 {name}")
            result[name] = digest(path)
    return result


def parent(runtime):
    return {
        key: value
        for key, value in runtime.items()
        if key not in ("mod", "environment_sha256", "plugins", "enabled")
    }


def run(args):
    import lab
    from rsi_lab.lab import r11_run

    root = args.root.resolve()
    folder = node.workspace_engine(args.workspace, lab.NODE_CFG).parent
    runtime = r11.identity(folder)
    capture = args.action == "capture"
    if (runtime["mod"] or {}).get("id") != (PROBE if capture else GDN) or not runtime["enabled"]:
        raise ValueError("请指定已开启的采集探针或 GDN 候选工作区")
    if runtime.get("verified"):
        raise ValueError("首版仅回放官方 R11，不叠加其他 MOD")
    if capture:
        if root.exists():
            raise ValueError("请用新目录，已有现场不会被覆盖")
        if not args.execute:
            return {"preview": True, "workspace": args.workspace, "root": str(root)}
        data = r11_run.capture(args.workspace, folder, root, inputs=True)
        cmd = lab.read(folder / "launch-command.json")["command"]
        data.update(files=files(root), port=cmd[cmd.index("--port") + 1])
        (root / "inputs.json").write_text(json.dumps(data))
        return {"files": data["files"], "timed": False}

    data = lab.read(root / "inputs.json")
    source = r11.identity(root, capture_port=data["port"])
    if (
        source != data["runtime"]
        or not source["enabled"]
        or source["mod"]["id"] != PROBE
        or parent(source) != parent(runtime)
        or data["scenario"] != "short"
        or data["requests"] != r11_window.input_batches()
        or len(data["outputs"]) != 3
        or not all(re.fullmatch("[a-f0-9]{64}", h) for h in data["outputs"])
        or files(root) != data["files"]
    ):
        raise ValueError("R11 输入来源、宿主或摘要不匹配")
    env = lab.read(folder / "runtime-environment.json")
    before = lab.read(root / "runtime-environment.json")
    before.pop("VLLMHUST_ENGINE_LOCKS", None)  # Added only by the live launcher, as in identity().

    def base(env, mod):
        stable = r11.stable_env(env)
        stable.pop(mod["flag"])
        stable["VLLM_PLUGINS"] = [
            p for p in stable["VLLM_PLUGINS"].split(",") if p != mod["plugin"]
        ]
        return stable

    if base(before, source["mod"]) != base(env, runtime["mod"]):
        raise ValueError("采集和回放环境或卡序不一致")
    if not args.execute:
        return {"preview": True, "files": data["files"]}
    cfg = lab.read(folder / "r11.json")
    sdk = Path(cfg["installation"]) / "sdk"
    host = lab.read(sdk / "deployment.json")
    devices = lab._parse_tp2_devices(env["ASCEND_RT_VISIBLE_DEVICES"])
    report = dict(samples=[], candidate=runtime, inputs=data["files"], service_gain=None)
    with node.acquire_devices(
        devices, dict(run=str(root), stage="replay"), lab.NODE_CFG["locks_dir"]
    ):
        for rank in (0, 1):
            worker_env = dict(
                os.environ,
                **{
                    "PYTHONPATH": os.pathsep.join([cfg["plugin"], *host["pythonpath"]]),
                    "ASCEND_RT_VISIBLE_DEVICES": ",".join(devices),
                    "VLLM_HUST_RSI_GDN": "1",
                    "OMP_NUM_THREADS": "1",
                    "VLLM_PLUGINS": "ascend",
                },
            )
            out = subprocess.check_output(
                [
                    host["python"],
                    str(ROOT / "tools/operator_lab/r11_worker.py"),
                    str(root),
                    str(rank),
                ],
                env=worker_env,
                text=True,
            )
            report["samples"].extend(json.loads(out.strip().splitlines()[-1]))
    return report
