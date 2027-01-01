"""Replay one trusted R11 layer. Diagnostic windows never become timing controls."""

import json
import os
import subprocess
from pathlib import Path

from rsi_lab.core import node, r11, r11_inputs
from rsi_lab.core.r11_inputs import GDN as GDN
from rsi_lab.core.r11_inputs import PROBE, files
from rsi_lab.paths import ROOT


def run(args):
    import lab
    from rsi_lab.lab import r11_run

    root = args.root.resolve()
    folder = node.workspace_engine(args.workspace, lab.NODE_CFG).parent
    runtime = r11.identity(folder)
    if args.action == "capture":
        if (
            (runtime["mod"] or {}).get("id") != PROBE
            or not runtime["enabled"]
            or runtime.get("verified")
        ):
            raise ValueError("请指定已开启探针且无其他 MOD 的 R11 采集工作区")
        if root.exists():
            raise ValueError("请用新目录，已有现场不会被覆盖")
        if not args.execute:
            return {"preview": True, "workspace": args.workspace, "root": str(root)}
        data = r11_run.capture(args.workspace, folder, root, inputs=True)
        cmd = lab.read(folder / "launch-command.json")["command"]
        data.update(files=files(root), port=cmd[cmd.index("--port") + 1])
        (root / "inputs.json").write_text(json.dumps(data))
        return {"files": data["files"], "timed": False}

    hashes, env = r11_inputs.validate(folder, root, runtime)
    if not args.execute:
        return {"preview": True, "files": hashes}
    cfg = lab.read(folder / "r11.json")
    sdk = Path(cfg["installation"]) / "sdk"
    host = lab.read(sdk / "deployment.json")
    devices = lab._parse_tp2_devices(env["ASCEND_RT_VISIBLE_DEVICES"])
    report = dict(samples=[], candidate=runtime, inputs=hashes, service_gain=None)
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
                    str(r11_inputs.TIMED_CYCLES),
                ],
                env=worker_env,
                text=True,
            )
            report["samples"].extend(json.loads(out.strip().splitlines()[-1]))
    return report
