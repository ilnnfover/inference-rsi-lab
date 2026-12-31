"""Replay the R11 shared-expert component on both cards of a dry-run plan."""

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

from rsi_lab.core.r11 import identity


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("plan", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--fallback", action="store_true")
    args = parser.parse_args()
    plan = args.plan.resolve()
    runtime = identity(plan)
    if args.fallback and not runtime["enabled"]:
        parser.error("--fallback requires an enabled candidate")
    if not runtime["mod"]:
        parser.error("Use an installed plugin in both arms")
    config = json.loads((plan / "r11.json").read_bytes())
    sdk = Path(config["installation"]) / "sdk"
    profile = json.loads((sdk / "deployment.json").read_bytes())
    if os.path.abspath(sys.executable) != profile["python"]:
        parser.error("Use the Python interpreter of the frozen installation")
    sys.path.insert(0, str(sdk.parent / "tools/scripts"))
    from dependency_admission import admit_dependencies
    from engine_entry import environment
    from resource_guard import acquire, release, verify_mapping
    from restore_b1_r4 import verify_installed_sources

    verify_installed_sources(sdk)
    admit_dependencies(sdk)
    raw = (plan / "runtime-environment.json").read_text()
    settings = json.loads(raw)
    os.environ["VLLM_HUST_PHYSICAL_DEVICES"] = settings["VLLM_HUST_PHYSICAL_DEVICES"]
    devices = settings["ASCEND_RT_VISIBLE_DEVICES"]
    mapping = verify_mapping(devices)
    out = args.out.resolve()
    out.mkdir(parents=True)
    (out / "mapping.json").write_text(json.dumps(mapping))
    cmd = json.loads((plan / "launch-command.json").read_bytes())["command"]
    leases = acquire(out, 0)
    jobs = []
    try:
        for rank, device in enumerate(devices.split(",")):
            folder = out / str(rank)
            folder.mkdir()
            cache = folder / "cache"
            env = environment(sdk, profile, folder, cache, device)
            env.update(
                json.loads(
                    raw.replace(settings["HUST_MICROFLOW_CACHE_ROOT"], str(cache)).replace(
                        str(plan), str(folder)
                    )
                )
            )
            env["PYTHONPATH"] += os.pathsep + config["plugin"]
            env.update(
                ASCEND_RT_VISIBLE_DEVICES=device,
                RSI_MODEL=cmd[3],
                OMP_NUM_THREADS="1",
                TRITON_CACHE_DIR=str(cache / "on/triton"),
                TORCHINDUCTOR_CACHE_DIR=str(cache / "on/inductor"),
            )
            probe = [
                sys.executable,
                "-u",
                "-P",
                str(Path(__file__).with_name("probe.py")),
                str(rank),
                device,
            ]
            if args.fallback:
                probe.append("--fallback")
            with (folder / "probe.log").open("x") as log:
                jobs.append(
                    subprocess.Popen(
                        [
                            sys.executable,
                            "-c",
                            "from vllm_hust_ext.cli import main;raise SystemExit(main())",
                            "run",
                            "--",
                            *probe,
                        ],
                        stdout=log,
                        stderr=subprocess.STDOUT,
                        env=env,
                    )
                )
        codes = [job.wait(timeout=600) for job in jobs]
        if any(codes):
            raise RuntimeError(f"Probe failed {codes}, see {out}")
    finally:
        for job in jobs:
            if job.poll() is None:
                job.terminate()
                job.wait()
        release(leases)


if __name__ == "__main__":
    main()
