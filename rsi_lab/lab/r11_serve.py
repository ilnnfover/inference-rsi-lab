"""Run the official frozen launcher with an optional isolated general plugin."""

import argparse
import json
import os
import sys
from pathlib import Path

from rsi_lab.core.r11 import FLAG, plugins_for


def main():
    parser = argparse.ArgumentParser(allow_abbrev=False)
    parser.add_argument("installation", nargs="?", type=Path)
    parser.add_argument("--workspace")
    parser.add_argument("--plugin", type=Path)
    parser.add_argument("--wheel", type=Path)
    parser.add_argument("--verified", nargs=2, action="append", type=Path, metavar=("WHEEL", "DIR"))
    parser.add_argument("--enable", action="store_true")
    parser.add_argument("--devices", default="0,1")
    parser.add_argument("--physical-devices", required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--profile-dir", type=Path)
    args = parser.parse_args()
    if args.installation is None:
        import lab

        if args.plugin or args.wheel or args.enable or args.verified:
            parser.error("Do not override the selected workspace")
        with lab.profile_parent(args.workspace) as parent:
            if "r11" not in parent:
                parser.error("Select an R11 workspace or specify the installation")
            folder = lab.node.workspace_engine(parent["workspace"], lab.NODE_CFG).parent
            saved = lab.read(folder / "r11.json")
            args.installation = Path(saved["installation"])
            args.verified = [
                (Path(m["wheel"]), Path(m["plugin"])) for m in saved.get("verified", [])
            ]
            if parent["r11"]["mod"]:
                args.plugin = Path(saved["plugin"])
                args.wheel = Path(saved["wheel"])
                args.enable = parent["r11"]["enabled"]
    elif args.workspace:
        parser.error("Specify either a workspace or an installation")
    extra = ["--model", str(args.model), "--port", str(args.port)]
    if args.dry_run:
        extra.append("--dry-run")
    if args.profile_dir:
        extra.extend(["--profile-dir", str(args.profile_dir)])
    root = args.installation.resolve() / "sdk"
    cfg = json.loads((root / "deployment.json").read_bytes())
    if cfg["release"] != "full-answer-b1-20261126-r11":
        parser.error("Only R11 with a new cache is supported")
    config = {"installation": str(root.parent)}
    if bool(args.plugin) != bool(args.wheel) or os.getenv(FLAG + "_KILL", "0") != "0":
        parser.error("Specify both --plugin and --wheel, and unset the emergency stop")
    if args.plugin:
        config.update(wheel=str(args.wheel.resolve()), plugin=str(args.plugin.resolve()))
    if args.enable and not args.plugin:
        parser.error("--enable requires --plugin")
    if args.verified:
        config["verified"] = [
            dict(wheel=str(w.resolve()), plugin=str(d.resolve())) for w, d in args.verified
        ]
    stack, candidate = plugins_for(config)
    scripts = root.parent / "tools/scripts"
    sys.path.insert(0, str(scripts))
    from engine_entry import environment

    out = args.out.resolve()
    cache = out.with_name(out.name + "-cache")
    out.mkdir(parents=True)
    cache.mkdir()
    (out / "r11.json").write_text(json.dumps(config))
    os.environ["VLLM_HUST_PHYSICAL_DEVICES"] = args.physical_devices
    env = environment(root, cfg, out, cache, args.devices)
    env["ASCEND_PROCESS_LOG_PATH"] = str(out / "cann-logs")
    (out / "cann-logs").mkdir()
    for spec, item in zip(config.get("verified", []), stack, strict=True):
        flag = item["flag"]
        if (
            item["plugin"] in env["VLLM_PLUGINS"].split(",")
            or flag in env
            or env.get(flag + "_KILL", "0") != "0"
            or flag in {"VLLM_HUST_EXT_CONFIG", "VLLM_HUST_PHYSICAL_DEVICES"}
        ):
            parser.error("Conflicting R11 stack")
        env["PYTHONPATH"] += os.pathsep + spec["plugin"]
        env["VLLM_PLUGINS"] += "," + item["plugin"]
        env[flag] = "1"
    if args.plugin:
        env["PYTHONPATH"] += os.pathsep + str(args.plugin.resolve(strict=True))
        if candidate["flag"] in env or env.get(candidate["flag"] + "_KILL", "0") != "0":
            parser.error("Conflicting candidate switch")
        env["VLLM_PLUGINS"] += "," + candidate["plugin"]
        env[candidate["flag"]] = "1" if args.enable else "0"
    elif not any(m["flag"] == FLAG for m in stack):
        env[FLAG] = "0"
    cmd = [
        cfg["python"],
        str(scripts / "serve_frozen.py"),
        "--deployment",
        str(root),
        "--devices",
        args.devices,
        "--physical-devices",
        args.physical_devices,
        "--out",
        str(out),
        "--cache",
        str(cache),
        *extra,
    ]
    os.execve(cfg["python"], cmd, env)


if __name__ == "__main__":
    main()
