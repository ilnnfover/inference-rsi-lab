"""One official launcher, one service window. Read-only unless --execute is given."""

import argparse
import json
import os
import socket
import subprocess
import sys
import time
from pathlib import Path
from urllib.request import ProxyHandler, build_opener

import lab
from rsi_lab.core import node, r11, r11_trace
from rsi_lab.core import r11_window as window
from rsi_lab.paths import ROOT


def wait_ready(server, port):
    client = build_opener(ProxyHandler({}))
    for _ in range(540):
        if server.poll() is not None:
            raise RuntimeError("R11 提前退出，请查启动日志")
        try:
            with client.open(f"http://127.0.0.1:{port}/health", timeout=3) as response:
                if response.status == 200:
                    return
        except OSError:
            pass
        time.sleep(5)
    raise TimeoutError("R11 等待就绪超时")


def capture(workspace, folder, run, scenario="short", *, inputs=False):
    env = lab.read(folder / "runtime-environment.json")
    devices = lab._parse_tp2_devices(env["ASCEND_RT_VISIBLE_DEVICES"])
    owner = dict(run=str(run), stage="r11")
    with node.acquire_devices(devices, owner, lab.NODE_CFG["locks_dir"]):
        return _capture(workspace, folder, run, env, scenario, inputs)


def _capture(workspace, folder, run, env, scenario, inputs):
    runtime = r11.identity(folder)
    probe = (runtime["mod"] or {}).get("id") == "org.vllm-hust.rsi-r11-inputs"
    if inputs != probe or (inputs and not runtime["enabled"]):
        raise ValueError("输入探针只能通过 Operator Lab 显式启用，不能用于计时")
    command = lab.read(folder / "launch-command.json")["command"]
    trace = Path(str(run) + "-traces")
    run.parent.mkdir(parents=True, exist_ok=True)
    if any(path.exists() for path in (run, trace, Path(str(run) + "-cache"))):
        raise ValueError("采集、轨迹和缓存必须使用新目录")
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    args = [
        sys.executable,
        "-m",
        "rsi_lab.lab.r11_serve",
        "--workspace",
        workspace,
        "--devices",
        env["ASCEND_RT_VISIBLE_DEVICES"],
        "--physical-devices",
        env["VLLM_HUST_PHYSICAL_DEVICES"],
        "--model",
        command[3],
        "--port",
        str(port),
        "--out",
        str(run),
        "--profile-dir",
        str(trace),
    ]
    with Path(str(run) + ".log").open("x") as log:
        extra = {"env": dict(os.environ, RSI_INPUTS_DIR=str(run))} if inputs else {}
        server = subprocess.Popen(args, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, **extra)
        try:
            wait_ready(server, port)
            if r11.identity(run, capture_port=command[command.index("--port") + 1]) != runtime:
                raise ValueError("实际启动配置与选定工作区不同")
            if inputs:
                outputs = window.run(port, scenario, inputs=run)
            else:
                outputs = window.run(port, scenario)
        finally:
            if server.poll() is None:
                server.terminate()
            try:
                server.wait(timeout=120)
            except subprocess.TimeoutExpired:
                # The R11 Manager propagates its second signal to the whole service tree.
                server.terminate()
                try:
                    server.wait(timeout=30)
                except subprocess.TimeoutExpired:
                    server.kill()
                    server.wait()
                    raise
        if inputs:
            return dict(
                runtime=runtime,
                outputs=outputs,
                scenario=scenario,
                requests=window.input_batches(),
            )
        for source in trace.glob("*/PROF_*"):
            if not list(source.rglob("op_summary*.csv")):
                subprocess.run(
                    [
                        "bash",
                        "-c",
                        'source /usr/local/Ascend/cann-9.1.0/set_env.sh && exec msprof --export=on --output="$1"',
                        "msprof",
                        str(source),
                    ],
                    check=True,
                    stdout=log,
                    stderr=subprocess.STDOUT,
                )
    ranks = r11_trace.traces(run, r11_trace.rule_for(folder, runtime))
    record = dict(
        runtime=runtime,
        scenario=scenario,
        requests=window.requests(scenario),
        outputs=outputs,
        traces={r: v["sha256"] for r, v in ranks.items()},
    )
    (run / "window.json").write_text(json.dumps(record))


def plan(argv):
    from rsi_lab.core import r11_plan

    parser = argparse.ArgumentParser(
        prog="lab.py r11 plan", description="只读规划单卡初测与复核，单位为卡分钟"
    )
    parser.add_argument("run", type=Path)
    parser.add_argument("--workspace", help="默认继承当前 R11 工作区")
    parser.add_argument("--scenario", choices=window.SCENARIOS, default="short")
    parser.add_argument("--screen", nargs=2, metavar=("CANDIDATE", "RUN"), help="复用已完成预筛")
    parser.add_argument("--card-minutes", type=int, required=True, help="剩余预算")
    parser.add_argument("--reserve", type=int, required=True, help="留给最终验证")
    parser.add_argument("--probe", type=int, required=True, help="单项默认成本")
    parser.add_argument("--history", type=Path, help="同一窗口的手工实验记录")
    args = parser.parse_args(argv)
    history = lab.read(args.history) if args.history else None
    if args.history and not isinstance(history, dict):
        raise ValueError("需要包含 profile_id 和 trials 的实验记录")
    with lab.profile_parent(args.workspace) as parent:
        base = node.workspace_engine(parent["workspace"], lab.NODE_CFG).parent
        screen = None
        if args.screen:
            name, after = args.screen
            candidate = node.workspace_engine(name, lab.NODE_CFG).parent
            screen = r11_trace.screen(base, candidate, args.run, after, args.scenario)
            control = screen["control"]
        else:
            control = r11_trace.profile(base, args.run, args.scenario)
        return r11_plan.plan(
            control,
            r11_trace.rule_for(base, control["runtime"]),
            screen,
            history,
            budget=args.card_minutes,
            reserve=args.reserve,
            probe=args.probe,
        )


def main(argv):
    if argv[:1] == ["plan"]:
        return plan(argv[1:])
    if argv[:1] == ["inspect"]:
        from rsi_lab.lab import r11_inspect

        return r11_inspect.main(argv[1:])
    parser = argparse.ArgumentParser(
        description=__doc__, epilog="查重请用 r11 inspect，分配实验预算请用 r11 plan --help"
    )
    parser.add_argument("action", choices=["profile", "screen"])
    parser.add_argument("run", type=Path)
    parser.add_argument(
        "--scenario", choices=window.SCENARIOS, default="short", help="单批诊断，默认 short"
    )
    parser.add_argument("--workspace", help="默认继承当前 R11 工作区")
    parser.add_argument("--candidate", help="同一配置下启用候选的工作区")
    parser.add_argument("--candidate-run", type=Path)
    parser.add_argument("--execute", action="store_true", help="只补采尚不存在的目录")
    parser.add_argument("--summary", action="store_true", help="screen 仅返回简短的逐卡对照")
    args = parser.parse_args(argv)
    pair = args.action == "screen"
    if args.summary and not pair:
        parser.error("--summary 仅可用于 screen")
    if pair != (args.candidate is not None) or pair != (args.candidate_run is not None):
        parser.error("仅 screen 需要 --candidate 和 --candidate-run")
    with lab.profile_parent(args.workspace) as parent:
        if "r11" not in parent:
            parser.error("需要选定 R11 工作区")

        def folder(name):
            return node.workspace_engine(name, lab.NODE_CFG).parent

        base = folder(parent["workspace"])
        run = args.run.resolve()
        if pair:
            candidate = folder(args.candidate)
            other = args.candidate_run.resolve()
            r11_trace.check_pair(base, candidate)
            if args.execute and other.exists() != run.exists():
                existing, source = (run, base) if run.exists() else (other, candidate)
                if r11_trace.profile(source, existing, args.scenario)["historical"]:
                    raise ValueError("历史窗口只可成对复核，请提供另一份原始采集")
            if other == run:
                parser.error("两组采集目录不能相同")
        if args.execute and not run.exists():
            capture(parent["workspace"], base, run, args.scenario)
        if not pair:
            return r11_trace.profile(base, run, args.scenario)
        if args.execute and not other.exists():
            capture(args.candidate, candidate, other, args.scenario)
        result = r11_trace.screen(base, candidate, run, other, args.scenario)
        if args.summary:
            return dict(
                scenario=args.scenario,
                mod=result["candidate"]["runtime"]["mod"]["id"],
                **{k: v for k, v in result.items() if k not in ("control", "candidate")},
                unattributed={
                    r: s.get("unattributed_native", 0)
                    for r, s in result["candidate"]["ranks"].items()
                },
            )
        return result
