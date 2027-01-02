"""No NPU or vLLM dependencies. Receipts cover both sides of the research gate."""

import json
from pathlib import Path
from zipfile import ZipFile

import pytest

import lab
from rsi_lab.core import r11


def write(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data))


@pytest.fixture
def workspace(tmp_path, monkeypatch):
    monkeypatch.setattr(lab, "RUNS", tmp_path / "runs")
    monkeypatch.setattr(
        lab,
        "NODE_CFG",
        dict(lab.NODE_CFG, workspaces_dir=str(tmp_path), locks_dir=str(tmp_path / "locks")),
    )
    sdk = tmp_path / "official/sdk"
    manager = sdk / "config/manager.json"
    write(manager, {})
    digest = r11.digest
    monkeypatch.setattr(
        r11,
        "digest",
        lambda p: (
            "ec8634dd52dad7a67573c272610c93583ca50475f7b3bcae19fb67cd1b62c164"
            if p == manager
            else digest(p)
        ),
    )
    write(sdk / "provenance/installed-files.json", {"base": "test"})
    write(
        sdk.parent / "installation.json",
        dict(
            package_version="2026.11.26.11",
            release=r11.RELEASE,
            python="py",
            dependencies={"metadata": {"vllm": "0.28.1.post1.dev143"}},
        ),
    )
    command = [
        "py",
        str(sdk / "mods/correction/corrected_service_entry.py"),
        "serve",
        "model",
        "--port",
        "8000",
        "--worker-cls",
        "betterscale.qwen35_worker.Worker",
        "--tensor-parallel-size",
        "2",
        "--compilation-config",
        '{"cudagraph_mode":"FULL"}',
        "--speculative-config",
        '{"method":"mtp","num_speculative_tokens":2}',
    ]
    plugins = "ascend,ascend_model,ascend_model_loader,ascend_kv_connector,kv_materialization,hust_microflow_school028_fa,hust_joint_packed,hust_joint_packed,hust_state_page_copy"
    for name in ["base", "gate"]:
        folder = tmp_path / name
        config = {"installation": str(sdk.parent)}
        if name == "gate":
            config.update(wheel=str(tmp_path / "gate.whl"), plugin=str(tmp_path / "plugin"))
            plugins = plugins.replace(
                "hust_joint_packed,hust_state", r11.PLUGIN + ",hust_joint_packed,hust_state"
            )
            with ZipFile(config["wheel"], "w") as wheel:
                for path in Path("examples/r11_gate/rsi_gate").glob("*"):
                    if path.is_file():
                        wheel.write(path, f"rsi_gate/{path.name}")
                wheel.writestr(
                    "rsi_r11_gate-0.1.0.dist-info/entry_points.txt",
                    f"[vllm.general_plugins]\nrsi_r11_gate = rsi_gate:register\n[vllm_hust.extension_bundles]\n{r11.GATE} = rsi_gate",
                )
            with ZipFile(config["wheel"]) as wheel:
                wheel.extractall(config["plugin"])
        write(folder / "r11.json", config)
        write(
            folder / "launch-command.json",
            dict(
                command=command,
                release=r11.RELEASE,
                runtime_geometry={"config": {"id": "r10-3072-E36-R54"}},
            ),
        )
        write(
            folder / "runtime-environment.json",
            dict(
                VLLM_PLUGINS=plugins,
                VLLM_HUST_EXT_CONFIG=str(manager),
                MTP_TOKENS="2",
                ASCEND_RT_VISIBLE_DEVICES="0,1",
                VLLM_HUST_PHYSICAL_DEVICES="1,2",
                VLLM_HUST_RSI_GATE=str(int(name == "gate")),
            ),
        )
    return tmp_path


def test_select_inherit_rollback(workspace, capsys):
    lab._main(["workspace", "select", "base"])
    base = lab._main(["workspace", "show"])
    assert base["r11"]["mod"] is None
    lab._main(["workspace", "select", "gate"])
    assert lab._main(["workspace", "show"])["r11"]["enabled"]
    capsys.readouterr()
    for name in ("profile", "advance", "verify", "matrix", "submit"):
        with pytest.raises(SystemExit):
            lab._main([name, "wrong"])
    lab._main(["workspace", "select", "base"])
    (workspace / "plugin/rsi_gate/kernel.py").write_text("changed")
    with pytest.raises(ValueError, match="Wheel"):
        lab._main(["workspace", "select", "gate"])
    assert lab._main(["workspace", "show"]) == base


@pytest.mark.parametrize("change", ["order", "switch", "kill", "missing", "version", "extra"])
def test_refuse_stale(workspace, change):
    lab._main(["workspace", "select", "gate"])
    path = workspace / "gate/runtime-environment.json"
    env = lab.read(path)
    if change == "missing":
        (workspace / "gate.whl").unlink()
    elif change == "extra":
        (workspace / "plugin/extra.py").touch()
    elif change == "version":
        write(workspace / "official/installation.json", {"package_version": "r10"})
    elif change == "order":
        env["VLLM_PLUGINS"] = ",".join(reversed(env["VLLM_PLUGINS"].split(",")))
    elif change == "kill":
        env[r11.FLAG + "_KILL"] = "1"
    else:
        env[r11.FLAG] = "0"
    write(path, env)
    with pytest.raises(ValueError):
        lab._main(["workspace", "show"])


def test_delivery_is_local_research(workspace, capsys):
    for action in ("status", "handoff"):
        lab._main(["delivery", action, "gate", "--r11"])
        record = json.loads(capsys.readouterr().out)
        assert not record["promoted"] and record["runtime"]["mod"]["id"] == r11.GATE
        assert record["rsi_ops"]["repository"].endswith("/vllm-hust-rsi-ops")
        assert record["rsi_ops"]["references"] == []
        assert ("rollback" in record) == (action == "handoff")


def test_reuse_is_limited_to_the_recorded_arm(workspace, monkeypatch):
    monkeypatch.setattr(r11, "ROOT", workspace)
    runtime = r11.identity(workspace / "gate")
    write(workspace / "examples/r11_gate/evidence.json", {"enabled": runtime})
    assert r11.component_evidence(runtime)
    assert not r11.component_evidence(dict(runtime, enabled=False))
    assert not r11.component_evidence(dict(runtime, base_sha256="changed"))
    assert not r11.component_evidence(
        dict(runtime, mod=dict(runtime["mod"], wheel_sha256="changed"))
    )
    assert not r11.component_evidence(r11.identity(workspace / "base"))


@pytest.fixture
def runner(workspace, monkeypatch):
    import csv
    from unittest.mock import Mock

    from rsi_lab.core.r11_trace import KERNEL, NATIVE
    from rsi_lab.lab import r11_run

    def launch(cmd, **kwargs):
        source = workspace / cmd[cmd.index("--workspace") + 1]
        run = Path(cmd[cmd.index("--out") + 1])
        plan = lab.read(source / "launch-command.json")
        plan["command"].extend(["--profiler-config", json.dumps(r11.profiler_config(run))])
        write(run / "launch-command.json", plan)
        for name in ("runtime-environment.json", "r11.json"):
            write(run / name, lab.read(source / name))
        visible = lab.read(run / "runtime-environment.json")["ASCEND_RT_VISIBLE_DEVICES"]
        devices = list(map(int, visible.split(",")))
        write(run / "device-mapping.json", dict(physical_cards=[1, 2], logical_cards=devices))
        for rank, device in enumerate(devices):
            path = (
                Path(str(run) + "-traces")
                / f"tp_rank{rank}_{rank + 1}_ascend_pt/PROF_0/op_summary.csv"
            )
            path.parent.mkdir(parents=True)
            with path.open("w") as stream:
                writer = csv.writer(stream)
                writer.writerow(
                    ["Device_id", "Op Name", "Input Shapes", "Block Num", "Task Duration(us)"]
                )
                for n in [24, 512] + ([16] if source.name == "gate" else []):
                    hit = source.name == "gate" and n <= 32
                    writer.writerow([device, "aclnnSigmoid_x", f"{n},1", n, "1"])
                    writer.writerow(
                        [device, KERNEL if hit else NATIVE, f"{n},1;{n},2048", n, 4 if hit else 9]
                    )
        return Mock(poll=lambda: None)

    monkeypatch.setattr(r11_run.subprocess, "Popen", launch)
    monkeypatch.setattr(r11_run, "wait_ready", lambda *a: None)
    monkeypatch.setattr(r11_run.window, "run", lambda port, scenario: ["a" * 64, "b" * 64])
    lab._main(["workspace", "select", "base"])
    return r11_run


def test_capture_screen_and_handoff(workspace, runner, monkeypatch, capsys):
    before, after = map(str, (workspace / "off", workspace / "on"))
    args = ["screen", before, "--candidate", "gate", "--candidate-run", after, "--execute"]
    result = runner.main(args)
    assert result["schedule_changed"] and result["service_gain"] is None
    assert result["matched"]["1"][0]["saved_us"] == 5
    assert result["fallback"]["0"][0]["rows"] == 512
    monkeypatch.setattr(runner, "capture", lambda *a: pytest.fail("repeated startup"))
    assert runner.main(args) == result
    capsys.readouterr()
    lab._main(["delivery", "handoff", "gate", "--r11", "--screen", "base", before, after])
    assert json.loads(capsys.readouterr().out)["screen"]["matched"] == result["matched"]
    with lab.profile_parent(None) as parent:
        assert parent["workspace"] == "base"


@pytest.mark.parametrize("bad", ["missing", "changed", "outputs", "native", "mismatch"])
def test_reject_bad_pair(workspace, runner, bad):
    before, after = workspace / "off", workspace / "on"
    args = ["screen", str(before), "--candidate", "gate", "--candidate-run", str(after)]
    runner.main([*args, "--execute"])
    record = lab.read(after / "window.json")
    path = next((workspace / "on-traces").rglob("op_summary.csv"))
    if bad == "missing":
        path.unlink()
    elif bad == "outputs":
        record["outputs"][1] = "d" * 64
    elif bad == "native":
        path.write_text(path.read_text().replace("_gate_mul_kernel", "aclnnMul_MulAiCore_Mul"))
        record["traces"] = {r: v["sha256"] for r, v in runner.r11_trace.traces(after).items()}
    elif bad == "mismatch":
        env = workspace / "gate/runtime-environment.json"
        write(env, dict(lab.read(env), OTHER_FLAG="1"))
    else:
        path.write_text(path.read_text().replace(",9\n", ",17\n"))
    write(after / "window.json", record)
    with pytest.raises(ValueError):
        runner.main(args)


def test_failed_window_preserves_parent(workspace, runner, monkeypatch):
    def fail(port, scenario):
        raise ValueError("failed request")

    monkeypatch.setattr(runner.window, "run", fail)
    run = workspace / "partial"
    with pytest.raises(ValueError, match="failed request"):
        runner.main(["profile", str(run), "--execute"])
    with pytest.raises(ValueError, match="未完成"):
        runner.main(["profile", str(run), "--execute"])
    with lab.profile_parent(None) as parent:
        assert parent["workspace"] == "base"


def test_verified_plugin_is_part_of_both_arms(workspace):
    from rsi_lab.core.r11_trace import check_pair

    receipt = workspace / "official/installation.json"
    write(
        receipt, dict(lab.read(receipt), dependencies={"metadata": {"vllm": "0.28.1.post1.dev143"}})
    )
    spec = {"wheel": str(workspace / "verified.whl"), "plugin": str(workspace / "verified")}
    with ZipFile(workspace / "gate.whl") as original, ZipFile(spec["wheel"], "w") as output:
        for name in original.namelist():
            body = original.read(name).decode()
            for a, b in [
                ("rsi_gate", "verified"),
                (r11.GATE, "org.test.verified"),
                (r11.PLUGIN, "verified_plugin"),
                (r11.FLAG, "VLLM_HUST_VERIFIED"),
                ("shared-experts.part2", "other"),
            ]:
                body = body.replace(a, b)
                name = name.replace(a, b)
            output.writestr(name, body)
    with ZipFile(spec["wheel"]) as wheel:
        wheel.extractall(spec["plugin"])
    for arm in ("base", "gate"):
        path = workspace / arm / "r11.json"
        write(path, dict(lab.read(path), verified=[spec]))
        env = workspace / arm / "runtime-environment.json"
        data = lab.read(env)
        data["VLLM_PLUGINS"] = data["VLLM_PLUGINS"].replace(
            "hust_joint_packed,", "hust_joint_packed,verified_plugin,", 1
        )
        write(env, dict(data, VLLM_HUST_VERIFIED="1"))
    check_pair(workspace / "base", workspace / "gate")
    assert r11.identity(workspace / "base")["verified"][0]["id"] == "org.test.verified"
    write(path, dict(lab.read(path), verified=[spec, spec]))
    with pytest.raises(ValueError, match="冲突"):
        r11.identity(workspace / "gate")


def test_lock_conflict_releases_partial_lease(workspace, runner):
    locks = lab.NODE_CFG["locks_dir"]
    with lab.node.acquire_devices(["1"], {"run": "busy"}, locks):
        with pytest.raises(RuntimeError, match="占用"):
            runner.main(["profile", str(workspace / "blocked"), "--execute"])
        assert set(lab.node.inspect_locks(locks)) == {"1"}
    assert not (workspace / "blocked").exists()
    assert not lab.node.inspect_locks(locks)


def test_no_implicit_development_fallback(workspace):
    with pytest.raises(ValueError, match="select"):
        lab._main(["workspace", "show"])
    lab._main(["workspace", "select", "base"])
    (workspace / "base/r11.json").unlink()
    with pytest.raises(ValueError, match="校验失败"):
        lab._main(["workspace", "show"])


def test_personal_flow_no_shared_state(workspace, runner, monkeypatch):
    shared = workspace / "unused-hub"
    monkeypatch.setenv("RSI_HUB_DIR", str(shared))
    monkeypatch.setenv("RSI_HISTORY_HUBS", str(shared))
    assert "hub_dir" not in lab.node.load_config()
    before, after = lab.RUNS / "pair/off", lab.RUNS / "pair/on"
    runner.main(["profile", str(before), "--execute"])
    screen = runner.main(
        ["screen", str(before), "--candidate", "gate", "--candidate-run", str(after), "--execute"]
    )
    result = lab._main(["delivery", "handoff", "gate", "--screen", "base", str(before), str(after)])
    assert result["screen"] == screen
    assert result["promoted"] is False
    assert lab._main(["history", "RSI-R11-GATE"]) == ["pair/on/window.json"]
    lab._main(["workspace", "select", "gate"])
    lab._main(["workspace", "select", "base"])
    assert lab._main(["workspace", "show"])["workspace"] == "base"
    assert not shared.exists()


def test_history_skips_raw_files_and_links(workspace):
    path = lab.RUNS / "sample"
    path.mkdir(parents=True)
    (path / "failures.jsonl").write_text('{"error":"Bad stride"}')
    (path / "raw.csv").write_text("Bad stride")
    (path / "screen.json").symlink_to(path / "raw.csv")
    (lab.RUNS / "linked").symlink_to(path, target_is_directory=True)
    assert lab._main(["history", "stride"]) == ["sample/failures.jsonl"]
    with pytest.raises(ValueError):
        lab._main(["history", " "])


@pytest.fixture
def sample_screen(workspace, runner):
    # The synthetic probe has a different ID, switch, operation and shape.
    from rsi_lab.core.r11_trace import screen

    wheel = workspace / "sample.whl"
    rule = dict(
        mod_id="org.test.sample",
        native=["old"],
        candidate="new",
        min_rows=1,
        max_rows=32,
        shape="{n},64",
    )
    with ZipFile(workspace / "gate.whl") as src, ZipFile(wheel, "w") as dst:
        for name in src.namelist():
            body = src.read(name).decode()
            for a, b in [
                (r11.GATE, rule["mod_id"]),
                (r11.PLUGIN, "sample_plugin"),
                (r11.FLAG, "VLLM_HUST_SAMPLE"),
                ("rsi_gate", "sample"),
            ]:
                name, body = name.replace(a, b), body.replace(a, b)
            dst.writestr(name, body)
        dst.writestr("sample/screen.json", json.dumps(rule))
    with ZipFile(wheel) as src:
        src.extractall(workspace / "installed")
    for i, name in enumerate(["off", "on"]):
        target = workspace / name
        config = dict(
            lab.read(workspace / "gate/r11.json"),
            wheel=str(wheel),
            plugin=str(workspace / "installed"),
        )
        write(target / "r11.json", config)
        write(target / "launch-command.json", lab.read(workspace / "gate/launch-command.json"))
        env = lab.read(workspace / "gate/runtime-environment.json")
        del env[r11.FLAG]
        env.update(
            VLLM_PLUGINS=env["VLLM_PLUGINS"].replace(r11.PLUGIN, "sample_plugin"),
            VLLM_HUST_SAMPLE=str(i),
        )
        write(target / "runtime-environment.json", env)
        run = workspace / (name + "-run")
        runner.capture(name, target, run)
        for path in (workspace / (name + "-run-traces")).rglob("op_summary.csv"):
            rank = path.parts[-3].split("_")[1][-1]
            path.write_text(
                "Device_id,Op Name,Input Shapes,Task Duration(us)\n"
                + f'{rank},{"new" if i else "old"},"24,64",{4 if i else 9}\n'
                + f'{rank},old,"512,64",8\n'
                + (f'{rank},old,"65,64",5\n' if i else "")
            )
        record = lab.read(run / "window.json")
        record["traces"] = {k: v["sha256"] for k, v in runner.r11_trace.traces(run).items()}
        write(run / "window.json", record)
    return screen(workspace / "off", workspace / "on", workspace / "off-run", workspace / "on-run")


def test_second_wheel(sample_screen):
    result = sample_screen
    assert result["coverage"]["0"]["hit_fraction"] == 1 / 3
    assert result["unmatched_fallback"]["1"] == [dict(rows=65, op="old", count=1, median_us=5)]
    assert result["matched"]["1"][0]["saved_us"] == 5
    assert result["fallback"]["1"][0]["saved_us"] == 0
    assert result["service_gain"] is None


def test_verified_gate_is_not_a_disabled_candidate(workspace):
    path = workspace / "gate/r11.json"
    data = lab.read(path)
    wheel = {k: data.pop(k) for k in ("wheel", "plugin")}
    write(path, dict(data, verified=[wheel]))
    runtime = r11.identity(path.parent)
    assert runtime["verified"][0]["id"] == r11.GATE
    assert not runtime["mod"] and not runtime["enabled"]


@pytest.mark.parametrize(
    "name,length,tokens",
    [("short", 512, 12), ("4k", 4115, 12), ("16k", 16407, 12), ("decode", 512, 128)],
)
def test_profile_scenario(workspace, runner, name, length, tokens):
    payload = runner.window.request(1, name)
    assert len(payload["prompt"]) == 8 and all(len(row) == length for row in payload["prompt"])
    assert payload["max_tokens"] == tokens
    result = dict(
        model=payload["model"],
        choices=[dict(index=i, text="abc") for i in range(8)],
        usage=dict(prompt_tokens=8 * length, completion_tokens=8 * tokens),
    )
    runner.window.output(result, name)
    result["usage"]["prompt_tokens"] -= 1
    with pytest.raises(ValueError):
        runner.window.output(result, name)
    run = workspace / "profile"
    cmd = ["profile", str(run), "--scenario", name]
    assert runner.main([*cmd, "--execute"]) == runner.main(cmd)
    with pytest.raises(ValueError, match="场景"):
        runner.main(
            [
                "screen",
                str(run),
                "--candidate",
                "gate",
                "--candidate-run",
                str(workspace / "trial"),
                "--execute",
                "--scenario",
                "short" if name != "short" else "4k",
            ]
        )
    assert not (workspace / "trial").exists()


def test_do_not_compare_mixed_windows(workspace, runner):
    a, b = workspace / "before", workspace / "after"
    runner.capture("base", workspace / "base", a, "4k")
    runner.capture("gate", workspace / "gate", b, "16k")
    with pytest.raises(ValueError, match="场景"):
        runner.r11_trace.screen(workspace / "base", workspace / "gate", a, b)
    record = lab.read(a / "window.json")
    write(a / "window.json", dict(record, scenario="decode"))
    with pytest.raises(ValueError, match="证据"):
        runner.main(["profile", str(a), "--scenario", "decode"])


def test_plan_only_reads_verified_screen(workspace, runner, monkeypatch):
    before, after = map(str, (workspace / "off", workspace / "on"))
    runner.main(["screen", before, "--candidate", "gate", "--candidate-run", after, "--execute"])
    monkeypatch.setattr(runner, "capture", lambda *a: pytest.fail("unexpected restart"))
    args = ["plan", before, "--screen", "gate", after]
    args += ["--card-minutes", "50", "--reserve", "40", "--probe", "5"]
    result = runner.main(args)
    assert not result["plan"] and result["service_gain"] is None
    assert "已预筛" in result["review"]["aclnnMul_MulAiCore_Mul@24"]
    with pytest.raises(SystemExit):
        runner.main([*args, "--execute"])
    receipt = Path(after) / "window.json"
    write(receipt, dict(lab.read(receipt), outputs=["c" * 64, "d" * 64]))
    with pytest.raises(ValueError, match="请求输出不一致"):
        runner.main(args)


def test_trace_uses_logical_card_per_rank(tmp_path):
    from rsi_lab.core.r11_trace import traces

    run = tmp_path / "control"
    for rank, device in enumerate((1, 3)):
        path = tmp_path / f"control-traces/tp_rank{rank}_{rank + 11}_ascend_pt/op_summary.csv"
        path.parent.mkdir(parents=True)
        path.write_text(f"Device_id,Op Name,Input Shapes,Task Duration(us)\n{device},op{rank},8,1.0\n")
    mapping = run / "device-mapping.json"
    with pytest.raises(ValueError, match="device-mapping"):
        traces(run)
    write(mapping, {})
    with pytest.raises(ValueError, match="logical_cards"):
        traces(run)
    write(mapping, dict(physical_cards=[1, 6], logical_cards=[1, 3]))
    ranks = traces(run)
    for rank in (0, 1):
        assert ranks[str(rank)]["pid"] == rank + 11
        assert ranks[str(rank)]["hotspots_us"] == [(f"op{rank}", 1.0)]
    for devices in ([0, 1], [1, 1], [3, 1], [True, 3], [1, -1], [1], [1, 6], [1, 3, 4], "13"):
        write(mapping, dict(physical_cards=[1, 6], logical_cards=devices))
        with pytest.raises(ValueError):
            traces(run)

    for physical in (None, "16", [6, 6]):
        write(mapping, dict(physical_cards=physical, logical_cards=[1, 3]))
        with pytest.raises(ValueError, match="physical_cards"):
            traces(run)


def test_replay_non_contiguous_devices(workspace, runner):
    for arm in ("base", "gate"):
        env = workspace / arm / "runtime-environment.json"
        write(env, dict(lab.read(env), ASCEND_RT_VISIBLE_DEVICES="3,1"))
    lab._main(["workspace", "select", "base"])
    before, after = workspace / "off", workspace / "on"
    args = ["screen", str(before), "--candidate", "gate", "--candidate-run", str(after)]
    result = runner.main([*args, "--execute"])
    assert runner.main(args) == result
    mapping = after / "device-mapping.json"
    write(mapping, dict(lab.read(mapping), logical_cards=[1, 3]))
    with pytest.raises(ValueError, match="两卡映射不匹配"):
        runner.main(args)
