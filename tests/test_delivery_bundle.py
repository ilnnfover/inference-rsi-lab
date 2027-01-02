"""A lab handoff stays local. Only delivery pack installs into a disposable target."""

import itertools
import json
import shutil
from pathlib import Path

import pytest

import lab
from rsi_lab.core import r11
from rsi_lab.runs import digest
from tests.test_r11 import runner as runner
from tests.test_r11 import sample_screen as sample_screen
from tests.test_r11 import workspace as workspace
from tests.test_r11 import write


@pytest.fixture
def pair(workspace, runner, monkeypatch):
    disabled = workspace / "disabled"
    shutil.copytree(workspace / "gate", disabled)
    env = disabled / "runtime-environment.json"
    write(env, dict(lab.read(env), VLLM_HUST_RSI_GATE="0"))
    before, after = workspace / "off", workspace / "on"
    runner.main(
        [
            "screen",
            str(before),
            "--workspace",
            "disabled",
            "--candidate",
            "gate",
            "--candidate-run",
            str(after),
            "--execute",
        ]
    )
    path = Path("examples/r11_gate/evidence.json")
    evidence = lab.read(path)
    evidence.update(disabled=r11.identity(disabled), enabled=r11.identity(workspace / "gate"))
    monkeypatch.setattr(r11, "ROOT", workspace)
    write(workspace / path, evidence)
    return [
        "delivery",
        "pack",
        "gate",
        "--screen",
        "disabled",
        str(before),
        str(after),
        "--out",
        str(workspace / "bundle"),
    ]


@pytest.mark.parametrize("misinstall", [False, True])
def test_bundle(pair, workspace, monkeypatch, misinstall):
    def simulate(cmd, **kw):
        target = Path(cmd[-1])
        if "pip" in cmd:
            assert "--no-index" in cmd and "--no-deps" in cmd
            shutil.copytree(workspace / "plugin", target)
        else:
            assert "--dry-run" in cmd
            source = "gate" if "--enable" in cmd or misinstall else "disabled"
            shutil.copytree(workspace / source, target)
            write(
                target / "r11.json",
                dict(
                    lab.read(target / "r11.json"),
                    plugin=cmd[cmd.index("--plugin") + 1],
                    wheel=cmd[cmd.index("--wheel") + 1],
                ),
            )

    monkeypatch.setattr("subprocess.run", simulate)
    root = Path(pair[-1])
    if misinstall:
        with pytest.raises(ValueError, match="开关计划"):
            lab._main(pair)
        assert not root.exists()
        return
    result = lab._main(pair)
    assert sorted(p.name for p in root.iterdir()) == ["gate.whl", "handoff.json"]
    assert digest(root / "handoff.json") == result["handoff_sha256"]
    assert digest(root / "gate.whl") == digest(workspace / "gate.whl")
    assert str(workspace) not in (root / "handoff.json").read_text()
    receipt = lab.read(root / "handoff.json")
    assert receipt["rsi_ops"]["references"] == []
    assert not receipt["promoted"] and receipt["screen"]["service_gain"] is None
    assert receipt["screen"]["matched"]["0"][0]["saved_us"] == 5
    assert {e["rows"] for e in receipt["screen"]["candidate"]["ranks"]["1"]["gate"]} == {
        16,
        24,
        512,
    }
    assert receipt["component"]["fallback_48_gain"][0][0] < 0
    assert not lab._main(["workspace", "show"])["r11"]["enabled"]
    with pytest.raises(ValueError, match="目录"):
        lab._main(pair)


def test_no_screen_or_evidence(pair, workspace):
    with pytest.raises(ValueError, match="screen"):
        lab._main([*pair[:3], *pair[-2:]])
    (workspace / "examples/r11_gate/evidence.json").unlink()
    with pytest.raises(ValueError, match="组件"):
        lab._main(pair)
    assert not Path(pair[-1]).exists()


def test_failed_install_does_not_publish(pair, monkeypatch):
    monkeypatch.setattr("subprocess.run", lambda *a, **kw: pytest.fail("unexpected launcher"))
    Path(pair[-1]).symlink_to("missing")
    with pytest.raises(ValueError, match="目录"):
        lab._main(pair)
    Path(pair[-1]).unlink()

    def stop(*args, **kw):
        raise OSError("failed install")

    monkeypatch.setattr("subprocess.run", stop)
    with pytest.raises(OSError, match="failed install"):
        lab._main(pair)
    assert not Path(pair[-1]).exists()


@pytest.mark.parametrize(
    "error", ["shard", "rank", "branches", "capture", "missing", "reverse", "gain", "ab", "aa"]
)
def test_reject_gate_evidence(error, tmp_path, monkeypatch):
    from rsi_lab.delivery.bundle import _component

    path = Path("examples/r11_gate/evidence.json")
    data = lab.read(path)
    monkeypatch.setattr(r11, "ROOT", tmp_path)
    record = data["fallback_recheck"][0]
    first = record["results"][0]
    if error == "shard":
        record["shard"] = 1
    elif error == "rank":
        first["rank"] = 1
    elif error == "branches":
        record["branches"].clear()
    elif error == "capture":
        data["on"][1]["branches"][-1] = "actual_branch 1 48 kernel 40"
    elif error == "missing":
        record["results"].pop()
    elif error == "reverse":
        record["results"][-1]["reverse"] = first["reverse"]
    elif error == "gain":
        first["gain"] = 1
    elif error == "ab":
        first["ab"].pop()
    else:
        first["aa"][0][0] = 0
    write(tmp_path / path, data)
    with pytest.raises(ValueError, match="门控"):
        _component(None, None, data["disabled"], data["enabled"])


@pytest.mark.parametrize(
    "error",
    [
        "mixed",
        "cycle",
        "rank",
        "median",
        "branch",
        "inputs",
        "candidate",
        "service",
        "layout",
        1,
        6,
        30,
    ],
)
def test_bad_replay(error, monkeypatch, tmp_path):

    from rsi_lab.core import r11_inputs
    from rsi_lab.delivery.bundle import _component

    path = tmp_path / "result.json"
    inputs = {"input": "digest"}
    active = {"mod": {"id": r11_inputs.GDN}}
    cycle = [list(p) for p in itertools.permutations(range(3))]
    count = r11_inputs.TIMED_CYCLES * len(cycle)
    data = dict(
        candidate=active,
        inputs=inputs,
        service_gain=None,
        samples=[
            dict(
                rank=rank,
                rows=rows,
                live=rows,
                branch=branch,
                strides={"x": [4096, 1]},
                samples_us=[[t] * count for t in [4, 3, 4]],
                median_us=[4, 3, 4],
            )
            for rank in (0, 1)
            for rows, branch in [(24, "candidate"), (3, "fallback")]
        ],
    )

    for row in data["samples"]:
        header = json.dumps({"__metadata__": {"strides": json.dumps(row["strides"])}}).encode()
        file = tmp_path / f"rank{row['rank']}-{row['rows']}.safetensors"
        file.write_bytes(len(header).to_bytes(8, "little") + header)
    monkeypatch.setattr(r11_inputs, "validate", lambda *args: (inputs, {}))
    write(path, data)
    args = (tmp_path, (tmp_path, path), {}, active)
    component = _component(*args)
    assert component["sha256"] == digest(path)
    assert component["order_cycle"] is None and component["iterations_per_graph"] == count
    for row in data["samples"]:
        row["order_cycle"] = cycle
    write(path, data)
    assert _component(*args)["order_cycle"] == cycle
    sample = data["samples"][-1]
    if error == "rank":
        sample["rank"] = 0
    elif error == "layout":
        sample["strides"]["x"][0] += 1
    elif isinstance(error, int):
        for row in data["samples"]:
            row["samples_us"] = [v[:error] for v in row["samples_us"]]
            if error == 1:
                row.pop("order_cycle")
    elif error == "mixed":
        sample["samples_us"] = [v[:6] for v in sample["samples_us"]]
    elif error == "cycle":
        for row in data["samples"]:
            row["order_cycle"] = [[0, 1, 2]] * 6
    elif error == "branch":
        sample["branch"] = "candidate"
    elif error == "inputs":
        data["inputs"] = {}
    elif error == "candidate":
        data["candidate"] = {}
    elif error == "service":
        data["service_gain"] = 1
    else:
        sample["median_us"][0] += 2
    write(path, data)
    with pytest.raises(ValueError):
        _component(*args)


@pytest.fixture
def measurements(sample_screen):
    expected = {"3": "small", "24": "wide", "65": "native", "512": "native"}
    return dict(
        control=sample_screen["control"]["runtime"],
        candidate=sample_screen["candidate"]["runtime"],
        producer_sha256="a" * 64,
        kernel="new",
        service_gain=None,
        expected=expected,
        samples=[
            dict(
                rank=r,
                n=int(n),
                rep=2,
                exact=True,
                actual=dict(native="native", control="native", new=branch),
                samples=dict(
                    native=[9] * 20, control=[11] * 20, new=[12 if branch == "native" else 6] * 20
                ),
                scores={"new": {"passed": True, "saved_us": 999}},
            )
            for r in (0, 1)
            for n, branch in expected.items()
        ],
    )


def test_pack_single_kernel(workspace, measurements, monkeypatch):
    path, out = workspace / "component.json", workspace / "bundle"
    cmd = [
        "delivery",
        "pack",
        "on",
        "--screen",
        "off",
        str(workspace / "off-run"),
        str(workspace / "on-run"),
        "--out",
        str(out),
    ]
    seen = []
    monkeypatch.setattr("rsi_lab.delivery.bundle._rehearse", lambda *args: seen.append(True))
    with pytest.raises(ValueError, match="组件"):
        lab._main(cmd)
    assert not seen and not out.exists()
    write(path, measurements)
    lab._main([*cmd, "--component", str(path)])
    receipt = lab.read(out / "handoff.json")
    assert seen == [True] and not receipt["promoted"]
    comp = receipt["component"]
    assert comp["sha256"] == digest(path)
    assert comp["shared_with_screen"] == {"matched": [24], "fallback": [512]}
    assert [r["paired_saved_us"] for r in comp["samples"]] == [4, 4, -2, -2] * 2
    assert all(r["control_gap_us"] == 2 for r in comp["samples"])


def test_component_cannot_replace_original_protocol(pair):
    with pytest.raises(ValueError, match="专用"):
        lab._main([*pair, "--component", "arbitrary.json"])
    with pytest.raises(SystemExit):
        lab._main([*pair, "--component", "file", "--replay", "in", "out"])


@pytest.mark.parametrize(
    "error",
    [
        "runtime",
        "kernel",
        "producer",
        "gain",
        "missing",
        "rank",
        "repeat",
        "exact",
        "branch",
        "control",
        "rounds",
        "invalid",
        "outside",
        "no_fallback",
        "no_overlap",
    ],
)
def test_reject_single_kernel(error, workspace, measurements, sample_screen):
    from rsi_lab.delivery.bundle import _single_kernel

    # Independent copy, so changing the artifact cannot update the reference screen.
    data = json.loads(json.dumps(measurements))
    sample = data["samples"][0]
    if error == "runtime":
        data["control"]["environment_sha256"] = "other"
    elif error == "kernel":
        data["kernel"] = "unseen"
    elif error == "producer":
        data["producer_sha256"] = ""
    elif error == "gain":
        data["service_gain"] = 0.2
    elif error == "missing":
        data["samples"].pop()
    elif error == "rank":
        sample["rank"] = 1
    elif error == "repeat":
        sample["rep"] = 3
    elif error == "exact":
        sample["exact"] = False
    elif error == "branch":
        sample["actual"]["new"] = "native"
    elif error == "control":
        sample["actual"]["control"] = "small"
    elif error == "rounds":
        sample["samples"]["new"].pop()
    elif error == "invalid":
        sample["samples"]["native"][0] = 0
    elif error == "outside":
        data["expected"]["65"] = "wide"
    else:
        keep = {3, 24} if error == "no_fallback" else {3, 512}
        data["samples"] = [s for s in data["samples"] if s["n"] in keep]
        data["expected"] = {str(n): data["expected"][str(n)] for n in keep}
    path = workspace / "case.json"
    write(path, data)
    with pytest.raises(ValueError):
        _single_kernel(workspace / "on", path, sample_screen)
