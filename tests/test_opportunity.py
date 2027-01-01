import json
import time
from pathlib import Path

import pytest

from rsi_lab.core.opportunity import replay, roofline, streams
from rsi_lab.lab import selection


def test_parallel_switch():
    dag = [
        (0, 100, 1, True, []),
        (0, 200, 2, True, []),
        (100, 150, 1, False, []),
        (200, 280, 3, False, [1, 2]),
    ]
    assert replay(dag, 0) == (280, [1, 3])
    dag[0] = (0, 100, 1, False, [])
    assert replay(dag, 0.5) == (230, [0, 2, 3])
    dag[1] = (0, 200, 2, False, [])
    assert replay(dag, 0.5)[0] == 280
    with pytest.raises(ValueError):
        replay([(0, 1, 1, True, [0])], 0.5)


def test_bounds():
    data = dict(types="DT_BF16;DT_BF16", shapes="32768,2048;256,2048,512;;;;;;256")
    result = roofline("aclnnGroupedMatmul", data)
    assert result["flops"] == 68719476736
    assert result["bytes"] == [169869312, 704643072]
    assert result["floor_us"][0] < 325 < result["floor_us"][1]
    assert roofline("aclnnGroupedMatmul", dict(data, types="INT8;INT8")) is None


def test_overlap(tmp_path):
    path = tmp_path / "op.csv"
    path.write_text(
        "Stream ID,Task Start Time(us),Task Duration(us),Op Name,Input Shapes,Input Data Types,Input Formats\n1,0,10,A,4,F,ND\n2,3,4,B,4,F,ND\nN/A,5,3,H,,,\n"
    )
    data = streams(path, dict(A=dict(shapes="4", types="F", formats="ND")))["A"]
    assert data["exclusive_us"] == 5
    assert data["saved_pct"]["50"] == 30


def test_blind_judge(monkeypatch):
    prompts = []

    def fake(prompt, seconds, execute, model, cwd):
        assert not execute and not list(Path(cwd).iterdir())
        prompts.append(prompt)
        if len(prompts) == 3:
            return json.dumps(dict(selected=["2"], reason="test"))
        return json.dumps({str(k): model for k in range(3)})

    monkeypatch.setattr(selection, "invoke", fake)
    r = selection.select(["x", "y", "z"], "ds", "glm", time.time() + 60)
    assert prompts[0] == prompts[1] and "glm" in prompts[2] and "ds" in prompts[2]
    assert r["selected"] == ["2"]


def test_real_time_scale_and_pilot(tmp_path):
    from rsi_lab.core.opportunity import enrich
    from rsi_lab.runs import digest

    t = 10**18
    assert replay([(t, t + 20, 0, True, [])], 0.5)[0] == 10
    folder = tmp_path / "run-traces"
    folder.mkdir()
    path = folder / "op_summary.csv"
    path.write_text(
        "Stream ID,Task Start Time(us),Task Duration(us),Op Name,Input Shapes,Input Data Types,Input Formats\n1,0,10,A,4,F,ND\n"
    )
    profile = dict(run=str(tmp_path / "run"), ranks={"0": dict(sha256=digest(path))})
    item = dict(
        target="A", action="confirm", input=dict(shapes="4", types="F", formats="ND", calls=[1, 1])
    )
    plan = dict(plan=[item])
    enrich(plan, profile)
    assert "fixed_window" not in item and "未知" in item["window_scope"]
    profile["ranks"]["1"] = profile["ranks"]["0"]
    enrich(plan, profile, {"A": dict(native_us=20, gain_us=6, noise_us=1)})
    assert item["fixed_window"][0]["saved_pct"]["25.0"] == 25
    assert item["exclusive_scenario_pct"]["25.0"] == 25


def test_question_excludes_test_labels():
    from tools.probes.selection_replay import questions

    fit = dict(item="D8-8-0-1-B1", split="fit", gain_us="5", noise_us="1")
    other = dict(item="D4-4-0-1-B1", split="other", native_us="12")
    assert (
        questions([fit, other], "D")
        == questions([fit, dict(other, gain_us=99, held_success=1)], "D")
        == [dict(case=other["item"], native_us=12, neighbor=fit["item"], estimated_net_us=4)]
    )


def test_cross_stream_wait_requires_unique_event(tmp_path):
    path = tmp_path / "op_summary_01.csv"
    path.write_text(
        "Device_id,Stream ID,Task Start Time(us),Task Duration(us),Op Name,Input Shapes,Input Data Types,Input Formats\n"
        "0,1,0,10,A,4,F,ND\n0,2,0,3,B,4,F,ND\n0,2,12,9,B,4,F,ND\n"
    )
    tasks = tmp_path / "task_time_01.csv"
    header = "Device_id,kernel_type,stream_id,event_id,task_stop(us)\n"
    records = "0,EVENT_RECORD,1,2,10\n0,EVENT_WAIT,2,2,12\n"

    def result():
        return streams(path, dict(A=dict(shapes="4", types="F", formats="ND")))["A"]

    assert result()["saved_pct"]["50"] == 0
    tasks.write_text(header + records)
    assert result()["synchronization"]["confirmed"] == 1
    assert result()["critical_stream_changes"] == 1
    assert result()["critical_target_us"] == 10
    assert result()["saved_pct"]["50"] == round(500 / 21, 5)
    for content in (
        header + records + "0,EVENT_RECORD,1,2,9\n",
        header.replace("event_id", "task_id") + records,
        header + records.replace("0,EVENT_WAIT", "1,EVENT_WAIT"),
    ):
        tasks.write_text(content)
        assert result()["synchronization"]["unresolved"] == 1
        assert result()["saved_pct"]["50"] == 0
    tasks.write_text(header.replace("event_id", "task_id") + records)
    assert result()["synchronization"]["status"] == "no_event_id"
    path.write_text(path.read_text().replace("Device_id", "unknown"))
    assert result()["synchronization"]["status"] == "unknown_device"
