import csv

import pytest

from rsi_lab.core import r11_plan
from rsi_lab.runs import digest

BUDGET = dict(budget=60, reserve=40, probe=5)
PILOT = dict(state="pilot", source="local report", native_us=10, gain_us=3, noise_us=1)


def test_budget_and_stop():
    targets = {name: [100, v] for name, v in dict(a=80, b=60, c=10, d=30, e=100).items()}
    trials = dict(
        a=dict(PILOT, cost=12),
        b=dict(PILOT, cost=6),
        c=dict(PILOT, noise_us=3),
        d=dict(state="failed", source="wrong"),
    )
    result = r11_plan.allocate(targets, trials, **BUDGET)
    assert [x["target"] for x in result["plan"]] == ["b", "a"]
    assert result["plan"][0]["priority_us_per_card_min"] == 2
    assert result["allocated"] == 18 and result["unassigned"] == 2
    assert {s["target"]: s["reason"] for s in result["skipped"]} == {
        "c": "below_noise",
        "d": "failed",
        "e": "budget",
    }
    blocked = r11_plan.allocate(targets, {}, budget=40, reserve=40, probe=1)
    assert not blocked["plan"] and blocked["allocated"] == 0


@pytest.mark.parametrize(
    "bad",
    [
        {"a": dict(PILOT, gain_us=float("nan"))},
        {"a": dict(PILOT, native_us=True)},
        {"a": dict(PILOT, noise_us=-1)},
        {"a": dict(PILOT, gain_us=11)},
        {"a": dict(PILOT, cost=0)},
        {"a": dict(PILOT, source="")},
        {"a": dict(state="unknown")},
        {"other": PILOT},
    ],
)
def test_bad_history(bad):
    with pytest.raises(ValueError):
        r11_plan.allocate({"a": [1, 1]}, bad, **BUDGET)


def trace(tmp_path):
    folder = tmp_path / "test-traces"
    folder.mkdir()
    ranks = {}
    for i in range(2):
        path = folder / f"op_summary_{i}.csv"
        with path.open("w") as stream:
            writer = csv.writer(stream)
            writer.writerow(
                [
                    "Op Name",
                    "Input Shapes",
                    "Input Data Types",
                    "Input Formats",
                    "Task Duration(us)",
                ]
            )
            writer.writerow(["mat", "8,16", "BF16", "ND", 30 if i else 12])
            writer.writerow(["mat", "8,16", "BF16", "ND", 1])
            writer.writerow(["mat", "4,16", "BF16", "ND", 5 if i else 90])
            writer.writerow(["mat", "5,16", "BF16" if i else "FP16", "ND", 42])
            writer.writerow(["x", "5,16", "BF16", "ND" if i else "NZ", 150])
        ranks[str(i)] = dict(
            sha256=digest(path),
            hotspots_us=[["mat", 145 if not i else 78], ["x", 150], [str(i), 50]],
            events=[dict(op="native", rows=n, count=1, median_us=3) for n in (3, 24)],
        )
    return dict(
        run=str(tmp_path / "test"),
        runtime=dict(enabled=False),
        ranks=ranks,
        physical=[1, 2],
        outputs=["a", "b"],
    )


def test_common_shape_and_scope(tmp_path):
    profile = trace(tmp_path)
    rule = dict(native=["native"], min_rows=16, max_rows=64)
    result = r11_plan.plan(profile, rule, **BUDGET)
    mat, native = result["plan"]
    assert mat["input"]["shapes"] == "8,16" and mat["rank_us"] == [13, 31]
    assert native["target"] == "native@24"
    assert set(result["review"]) == {"0", "1", "x", "native@3"}
    history = dict(profile_id=result["profile_id"], trials={"mat": dict(state="done", source="ok")})
    again = r11_plan.plan(profile, rule, history=history, **BUDGET)
    assert again["plan"] == [native] and again["skipped"][0]["reason"] == "done"
    with pytest.raises(ValueError, match="窗口"):
        r11_plan.plan(dict(profile, scenario="16k"), rule, history=history, **BUDGET)
    with pytest.raises(ValueError, match="窗口"):
        r11_plan.plan(dict(profile, outputs=["a", "c"]), rule, history=history, **BUDGET)
    path = next((tmp_path / "test-traces").glob("*.csv"))
    path.write_text("changed")
    with pytest.raises(ValueError, match="轨迹"):
        r11_plan.plan(profile, rule, **BUDGET)


@pytest.mark.parametrize("last", ["activation", "other", None])
def test_hint_requires_all_calls_and_both_ranks(tmp_path, last):
    profile = trace(tmp_path)
    for rank in range(2):
        path = tmp_path / "test-traces" / f"op_summary_{rank}.csv"
        with path.open("w") as stream:
            w = csv.writer(stream)
            w.writerow(
                [
                    "Op Name",
                    "Input Shapes",
                    "Input Data Types",
                    "Input Formats",
                    "Task Duration(us)",
                    "Stream ID",
                ]
            )
            for i in range(2):
                w.writerow(["mat", "8,16", "BF16", "ND", 9, "5"])
                w.writerow(["unrelated", "1", "BF16", "ND", 1, "6"])
                name = last if rank and i else "activation"
                if name:
                    w.writerow([name, "8,16", "BF16", "ND", 2, "5"])
        profile["ranks"][str(rank)]["sha256"] = digest(path)
    result = r11_plan.plan(profile, dict(native=["native"], min_rows=16, max_rows=64), **BUDGET)
    info = result["plan"][0]["input"]
    assert info["calls"] == [2, 2]
    assert info.get("next_on_stream") == ("activation" if last == "activation" else None)
