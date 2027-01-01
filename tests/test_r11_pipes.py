import csv
import json

import pytest

from tools.probes import r11_pipes as pipes


@pytest.fixture
def window(tmp_path):
    run = tmp_path / "run"
    run.mkdir()
    traces = {}
    for rank in ("0", "1"):
        root = tmp_path / "run-traces" / f"t_rank{rank}_123_pt" / "PROF"
        (root / "host").mkdir(parents=True)
        (root / "host/info.json").write_text('{"pid":123}')
        (root / f"device_{rank}").mkdir()
        path = root / "output/op_summary.csv"
        path.parent.mkdir()
        with path.open("w", newline="") as f:
            w = csv.writer(f)
            w.writerow(
                "Device_id|Task ID|Stream ID|Task Start Time(us)|Task Duration(us)|OP Type|Op Name|Input Shapes|Input Formats|Input Data Types|aiv_vec_time(us)".split(
                    "|"
                )
            )
            for i, t in enumerate(["N/A", "0", "2"]):
                w.writerow([rank, i, 1, i, 4 + i, "Mul", "kernel", "24,4", "ND", "BF16", t])
        traces[rank] = pipes.digest(path)
    (run / "window.json").write_text(json.dumps(dict(traces=traces)))
    return run


def test_counts(window):
    a = pipes.analyze(window, ["Mul"])
    assert not a["checked_by_cannbot"]
    for rows in a["ranks"].values():
        (x,) = rows
        assert x["count"] == 3 and x["median_us"] == 5
        assert x["pipes"]["aiv_vec"] == dict(
            column_present=True, missing=1, positive=1, positive_median_us=2
        )
        assert x["pipes"]["aic_mac"]["positive_median_us"] is None


def test_reject(window, tmp_path):
    with pytest.raises(ValueError, match="缺少"):
        pipes.analyze(window, ["Other"])
    with pytest.raises(ValueError, match="非法"):
        pipes.counters([{"aic_mac_time(us)": "nan"}])
    fake = tmp_path / "fake.py"
    fake.write_text("""print('{"status":"partial"}')""")
    with pytest.raises(ValueError, match="不完整"):
        pipes.analyze(window, ["Mul"], fake)
    path = next((tmp_path / "run-traces").rglob("op_summary.csv"))
    path.write_text("changed")
    with pytest.raises(ValueError, match="摘要"):
        pipes.analyze(window, ["Mul"])
    path.unlink()
    with pytest.raises(ValueError, match="双卡"):
        pipes.analyze(window, ["Mul"])


def test_cross_group_duplicate(window, tmp_path):
    path = next((tmp_path / "run-traces").glob("*rank0*/PROF/output/op_summary.csv"))
    with path.open("a") as f:
        csv.writer(f).writerow([0, 0, 1, 0, 4, "Mul", "kernel", "48,4", "ND", "BF16", "0"])
    record = window / "window.json"
    data = json.loads(record.read_text())
    data["traces"]["0"] = pipes.digest(path)
    record.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="重复"):
        pipes.analyze(window, ["Mul"])


def test_counter_coverage():
    c = pipes.counters([{"aic_mac_time(us)": "0", "aiv_vec_time(us)": "NA"}])
    assert c["aic_mac"]["missing"] == 0 and c["aic_mac"]["positive"] == 0
    assert c["aiv_vec"]["missing"] == 1 and c["aiv_vec"]["column_present"]
    assert not c["aic_mte2"]["column_present"]
    for value in ("-1", "inf"):
        with pytest.raises(ValueError, match="非法"):
            pipes.counters([{"aic_mac_time(us)": value}])


def test_prof_contract(tmp_path):
    fake = tmp_path / "prof.py"
    launch = dict(stream=2, task=1, device=0, pid=42, name="mul", start_us=0.1, duration_us=1.2)
    report = dict(
        status="ok",
        provider="msprof",
        issues=[],
        truncated=False,
        total=1,
        matched=1,
        launches=[launch],
    )

    def check(data):
        fake.write_text(f"print({json.dumps(data)!r})")
        pipes.crosscheck(
            fake, tmp_path / "a.csv", "mul", "0", 42, [(2, 1, pipes.Decimal("0.1"), 1.2)]
        )

    check(report)
    for k, v in dict(truncated=True, issues=["bad"], total=2, matched=0).items():
        with pytest.raises(ValueError):
            check(dict(report, **{k: v}))
    for k, v in dict(device=1, pid=1, name="x", start_us=0.11, duration_us=2).items():
        with pytest.raises(ValueError):
            check(dict(report, launches=[dict(launch, **{k: v})]))
