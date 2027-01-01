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
        assert x["pipes"]["aiv_vec"] == dict(positive=1, positive_median_us=2)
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
