import pytest

from rsi_lab.core.r11_screen import Events


def row(op, t, stream="1"):
    return {
        "Op Name": op,
        "Input Shapes": "8,64",
        "Stream ID": stream,
        "Task Start Time(us)": t,
        "Task Duration(us)": 2,
    }


def test_chain():
    rule = dict(native=["a", "b"], candidate="fused", shape="{n},64", min_rows=1, max_rows=8)
    events = Events(rule)
    assert events.observe(row("a", 0), 2) is None
    assert events.observe(row("b", 3), 2) == (8, "a + b", 5)
    assert events.observe(row("fused", 6), 2) == (8, "fused", 2)
    for t, stream in [(1, "1"), (3, "2")]:
        events.observe(row("a", 0), 2)
        with pytest.raises(ValueError):
            events.observe(row("b", t, stream), 2)
    with pytest.raises(ValueError, match="越界"):
        events.observe(dict(row("fused", 6), **{"Input Shapes": "9,64"}), 2)
