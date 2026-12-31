import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from examples.r11_gdn import rsi_gdn as mod
from rsi_lab.core.r11_screen import Events


def tensor(shape):
    return SimpleNamespace(
        shape=shape,
        device=SimpleNamespace(type="npu"),
        dtype="torch.bfloat16",
        stride=lambda dim: 1,
    )


@pytest.mark.parametrize("n", [3, 15, 16, 17, 24, 64, 65, 512])
def test_dispatch(n):
    x, a, b, log, bias = map(tensor, [(n, 4096), (n, 16), (n, 16), (16,), (16,)])
    args = x, a, b, log, bias
    assert mod.eligible(*args, None, False, 48) == (16 <= n <= 64)
    assert not mod.eligible(*args, None, True, 48)
    assert not mod.eligible(*args, object(), False, 48)
    assert not mod.eligible(*args, None, False, 0)
    a.stride = lambda dim: 2
    assert not mod.eligible(*args, None, False, 48)


def test_fallback(monkeypatch):
    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace())
    monkeypatch.setattr(mod, "_original", lambda *args, **kwargs: (args, kwargs))
    args = tensor((24, 4096)), None, None, None, None, object()
    assert mod._preprocess(*args, q_head_major=True) == (args, {"q_head_major": True})


def test_skip_mapped():
    config = json.loads(Path(mod.__file__).with_name("screen.json").read_text())
    events = Events(config)

    def op(name):
        return events.observe({"Op Name": name, "Stream ID": "1", "Output Shapes": "24,4096"}, 3)

    op(config["anchor"])
    op("preprocess_kernel")
    assert events.unknown == 0  # pending until the next op identifies the path
    op("preprocess_kernel")
    # First lacks the required successor, second lacks the convolution anchor.
    assert events.unknown == 2
    op("cumulative_kernel")
    assert events.unknown == 2
    op(config["anchor"])
    op(config["candidate"])
    assert op(config["successor"]) == (24, config["candidate"], 3)
    op(config["anchor"])
    op(config["candidate"])
    with pytest.raises(ValueError):
        op("cumulative_kernel")
