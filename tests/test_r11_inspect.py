import base64
import json

import pytest

from rsi_lab.core import r11
from rsi_lab.lab import r11_inspect as inspect


def test_resources():
    seen = {}

    def add(mode, scope="local"):
        r11.claim_resources(seen, [dict(resource="layer", scope=scope, mode=mode)])

    add("shared")
    add("shared")
    add("exclusive", "worker")
    with pytest.raises(ValueError):
        add("exclusive")
    with pytest.raises(ValueError):
        add("shared", "worker")


def test_search(tmp_path, monkeypatch):
    def get(path):
        if path == "commits/main":
            return dict(sha="123")
        if path.startswith("pulls"):
            return [dict(number=1, title="MoE", body="GDN", html_url="link")]
        data = dict(entries=[dict(id="moe-topk")])
        if "active-stack" in path:
            assert path.endswith(r11.RELEASE)
            data = dict(release=r11.RELEASE, enabled_mods=[dict(id="betterscale")])
        return dict(content=base64.b64encode(json.dumps(data).encode()))

    monkeypatch.setattr(inspect, "get", get)
    assert inspect.search(tmp_path, "gdn", False)["warnings"]
    (tmp_path / "REPORT.md").write_text("propagate aggregate")
    assert not inspect.search(tmp_path, "gate", False)["history"]
    (tmp_path / "screen.json").write_text("gated_delta")
    result = inspect.search(tmp_path, "gdn", True)
    assert [r["kind"] for r in result["matches"]] == ["default", "open_pr"]
    assert result["history"] == ["screen.json"]
    monkeypatch.setattr(inspect, "get", lambda _: pytest.fail("offline network"))
    assert inspect.search(tmp_path, "gdn", False) == result

    def fail(_):
        raise OSError("offline")

    monkeypatch.setattr(inspect, "get", fail)
    retry = inspect.search(tmp_path, "moe", True)
    assert retry["warnings"] and retry["matches"][0]["kind"] == "registered"
