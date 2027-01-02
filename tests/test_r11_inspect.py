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


def test_similar_rows_are_paired_and_target_specific(tmp_path):
    def save(name, mod, rows, key="matched", paired=True):
        event = dict(rows=rows, op="kernel", saved_us=-1)
        data = {"mod": mod, key: {"0": [event], "1": [event] if paired else []}}
        if name == "bundle":
            data = {"scenario": "16k", "screen": data}
        (tmp_path / name).mkdir()
        (tmp_path / name / "screen.json").write_text(json.dumps(data))

    save("off", "gate", 24, paired=False)
    save("other", "gdn", 24)
    save("bundle", "gate", 23, "fallback")
    save("small", "gate", 3)
    (tmp_path / "result.json").write_text("{gate")
    found = inspect.search(tmp_path, "gate", False, rows=24)
    assert [p["rows"] for p in found["similar"]] == [23, 3]
    assert found["similar"][0]["scenario"] == "16k"
    assert found["similar"][0]["kind"] == "fallback"
    assert found["similar"][0]["saved_us_by_rank"] == [-1, -1]
    assert "tools/tp2/tp2_slices.py" in found["tools"]


def test_gmm_finds_moe_catalog_and_tools(tmp_path):
    (tmp_path / ".r11-catalog.json").write_text(
        json.dumps({"items": [{"text": "MoE", "id": "#132"}]})
    )
    result = inspect.search(tmp_path, "gmm", False)
    assert result["matches"] == [{"id": "#132"}]
    assert "tools/tp2/tp2_cpu.py" in result["tools"]


def test_empty_search_rejected_before_refresh(tmp_path, monkeypatch):
    monkeypatch.setattr(inspect, "fetch", lambda: pytest.fail("unexpected refresh"))
    with pytest.raises(ValueError, match="关键词"):
        inspect.search(tmp_path, "  ", True)


def test_private_candidates_are_offline_leads(tmp_path, monkeypatch):
    monkeypatch.setattr(inspect, "get", lambda _: pytest.fail("unexpected network access"))
    for term, slug in (
        ("gate", "moe-decode-acceleration"),
        ("solve_tril", "gdn-prefill-acceleration"),
    ):
        result = inspect.search(tmp_path, term, False)
        assert not result["matches"]
        assert any(item["url"].endswith("/mods/" + slug) for item in result["rsi_ops"])
    assert not inspect.search(tmp_path, "unrelated", False)["rsi_ops"]


def test_handoff_distinguishes_tested_released_and_unknown_wheels():
    from rsi_lab.delivery.ops import catalog, destination

    release = catalog()["releases"][0]
    assert release["tag"] == "v0.2.0-rc.1"
    for item in release["modules"]:
        for kind in ("tested", "release"):
            mod = dict(id=item["id"], version=item["version"], wheel_sha256=item[kind + "_sha256"])
            (ref,) = destination(mod)["references"]
            assert ref["wheel_matches"] == [kind]
            assert ref["commit"] == release["commit"]
            for key in mod:
                assert not destination({**mod, key: "unknown"})["references"]
            (other,) = [m for m in release["modules"] if m["id"] != mod["id"]]
            assert not destination({**mod, "wheel_sha256": other[kind + "_sha256"]})["references"]


def test_optional_catalog_does_not_block_official_search_or_handoff(tmp_path, monkeypatch):
    from rsi_lab.delivery import ops

    data = ops.catalog()
    item = data["releases"][0]["modules"][0]
    mod = dict(id=item["id"], version=item["version"], wheel_sha256=item.pop("tested_sha256"))
    monkeypatch.setattr(ops, "ROOT", tmp_path)
    path = tmp_path / "registry/rsi-ops.json"
    path.parent.mkdir()
    (tmp_path / ".r11-catalog.json").write_text(
        json.dumps({"items": [{"text": "gdn", "id": "host"}]})
    )
    for content in (None, "{", "{}", json.dumps(data)):
        if content is not None:
            path.write_text(content)
        result = inspect.search(tmp_path, "gdn", False)
        assert result["matches"] == [{"id": "host"}]
        assert result["warnings"] and not result["rsi_ops"]
        assert not ops.destination(mod)["references"]
        assert ops.destination(mod)["warning"]
        assert ops.destination(None) == {"repository": ops.REPOSITORY, "references": []}
