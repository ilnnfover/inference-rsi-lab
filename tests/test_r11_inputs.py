import json
from types import SimpleNamespace

import pytest

from rsi_lab.core import r11_window
from tools.operator_lab import r11_gdn


def test_probe_files(tmp_path):
    for rank in (0, 1):
        (tmp_path / f"rank{rank}-24.safetensors").write_bytes(bytes([rank]))
    with pytest.raises(ValueError):
        r11_gdn.files(tmp_path)
    for rank in (0, 1):
        (tmp_path / f"rank{rank}-3.safetensors").touch()
    first = r11_gdn.files(tmp_path)
    (tmp_path / "rank0-24.safetensors").write_bytes(b"")
    assert r11_gdn.files(tmp_path) != first
    (tmp_path / "rank1-3.safetensors").unlink()
    with pytest.raises(ValueError):
        r11_gdn.files(tmp_path)
    (tmp_path / "rank1-3.safetensors").symlink_to(tmp_path / "rank0-3.safetensors")
    with pytest.raises(ValueError):
        r11_gdn.files(tmp_path)


def test_capture_only_on_second_batch(monkeypatch, tmp_path):
    armed = tmp_path / "armed"
    calls = []

    def post(request, timeout):
        calls.append((request.full_url, armed.exists()))
        assert "/v1/completions" in request.full_url
        raise OSError("stop")

    from io import BytesIO

    def client(request, timeout):
        if calls:
            return post(request, timeout)
        calls.append((request.full_url, armed.exists()))
        return BytesIO(b"{}")

    monkeypatch.setattr(r11_window, "build_opener", lambda *args: SimpleNamespace(open=client))
    monkeypatch.setattr(r11_window, "output", lambda *args, **kwargs: "ok")
    with pytest.raises(OSError, match="stop"):
        r11_window.run(8000, inputs=tmp_path)
    assert [flag for _, flag in calls] == [False, True]
    assert not armed.exists()


def test_preview_and_binding(tmp_path, monkeypatch):
    args = SimpleNamespace(root=tmp_path / "r", workspace="probe", action="capture", execute=False)
    source = dict(
        mod=dict(id=r11_gdn.PROBE, flag="probe", plugin="inputs"), enabled=True, plan_sha256="a"
    )
    candidate = dict(source, mod=dict(id=r11_gdn.GDN, flag="gdn", plugin="candidate"))
    monkeypatch.setattr(r11_gdn.node, "workspace_engine", lambda *args: tmp_path / "engine")
    monkeypatch.setattr(
        r11_gdn.r11,
        "identity",
        lambda root, **kw: source if root == args.root or args.action == "capture" else candidate,
    )
    assert r11_gdn.run(args)["preview"] and not args.root.exists()
    args.root.mkdir()
    with pytest.raises(ValueError):
        r11_gdn.run(args)
    args.action = "replay"
    for rank in (0, 1):
        for rows in (24, 3):
            (args.root / f"rank{rank}-{rows}.safetensors").write_bytes(b"data")
    record = dict(
        files=r11_gdn.files(args.root),
        runtime=source,
        outputs=["a" * 64, "b" * 64, "c" * 64],
        port="8000",
        requests=r11_window.input_batches(),
        scenario="short",
    )
    (args.root / "inputs.json").write_text(json.dumps(record))
    for folder, mod in [(tmp_path, candidate["mod"]), (args.root, source["mod"])]:
        env = {
            "VLLM_PLUGINS": "ascend," + mod["plugin"],
            mod["flag"]: "1",
            "ASCEND_RT_VISIBLE_DEVICES": "0,1",
        }
        if folder == args.root:
            env["VLLMHUST_ENGINE_LOCKS"] = "temporary"
        (folder / "runtime-environment.json").write_text(json.dumps(env))
    assert r11_gdn.run(args)["preview"]
    (args.root / "rank1-24.safetensors").write_bytes(b"changed")
    with pytest.raises(ValueError, match="摘要"):
        r11_gdn.run(args)


def test_input_batches_only():
    batches = r11_window.input_batches()
    assert batches[:2] == r11_window.requests("short")
    assert len(batches[2]["prompt"]) == 1
    assert batches[2]["max_tokens"] == 2
    assert batches[2]["prompt"][0] not in batches[1]["prompt"]


def test_probe_single_short_output():
    result = dict(
        choices=[dict(index=0, text="x")],
        model="hust-35b",
        usage=dict(prompt_tokens=512, completion_tokens=2),
    )
    assert r11_window.output(result, count=1, tokens=2)
    with pytest.raises(ValueError):
        r11_window.output(result, count=1)
