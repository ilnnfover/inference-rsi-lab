from rsi_lab.core.r11_screen import Events


def test_anchor_alone_cannot_prove_a_broadcast():
    events = Events(
        dict(
            native=["mul"],
            anchor="sigmoid",
            candidate="fused",
            native_input_shape="{n},1;{n},2048",
            shape="{n},1",
            min_rows=2,
            max_rows=8192,
        )
    )
    for shape in ("24,1;24,4096", "24,1;12,2048", "24,1;24,2048"):
        anchor = {"Op Name": "sigmoid", "Stream ID": "1", "Output Shapes": "24,1"}
        assert events.observe(anchor, 1) is None
        row = {"Op Name": "mul", "Stream ID": "1", "Input Shapes": shape}
        assert events.observe(row, 2) == ((24, "mul", 2) if shape == "24,1;24,2048" else None)
    assert events.unknown == 2


def test_native_shape_rule_requires_row_placeholder(tmp_path):
    import json
    from zipfile import ZipFile

    import pytest

    from rsi_lab.core.r11_screen import rule_for

    wheel = tmp_path / "example.whl"
    (tmp_path / "r11.json").write_text(json.dumps({"wheel": str(wheel)}))
    rule = dict(
        mod_id="example",
        native=["mul"],
        candidate="fused",
        shape="{n},1",
        min_rows=1,
        max_rows=32,
        native_input_shape="24,1;24,2048",
    )
    with ZipFile(wheel, "w") as archive:
        archive.writestr("example/screen.json", json.dumps(rule))
    with pytest.raises(ValueError, match="预筛规则"):
        rule_for(tmp_path, {"mod": {"id": "example"}})
