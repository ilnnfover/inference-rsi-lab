"""Compare diagnostic TP2 graph replays. Observations never grant baseline approval."""

import json
from collections import Counter, defaultdict


def same_json(a, b):
    return json.dumps(a, sort_keys=True, allow_nan=False) == json.dumps(
        b, sort_keys=True, allow_nan=False
    )


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def _rows(record, valid, sizes):
    selected = record.get("selection")
    descriptor = record.get("graph")
    _require(
        isinstance(selected, dict) and isinstance(descriptor, dict), "缺少 FULL 调度或图描述符"
    )
    dispatched = selected.get("dispatch_tokens")
    _require(
        type(dispatched) is int and dispatched in {valid, valid + valid % 2},
        "TP2 填充前后的 token 数不相符",
    )
    rows = next((size for size in sizes if size >= dispatched), None)
    expected = dict(
        num_tokens=rows, num_reqs=rows, uniform=True, has_lora=False, num_active_loras=0
    )
    _require(
        rows
        and selected.get("runtime_mode") == "FULL"
        and same_json(selected.get("descriptor"), expected)
        and same_json(descriptor, expected),
        "图重放与分发选择不一致",
    )
    return rows


def _tensor(item, rows, width, dtype):
    return same_json(item, dict(shape=[rows, width], stride=[width, 1], dtype=dtype))


def _moe(record, rows):
    data = record.get("moe") or {}
    layout = data.get("layout") or {}
    _require(
        data.get("consistent") is True and same_json(data.get("calls"), 40), "MoE 层数或布局不一致"
    )
    _require(
        _tensor(layout.get("x"), rows, 2048, "bfloat16")
        and _tensor(layout.get("ids"), rows, 8, "int32"),
        "MoE 输入形状或步长不符",
    )
    kind = layout.get("kind")
    groups = layout.get("groups")
    _require(type(kind) is int and kind in (1, 2), "MoE 路由类型缺失")
    if kind == 2:
        _require(rows == 1 and _tensor(groups, 256, 2, "int64"), "稀疏分组只能用于物理单行")
    else:
        _require(
            same_json(groups, dict(shape=[256], stride=[1], dtype="int64")), "原始专家计数格式错误"
        )
    return kind


def _gdn(record, rows):
    data = record.get("gdn") or {}
    _require(
        same_json(record.get("calls"), 30) and same_json(data.get("op_rows"), rows),
        "GDN 层数或行数不一致",
    )
    _require(data.get("uniform") is True and data.get("runtime_mode") == "FULL", "GDN 图模式错误")
    for name, width in (("mixed_qkv_non_spec", 4096), ("a", 16), ("b", 16)):
        _require(_tensor(data.get(name), rows, width, "bfloat16"), "GDN 布局错误")
    branch = data.get("branch")
    _require(branch == "unfused" or branch == "fused" and rows <= 128, "超出 GDN 适用范围")
    return branch


def _bucket(sizes, rows):
    lower = max((n for n in sizes if n < rows), default=0)
    return dict(missing=list(range(lower + 1, rows + 1)), fused=0, fallback=0)


def _step(off, on, sizes, anchor, routes):
    valid = anchor["tokens"]
    _require(
        type(valid) is int and valid > 0 and same_json(valid, anchor["batch"]),
        "单步有效 token 与请求数不符",
    )
    _require(
        anchor["phase"] in {"prefill", "decode", "mixed"} and same_json(anchor["spec_tokens"], 0),
        "调度阶段或推测输入未知",
    )
    rows = _rows(on, valid, sizes)
    _require(_rows(off, valid, sizes) == rows, "两臂图不同")
    _require(_gdn(off, rows) == "unfused" and _moe(off, rows) == 1, "对照臂已命中")
    branch, kind = _gdn(on, rows), _moe(on, rows)
    _require(routes.setdefault(rows, (branch, kind)) == (branch, kind), "同一图的执行路径冲突")
    return rows, branch, kind


def _paired(a, b):
    case, anchor, off = a
    other, trial, on = b
    _require(
        case == other and same_json(anchor, trial) and off["mode"] == on["mode"], "两臂调度不一致"
    )
    _require(same_json(off["selection"], on["selection"]), "两臂分发选择不一致")
    return anchor, off, on


def _record(replays, rows, phase, branch, kind):
    item = replays.setdefault(
        str(rows), dict(phases=Counter(), gdn=branch, moe="sparse" if kind == 2 else "native")
    )
    item["phases"][phase] += 1


def compare_steps(reference: list, candidate: list, sizes: list[int]) -> dict:
    """Report per-rank coverage after TP2 validation. Reject inconsistent step pairs."""
    _require(
        sizes and sizes == sorted(set(sizes)) and all(type(n) is int and n > 0 for n in sizes),
        "无效图档位",
    )
    _require(reference and candidate, "无观察记录")
    routes, replays, buckets = {}, {}, {}
    moe = defaultdict(lambda: dict(sparse=0, native=0))
    missing = set(range(1, 130))
    outside = 0
    skipped = Counter()
    modes = Counter()
    padding = set()
    for a, b in zip(reference, candidate, strict=True):
        anchor, off, on = _paired(a, b)
        phase, valid = anchor["phase"], anchor["tokens"]
        if on["mode"] != "replay":
            skipped[phase] += 1
            modes[on["selection"]["runtime_mode"]] += 1
            continue
        rows, branch, kind = _step(off, on, sizes, anchor, routes)
        if valid % 2:
            padding.add(on["selection"]["dispatch_tokens"] - valid)
        _record(replays, rows, phase, branch, kind)
        moe[phase]["sparse" if kind == 2 else "native"] += 1
        if phase != "decode":
            outside += int(branch == "fused")
            continue
        missing.discard(valid)
        item = buckets.setdefault(str(rows), _bucket(sizes, rows))
        if valid in item["missing"]:
            item["missing"].remove(valid)
        item["fused" if branch == "fused" else "fallback"] += 1
    _require(len(padding) <= 1, "相同配置出现多种序列并行填充规则")
    return dict(
        approval_sha256=None,
        decode_buckets=buckets,
        missing_decode_tokens=sorted(missing),
        replays=replays,
        moe=dict(moe),
        gdn_outside_decode=outside,
        excluded_non_replay=dict(skipped),
        excluded_modes=dict(modes),
    )
