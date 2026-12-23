"""Read-only checks for automatic local advancement. No promotion, leases or measurement."""

import csv
import subprocess
from pathlib import Path
from types import ModuleType

import catalog
import node
import profile_reuse
from evidence import activation_receipts, check_measurement_arms
from tools.quick_graphs import check_resolved

from .baseline_evidence import OBSERVATIONS, inspect_originals
from .baseline_guard import check_selector

INVALID = (
    csv.Error,
    ValueError,
    KeyError,
    TypeError,
    OSError,
    subprocess.SubprocessError,
    AttributeError,
    IndexError,
)


class _MissingObservation(ValueError):
    """Missing step fields are enumerated per arm by the historical reader."""


def _observed(step):
    missing = [key for key in OBSERVATIONS if key not in step]
    if missing:
        raise _MissingObservation("缺少逐步实测 " + ", ".join(missing))
    rows, tokens, key = step["op_rows"], step["tokens"], step["graph_key"]
    if type(rows) is not int or type(tokens) is not int or not 0 < tokens <= rows:
        raise ValueError("缺少实测有效 token 或物理行数")
    if (
        not isinstance(key, str)
        or not key.strip()
        or key == "unknown"
        or step["runtime_mode"] != "FULL"
    ):
        raise ValueError("缺少实际 FULL 图键")
    if type(step.get("unknown")) is not int or step["unknown"] != 0:
        raise ValueError("存在未解释路径或缺少未知次数")
    return rows, tokens, key


def _layout(step, plan):
    layout = step["layout"]
    shape, stride = layout["shape"], layout["stride"]
    if (
        layout["dtype"] != plan["engine"]["dtype"]
        or not isinstance(shape, list)
        or not isinstance(stride, list)
        or not shape
        or len(shape) != len(stride)
        or shape[0] != step["op_rows"]
        or any(type(n) is not int or n < 1 for n in shape + stride)
    ):
        raise ValueError("缺少原始输入布局或实测行数不一致")
    return layout


def _scope(doc, graph, plan):
    """Accept only singleton FULL buckets. A shared graph needs additional coverage."""
    on, off = doc["B1"]["steps"], doc["B0"]["steps"]
    if plan["phase"] != "decode" or len(on) != plan["decode_steps"]:
        raise ValueError("自动推进仅支持固定 Decode 窗口，逐步原件不全")
    active = _observed(on[0])
    layout = _layout(on[0], plan)
    if any(_observed(step) != active or _layout(step, plan) != layout for step in on + off):
        raise ValueError("逐步图键或行数不一致，混合路径待复核")
    rows, tokens, key = active
    sizes = graph["cudagraph_capture_sizes"]
    if (
        sizes != sorted(set(sizes))
        or tokens != plan["batch"]
        or rows != tokens
        or rows != doc["summary"]["shape"][0]
        or rows not in sizes
        or (rows > 1 and rows - 1 not in sizes)
    ):
        raise ValueError("缺少共享图填充边界或实测形状不匹配")
    if layout["shape"] != doc["summary"]["shape"]:
        raise ValueError("实测布局与逐卡摘要不一致")
    boundary = _boundaries(doc, graph, rows, key, plan)
    return {
        "op_rows": rows,
        "tokens": tokens,
        "graph_key": key,
        "layout": layout,
        "expected_layers": [step["expected_layers"] for step in on],
        "fallback": boundary,
    }


def _fallback(step, layers):
    counts = [step[k] for k in ("expected_layers", "hits", "fallback", "B1_vs_B0")]
    if any(type(n) is not int for n in counts) or counts != [layers, 0, layers, 0]:
        raise ValueError("范围外回退次数或数值异常")


def _boundaries(doc, graph, rows, key, plan):
    boundaries = []
    active = doc["B1"]["steps"][0]["layout"]
    keys = {}
    buckets = {}
    for step in doc.get("boundaries", []):
        shape = _observed(step)
        _fallback(step, doc["B1"]["steps"][0]["expected_layers"])
        if shape[0] == rows or shape[2] == key:
            raise ValueError("范围外回退使用了相同图键或物理行")
        bucket = next((n for n in graph["cudagraph_capture_sizes"] if n >= shape[1]), None)
        if shape[0] != bucket:
            raise ValueError("边界图档位或预期层数不符")
        layout = _layout(step, plan)
        if layout["shape"][1:] != active["shape"][1:] or layout["stride"] != active["stride"]:
            raise ValueError("边界输入与启用范围的非行维度或布局不一致")
        if (
            keys.setdefault(bucket, shape[2]) != shape[2]
            or buckets.setdefault(shape[2], bucket) != bucket
        ):
            raise ValueError("边界图键与物理档位不一致")
        boundaries.append((*shape, layout))
    if not {n for n in (rows - 1, rows + 1) if n > 0} <= {b[1] for b in boundaries}:
        raise ValueError("缺少相邻输入的逐卡回退与数值证据")
    return boundaries


def _guard(lab, sub, sha):
    bindings = []
    author = (sub.get("contributors") or {}).get("code_implementation") or sub["author"]
    for review in lab.hub.list_reviews(sub["submission_id"]):
        lab.hub.validate_review_record(review, sub)
        if (
            review["verdict"] == "request_changes"
            or review["guard_check"] != "pass"
            or review["correctness_risk"] != "low"
            or review["task_id"] != sub["task_id"]
        ):
            raise ValueError("守卫评审仍有风险或修改请求")
        independent = any(review["reviewer"][k] != author[k] for k in ("node_id", "agent_id"))
        if (
            review["independent"] is True
            and independent
            and review["verdict"] == "approve"
            and review["correctness_risk"] == "low"
            and "guard_sha256=" + sha in review["findings"]
        ):
            bindings.append(review["review_binding_sha256"])
    if not bindings:
        raise ValueError("需独立审核实际守卫、图和回退并绑定 guard_sha256=" + sha)
    return bindings


def _matching_scope(docs, graph, plan):
    left, right = [_scope(doc, graph, plan) for doc in docs]
    if left != right or docs[0]["summary"]["shape"] != docs[1]["summary"]["shape"]:
        raise ValueError("两卡实测范围不一致")
    return left


def _activation(lab, run, plan, records, files):
    scopes = {}
    for file in files or [run / "attribution.json"]:
        flag = lab.read(file)["flag"] if files else next(iter(records))
        docs = activation_receipts(run, records[flag], file.parent)
        graph = lab.read(run / "R0.graph.json")
        check_resolved(plan["engine"], graph)
        left = _matching_scope(docs, graph, plan)
        sub, _ = lab.hub.load_submission(docs[0]["submission_id"])
        scopes[flag] = dict(left, reviews=_guard(lab, sub, lab.digest(file)))
        if not files:
            scopes[flag]["selector_sha256"] = check_selector(lab, sub, plan, left["layout"])
    return scopes


def _compatibility(lab, run, plan, row):
    current = lab.current_execution(plan)
    current.update(devices=row["devices"], baseline=catalog.switches())
    row["differences"] = profile_reuse.execution_differences(plan, current)
    row["same_execution"] = profile_reuse.same_execution(plan, current)
    if not row["same_execution"]:
        row["blockers"].append("复验环境变化 " + ", ".join(row["differences"]))
    row["execution_sha256"] = lab.hub.canonical_sha256(current)
    manifest = lab.read(run / "manifest.json")
    missing = [
        f"{label}.graph.json"
        for label in plan["order"]
        if f"{label}.graph.json" not in manifest or not (run / f"{label}.graph.json").is_file()
    ]
    if missing:
        row["blockers"].append("缺少逐臂实测图 " + ", ".join(missing))
    first = lab.read(run / "R0.command.json")
    if first["cmd"][1] != str(lab.ROOT / "launch.sh"):
        row["blockers"].append(
            "R0 的 launch.sh 路径与当前检出不同，请在原始可信检出复核，勿改写旧记录"
        )
    if first["cmd"][2] != str(run):
        row["blockers"].append("R0 原件目录与实测启动路径不一致")
    check_measurement_arms(run, plan, lab.read(run / "arms.json"), manifest)
    row["measurement_arms"] = "verified"


def _graph_gaps(lab, run, plan, report, gaps, docs):
    shape = report["ranks"]["0"]["shape"]
    try:
        manifest = lab.read(run / "manifest.json")
        if "R0.graph.json" not in manifest:
            raise ValueError("原始清单未绑定 R0.graph.json")
        lab.validate_files(run, {"R0.graph.json": manifest["R0.graph.json"]})
        graph = lab.read(run / "R0.graph.json")
        check_resolved(plan["engine"], graph)
        sizes = graph["cudagraph_capture_sizes"]
        rows = shape[0]
        if rows in sizes and rows > 1 and rows - 1 not in sizes:
            start = max((n for n in sizes if n < rows), default=0) + 1
            gaps.append(
                f"R0 图档 {rows} 可由 {start}..{rows} 个有效 token 共用，不能从摘要推断图键"
            )
    except INVALID as exc:
        gaps.append(f"缺少可核验的 R0 实测图 {exc}")
        return
    if docs and plan["phase"] == "decode":
        try:
            _matching_scope(docs, graph, plan)
        except _MissingObservation:
            return
        except INVALID as exc:
            gaps.append(str(exc))


def _diagnose(lab, row, run, plan, sub, ticket):
    """Report independent failures without populating the scope used for approval."""
    try:
        report, gaps, docs = inspect_originals(lab, run, plan, sub, ticket)
    except INVALID as exc:
        row["blockers"].append(f"历史原件未通过复核 {exc}")
        return
    row["originals"] = report
    row["scope_gaps"] = gaps
    if plan["phase"] != "decode":
        gaps.append(f"当前只支持固定 Decode，原件为 {plan['phase']}")
    _graph_gaps(lab, run, plan, report, gaps, docs)
    try:
        layout = None
        if docs and "layout" in docs[0]["B1"]["steps"][0]:
            layout = _layout(docs[0]["B1"]["steps"][0], plan)
        check_selector(lab, sub, plan, layout)
    except INVALID as exc:
        if str(exc) not in row["blockers"]:
            gaps.append(f"源码守卫未通过 {exc}")
    try:
        _guard(lab, sub, lab.digest(run / "attribution.json"))
    except INVALID as exc:
        gaps.append(str(exc))
    row["blockers"].extend(gap for gap in gaps if gap not in row["blockers"])


def _originals(lab, row, ids, files, *, submission=None, ticket=None):
    run = lab.RUNS / node.sanitize_id(row["run"], "run")
    if run.is_symlink():
        raise ValueError("原件目录是符号链接")
    names = ["manifest.json", "plan.json", "arms.json"]
    if len(ids) == 1:
        names.append("attribution.json")
    missing = [name for name in names if not (run / name).is_file()]
    if missing:
        raise ValueError("请查同轮授权归档，缺少原件 " + ", ".join(missing))
    plan = lab.read(run / "plan.json")
    row.update(
        workload=lab.hub.canonical_workload(plan), manifest_sha256=lab.digest(run / "manifest.json")
    )
    if plan.get("mode") != "live" or plan.get("devices") != row["devices"]:
        raise ValueError("原件不是指定卡组的正式实测")
    if len(ids) == 1 and plan.get("verification_of") != ids[0]:
        raise ValueError("需要原独立复验，不能使用组合或开发测量")
    try:
        _compatibility(lab, run, plan, row)
    except INVALID as exc:
        row["blockers"].append(f"运行环境或逐臂证据未核验 {exc}")
    try:
        records = lab.checked_originals(run, ids, files)
        row["scope"] = _activation(lab, run, plan, records, files)
        row["attribution_sha256"] = lab.hub.canonical_sha256(records)
    except INVALID as exc:
        if submission is None:
            raise
        row["blockers"].append(str(exc))
        _diagnose(lab, row, run, plan, submission, ticket)


def _history(record):
    keys = (
        "run_id",
        "independent",
        "workload",
        "verdict",
        "attribution_verdict",
        "manifest_sha256",
        "attribution_sha256",
        "gains",
        "noise",
        "block_gains",
    )
    return {k: record.get(k) for k in keys}


def _cost(lab, row):
    result = {"timing_starts": 0, "l4_starts": 0, "card_minutes": 0}
    if row.get("protected_by"):
        return dict(result, next="保留已启用的守卫，单独复核同文件的交互，不自动覆盖")
    if row["reusable"]:
        return dict(result, next="直接复用同轮计时与逐卡归因，不补测")
    if "manifest_sha256" not in row:
        return dict(result, next="先查同轮原件、提交绑定、独立票与反例，缺证保留原版本")
    result["next"] = "复核同轮逐臂实测图、逐卡原件和已审核的守卫与回退，禁止补写原轮次"
    if row.get("differences"):
        result["next"] = "先核对节点、原路径和执行环境。真实漂移需重新评估证据资格，禁止直接复用"
        if row["promoted"] and row["patch_only"]:
            result["if_combination_required"] = {
                "timing_starts": len(lab.schedule(row["workload"]["blocks"])),
                "l4_starts": 2,
                "card_minutes": None,
                "reason": "另行冻结同父版本组合及双卡归因预算。无同环境上界，不授权启动或补正式票",
            }
    return result


def _candidate(lab, sid, devices, requested):
    row = {"id": sid, "devices": devices, "blockers": [], "reusable": False}
    try:
        sub, _ = lab.hub.load_submission(sid)
        item = catalog.promotions().get(sid, {})
        row.update(
            flag=sub["flag"],
            patch_sha256=sub["patch_sha256"],
            target=sub["target"],
            parent=sub["base_commit"],
            host=sub["host_commit"],
            promoted=bool(item),
            patch_only=item.get("patch_only"),
            binding_sha256=sub.get("binding_sha256"),
            history=[_history(v) for v in lab.hub.list_verifications(sid)],
        )
        _, task, passing, _ = lab.hub.promotion_evidence(sid, lab.hub.HUB, runs_dir=lab.RUNS)
        lab.hub.check_baseline(task)
        if sub["change"]["numerical_passed"] is not True:
            raise ValueError("数值结果未通过")
        eligible = [v for v in passing if v["independent"] is True and v["devices"] == devices]
        if requested is not None:
            eligible = [v for v in eligible if v["run_id"] == requested]
        if not eligible:
            raise ValueError("缺少指定卡组和编号的独立正式原件")
        ticket = max(eligible, key=lambda v: (v["verified_at"], v["verify_id"]))
        row["run"] = ticket["run_id"]
        _originals(lab, row, [sid], [], submission=sub, ticket=ticket)
        enabled = catalog.read("baseline")["enabled"]
        row["protected_by"] = [
            item["id"]
            for item in catalog.inventory()
            if item["id"] in enabled and Path(item["target"]) == Path(row["target"])
        ]
        if row["protected_by"]:
            raise ValueError(f"候选会覆盖已启用项 {row['protected_by']} 的守卫文件 {row['target']}")
        row["reusable"] = not row["blockers"]
    except INVALID as exc:
        row["blockers"].append(f"{exc}")
    row["minimum_evidence"] = _cost(lab, row)
    return row


def _combine(lab, request, report):
    ids = request["ids"]
    _, _, workload = lab._combination(ids, lab.hub.HUB, local_only=False)
    if not request["run"] or len(request["evidence"]) != len(ids):
        report["additional_evidence"] = {
            "reason": "同一父版本和场景的组合计时及逐开关双卡归因，须另行审批",
            "timing_starts": len(lab.schedule(workload["blocks"])),
            "l4_starts": 2,
            "card_minutes": None,
        }
        raise ValueError("需已有组合实测 --run 和每个开关的 --evidence，不自动补测")
    combo = {"run": request["run"], "devices": request["devices"], "blockers": []}
    report["combination"] = combo
    paths = evidence_paths(lab, request)
    _originals(lab, combo, ids, paths)
    for row in report["candidates"]:
        if not row["reusable"]:
            continue
        flag = row["flag"]
        single = row["scope"][flag]
        paired = combo["scope"][flag]
        if any(single[key] != value for key, value in paired.items() if key != "reviews"):
            raise ValueError("组合和已核验的单项守卫范围不一致")
    report["blockers"].extend(combo["blockers"])
    return combo


def evidence_paths(lab: ModuleType, request: dict) -> list[Path]:
    """Resolve requested combination receipts inside the original run or raise ValueError."""
    if not request["evidence"]:
        return []
    run = lab.RUNS / node.sanitize_id(request["run"], "run")
    paths = [run / node.sanitize_id(name, "evidence") for name in request["evidence"]]
    if any(p.is_symlink() or p.suffix != ".json" for p in paths):
        raise ValueError("仅支持组合原目录内的 JSON 归因")
    return paths


def proposals(lab: ModuleType, request: dict) -> dict:
    """Report local compatibility, activation and costs. Missing evidence never starts a run."""
    ids = request["ids"]
    run = request["run"] if len(ids) == 1 else None
    rows = [_candidate(lab, sid, request["devices"], run) for sid in ids]
    blockers = [f"{r['id']} {error}" for r in rows for error in r["blockers"]]
    report = {"candidates": rows, "blockers": blockers, "reuse_run": None}
    try:
        flags = [r["flag"] for r in rows]
        before, after = catalog.switches(), catalog.switches(flags, True)
        report["switch_changes"] = {
            k: {"before": before[group].get(k), "after": value}
            for group, settings in after.items()
            for k, value in settings.items()
            if before[group].get(k) != value
        }
        if set(report["switch_changes"]) != set(flags):
            raise ValueError("开关已启用或别名冲突")
        source = rows[0] if len(ids) == 1 else _combine(lab, request, report)
        if not blockers:
            report.update(
                reuse_run=source["run"],
                workload=source["workload"],
                manifest_sha256=source["manifest_sha256"],
                attribution_sha256=source["attribution_sha256"],
                switches_sha256=lab.hub.canonical_sha256(after),
            )
    except INVALID as exc:
        blockers.append(str(exc))
    return report
