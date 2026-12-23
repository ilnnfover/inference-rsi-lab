"""Read a complete pair of local TP2 diagnostic sweeps. No measurement or state writes."""

import json
import re
from collections import Counter
from types import ModuleType

import catalog
import node
from evidence import validate_files
from tools.quick_graphs import check_resolved

from .baseline_coverage import compare_steps, same_json

_GDN = "qwen35_gdn_decode_preprocess"
_MOE = "qwen35_moe_decode_dispatch"
_FLAGS = {"off": [], "gdn": [_GDN], "moe": [_MOE], "both": [_GDN, _MOE]}
_MODEL = "5e4d7f74fec2f360eb9cfbfcd6ec0c4c76e684d3a11caaed259d9fd9bfbc7944"


def _check_plan(lab, plan, reservation, launch, ref):
    env = plan["environment"]
    expected = lab.read(lab.ROOT / "qwen35.json")
    expected["model"] = plan["engine"]["model"]
    if (
        plan["scope"] != "diagnostic"
        or plan["trace"] is not True
        or plan["acceptance_passed"] is not None
        or not same_json(plan["engine"], expected)
        or env["model_files"]["config.json"] != _MODEL
        or launch["source"] != env["source"]
    ):
        raise ValueError("仅支持 Qwen3.5-35B-A3B TP2 BF16 非 EP 同源诊断")
    mapping = env["runtime"]["logical_to_physical"]
    physical = {mapping[k] for k in lab._parse_tp2_devices(plan["devices"])}
    if len(physical) != 2 or reservation["devices"] != mapping:
        raise ValueError("诊断设备映射冲突")
    _check_flags(lab, plan, ref)


def switches(variant: str, registry: dict | None = None) -> dict:
    """Pin both booleans explicitly, including the patch-only MoE flag."""
    flags = _FLAGS[variant]
    expected = catalog.switches(flags, True, registry=registry)
    expected["additional_config"].update({_GDN: _GDN in flags, _MOE: _MOE in flags})
    return expected


def _check_flags(lab, plan, ref):
    variant = plan["variant"]
    if variant not in _FLAGS or (variant == "off") != ref:
        raise ValueError("请先给出关闭侧，再给出同一源码的开启侧")
    registry = catalog.offline_registry(plan["environment"])
    pin = catalog.read("baseline", registry)
    env = plan["environment"]
    if pin["enabled"] or env["commit"] != pin["development"] or env["host_commit"] != pin["host"]:
        raise ValueError("诊断引擎或宿主偏离登记版本")
    expected = switches(variant, registry)
    patch = lab.ROOT / "hub/submissions/opt02-d1-moe-sparse-gmm/candidate.patch"
    if not same_json(expected, plan["settings"]) or plan["patch_sha256"] != lab.digest(patch):
        raise ValueError("诊断开关、别名或补丁与约定不符")


def _archive(lab, name, ref):
    root = lab.RUNS / node.sanitize_id(name, "run")
    if (
        root.is_symlink()
        or (root / "manifest.json").is_symlink()
        or (root / "reservation.json").is_symlink()
    ):
        raise ValueError("诊断归档不接受符号链接")
    receipt = lab.read(root / "reservation.json")
    if receipt["status"] != "complete" or receipt["name"] != name:
        raise ValueError("诊断未完成")
    manifest = lab.read(root / "manifest.json")
    required = {
        "plan.json",
        "launch.json",
        "scope.graph.json",
        "outputs.jsonl",
        "graphs-0.json",
        "graphs-1.json",
        "events-0.jsonl",
        "events-1.jsonl",
    }
    if not required <= manifest.keys() or not set(manifest) <= required | {
        "devices.txt",
        "output.log",
    }:
        raise ValueError("诊断清单缺少双卡原件或有未识别的文件")
    validate_files(root, manifest)
    plan = lab.read(root / "plan.json")
    graph = lab.read(root / "scope.graph.json")
    _check_plan(lab, plan, receipt, lab.read(root / "launch.json"), ref)
    check_resolved(plan["engine"], graph)
    return root, plan, graph


def _excluded(obs, anchor):
    selected = obs["selected"]
    if (
        obs["event"] not in ("unknown", "direct")
        or anchor["phase"] == "decode"
        or selected["runtime_mode"] not in ("NONE", "PIECEWISE")
    ):
        raise ValueError("缺少可归属到捕获实例的 FULL 重放")
    return {"mode": obs["event"], "selection": selected}


def _observed(step, graphs):
    obs = step["observed"]
    anchor = step["anchor"]
    if obs["logical_step"] != anchor["logical_step"] or obs["valid_tokens"] != anchor["tokens"]:
        raise ValueError("调度锚点与图事件不一致")
    if obs["event"] != "replay":
        return _excluded(obs, anchor)
    index = obs["graph_instance"]
    if type(index) is not int or not 1 <= index <= step["captures"] <= len(graphs):
        raise ValueError("重放找不到对应的捕获实例")
    g = graphs[index - 1]
    if (
        g["event"] != "capture"
        or g["graph_instance"] != index
        or obs["runtime_mode"] != "FULL"
        or not same_json(obs["descriptor"], g["descriptor"])
    ):
        raise ValueError("重放实例或描述符与原图不符")
    return dict(
        mode="replay",
        graph=g["descriptor"],
        selection=obs["selected"],
        gdn=g["layout"],
        calls=g["calls"],
        moe=g["moe"],
    )


def _read_rank(lab, root, rank):
    graphs = lab.read(root / f"graphs-{rank}.json")
    keys = set()
    for i, g in enumerate(graphs, 1):
        key = json.dumps(g["descriptor"], sort_keys=True)
        if not same_json(g["graph_instance"], i) or key in keys:
            raise ValueError("图捕获序号无效或同键重复捕获")
        keys.add(key)
    with (root / f"events-{rank}.jsonl").open() as stream:
        for line in stream:
            step = json.loads(line)
            (case,) = step["cases"]
            yield case, step["anchor"], _observed(step, graphs)


def _phase(anchor):
    starts = anchor["kv_lengths"]
    prompts = anchor["prompt_lengths"]
    if (
        not 0 < len(starts) == anchor["batch"] == len(prompts)
        or any(type(k) is not int or k < 0 for k in starts)
        or any(type(n) is not int or n < 1 for n in prompts)
        or not same_json(anchor["spec_tokens"], 0)
        or anchor["graph"] != "FULL_AND_PIECEWISE"
    ):
        raise ValueError("未知的调度状态或图模式")
    kinds = {"prefill" if k < n else "decode" for k, n in zip(starts, prompts, strict=True)}
    return kinds.pop() if len(kinds) == 1 else "mixed"


def _aligned(anchor, cohorts, requests, seen):
    # vLLM appends a per-process UUID to each request. Preserve the pattern of
    # repeated identities within each process, after exact TP rank comparison.
    key = anchor["logical_step"]
    if anchor["request_hash"] != key or key in seen:
        raise ValueError("调度键重复或与请求摘要冲突")
    if anchor["phase"] != _phase(anchor):
        raise ValueError("阶段与逐请求 KV 进度冲突")
    seen.add(key)
    result = {
        k: v for k, v in anchor.items() if k not in {"logical_step", "request_hash", "cohort_hash"}
    }
    result["cohort"] = cohorts.setdefault(anchor["cohort_hash"], len(cohorts))
    if anchor["phase"] == "prefill":
        chunks = anchor["prefill_chunks"]
        if len(chunks) != anchor["batch"] or sum(n for _, n in chunks) != anchor["tokens"]:
            raise ValueError("Prefill 分块与调度记录不符")
        result["prefill_chunks"] = [
            (requests.setdefault(rid, len(requests)), n) for rid, n in chunks
        ]
    return result


def _check_schedule(cases, data):
    totals = Counter()
    actual = Counter()
    for case, anchor, _ in data:
        totals[case] += anchor["tokens"]
        for p, k in zip(anchor["prompt_lengths"], anchor["kv_lengths"], strict=True):
            if k >= p:
                actual[case, p, k] += 1
    expected = {k: sum(ins) + sum(outs) - len(ins) for k, ins, outs, _ in cases}
    if totals != expected or list(totals) != list(expected):
        raise ValueError("调度 token 总数或顺序与计划不一致")
    # One token per Decode request per step, including Decode rows in mixed steps.
    offsets = Counter(
        (case, p, k)
        for case, inputs, counts, _ in cases
        for p, n in zip(inputs, counts, strict=True)
        for k in range(p, p + n - 1)
    )
    if offsets != actual:
        raise ValueError("Decode 的 KV 进度与逐请求输出长度不符")


def _paired_ranks(lab, root, plan):
    for prefix, suffix in (("graphs", "json"), ("events", "jsonl")):
        if (root / f"{prefix}-0.{suffix}").samefile(root / f"{prefix}-1.{suffix}"):
            raise ValueError("两卡不能复用同一份原件")
    data = []
    cohorts, requests, seen = {}, {}, set()
    for left, right in zip(_read_rank(lab, root, 0), _read_rank(lab, root, 1), strict=True):
        if not same_json(left, right):
            raise ValueError("两卡调度、布局或命中不一致")
        case, anchor, observed = left
        data.append((case, _aligned(anchor, cohorts, requests, seen), observed))
    _check_schedule(plan["cases"], data)
    return data


def _check_output(row, case):
    name, inputs, counts, rounds = case
    if (
        rounds != 1
        or row["repeat"] != 0
        or row["case"] != name
        or row["lengths"] != inputs
        or row["counts"] != counts
        or len(counts) != len(inputs)
        or [len(r["tokens"]) for r in row["requests"]] != counts
    ):
        raise ValueError("诊断请求顺序或长度不符")
    result = [r["tokens"] for r in row["requests"]]
    if any(type(x) is not int or x < 0 for tokens in result for x in tokens):
        raise ValueError("输出必须是非负整数 token")
    if not re.fullmatch("[a-f0-9]{64}", row["prompt_sha256"]):
        raise ValueError("缺少有效输入摘要")
    return result


def _numerics(paths, cases):
    seen = set()
    requests = tokens = 0
    differences = []
    with paths[0].open() as first, paths[1].open() as second:
        for left, right, case in zip(first, second, cases, strict=True):
            a, b = json.loads(left), json.loads(right)
            if case[0] in seen or a["prompt_sha256"] != b["prompt_sha256"]:
                raise ValueError("诊断场景重复或输入不同")
            seen.add(case[0])
            for j, (off, on) in enumerate(
                zip(_check_output(a, case), _check_output(b, case), strict=True)
            ):
                requests += 1
                tokens += len(off)
                for pos, (x, y) in enumerate(zip(off, on, strict=True), 1):
                    if x != y:
                        differences.append(dict(case=case[0], request=j, position=pos))
                        break
    return dict(requests=requests, tokens=tokens, mismatches=differences)


def compare(lab: ModuleType, reference: str, candidate: str) -> dict:
    """Read only sealed local observations. Reject incompatible archives with ValueError."""
    a, off, graph = _archive(lab, reference, True)
    b, on, other = _archive(lab, candidate, False)

    def version(plan):
        return {k: v for k, v in plan.items() if k not in {"settings", "variant"}}

    if not same_json(lab.read(a / "launch.json"), lab.read(b / "launch.json")):
        raise ValueError("启动命令或宿主路径不同")
    if not same_json(graph, other) or not same_json(version(off), version(on)):
        raise ValueError("诊断输入、环境、图或代码版本不一致")
    numerics = _numerics([a / "outputs.jsonl", b / "outputs.jsonl"], off["cases"])
    report = compare_steps(
        _paired_ranks(lab, a, off), _paired_ranks(lab, b, on), graph["cudagraph_capture_sizes"]
    )
    for item in report["replays"].values():
        flags = _FLAGS[on["variant"]]
        if (item["gdn"] == "fused" and _GDN not in flags) or (
            item["moe"] == "sparse" and _MOE not in flags
        ):
            raise ValueError("关闭的算子出现命中")
    return dict(
        report,
        **numerics,
        reference=reference,
        candidate=candidate,
        variant=on["variant"],
        scope="diagnostic",
        acceptance_passed=None,
    )
