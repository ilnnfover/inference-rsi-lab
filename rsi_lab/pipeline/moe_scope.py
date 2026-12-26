"""只读核对 Qwen3.5-35B-A3B TP2 单行 MoE 路由，缺证时保留关闭建议。"""

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

import lab
import worker
from rsi_lab import hub
from rsi_lab.core import catalog, evidence, graphs
from rsi_lab.core.dynamic_workload import evaluate_serving_smoke, requests_for
from tools.quick import quick_graphs, region_report

PROBE = lab.ROOT / "tools/probes/moe_route.py"
FLAG = "VLLM_HUST_MOE_DECODE_DISPATCH"
EMPTY = hashlib.sha256(b"").hexdigest()
REQUIRED = {"D1", "D2", "padded", "layout", "tail", "single", "mixed", "NONE", "PIECEWISE"}
INVALID = (ValueError, KeyError, OSError, TypeError, IndexError, AttributeError, OverflowError)


def _require(valid, reason):
    if not valid:
        raise ValueError(reason)


def _manifest(folder):
    files = evidence.evidence_files(folder)
    files.pop("manifest.json", None)
    _require(not folder.is_symlink() and files == lab.read(folder / "manifest.json"), f"{folder.name} 原件摘要不符")


def _arm(folder, label, enabled):
    plan = lab.read(folder / "plan.json")
    graphs.check_resolved(plan["engine"], lab.read(folder / f"{label}.graph.json"))
    _require(lab.read(folder / f"{label}.settings.json") == catalog.switches(FLAG, enabled), f"{label} 开关不符")
    return plan


def _trace(folder, rank, workloads, counts, gaps, anchors):
    on = folder.name == "B1"
    covered, pids, progress = set(), set(), Counter()
    path = folder / f"rank{rank}.jsonl"
    for step, line in enumerate(path.read_text().splitlines(), 1):
        r = json.loads(line)
        pids.add(r["pid"])
        ids, scheduled, kv = r["request_ids"], r["scheduled"], r["kv_lengths"]
        index, turn = ids[0].split(":")
        w = workloads[int(index)]
        case, phase, mode = w["case"], r["phase"], r["mode"]
        rows, n, length = r["rows"], r["tokens"], w["input_len"]
        anchor = (ids, scheduled, kv, phase, mode, rows)
        _require(anchors.setdefault(step, anchor) == anchor, f"{case} step {step} 调度不一致")
        branch = "multi" if rows and rows > 1 else "layout" if case == "layout" else "hit"
        reason = branch if on else "disabled"
        _require(all(type(r[k]) is int for k in ("step", "rank", "pid", "tokens", "expected", "hit", "unknown"))
                 and r["step"] == step and r["rank"] == rank and r["pid"] > 0 and r["enabled"] is on
                 and n == sum(scheduled) > 0 and r["expected"] == 40, f"{case} {path.name} step {step}")
        if (type(rows) is not int or rows < n or mode not in ("FULL", "NONE", "PIECEWISE")
                or mode == "FULL" and r["replayed"] is not True
                or r["hit"] != (40 if reason == "hit" else 0) or r["unknown"]
                or r["fallback"] != ({} if reason == "hit" else {reason: 40})):
            gaps.add(f"{folder.name} rank{rank} {case}/{phase}/{mode} 预期 {reason}，核对守卫并补测")
        if turn.startswith("-1-"):
            continue
        counts[f"{case}/{phase}/{mode}/expected_{reason}"] += r["expected"]
        observed = {**r["fallback"], "hit": r["hit"], "unknown": r["unknown"]}
        counts.update({f"{case}/{phase}/{mode}/{k}": v for k, v in observed.items() if v})
        kinds = set()
        for rid, start, size in zip(ids, kv, scheduled, strict=True):
            _require(type(start) is int and progress[rid] == start and type(size) is int
                     and 0 < size <= max(1, length - start), f"{case} KV 不连续或调度量异常")
            progress[rid] += size
            kinds.add("decode" if start >= length else "prefill")
        _require(len(set(ids)) == r["batch"] == len(ids) and r["prompt_lengths"] == [length] * len(ids)
                 and phase == ("mixed" if len(kinds) > 1 else kinds.pop()), f"{case} 调度阶段冲突")
        covered.add(mode)
        if (case == "padded" and n == 1 and rows > 1
                or case == "D1" and phase == "decode" and mode == "FULL" and rows == 1
                or case == "D2" and phase == "decode" and n == 8
                or case == "single" and length == rows == 1 and kv == [0]
                or case == "tail" and mode == "FULL" and rows == 1 and 0 < kv[0] == length - 1
                or case == "mixed" and phase == "mixed" or case == "layout" and rows == 1):
            covered.add(case)
    expected = {f"{i}:0-{j}": w["input_len"] + w["output_len"] - 1
                for i, w in enumerate(workloads) for j in range(w["batch"])}
    _require(progress == expected and len(pids) == 1, f"{path.name} 调度缺步或进程不唯一")
    return covered, pids.pop()


def _routes(root, ref, out):
    workloads = ref["screen_workloads"]
    covered, pids, tokens, gaps = REQUIRED.copy(), set(), {}, set()
    anchors = {}
    for arm in ("B0", "B1", "rollback"):
        folder = root / arm
        try:
            _manifest(folder)
            _require(_arm(folder, "R0", arm == "B1") == ref, "配置不符")
            for i, w in enumerate(workloads):
                row = lab.read(folder / str(i) / "R0.jsonl")
                seq = [req["tokens"] for req in row["requests"]]
                prompt = hashlib.sha256(json.dumps(worker.prompts(w, 0)).encode()).hexdigest()
                _require(row["prompt_sha256"] == prompt and row["round"] == 0 and len(seq) == row["batch"] == w["batch"]
                         and all(isinstance(s, list) and len(s) == w["output_len"]
                                 and all(type(t) is int and t >= 0 for t in s) for s in seq)
                         and tokens.setdefault(i, seq) == seq, f"{w['case']} 输入或 token 分歧")
            counts = out["counts"][arm] = [Counter(), Counter()]
            for rank in (0, 1):
                seen, pid = _trace(folder, rank, workloads, counts[rank], gaps, anchors)
                pids.add(pid)
                covered &= seen
            expected = "hit" if arm == "B1" else "disabled"
            _require(counts[0] == counts[1] and counts[0][f"D1/decode/FULL/{expected}"] == 127 * 40,
                     "两卡路由冲突或 D1 缺步")
        except INVALID as exc:
            out["gaps"].append(f"{arm} {exc}")
            covered.clear()
    out["gaps"].extend(sorted(gaps))
    out["missing"] = sorted(REQUIRED - covered)
    if len(pids) != 6 and not out["gaps"]:
        out["gaps"].append("缺少六个独立进程，需重启整个 TP 组并重新捕图")
    out["rollback_verified"] = not out["gaps"]


def _targeted(folder, workloads, common):
    _manifest(folder)
    gains = {}
    _require(lab.digest(folder / "candidate-00/candidate.patch") == EMPTY, "补测补丁不符")
    arms = [(folder / "baseline", "R0"), (folder / "candidate-00", "00-0-B1"), (folder / "baseline", "R1")]
    matrix = [dict(w, rounds=7) for w in workloads if w["case"] not in ("D1", "D2")]
    for path, arm in arms:
        plan = _arm(path, arm, arm.endswith("B1"))
        _require(common(plan) and plan["screen_workloads"] == matrix and plan["mode"] == "live"
                 and (arm != "00-0-B1" or plan["flag"] == FLAG and plan["patch_sha256"] == EMPTY),
                 f"{arm} 无探针补测条件不符")
    for i, w in enumerate(matrix):
        a, b, c = (path / str(i) / f"{arm}.jsonl" for path, arm in arms)
        first = json.loads(a.read_text().splitlines()[0])
        prompt = hashlib.sha256(json.dumps(worker.prompts(w, 0)).encode()).hexdigest()
        _require(first["prompt_sha256"] == prompt, f"{w['case']} 补测输入不符")
        key = "ttft_s" if w["output_len"] == 1 else "tpot_s"
        r0, r1, drift = [1 - evidence.compare(x, y, dict(w, mode="live"))["median"][key]
                         for x, y in ((a, b), (c, b), (a, c))]
        _require(max(-r0, -r1, abs(drift)) <= .01 + 1e-12, f"{w['case']} 退化或参考漂移")
        gains[w["case"]] = dict(vs_R0=r0, vs_R1=r1, drift=drift)
    return gains


def _formal(verify, smoke, common, out):
    plan = lab.read(verify / "plan.json")
    result = lab.validate_result(verify)
    arms = lab.read(verify / "arms.json")
    evidence.check_measurement_arms(verify.resolve(), plan, arms, lab.read(verify / "manifest.json"))
    sub, _, records, _ = hub.promotion_evidence(plan["verification_of"], hub.HUB, runs_dir=verify.parent)
    record, = [v for v in records if v["manifest_sha256"] == lab.digest(verify / "manifest.json")]
    att = lab.read(verify / "attribution.json")["evidence"]
    _require(common(plan) and plan["protocol"] == "switch" and sub["flag"] == FLAG
             and arms["B1"] == catalog.switches(FLAG, True)
             and sub["patch_sha256"] == EMPTY and record["independent"] is True
             and (plan["phase"], plan["batch"], plan["input_len"], plan["output_len"]) == ("decode", 1, 1024, 128)
             and lab.digest(verify / "attribution.json") == record["attribution_sha256"]
             and evidence.assess_attribution(result, att, record["manifest_sha256"], FLAG,
                                             evidence_dir=verify)[0] == "verified_faster", "独立 D1 复验或 L4 不符")
    out["D1_gain"] = result["gains"][result["primary"]]
    if not smoke:
        return
    _manifest(smoke)
    summary = record["serving_smoke"]
    cfg = _arm(smoke, "smoke-B0", False)
    _arm(smoke, "smoke-B1", True)
    measured = evaluate_serving_smoke(*(lab.read(smoke / f"smoke-{arm}.requests.json") for arm in ("B0", "B1")))
    _require(common(cfg) and cfg["flag"] == FLAG and cfg["patch_sha256"] == EMPTY
             and cfg["mode"] == "serving_smoke" and cfg["requests"] == requests_for("SMOKE")
             and measured["requests"] == len(cfg["requests"]) and measured["qa_requests"] == 4
             and summary["manifest_sha256"] == lab.digest(smoke / "manifest.json")
             and measured["status"] == summary["status"] == "pass", "冒烟或 QA 不符")


def report(root: Path, *, region=None, verify=None, smoke=None, timed=None) -> dict:
    """仅复核本机原件，不启动实验。必测项未覆盖或原件无效时返回 keep_disabled。"""
    sources = dict(region=region, verify=verify, smoke=smoke, timed=timed)
    out = dict(decision="keep_disabled", acceptance_passed=None, rollback_verified=False,
               counts={}, gaps=[], routes=str(root),
               missing=sorted(REQUIRED), sources={k: str(v) for k, v in sources.items() if v})
    try:
        ref = lab.read(root / "B0/plan.json")
        env, engine, pin = ref["environment"], ref["engine"], catalog.read("baseline")
        _require(ref["mode"] == "route" and ref["probe_sha256"] == lab.digest(PROBE), "探针版本或模式不符")
        _require((env["commit"], env["host_commit"]) == (pin["development"], pin["host"])
                 and ref["patch_sha256"] == EMPTY and ref["flag"] == FLAG and ref["baseline"] == catalog.switches()
                 and Path(engine["model"]).name == "Qwen3.5-35B-A3B" and engine["dtype"] == "bfloat16"
                 and engine["tensor_parallel_size"] == 2 and engine["enable_expert_parallel"] is False
                 and engine["worker_cls"] == "tools.probes.moe_route.RouteWorker", "双宿主或 TP2 配置不符")
        shapes = {w["case"]: (w["batch"], w["input_len"], w["output_len"]) for w in ref["screen_workloads"]}
        _require(all(type(n) is int and n > 0 for shape in shapes.values() for n in shape)
                 and len(shapes) == len(ref["screen_workloads"]) and shapes["D1"] == (1, 1024, 128)
                 and shapes["D2"] == (8, 1024, 128), "D1/D2 负载不符")
        _routes(root, ref, out)
        normal = {k: v for k, v in engine.items() if k != "worker_cls"}
        if "cudagraph_capture_sizes" in normal["compilation_config"]:
            normal["worker_cls"] = quick_graphs.WORKER

        def common(plan):
            return (plan["engine"] == normal and plan["devices"] == ref["devices"]
                    and plan["baseline"] == ref["baseline"] and
                    all(plan["environment"][k] == env[k] for k in ("commit", "host_commit", "model_files")))

        if verify:
            try:
                _formal(verify, smoke, common, out)
            except INVALID as exc:
                out["gaps"].append(f"复验或冒烟 {exc}")
        if region:
            entry, = [e for e in region_report.report(region)["candidates"] if e["flag"] == FLAG]
            out["region"] = entry["cases"]
            _require(common(lab.read(region / "baseline/plan.json")) and entry["patch_sha256"] == EMPTY
                     and {"D1", "D2"} <= {r["case"] for r in entry["cases"]}
                     and all(r["signal"] in ("retest", "inconclusive")
                             and min(r["gain_vs_R0"], r["gain_vs_R1"]) >= -r["drift_limit"] - 1e-12
                             for r in entry["cases"]), "区域预筛未通过")
        if timed:
            out["timed"] = _targeted(timed, ref["screen_workloads"], common)
    except INVALID as exc:
        out["gaps"].append(str(exc))
    out["gaps"].extend(key for key, path in sources.items() if not path)
    if out["missing"]:
        out["next"] = "补测 missing 中的输入或图模式，无法覆盖时在 vllm-ascend-hust 收紧单行守卫"
    if not out["gaps"] and not out["missing"]:
        out["decision"] = "ready_to_enable_within_scope"
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, help="包含 B0、B1、rollback 各臂原件的目录")
    parser.add_argument("--region", type=Path, help="D1、D2 区域预筛目录")
    parser.add_argument("--verify", type=Path, help="已绑定逐卡 L4 的 D1 独立复验目录")
    parser.add_argument("--smoke", type=Path, help="同一复验绑定的 Serving Smoke 目录")
    parser.add_argument("--timed", type=Path, help="未插桩边界补测的 R0/B1/R1 目录")
    print(json.dumps(report(**vars(parser.parse_args())), ensure_ascii=False, indent=2))
