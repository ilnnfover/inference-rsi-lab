"""Read profiler evidence and evaluate paired in-process diagnostics."""

import csv
import hashlib
import json
import math
import re
import statistics as stats
import subprocess
from pathlib import Path

from alignment import align, percentile
from rsi_lab import gdn_decode_l4
from rsi_lab.runs import MIN_CONFIRM_BLOCKS, check_round, digest, profile_plan, relocated
from rsi_lab.runs import SCREEN_BLOCKS as SCREEN_BLOCKS


def evidence_files(root):
    """Relative names retain the rank and session of files sharing a basename."""
    files = {}
    for path in sorted(root.rglob("*")):
        if path.is_symlink():
            raise ValueError(f"证据目录不接受符号链接 {path}")
        if path.is_file():
            files[path.relative_to(root).as_posix()] = digest(path)
    return files


def validate_files(root, expected):
    for name, sha in expected.items():
        path = root / name
        if (
            not path.is_file()
            or path.resolve() != root.resolve() / name
            or not path.resolve().is_relative_to(root.resolve())
            or digest(path) != sha
        ):
            raise ValueError(f"采集输入或证据已变化 {name}")


def matching_graphs(reference, *others):
    """Compare resolved settings across engine processes in separate directories."""
    expected = None
    for path in (reference, *others):
        if path.is_symlink() or not path.is_file():
            return False
        graph = json.loads(path.read_text())
        if not isinstance(graph, dict) or (expected is not None and graph != expected):
            return False
        mode = graph.get("cudagraph_mode")
        sizes = graph.get("cudagraph_capture_sizes")
        limit = graph.get("max_cudagraph_capture_size")
        if (not isinstance(mode, str) or not mode or not isinstance(sizes, list)
                or any(type(n) is not int or n < 1 for n in sizes)
                or type(limit) is not int or limit < 0):
            return False
        expected = graph
    return True


def check_measurement_arms(run: Path, plan: dict, arms: dict, manifest: dict) -> None:
    """Match each launch to its recorded source, settings, device pair and resolved graph."""
    required = {"plan.json", "arms.json", "candidate.patch", "change.json", "result.json"}
    for label in plan["order"]:
        required.update(f"{label}.{suffix}" for suffix in ("command.json", "settings.json", "graph.json", "jsonl"))
    if not required <= manifest.keys():
        raise ValueError("缺少已绑定的逐臂证据")
    env = plan["environment"]
    reference = json.loads((run / "R0.command.json").read_bytes())
    clean = reference.get("source") if isinstance(reference, dict) else None
    if not isinstance(clean, str) or not clean or clean == env["source"]:
        raise ValueError("基线必须使用独立的干净源码")
    graphs = []
    for label in plan["order"]:
        reference = label in ("R0", "R1")
        check_launch(run, label, plan, clean_source=clean if reference else None)
        key = "reference" if reference else "B1" if candidate(label) else "B0"
        if json.loads((run / f"{label}.settings.json").read_bytes()) != arms[key]:
            raise ValueError(f"{label} 的实测配置或来源不符")
        graphs.append(run / f"{label}.graph.json")
    mode = plan["engine"]["compilation_config"]["cudagraph_mode"]
    if not matching_graphs(*graphs) or json.loads(graphs[0].read_bytes())["cudagraph_mode"] != mode:
        raise ValueError("实测配置与计划不符或逐臂实测图不一致")


def check_launch(run: Path, label: str, plan: dict, *, clean_source: str | None = None) -> None:
    """Require an exact local timing or profile receipt. Raise ValueError on a binding mismatch."""
    env = plan["environment"]
    launcher = Path(__file__).resolve().with_name("launch.sh")
    command = json.loads((run / f"{label}.command.json").read_bytes())
    expected = {
        "cmd": ["bash", str(launcher), str(run), label],
        "devices": plan["devices"],
        "commit": env["commit"],
        "source_kind": "clean" if clean_source is not None else "candidate",
        "source": clean_source if clean_source is not None else env["source"],
    }
    if (
        not isinstance(command, dict)
        or type(command.get("exit_code")) is not int
        or command["exit_code"] != 0
        or env.get("launcher") != digest(launcher)
        or any(command.get(k) != v for k, v in expected.items())
    ):
        raise ValueError(f"{label} 的实测配置或来源不符")


def save(path, data):
    with path.open("x") as f:
        json.dump(data, f, ensure_ascii=False, indent=2, allow_nan=False)
        f.write("\n")


def table(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def _finite_number(value):
    try:
        return type(value) in (int, float) and math.isfinite(value)
    except OverflowError:
        return False


def positive(x: float) -> float:
    """Return a positive finite timing/rate or reject the measurement with ValueError."""
    if not _finite_number(x) or x <= 0:
        raise ValueError(f"无效测量值 {x!r}")
    return x


def analyze(raw, run, mcp_python):
    paths = sorted(raw.resolve().rglob("op_statistic.csv"))
    if len(paths) != 2:
        raise ValueError(f"请传入一次 TP2 采集，发现 {len(paths)} 份 op_statistic.csv")
    reports = None
    if mcp_python:
        client = Path(__file__).with_name("msprof.py")
        reports = json.loads(subprocess.check_output([mcp_python, client, *paths], timeout=120))
        save(run / "mcp.json", reports)
    ranks = {}
    steps = {}
    for i, path in enumerate(paths):
        match = re.search(r"(?:^|[/_])rank([01])(?:[/_]|$)", str(path.relative_to(raw.resolve())))
        if not match or match[1] in ranks:
            raise ValueError(f"无法确认唯一 rank0/1 目录 {path}")
        rows = table(path)
        if reports:
            top = reports[i]["top_operators"][:5]
        else:
            top = sorted(
                [
                    {
                        "op_type": r["OP Type"],
                        "count": int(r["Count"]),
                        "total_time": positive(float(r["Total Time(us)"])),
                        "ratio": float(r["Ratio(%)"]),
                    }
                    for r in rows
                ],
                key=lambda r: -r["total_time"],
            )[:5]
        if not top:
            raise ValueError(f"空算子表 {path}")
        rank = ranks[match[1]] = {"csv": str(path), "sha256": digest(path), "top": top}
        step = path.with_name("step_trace_time.csv")
        if step.exists():
            steps[match[1]] = step
            rank["step_sha256"] = digest(step)
    alignment = (
        align(raw, steps)
        if len(steps) == 2
        else {"status": "missing_step_table", "matched_steps": 0, "clock_aligned": False, "groups": []}
    )
    if (raw / "step_map.json").exists():
        alignment["mapping_sha256"] = digest(raw / "step_map.json")
    if len(alignment["groups"]) == 1:
        step_id = alignment["groups"][0]["p50_step"]
        pair = next(x for x in alignment["pairs"] if x["logical_step"] == step_id)
        for r, rank in ranks.items():
            rank["typical_step"] = pair["ranks"][r]
    save(run / "alignment.json", alignment)
    save(
        run / "profile.json",
        {
            "backend": "msprof-mcp" if reports else "local-csv",
            "scope": "逐 rank 整次累计算子时间 (us)，占比 (%) 不等于关键路径占比",
            "raw": str(raw.resolve()),
            "ranks": ranks,
            "alignment": {k: v for k, v in alignment.items() if k != "pairs"},
        },
    )


def validate_timing_format(*arms):
    """A comparison or an R0 series must use a single timing format."""
    formats = {"elapsed_s" in row for rows in arms for row in rows}
    if len(formats) > 1:
        raise ValueError("不能混用带整批耗时的新记录和旧记录")


def batch_timing(row, plan):
    """Validate a complete fixed batch and return its window and comparable rates."""
    batch, length = plan["batch"], plan["output_len"]
    tokens = batch * length
    timed = "elapsed_s" in row
    rate = positive(row.get("output_tokens_per_s"))
    if timed:
        elapsed = positive(row.get("elapsed_s"))
        if not math.isclose(rate, tokens / elapsed, rel_tol=1e-6):
            raise ValueError("输出吞吐与整批耗时不一致")
        rate = tokens / elapsed
    else:
        elapsed = positive(tokens / rate)
    for req in row["requests"]:
        first = positive(req.get("ttft_s"))
        end = positive(req.get("e2e_s", first if not timed and length == 1 else None))
        if not first <= end <= elapsed + 1e-9:
            raise ValueError("请求时延与整批耗时不一致")
    rates = {"output_tokens_per_s": rate}
    if length == 1 or "input_tokens_per_s" in row:
        expected = batch * plan["input_len"] / elapsed if timed else rate * plan["input_len"] / length
        reported = positive(row.get("input_tokens_per_s", expected))
        if not math.isclose(expected, reported, rel_tol=1e-6):
            raise ValueError("输入与输出吞吐不一致")
        if length == 1:
            rates["input_tokens_per_s"] = expected if timed else reported
    return elapsed, rates


def compare(a, b, plan):
    batch, rounds, length = (plan[k] for k in ("batch", "rounds", "output_len"))
    if rounds < 3 or batch < 1 or length < 1:
        raise ValueError("至少需要三轮有效配对")
    arms = []
    for path in (a, b):
        rows = [json.loads(line) for line in path.read_text().splitlines()]
        early = path == b and plan["mode"] == "live" and 0 < len(rows) < rounds
        if not early and len(rows) != rounds:
            raise ValueError(f"轮次不完整 {path}")
        for i, row in enumerate(rows):
            if (row["batch"], row["round"], len(row["requests"])) != (batch, i, batch):
                raise ValueError(f"请求数或次序错误 {path} round={i}")
            for req in row["requests"]:
                tokens = req["tokens"]
                if (
                    not isinstance(tokens, list)
                    or len(tokens) != length
                    or any(type(t) is not int or t < 0 for t in tokens)
                ):
                    raise ValueError("输出 token 无效")
        arms.append(rows)
    pairs = list(zip(*arms))
    mismatches = []
    for i, (left, right) in enumerate(pairs):
        if plan["mode"] == "live" and (
            not left["prompt_sha256"] or left["prompt_sha256"] != right["prompt_sha256"]
        ):
            raise ValueError("两臂输入不一致")
        for j, (x, y) in enumerate(zip(left["requests"], right["requests"], strict=True)):
            if x["tokens"] != y["tokens"]:
                mismatches.append([i, j])
    result = {
        "scope": "in_process_diagnostic",
        "mode": plan["mode"],
        "requests": len(pairs) * batch,
        "planned": rounds * batch,
        "mismatches": mismatches,
        "acceptance_passed": None,
        "default_on": False,
    }
    if mismatches:
        return dict(result, verdict="reject_tokens")

    if len(pairs) != rounds:
        raise ValueError("候选未完成且未发现 token 差异")

    validate_timing_format(*arms)

    def metrics(row):
        _, out = batch_timing(row, plan)
        reqs = row["requests"]
        out["ttft_s"] = stats.mean(r["ttft_s"] for r in reqs)
        if length > 1:
            out["tpot_s"] = stats.mean(positive(r["e2e_s"] - r["ttft_s"]) / (length - 1) for r in reqs)
        return out

    values = [(metrics(x), metrics(y)) for x, y in pairs]
    ratios = {key: [y[key] / x[key] for x, y in values] for key in values[0][0]}
    med = {k: stats.median(v) for k, v in ratios.items()}
    return dict(result, ratios_b1_over_b0=ratios, median=med, verdict="needs_retest")


def confirmation_signal(result, blocks=None):
    """review_signal already requires a median beyond noise and positive gains in every pair."""
    measured = len(result.get("block_gains") or [])
    return (
        result["verdict"] == "review_signal"
        and measured >= MIN_CONFIRM_BLOCKS
        and (blocks is None or measured == blocks)
    )


def schedule(blocks, protocol="legacy"):
    """Keep old manifests, development runs and combination trials on their original order."""
    arms = [f"{i:02d}-{arm}" for i in range(blocks) for arm in ("0-B0", "0-B1", "1-B1", "1-B0")]
    if protocol == "legacy":
        return ["R0", "AA0", "AA1", "R1", *arms]
    if blocks < MIN_CONFIRM_BLOCKS:
        raise ValueError("精简复验至少需要两组 ABBA")
    if protocol == "patch":
        return ["R0", *arms, "R1"]
    if protocol == "switch":
        # R0 is the first OFF observation, never a second copy of that sample.
        return ["R0", *arms[1:]]
    raise ValueError("未知复验协议")


def formal_protocol(action):
    return "switch" if action == "reuse" else "patch"


def _off_label(protocol, block, pair):
    if protocol == "switch" and block == pair == 0:
        return "R0"
    return f"{block:02d}-{pair}-B0"


def _off_calibration(pair, plan):
    # Pair the two distinct OFF launches within each block, pooling only OFF/OFF ratios.
    protocol = plan["protocol"]
    ratios = {}
    for i in range(plan["blocks"]):
        comparison = pair(_off_label(protocol, i, 0), _off_label(protocol, i, 1))
        for key, values in comparison["ratios_b1_over_b0"].items():
            ratios.setdefault(key, []).extend(values)
    return {"ratios_b1_over_b0": ratios}


def candidate(label):
    return label.endswith("-B1")


def gain(key, ratio):
    return (ratio - 1) if key.endswith("per_s") else (1 - ratio)


# A ratio near one loses precision when converted to a gain by subtraction.
_GAIN_TOLERANCE = 4 * math.ulp(1.0)


def _above_noise(effect, noise):
    return effect > noise and effect - noise > _GAIN_TOLERANCE


def _consistent_metric(metric, floor):
    ratio = metric.get("median_b1_over_b0")
    reported = metric.get("gain")
    noise = metric.get("noise")
    if not all(_finite_number(v) for v in (ratio, reported, noise)):
        return False
    if ratio <= 0 or noise < floor:
        return False
    effect = gain(metric["name"], ratio)
    return abs(effect - reported) <= _GAIN_TOLERANCE and not _above_noise(-effect, noise)


def positive_archive_metrics(metrics: object, workload: dict) -> bool:
    """Check all exported metric ratios against the live scoring rules, without granting a vote."""
    expected = {"ttft_s", "output_tokens_per_s"}
    expected.add("tpot_s" if workload["output_len"] > 1 else "input_tokens_per_s")
    if not isinstance(metrics, list) or len(metrics) != len(expected):
        return False
    if not all(isinstance(m, dict) and isinstance(m.get("name"), str) for m in metrics):
        return False
    rows = {m["name"]: m for m in metrics}
    if rows.keys() != expected or workload["primary"] not in rows:
        return False
    if not all(_consistent_metric(m, workload["noise_floor"]) for m in metrics):
        return False
    main = rows[workload["primary"]]
    effect = gain(main["name"], main["median_b1_over_b0"])
    return _above_noise(min(effect, main["gain"]), main["noise"])


def noise_band(calibration, floor):
    return {
        k: max(floor, percentile([abs(x - 1) for x in values], 0.95))
        for k, values in calibration["ratios_b1_over_b0"].items()
    }


def baseline_check(run, plan):
    """Screen OFF vs unpatched code independently of OFF/OFF measurement noise."""

    def pair(a, b):
        return compare(run / f"{a}.jsonl", run / f"{b}.jsonl", plan)

    protocol = plan.get("protocol", "legacy")
    off = pair("AA0", "AA1") if protocol == "legacy" else _off_calibration(pair, plan)
    off_noise = noise_band(off, plan["noise_floor"])
    if protocol == "switch":
        return {"verdict": None, "reason": "empty_patch", "reference_noise": {}, "off_noise": off_noise,
                "off_calibration": off["ratios_b1_over_b0"]}
    clean = pair("R0", "R1")
    ref_noise = noise_band(clean, plan["noise_floor"])
    first, last = ("AA0", "AA1") if protocol == "legacy" else ("00-0-B0", f"{plan['blocks'] - 1:02d}-1-B0")
    checks = [pair("R0", first), pair("R1", last)]
    effects = {k: [gain(k, p["median"][k]) for p in checks] for k in ref_noise}
    return {
        "reference_noise": ref_noise,
        "off_noise": off_noise,
        "reference_calibration": clean["ratios_b1_over_b0"],
        "off_calibration": off["ratios_b1_over_b0"],
        "off_vs_reference": effects,
        "gains": {k: stats.median(v) for k, v in effects.items()},
        **_patch_parity(effects, ref_noise),
    }


def _patch_parity(effects, ref_noise):
    regressions = [k for k, v in effects.items() if all(_above_noise(-x, ref_noise[k]) for x in v)]
    # An improvement with the switch OFF also confounds attribution.
    shifted = [k for k, v in effects.items() if all(_above_noise(x, ref_noise[k]) for x in v)]
    inconsistent = [
        k
        for k, v in effects.items()
        if k not in regressions + shifted and any(_above_noise(abs(x), ref_noise[k]) for x in v)
    ]
    if regressions:
        verdict = "patch_regression"
    elif shifted:
        verdict = "patch_shift"
    elif inconsistent:
        verdict = "patch_inconclusive"
    else:
        verdict = "within_noise"
    return {
        "verdict": verdict,
        "regressions": regressions,
        "shifted": shifted,
        "inconsistent": inconsistent,
    }


def check_formal_inputs(run, plan, order):
    change = json.loads((run / "change.json").read_bytes())
    patch = run / "candidate.patch"
    if (not plan.get("verification_of") or plan["order"] != order
            or plan["protocol"] != formal_protocol(change["action"])
            or (patch.stat().st_size == 0) != (plan["protocol"] == "switch")
            or digest(patch) != plan["submission_patch_sha256"]):
        raise ValueError("复验协议、补丁与测量顺序不匹配")
    if plan["protocol"] == "switch":
        arms = json.loads((run / "arms.json").read_bytes())
        if arms["reference"] != arms["B0"] or arms["B0"] != plan["baseline"] or arms["B0"] == arms["B1"]:
            raise ValueError("空补丁复验的原始基线与关闭配置必须一致，开启配置必须不同")


def _check_sequence(run, plan, path):
    protocol = plan.get("protocol", "legacy")
    sequence = schedule(plan["blocks"], protocol)
    if protocol != "legacy":
        check_formal_inputs(run, plan, sequence)
    parity = None
    for label in sequence[1:]:
        check = compare(path("R0"), path(label), plan)
        if check["mismatches"]:
            if candidate(label):
                verdict = "reject_tokens"
            elif label == "R1":
                verdict = "unstable_reference"
            elif label == "AA0" or (protocol == "patch" and label == "00-0-B0"):
                verdict = "patch_tokens"
            else:
                verdict = "unstable_baseline"
            return dict(check, stopped_at=label, verdict=verdict)
        if label == "R1":
            parity = baseline_check(run, plan)
            if parity["verdict"] != "within_noise":
                return dict(check, stopped_at=label, verdict=parity["verdict"], baseline_check=parity)
    return parity if parity is not None else baseline_check(run, plan)


def evaluate(run, plan):
    """Check all token streams against the clean reference before judging speed."""

    def path(label):
        return run / f"{label}.jsonl"

    if plan["mode"] == "replay":
        return compare(path("B0"), path("B1"), plan)
    protocol = plan.get("protocol", "legacy")
    parity = _check_sequence(run, plan, path)
    if "stopped_at" in parity:
        return parity
    noise = {k: max(v, parity["reference_noise"].get(k, 0)) for k, v in parity["off_noise"].items()}
    pairs = []
    for i in range(plan["blocks"]):
        for j in (0, 1):
            left, right = _off_label(protocol, i, j), f"{i:02d}-{j}-B1"
            pairs.append(dict(compare(path(left), path(right), plan), baseline=left, candidate=right))
    med = {k: stats.median(p["median"][k] for p in pairs) for k in noise}
    effects = {k: gain(k, v) for k, v in med.items()}
    primary = plan["primary"]
    # Count independent ABBA blocks, not requests or rounds within a process.
    blocks = [
        stats.mean(gain(primary, p["median"][primary]) for p in pairs[i : i + 2])
        for i in range(0, len(pairs), 2)
    ]
    wins = sum(_above_noise(b, noise[primary]) for b in blocks)
    n = len(blocks)
    sign_p = sum(math.comb(n, k) for k in range(wins, n + 1)) / 2**n
    regressions = [k for k, v in effects.items() if _above_noise(-v, noise[k])]
    if regressions:
        verdict = "regression"
    elif not _above_noise(abs(effects[primary]), noise[primary]):
        verdict = "within_noise"
    elif not all(gain(primary, p["median"][primary]) > 0 for p in pairs):
        verdict = "needs_retest"
    else:
        verdict = "review_signal"
    return {
        "scope": "in_process_diagnostic",
        "mode": "live",
        "acceptance_passed": None,
        "default_on": False,
        "verdict": verdict,
        "primary": primary,
        "noise": noise,
        "calibration": parity["off_calibration"],
        "baseline_check": parity,
        "median": med,
        "gains": effects,
        "regressions": regressions,
        "pairs": pairs,
        "block_gains": blocks,
        "sign_test_p": sign_p,
        "requests": sum(p["requests"] for p in pairs),
        "mismatches": [],
        "attribution": "unverified",
    }


GDN_DECODE = "qwen35_gdn_decode_preprocess"
DECODE_FLAGS = (GDN_DECODE, "VLLM_HUST_GDN_DECODE_PREPROCESS")


def check_graph(run: Path, path: Path) -> None:
    """Reject a capture whose graph differs from the manifest-bound R0 graph."""
    reference = run / "R0.graph.json"
    if not matching_graphs(reference, path / "profile.graph.json") or json.loads(
        (run / "manifest.json").read_bytes()
    ).get(reference.name) != digest(reference):
        raise ValueError(f"{path.name} 归因采集缺少图配置或与正式 R0 的图配置不一致")


def _gdn_rank_context(run, manifest_sha256, flag):
    # Keep the workload identity identical to the one used by the L4 producer.
    from hub_records import workload_sha256

    validate_files(run, {"manifest.json": manifest_sha256})
    manifest = json.loads((run / "manifest.json").read_bytes())
    validate_files(run, {k: manifest[k] for k in ("plan.json", "result.json", "candidate.patch", "R0.jsonl")})
    plan = json.loads((run / "plan.json").read_bytes())
    with (run / "R0.jsonl").open() as source:
        ref = json.loads(source.readline())
    tokens = [r["tokens"] for r in ref["requests"]]
    if ref["round"] != 0 or len(tokens) != plan["batch"]:
        raise ValueError("GDN 归因需要正式 R0 首轮完整请求")
    reference = {"l4_round": 0, "requests_per_arm": len(tokens), "prompt_sha256": ref["prompt_sha256"],
                 "ordered_token_lists_sha256": hashlib.sha256(json.dumps(tokens).encode()).hexdigest()}
    env = plan["environment"]
    mapping = env["runtime"]["logical_to_physical"]
    devices = [mapping[d] for d in plan["devices"].split(",")]
    if len(devices) != 2 or len(set(devices)) != 2:
        raise ValueError("GDN 逐卡设备映射无效")
    if plan.get("combination"):
        (submission,) = [part["id"] for part in plan["combination"] if part["flag"] == flag]
    elif flag in DECODE_FLAGS:
        submission = plan.get("verification_of")
    else:
        submission = plan["verification_of"]
    identity = {"run_id": run.name, "submission_id": submission, "flag": flag,
                "manifest_sha256": manifest_sha256, "result_sha256": manifest["result.json"],
                "patch_sha256": manifest["candidate.patch"], "workload_sha256": workload_sha256(plan),
                "model_config_sha256": env["model_files"]["config.json"]}
    return [dict(identity, rank=i, physical_device=device) for i, device in enumerate(devices)], reference


def _decode_capture(run, plan, identity, arm, settings, reference):
    path = run.parent / ".l4" / run.name / arm
    if path.resolve() != run.parent.resolve() / ".l4" / run.name / arm:
        raise ValueError("GDN 采集路径不接受符号链接")
    files = json.loads((path / "inputs.json").read_bytes())
    sha = digest(path / "inputs.json")
    if evidence_files(path) != {**files, "inputs.json": sha}:
        raise ValueError("GDN 采集文件与原始清单不一致")
    q = json.loads((path / "plan.json").read_bytes())
    if (
        q != profile_plan(plan, identity, arm, settings)
        or json.loads((path / "profile.settings.json").read_bytes()) != settings
    ):
        raise ValueError("采集与正式复验的开关或绑定不一致")
    check_launch(path, "profile", q)
    check_graph(run, path)
    check_round(reference, json.loads((path / "profile-rounds.jsonl").read_bytes()), q)
    return sha


def decode_originals(run: Path, manifest_sha256: str, flag: str) -> tuple[list[dict], dict]:
    """Recompute both Decode rank receipts and R0 output identity. Never update a saved vote."""
    identities, reference = _gdn_rank_context(run, manifest_sha256, flag)
    manifest = json.loads((run / "manifest.json").read_bytes())
    plan = json.loads((run / "plan.json").read_bytes())
    arms = json.loads((run / "arms.json").read_bytes())
    validate_files(run, {name: manifest[name] for name in ("arms.json", "change.json")})
    gdn_decode_l4.check_settings(plan, flag, arms, json.loads((run / "change.json").read_bytes()))
    if (
        manifest["candidate.patch"] != hashlib.sha256(b"").hexdigest()
        or plan.get("submission_patch_sha256", manifest["candidate.patch"])
        != manifest["candidate.patch"]
        or plan["order"] != schedule(plan["blocks"], plan.get("protocol", "legacy"))
    ):
        raise ValueError("GDN Decode 复用需要空补丁和原测量顺序")
    check_measurement_arms(run, plan, arms, manifest)
    with (run / "R0.jsonl").open() as source:
        first = json.loads(source.readline())
    root = run.parent / ".l4" / run.name
    if plan.get("combination"):
        source = json.loads((root / "B0/plan.json").read_bytes())["environment"]["source"]
        plan = relocated(plan, source)
    inputs = {
        arm: _decode_capture(run, plan, identities[0], arm, arms[arm], first)
        for arm in gdn_decode_l4.ARMS
    }
    if inputs != json.loads((root / "captured.json").read_bytes()):
        raise ValueError("GDN 双臂采集摘要不匹配")
    observed = gdn_decode_l4.observed_ranks(root, plan, inputs)
    return [dict(i, **o) for i, o in zip(identities, observed, strict=True)], reference


def _gdn_step_layout(block, arm):
    steps = block["steps"]
    if not isinstance(steps, list) or not steps:
        raise ValueError("GDN 缺少逐步记录")
    layout = []
    hits = fallback = 0
    for step in steps:
        expected, active = step["expected_layers"], step["hits"]
        missed = step["fallback"] if arm == "B1" else 0
        if (any(type(n) is not int or n < 0 for n in (expected, active, missed))
                or not expected or active > expected or (arm == "B1" and active + missed != expected)):
            raise ValueError("GDN 单步命中或回退计数与预期层数不一致")
        layout.append(expected)
        hits += active
        fallback += missed
    totals = block["totals"]
    if (sum(layout) != totals["expected"] or hits != totals["hits"]
            or (arm == "B1" and fallback != totals["fallback"])):
        raise ValueError("GDN 逐步计数与逐卡总数不一致")
    return layout


def _check_gdn_rank(path, identity, reference, row, numerical_passed):
    doc = json.loads(path.read_bytes())
    for data, expected in ((doc, identity), (doc["numerical"], reference)):
        observed = {k: data[k] for k in expected}
        if json.dumps(observed, sort_keys=True) != json.dumps(expected, sort_keys=True):
            raise ValueError("GDN 逐卡原件身份或采集窗口不匹配")
    summary = {k: row[k] for k in ("shape", "expected", "B0", "B1", "fallback", "duration_us")}
    if json.dumps(doc["summary"], sort_keys=True) != json.dumps(summary, sort_keys=True):
        raise ValueError("GDN 逐卡摘要与原件不一致")
    off, on = doc["B0"]["totals"], doc["B1"]["totals"]
    counts = (off["expected"], on["expected"], off["hits"], on["hits"], on["fallback"])
    if (any(type(n) is not int for n in counts)
            or counts != (row["expected"], row["expected"], row["B0"], row["B1"], row["fallback"])):
        raise ValueError("GDN 逐卡原件计数不一致")
    layout = _gdn_step_layout(doc["B0"], "B0")
    if layout != _gdn_step_layout(doc["B1"], "B1"):
        raise ValueError("GDN 两臂的步数或逐步预期层数不一致")
    numerical = doc["numerical"]
    counts = [numerical[k] for k in ("formal_mismatches", "B0_vs_R0", "B1_vs_R0", "B1_vs_B0")]
    if numerical_passed and (numerical["change_numerical_passed"] is not True
                             or any(type(n) is not int or n != 0 for n in counts)):
        raise ValueError("GDN 逐卡原件数值检查不通过")
    return layout


def rank_hit(row: dict) -> bool:
    """Validate shared rank fields and return full activation. Invalid evidence raises ValueError."""
    if not isinstance(row, dict) or not row.get("sha256"):
        raise ValueError("无效归因证据")
    shape = row.get("shape")
    if not isinstance(shape, list) or not shape or any(type(v) is not int or v < 1 for v in shape):
        raise ValueError("无效归因形状")
    for key in ("expected", "B0", "B1", "fallback"):
        if type(row.get(key)) is not int or row[key] < 0:
            raise ValueError("无效归因计数")
    if row["expected"] == 0:
        raise ValueError("无效归因预期次数")
    if row["B1"]:
        positive(row.get("duration_us"))
    return row["B0"] == 0 and row["B1"] == row["expected"] and row["fallback"] == 0


def _attribution_context(flag, manifest_sha256, run_dir, evidence_dir):
    if evidence_dir is None or flag not in ("qwen35_gdn_prefill_fused", *DECODE_FLAGS):
        return None
    run = Path(run_dir or evidence_dir)
    try:
        if flag in DECODE_FLAGS:
            return decode_originals(run, manifest_sha256, flag)
        return _gdn_rank_context(run, manifest_sha256, flag)
    except (KeyError, TypeError, OSError) as exc:
        raise ValueError("缺少 GDN 正式测量清单、逐卡采集或设备身份") from exc


def assess_attribution(
    result: dict,
    record: dict,
    manifest_sha256: str,
    flag: str,
    *,
    evidence_dir: Path | None = None,
    saved_verdict: str | None = None,
    run_dir: Path | None = None,
) -> tuple[str, bool]:
    """Recompute L4. Intake, advancement and export have originals; historical stats may not."""
    if result["mode"] != "live" or result["mismatches"]:
        raise ValueError("未得到有效实机测量")
    if record["manifest_sha256"] != manifest_sha256 or record["flag"] != flag:
        raise ValueError("归因证据不属于本次测量")
    if set(record["ranks"]) != {"0", "1"}:
        raise ValueError("需要两卡证据")
    hit = True
    files = set()
    context = _attribution_context(flag, manifest_sha256, run_dir, evidence_dir)
    gdn_layout = None
    for rank, r in record["ranks"].items():
        if not isinstance(r.get("file"), str) or not r["file"]:
            raise ValueError("无效逐卡文件名")
        relative = Path(r["file"])
        if relative.is_absolute() or ".." in relative.parts:
            raise ValueError("逐卡文件须位于归因目录内")
        # Historical statistics may only have the saved paths. At intake also detect aliases.
        identity = relative
        if evidence_dir is not None:
            base = Path(evidence_dir).resolve()
            path = (base / relative).resolve(strict=True)
            if not path.is_relative_to(base) or not path.is_file() or digest(path) != r["sha256"]:
                raise ValueError("无效归因证据")
            stat = path.stat()
            identity = (stat.st_dev, stat.st_ino)
        if identity in files:
            raise ValueError("两卡必须使用独立的逐卡文件")
        files.add(identity)
        hit &= rank_hit(r)
        if context is not None:
            identities, reference = context
            try:
                layout = _check_gdn_rank(path, identities[int(rank)], reference, r, record["numerical_passed"])
                if gdn_layout is not None and layout != gdn_layout:
                    raise ValueError("GDN 两卡的步数或逐步预期层数不一致")
                gdn_layout = layout
            except (KeyError, TypeError, json.JSONDecodeError) as exc:
                raise ValueError("GDN 逐卡原件缺少必需字段或格式无效") from exc
    verdict = result["verdict"] if hit else "not_activated"
    if verdict == "review_signal":
        verdict = "verified_faster" if confirmation_signal(result) else "needs_retest"
        # Re-reading a historical attestation must not upgrade its original decision.
        if saved_verdict == "needs_retest" and result["sign_test_p"] > 0.05:
            verdict = saved_verdict
    if record["numerical_passed"] is not True:
        verdict = "correctness_failed"
    if evidence_dir is None and flag in DECODE_FLAGS and verdict != saved_verdict:
        raise ValueError("GDN Decode 缺少原件，只能复核已保存的判定")
    return verdict, hit
