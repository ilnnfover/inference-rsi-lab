"""Route each fixed profiling workload to a compatible, verified local baseline."""

import argparse
import json
from contextlib import nullcontext

import catalog
import evidence
import hub
import lab
import node
from tools import profile_matrix


def context(workspace):
    return lab.local_parent(workspace) if workspace else nullcontext()


def check_layer(name, devices):
    """Reconcile the installed commit with the combination and its actual parent."""
    with lab.local_parent(name):
        engine = lab.ENGINE
        data = lab.read(engine.parent / "baseline-source.json")
        source, records = data["source"], data["evidence"]
        run = lab.RUNS / node.sanitize_id(source["run"], "run")
        plan = lab.read(run / "plan.json")
        env = plan["environment"]
        graph = run / "R0.graph.json"
        manifest = lab.read(run / "manifest.json")
        if (source["manifest"] != lab.digest(run / "manifest.json")
                or not {"plan.json", "candidate.patch", "arms.json", "result.json"} <= manifest.keys()
                or source["parts"] != plan["combination"] or not source["parts"]
                or source["base_commit"] != env["commit"] or source["host"] != env["host_commit"]
                or source["patch_sha256"] != lab.digest(run / "candidate.patch")
                or source["attribution_sha256"] != hub.canonical_sha256(records)
                or plan["mode"] != "live" or plan.get("quick") or plan["order"] != evidence.schedule(plan["blocks"])):
            raise ValueError(f"{name} 的组合来源与清单不匹配")
        if (lab.git(engine, "status", "--porcelain").strip()
                or lab.git(engine, "rev-parse", "HEAD^").decode().strip() != source["base_commit"]
                or lab.git(engine, "rev-parse", "HEAD^{tree}").decode().strip() != source["tree"]
                or lab.git(engine, "diff", "--binary", "HEAD^", "HEAD") != (run / "candidate.patch").read_bytes()):
            raise ValueError(f"{name} 源码有改动或与实测补丁不符")
        arms = lab.read(run / "arms.json")
        if catalog.switches() != arms["B1"]:
            raise ValueError(f"{name} 开关与实测 B1 不符")
        flags = [part["flag"] for part in source["parts"]]
        result = lab.validate_result(run)
        if not evidence.confirmation_signal(result, plan["blocks"]) or set(records) != set(flags):
            raise ValueError(f"{name} 缺少正式组合信号或逐开关归因")
        for flag, record in records.items():
            verdict, _ = evidence.assess_attribution(result, record, source["manifest"], flag, evidence_dir=run)
            if verdict != "verified_faster":
                raise ValueError(f"{name} 逐卡归因不通过 {flag}")
        for arm in plan["order"]:
            key = "reference" if arm in ("R0", "R1") else "B1" if evidence.candidate(arm) else "B0"
            if (f"{arm}.graph.json" not in manifest or f"{arm}.settings.json" not in manifest
                    or f"{arm}.jsonl" not in manifest or lab.read(run / f"{arm}.settings.json") != arms[key]
                    or not evidence.matching_graphs(graph, run / f"{arm}.graph.json")):
                raise ValueError(f"{name} 缺少已绑定且一致的实测图或开关")
        current = lab.snapshot({"engine": lab.engine_config()})
        compatible = (
            devices == plan["devices"] and plan["engine"] == lab.engine_config()
            and all(current[k] == env[k] for k in ("model_files", "weights_stat", "runner", "launcher"))
            and all(current["runtime"][k] == env["runtime"][k]
                    for k in ("versions", "extensions", "logical_to_physical"))
            and all(node.identity(lab.NODE_CFG)[k] == plan["node"][k] for k in ("node_id", "hardware_tag"))
        )
    parent = env.get("local_parent")
    with context(parent):
        parts, _, wl = lab._combination([p["id"] for p in source["parts"]], hub.HUB, local_only=True)
        if (catalog.read("baseline")["development"] != source["base_commit"] or parts != source["parts"]
                or hub.workload_sha256(wl) != hub.workload_sha256(plan)
                or arms != {"reference": catalog.switches(), "B0": catalog.switches(flags),
                            "B1": catalog.switches(flags, True)} or plan["baseline"] != arms["reference"]):
            raise ValueError(f"{name} 的晋升证据或父基线不符")
    return {
        "workspace": name, "parent": parent, "scenario": hub.scenario(plan), "compatible": compatible,
        "commit": source["development"], "run": run.name, "graph": lab.read(graph), "settings": arms["B1"],
    }


def routes(names, rows, devices):
    if not names or len(names) != len(set(names)) or lab.NODE_CFG.get("local_parent"):
        raise ValueError("请从原始基线指定不重复的本机父工作区")
    lab._parse_tp2_devices(devices)
    layers = {}
    for name in names:
        while name and name not in layers:
            layers[name] = check_layer(name, devices)
            name = layers[name]["parent"]
    choices = []
    for row in rows:
        eligible = []
        for layer in layers.values():
            chain = []
            head = layer
            while head:
                if head["workspace"] in chain:
                    raise ValueError("父工作区循环引用")
                chain.append(head["workspace"])
                if (not head["compatible"] or head["scenario"] != row or head["graph"] != layer["graph"]):
                    break
                head = layers.get(head["parent"])
            else:
                eligible.append((len(chain), layer))
        # Prefer the deepest verified chain. Explicit input order breaks ties.
        chosen = max(eligible, key=lambda pair: pair[0])[1] if eligible else None
        choices.append(chosen)
    return choices


def scenarios(prefix, cases, like):
    if like:
        plan = lab.read(lab.RUNS / node.sanitize_id(like, "run") / "plan.json")
        if plan["mode"] != "live" or plan.get("quick"):
            raise ValueError("--like 只接受单场景实机计划")
        return [(node.sanitize_id(prefix, "run"), hub.scenario(plan))]
    result = []
    for row in profile_matrix.scenarios(prefix, cases, lab.engine_config()):
        primary = "ttft_s" if row["phase"] == "prefill" else "tpot_s"
        scenario = hub.scenario(dict(row, primary=primary, rounds=7, blocks=1, noise_floor=.01))
        result.append((row["run"], scenario))
    return result


def profile(run, row, devices, choice, csv, msagent):
    workspace = choice["workspace"] if choice else None
    fixed = {k: v for k, v in row.items() if v is not None}
    args = profile_matrix.fixed_args(dict(fixed, run=run), devices, csv)
    args.extend(["--primary", row["primary"]])
    # A preceding case may have occupied the devices for several minutes.
    if choice and routes([workspace], [row], devices) != [choice]:
        raise ValueError("工作区在预检后已变化")
    with context(workspace), node.workspace_guard(lab.ENGINE, lab.NODE_CFG):
        if choice and (catalog.switches() != choice["settings"]
                       or catalog.read("baseline")["development"] != choice["commit"]):
            raise ValueError("工作区在预检后已变化")
        lab._main(args, capture_only=True)
        folder = lab.RUNS / run
        with lab.record_failure(folder, "profile"):
            plan = lab.read(folder / "plan.json")
            if (hub.scenario(plan) != row or plan["environment"].get("local_parent") != workspace
                    or plan["devices"] != devices or plan["baseline"] != catalog.switches()
                    or lab.read(folder / "profile.settings.json") != plan["baseline"]
                    or choice and lab.read(folder / "profile.graph.json") != choice["graph"]):
                raise ValueError("实际采集与选中的工作区、负载或图配置不符")
            lab.complete_profile(folder, csv)
        if msagent:
            lab._main(["diagnose", run])


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("prefix")
    parser.add_argument("--parent", action="append", required=True)
    parser.add_argument("--devices", required=True)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--cases", nargs="+", choices=profile_matrix.FIXED)
    source.add_argument("--like")
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--csv", action="store_true")
    parser.add_argument("--msagent", action="store_true")
    args = parser.parse_args(argv)
    items = scenarios(args.prefix, args.cases, args.like)
    if args.execute and any((lab.RUNS / run).exists() for run, _ in items):
        raise ValueError("已有实验使用所选编号")
    choices = routes(args.parent, [row for _, row in items], args.devices)
    for (run, row), choice in zip(items, choices, strict=True):
        print(json.dumps({
            "run": run, "scenario": row, "workspace": choice["workspace"] if choice else None,
            "verified_by": choice["run"] if choice else None,
            "commit": choice["commit"] if choice else catalog.read("baseline")["development"],
        }, ensure_ascii=False), flush=True)
    if args.execute:
        for (run, row), choice in zip(items, choices, strict=True):
            profile(run, row, args.devices, choice, args.csv, args.msagent)


if __name__ == "__main__":
    main()
