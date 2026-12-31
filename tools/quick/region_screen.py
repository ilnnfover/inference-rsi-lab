"""Screen isolated optimizations on identical fixed scenarios. Local Quick diagnostics only."""

import argparse
import hashlib
import json
import tempfile
import time
from contextlib import ExitStack
from pathlib import Path

import lab
from rsi_lab import hub
from rsi_lab.core import catalog
from tools.matrix import profile_matrix
from tools.matrix.pipeline_matrix import workloads
from tools.quick import quick_graphs
from tools.quick import quick_submissions as quick


def candidates(ids, switches):
    groups, pin = quick.load_groups(ids, True) if ids else ([], catalog.read("baseline"))
    if not (groups or switches):
        raise ValueError("至少指定一个提交或上游开关")
    active = hub.active_verifications(hub.HUB)
    promoted = catalog.promotions()
    entries = []
    for subs, path in groups:
        sub = subs[0]
        sid = sub["submission_id"]
        if len(subs) != 1:
            raise ValueError("同一份补丁与开关只需提供一个提交编号")
        task = hub.get_task(sub["task_id"])
        if (sub["change"].get("numerical_passed") is not True or sid in active
                or task.get("promoted_submission") not in (None, sid)):
            raise ValueError(f"{sid} 缺少数值测试、正在复验或已有其他晋升版本")
        if sid in promoted:
            lab._combination([sid], hub.HUB)
        else:
            catalog.review(lab.ENGINE, sub["diagnosis"], sub["change"], sub["workload"]["phase"],
                           verification_patch_sha256=sub["patch_sha256"] if sub.get("patch_bytes") else None)
        entries.append(({"submission_id": sid, "promoted": sid in promoted,
                         "binding_sha256": sub.get("binding_sha256") or sub["patch_sha256"],
                         "flag": sub["flag"], "patch_sha256": sub["patch_sha256"]}, path))
    upstream = {item["id"]: item for item in catalog.read("upstream")}
    for name in switches:
        item = upstream.get(name)
        if not item or not item["flags"] or name in pin["enabled"]:
            raise ValueError(f"{name} 并非可用的上游优化开关")
        entry = {"upstream": name, "flag": item["flags"][0], "patch_sha256": hashlib.sha256(b"").hexdigest()}
        entries.append((entry, None))
    if len({entry["flag"] for entry, _ in entries}) != len(entries):
        raise ValueError("每个开关只能测试一次")
    return entries, pin


def screen(ids, switches, cases, devices, execute=False, *, compact_text=False, workspace=None):
    """Bind the same read-only parent for planning, both controls and every candidate."""
    with lab.profile_parent(workspace) as parent:
        if "r11" in parent:
            raise ValueError("R11 不使用开发版区域预筛，请用 lab.py r11 screen")
        return _screen(ids, switches, cases, devices, execute, compact_text, parent)


def _screen(ids, switches, cases, devices, execute, compact_text, parent):
    device_ids = lab._parse_tp2_devices(devices)
    engine = lab.engine_config()
    matrix = workloads(cases, engine)
    entries, pin = candidates(ids, switches)
    if compact_text:
        if engine.get("safetensors_load_strategy") or engine.get("model_loader_extra_config"):
            raise ValueError("精简纯文本预筛需要默认的 Safetensors 加载配置")
        engine = quick_graphs.compact_engine(
            dict(engine, language_model_only=True, safetensors_load_strategy="lazy"), matrix)
    batch = {
        "scope": "region_screen", "acceptance_passed": None, "devices": devices, "engine": engine,
        "baseline": catalog.switches(), "workloads": matrix, "candidates": [e for e, _ in entries],
        "engine_starts": len(entries) + 2, "shared_baseline": True, "comparisons": len(entries) * len(matrix),
    }
    batch["parent"] = parent
    if compact_text:
        batch.update(fast_start=True, quick_compile_cache=False,
                     compact_graphs=engine["compilation_config"]["cudagraph_capture_sizes"])
    if not execute:
        return batch
    cfg = lab.NODE_CFG
    root = lab.RUNS / ".regions"
    root.mkdir(parents=True, exist_ok=True)
    folder = Path(tempfile.mkdtemp(prefix="trial-", dir=root))
    print(folder, flush=True)
    common = {
        "mode": "live", "quick": True, "region_screen": True, "node": lab.node.identity(cfg),
        "parent": batch["parent"],
        "devices": devices, "engine": engine, "baseline": batch["baseline"], "sweep": folder.name,
        "screen_script_sha256": lab.digest(Path(quick.__file__)),
        "region_script_sha256": lab.digest(Path(__file__)),
        "runtime_env_sha256": lab.digest(Path(cfg["runtime_env"])),
    }
    if compact_text:
        # Switches may alter the process environment. Inspect the model in each arm.
        common["quick_compile_cache"] = False
        common["compact_graphs"] = {name: lab.digest(Path(__file__).with_name(name))
                                    for name in ("quick_graphs.py", "quick_graph_worker.py")}
    with lab.record_failure(folder, "region-screen"), ExitStack() as stack:
        lab.save(folder / "batch.json", batch)
        groups = []
        for index, (entry, path) in enumerate(entries):
            ws = stack.enter_context(lab.node.temporary_workspace("region-", pin, cfg=cfg, seed_repo=lab.ENGINE))
            dest = folder / f"candidate-{index:02d}"
            for i in range(len(matrix)):
                (dest / str(i)).mkdir(parents=True)
            if path is None:
                path = dest / "upstream.patch"
                path.touch(exist_ok=False)
            groups.append(quick.candidate_arm(dest, dict(common, origin=entry), ws.engine, matrix, entry["flag"],
                                              path, entry["patch_sha256"], shared=True))
        clean = stack.enter_context(lab.reference_source(groups[0].plan, engine=groups[0].engine))
        baseline = quick.reference(folder / "baseline", common, clean, matrix, ["R0", "R1"])
        for group in groups:
            group.check()
            if group.plan["environment"] != dict(baseline.plan["environment"], source=str(group.engine)):
                raise ValueError("候选环境不同，无法共享基线")
        owner = dict(common["node"], run=folder.name, sweep=folder.name, stage="region-screen", scope="experiment")
        with lab.node.acquire_devices(device_ids, owner, cfg["locks_dir"]):
            start = time.monotonic()
            try:
                rows, wall, graphs = quick.measure(folder, groups, baseline, None, clean, True)
            finally:
                elapsed = time.monotonic() - start
                lab.save(folder / "cost.json", {"total_wall_s": elapsed, "total_card_minutes": elapsed / 30})
        lab.save(folder / "summary.json", dict(batch, **lab.read(folder / "cost.json"),
                                                pair_wall_s=wall, graph_sha256=graphs, rows=rows))
        lab.save(folder / "manifest.json", lab.evidence_files(folder))
    return {"trial": str(folder), "parent": parent, "engine_starts": batch["engine_starts"], "total_card_minutes": elapsed / 30}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--submission", action="append", default=[])
    parser.add_argument("--switch", action="append", default=[], help="registry/upstream.json 中的优化编号")
    parser.add_argument("--devices", required=True)
    parser.add_argument("--workspace", help="指定只读父工作区，省略时沿用当前基线")
    parser.add_argument("--cases", nargs="+", choices=profile_matrix.FIXED, required=True)
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--compact-text", action="store_true",
                        help="固定纯文本预筛使用按需加载、无磁盘编译缓存和按负载精简的图档位")
    args = parser.parse_args()
    result = screen(args.submission, args.switch, args.cases, args.devices, args.execute,
                    compact_text=args.compact_text, workspace=args.workspace)
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
