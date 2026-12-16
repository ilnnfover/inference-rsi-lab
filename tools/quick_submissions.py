"""Quick-only screening. Share clean references across isolated patches on one TP2 pair."""

import argparse
import json
import re
import shutil
import tempfile
import time
from contextlib import ExitStack, nullcontext
from dataclasses import dataclass
from pathlib import Path

import lab
from evidence import matching_graphs
from tools import quick_graphs, startup


def group_key(sub):
    return tuple(sub[k] for k in ("patch_sha256", "flag", "base_commit", "host_commit"))


def pending_groups():
    """Suggest groups only. Validate the complete submission before launching."""
    groups = {}
    for row in lab.hub.board()["mode_c_verification_queue"]:
        sid = row["submission_id"]
        sub, _ = lab.hub.load_submission(sid)
        groups.setdefault(group_key(sub), []).append(sid)
    return [
        {"flag": key[1], "submissions": ids, "separate_quick_starts": 2 * len(ids), "grouped_starts": 2}
        for key, ids in groups.items()
    ]


def load_groups(ids, shared):
    if not ids or len(set(ids)) != len(ids):
        raise ValueError("请提供不重复的提交编号")
    groups = {}
    pin = lab.catalog.read("baseline")
    for sid in ids:
        sub, path = lab.hub.load_submission(sid)
        if sub.get("schema_version", 1) < 3:
            raise ValueError("预筛需要包含证据绑定的提交")
        task = lab.hub.get_task(sub["task_id"])
        lab.hub.check_baseline(task)
        if sub["base_commit"] != pin["development"] or sub["host_commit"] != pin["host"]:
            raise ValueError("预筛提交与当前引擎或宿主基线不一致")
        lab.hub.validate_submission_change(sub["change"])
        if sub["change"].get("flag") != sub["flag"]:
            raise ValueError("预筛开关与提交不一致")
        lab.hub.assert_workload_matches(task, sub["workload"], context="预筛")
        groups.setdefault(group_key(sub), ([], path))[0].append(sub)
    if not shared and len(groups) > 1:
        raise ValueError("只能在相同基线、补丁和开关下复用引擎")
    return list(groups.values()), pin


@dataclass
class ArmSet:
    folder: Path
    engine: Path
    plan: dict
    patch: bytes

    @property
    def workloads(self):
        return self.plan["screen_workloads"]

    def check(self):
        if "early_spawn" in self.plan:
            lab.validate_files(Path(__file__).parent, self.plan["early_spawn"])
        if "compact_graphs" in self.plan:
            lab.validate_files(Path(__file__).parent, self.plan["compact_graphs"])
        if (
            lab.snapshot(self.plan, engine=self.engine) != self.plan["environment"]
            or lab.digest(Path(__file__)) != self.plan["screen_script_sha256"]
            or lab.digest(Path(lab.NODE_CFG["runtime_env"])) != self.plan["runtime_env_sha256"]
            or lab.git(self.engine, "diff", "--binary", "HEAD") != self.patch
        ):
            raise ValueError("环境或补丁发生变化，停止预筛")


def can_reuse_model_info(engine, baseline, candidate):
    """Limit reuse to operator/config patches with identical process switches."""
    if candidate["env"] != baseline["env"]:
        return False
    paths = lab.git(engine, "diff", "--name-only", "--no-renames", "-z", "HEAD").split(b"\0")
    return all(
        p.startswith(b"tests/") or p == b"vllm_ascend/ascend_config.py"
        or (p.startswith(b"vllm_ascend/ops/") and p.endswith(b".py") and not p.endswith(b"/__init__.py"))
        for p in paths if p
    )


def prepare(folder, common, engine, subs, path, shared):
    workloads = []
    flag = subs[0]["flag"]
    for index, sub in enumerate(subs):
        wl = lab.hub.canonical_workload(sub["workload"])
        review = lab.catalog.review(
            engine, sub["diagnosis"], sub["change"], wl["phase"],
            verification_patch_sha256=sub["patch_sha256"] if sub.get("patch_bytes") else None,
        )
        dest = folder / str(index)
        dest.mkdir(parents=True)
        lab.save(dest / "review.json", review)
        workloads.append(dict(wl, submission_id=sub["submission_id"]))
    plan = dict(
        common, screen_workloads=workloads, rounds=sum(w["rounds"] for w in workloads),
        order=["00-0-B1"] if shared else ["R0", "00-0-B1"], flag=flag,
        patch_sha256=subs[0]["patch_sha256"],
    )
    plan["environment"] = lab.snapshot(plan, engine=engine)
    patch = lab._apply_patch(engine, path, plan["patch_sha256"])
    if flag.startswith("qwen35_"):
        config = (engine / "vllm_ascend/ascend_config.py").read_text()
        if not re.search(rf"^\s*{re.escape(flag)}:\s*bool\s*=\s*False\b", config, re.MULTILINE):
            raise ValueError("补丁未定义默认关闭的开关")
    switches = lab.catalog.switches(flag, True)
    if plan.get("reuse_model_info"):
        plan["reuse_model_info"] = can_reuse_model_info(engine, plan["baseline"], switches)
    if plan.get("early_spawn") and not plan.get("reuse_model_info"):
        raise ValueError("--early-spawn 需要环境开关不变且可复用模型描述的补丁")
    (folder / "candidate.patch").write_bytes(patch)
    lab.save(folder / "plan.json", plan)
    lab.save(folder / "arms.json", {"reference": plan["baseline"], "B1": switches})
    return ArmSet(folder, engine, plan, patch)


def reference(folder, common, clean, workloads, order):
    for index in range(len(workloads)):
        (folder / str(index)).mkdir(parents=True)
    plan = dict(common, shared_reference=True, screen_workloads=workloads,
                rounds=sum(w["rounds"] for w in workloads), order=order)
    plan["environment"] = lab.snapshot(plan, engine=clean)
    lab.save(folder / "plan.json", plan)
    return ArmSet(folder, clean, plan, b"")


def compare_files(a, b, wl):
    return lab.compare(a, b, dict(wl, mode="live"))


def results(folder, plan, references=None):
    rows = []
    prefix_matched = True
    for index, wl in enumerate(plan["screen_workloads"]):
        base = folder / str(index)
        pair = compare_files(base / "R0.jsonl", base / "00-0-B1.jsonl", wl)
        key = wl["primary"]
        row = {
            **({"case": wl["case"]} if plan.get("pipeline") else {"submission_id": wl["submission_id"]}),
            "phase": wl["phase"], "primary": key,
            "requests": pair["requests"], "planned": pair["planned"], "mismatches": pair["mismatches"],
            "gain_vs_R0": None,
        }
        # Each reference path is keyed by the full workload digest. Matching
        # its position at every step also checks the entire preceding order.
        matched = prefix_matched
        completed = pair["requests"] == pair["planned"]
        stable = True
        if references is not None:
            ref = references[lab.hub.workload_sha256(wl)]
            row["graph_matched"] = matching_graphs(
                ref.parent / "R0.graph.json", ref.parent / "R1.graph.json", folder / "00-0-B1.graph.json"
            )
            reference_index = int(ref.name)
            matched = matched and index == reference_index
            drift = compare_files(ref / "R0.jsonl", ref / "R1.jsonl", wl)
            completed = completed and drift["requests"] == drift["planned"]
            delta = None if drift["mismatches"] else drift["median"][key] - 1
            stable = delta is not None and abs(delta) <= wl["noise_floor"] + 1e-12
            row.update(candidate_index=index, reference_index=reference_index,
                       reference_drift=delta, drift_limit=wl["noise_floor"],
                       reference_mismatches=drift["mismatches"], reference_stable=stable)
        row["order_matched"] = matched
        if not stable:
            row["next"] = "unstable_reference"
        elif pair["mismatches"]:
            row["next"] = "inspect_tokens"
        elif references is not None and not row["graph_matched"]:
            row["next"] = "incomparable_graph"
        elif not matched:
            row["next"] = "incomparable_order"
        else:
            # Speculative startup is exploratory even when all six handoffs
            # succeed. A partial fallback can make the two arms asymmetric.
            action = "recheck_standard_spawn" if "early_spawn" in plan else "needs_full_verify"
            row.update(gain_vs_R0=lab.gain(key, pair["median"][key]), next=action)
        prefix_matched = matched and completed
        rows.append(row)
    return rows


def compare_control(control, baseline, variant):
    rows = []
    for i, wl in enumerate(baseline.workloads):
        pair = compare_files(control.folder / str(i) / "R0.jsonl", baseline.folder / str(i) / "R0.jsonl", wl)
        rows.append({"phase": wl["phase"], "requests": pair["requests"], "mismatches": pair["mismatches"]})
    costs = {}
    for name, trial in (("default", control), (variant, baseline)):
        costs[name] = {
            "process_s": lab.read(trial.folder / "R0.command.json")["process_s"],
            "engine_init_s": lab.read(trial.folder / "R0.timing.json")["engine_init_s"],
        }
    return {"workloads": rows, "costs": costs, "tokens_match": all(not r["mismatches"] for r in rows)}


def spawn_status(folder, arm):
    from tools import spawn_entry, startup

    log = folder / f"{arm}.log"
    lines = startup.ANSI.sub("", log.read_text(errors="replace")).splitlines()
    used = sorted(line.split()[-1] for line in lines if "RSI spawn prepared " in line)
    fallback = any("RSI spawn fallback " in line for line in lines)
    complete = not fallback and used == sorted(spawn_entry.TARGETS)
    return {"prepared": used, "fallback": fallback, "complete": complete, "log_sha256": lab.digest(log)}


def measure(folder, groups, baseline, control, clean, shared, pair=None):
    """All plans are frozen before locking. Bind each new result before the next launch."""
    frozen = lab.evidence_files(folder)

    def launch(trial, arm):
        is_ref = arm in ("R0", "R1")
        lab.validate_files(folder, frozen)
        trial.check()
        if trial.plan.get("reuse_model_info") and arm != "R0":
            seed = trial.folder / "R0.modelinfo.json"
            if seed.exists() and seed.relative_to(folder).as_posix() not in frozen:
                raise ValueError("模型描述并非来自本轮干净基线")
        print(f"{lab.now()} {trial.folder.name} {arm}", flush=True)
        with pair.launch(trial, arm) if pair is not None else nullcontext():
            lab.execute(trial.folder, arm, trial.plan, source=clean if is_ref else None,
                        engine=groups[0].engine if is_ref else trial.engine)
        trial.check()
        lab.validate_files(folder, frozen)
        if "early_spawn" in trial.plan:
            log = trial.folder / f"{arm}.log"
            frozen[log.relative_to(folder).as_posix()] = lab.digest(log)
        if "compact_graphs" in trial.plan:
            quick_graphs.check_resolved(trial.plan["engine"], lab.read(trial.folder / f"{arm}.graph.json"))
        if (shared or trial.plan.get("pipeline") or "compact_graphs" in trial.plan) and trial is not control:
            graph = trial.folder / f"{arm}.graph.json"
            frozen[graph.relative_to(folder).as_posix()] = lab.digest(graph)
        if pair is not None:
            receipt = trial.folder / f"{arm}.preparation.json"
            frozen[receipt.relative_to(folder).as_posix()] = lab.digest(receipt)
        for index, wl in enumerate(trial.workloads):
            out = trial.folder / str(index) / f"{arm}.jsonl"
            if arm == "R0":
                compare_files(out, out, wl)
            frozen[out.relative_to(folder).as_posix()] = lab.digest(out)

    if control:
        launch(control, "R0")
    started = time.monotonic()
    launch(baseline, "R0")
    seed = baseline.folder / "R0.modelinfo.json"
    seed_sha = None
    overlap = baseline.plan.get("overlap_model_info")
    if overlap:
        status = startup.parse_log(baseline.folder / "R0.log")
        if not seed.is_file() or not status["model_info_hit"] or status["model_info_wait_s"] is None:
            raise ValueError("缺少 R0 并行检查或模型描述命中记录")
    if (overlap or baseline.plan.get("reuse_model_info")) and seed.is_file():
        seed_sha = lab.digest(seed)
        frozen[seed.relative_to(folder).as_posix()] = seed_sha
        lab.validate_files(folder, frozen)
    if control:
        check_cache = control.plan.get("quick_compile_cache") is True
        comparison = compare_control(control, baseline, "no_compile_cache" if check_cache else "text_only")
        lab.save(folder / ("compile_cache_check.json" if check_cache else "text_check.json"), comparison)
        if not comparison["tokens_match"]:
            name = "关闭编译缓存后的基线" if check_cache else "纯文本基线"
            raise ValueError(f"{name}与默认输出不一致，停止预筛")
    refs = None
    if shared:
        refs = {lab.hub.workload_sha256(w): baseline.folder / str(i) for i, w in enumerate(baseline.workloads)}
    for group in groups:
        if shared:
            if group.plan.get("reuse_model_info") and seed_sha:
                dst = group.folder / seed.name
                with dst.open("xb") as out:
                    out.write(seed.read_bytes())
                frozen[dst.relative_to(folder).as_posix()] = seed_sha
            for index, wl in enumerate(group.workloads):
                src = refs[lab.hub.workload_sha256(wl)] / "R0.jsonl"
                dst = group.folder / str(index) / "R0.jsonl"
                shutil.copyfile(src, dst)
                frozen[dst.relative_to(folder).as_posix()] = frozen[src.relative_to(folder).as_posix()]
        launch(group, "00-0-B1")
    if shared:
        launch(baseline, "R1")
        lab.validate_files(folder, frozen)
    wall = time.monotonic() - started
    rows = [row for group in groups for row in results(group.folder, group.plan, refs)]
    graphs = {name: sha for name, sha in frozen.items() if name.endswith(".graph.json")}
    return rows, wall, graphs


def screen(ids, devices, *, shared=False, text_only=False, check_text=False, reuse_model_info=False,
           compile_cache=None, lazy_weights=False, fast_start=False, tp2_reference=None, compact_graphs=False,
           overlap_model_info=False, early_spawn=False):
    started = time.monotonic()
    if overlap_model_info and (not fast_start or tp2_reference is not None):
        raise ValueError("--overlap-model-info 仅用于 --fast-start，不能与 --tp2-reference 组合")
    if compact_graphs and (not fast_start or tp2_reference is not None):
        raise ValueError("--compact-graphs 仅用于 --fast-start，不能与 --tp2-reference 组合")
    if tp2_reference is not None and (shared or not fast_start):
        raise ValueError("--tp2-reference 仅用于单补丁 --fast-start")
    if early_spawn and (shared or not fast_start or tp2_reference is not None):
        raise ValueError("--early-spawn 仅用于单补丁 --fast-start，不能与 --tp2-reference 组合")
    if fast_start:
        if check_text or compile_cache == "check":
            raise ValueError("--fast-start 不能与单项启动对照混用")
        text_only = reuse_model_info = lazy_weights = True
        compile_cache = "off"
    check_cache = compile_cache == "check"
    if compile_cache not in (None, "off", "check") or (check_cache and check_text):
        raise ValueError("一次只对照一项启动设置，编译缓存对照可与 --text-only 组合")
    device_ids = lab._parse_tp2_devices(devices)
    batches, pin = load_groups(ids, shared)
    cfg = lab.NODE_CFG
    root = lab.RUNS / ".quick" / ("shared" if shared else "submissions")
    root.mkdir(parents=True, exist_ok=True)
    folder = Path(tempfile.mkdtemp(prefix="trial-", dir=root))
    print(folder, flush=True)
    default_engine = lab.engine_config()
    if default_engine["enable_prefix_caching"]:
        raise ValueError("复用引擎预筛需要禁用前缀缓存")
    if lazy_weights:
        if default_engine.get("safetensors_load_strategy") or default_engine.get("model_loader_extra_config"):
            raise ValueError("按需读取需要默认的 Safetensors 加载配置")
        default_engine = dict(default_engine, safetensors_load_strategy="lazy")
    common = {
        "mode": "live", "quick": True, "node": lab.node.identity(cfg), "devices": devices,
        "engine": dict(default_engine, language_model_only=True) if text_only or check_text else default_engine,
        "baseline": lab.catalog.switches(), "sweep": folder.name,
        "screen_script_sha256": lab.digest(Path(__file__)),
        "runtime_env_sha256": lab.digest(Path(cfg["runtime_env"])),
    }
    if early_spawn:
        common["early_spawn"] = {name: lab.digest(Path(__file__).with_name(name))
                                 for name in ("spawn_entry.py", "early_spawn.py", "import_workers.py")}
    if compact_graphs:
        workloads = [s["workload"] for subs, _ in batches for s in subs]
        common["engine"] = quick_graphs.compact_engine(common["engine"], workloads)
        common["compact_graphs"] = {name: lab.digest(Path(__file__).with_name(name))
                                    for name in ("quick_graphs.py", "quick_graph_worker.py")}
    if overlap_model_info:
        common["overlap_model_info"] = True
    if reuse_model_info:
        common["reuse_model_info"] = True
    if compile_cache:
        common["quick_compile_cache"] = False
    with lab.record_failure(folder, "quick-submissions"), ExitStack() as stack:
        pair = None
        if tp2_reference is not None:
            from tools import tp2_quick

            pair = tp2_quick.select(tp2_reference, common, batches[0][0])
            if pair is None:
                print("TP2 native fallback:", common["tp2_shards"]["fallback"], flush=True)
        groups = []
        for index, (subs, path) in enumerate(batches):
            ws = stack.enter_context(lab.node.temporary_workspace("screen-", pin, cfg=cfg, seed_repo=lab.ENGINE))
            dest = folder / f"candidate-{index:02d}" if shared else folder
            groups.append(prepare(dest, common, ws.engine, subs, path, shared))
        first = groups[0]
        clean = stack.enter_context(lab.reference_source(first.plan, engine=first.engine))
        baseline = first
        if shared:
            unique = {}
            for group in groups:
                for wl in group.workloads:
                    unique[lab.hub.workload_sha256(wl)] = lab.hub.canonical_workload(wl)
            baseline = reference(folder / "baseline", common, clean, list(unique.values()), ["R0", "R1"])
            lab.save(folder / "batch.json", {
                "groups": [g.folder.name for g in groups], "reference": "baseline",
                "text_check": check_text, "compile_cache_check": check_cache,
                "order": ["R0", *(g.folder.name for g in groups), "R1"],
            })
        control = None
        if check_text or check_cache:
            settings = dict(common, reuse_model_info=False)
            if check_text:
                settings["engine"] = default_engine
            else:
                settings["quick_compile_cache"] = True
            control = reference(folder / "default", settings, clean, baseline.workloads, ["R0"])
        for group in groups:
            expected = dict(baseline.plan["environment"], source=str(group.engine))
            if group.plan["environment"] != expected:
                raise ValueError("候选环境不同，无法共享基线")
        owner = dict(common["node"], run=folder.name, sweep=folder.name, stage="quick-submissions", scope="experiment")
        with lab.node.acquire_devices(device_ids, owner, cfg["locks_dir"]):
            start = time.monotonic()
            with pair if pair is not None else nullcontext():
                rows, wall, graphs = measure(folder, groups, baseline, control, clean, shared, pair)
            occupied = time.monotonic() - start
    summary = {
        "scope": "quick_screen", "acceptance_passed": None, "workloads": rows,
        "engine_starts": len(groups) + 1 + int(shared) + int(control is not None),
        "separate_quick_starts": 2 * len(ids), "grouped_starts": 2 * len(groups),
        "text_only": text_only or check_text, "shared_baseline": shared,
        "pair_wall_s": wall, "pair_card_minutes": wall / 30, "total_wall_s": occupied,
        "total_card_minutes": occupied / 30,
    }
    if shared or compact_graphs:
        summary["graph_sha256"] = graphs
    if compact_graphs:
        summary["compact_graphs"] = common["engine"]["compilation_config"]["cudagraph_capture_sizes"]
    if overlap_model_info:
        summary["overlap_model_info"] = True
    if reuse_model_info:
        summary["model_info_eligible"] = [g.folder.name for g in groups if g.plan["reuse_model_info"]]
    if compile_cache:
        summary.update(quick_compile_cache=False, compile_cache_check=check_cache)
    if lazy_weights:
        summary["safetensors_load_strategy"] = "lazy"
    if fast_start:
        summary["fast_start"] = True
    if early_spawn:
        arms = {arm: spawn_status(folder, arm) for arm in first.plan["order"]}
        summary["early_spawn"] = {"arms": arms, "complete": all(row["complete"] for row in arms.values())}
    if tp2_reference is not None:
        summary["tp2_shards"] = dict(common["tp2_shards"], used=False)
        if pair is not None:
            summary["tp2_shards"].update(used=not pair.results["parallel"].get("fallback"), arms=pair.results)
    # Also count submission validation, workspace setup, lock wait and cleanup.
    # total_wall_s remains device occupancy for compatibility with cost reports.
    summary["time_to_result_s"] = time.monotonic() - started
    lab.save(folder / "quick.json", summary)
    print(json.dumps(summary, indent=2))
    return folder


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("submissions", nargs="*")
    parser.add_argument("--devices", help="two logical NPU IDs, e.g. 0,1")
    parser.add_argument("--list", action="store_true", help="list pending groups without using NPUs")
    parser.add_argument("--shared-baseline", action="store_true", help="share clean R0/R1 across patch groups")
    parser.add_argument("--early-spawn", action="store_true",
                        help="pre-import the core and two TP workers for both arms of --fast-start")
    parser.add_argument("--fast-start", action="store_true",
                        help="warm text-only Quick: lazy weights, eligible model info reuse, AOT without disk cache")
    parser.add_argument("--compact-graphs", action="store_true",
                        help="capture fewer graph sizes for fixed text --fast-start workloads")
    parser.add_argument("--overlap-model-info", action="store_true",
                        help="inspect the clean R0 model in parallel with --fast-start frontend imports")
    parser.add_argument("--tp2-reference", type=Path, help="local tp2-native trial for a reviewed --fast-start pair")
    parser.add_argument("--reuse-model-info", action="store_true", help="seed eligible engines with clean R0 model info")
    parser.add_argument("--lazy-weights", action="store_true", help="skip automatic safetensors prefetch on warm storage")
    cache = parser.add_mutually_exclusive_group()
    cache.add_argument("--no-compile-cache", dest="compile_cache", action="store_const", const="off",
                       help="keep AOT compilation and skip vLLM compile cache reads and writes")
    cache.add_argument("--check-compile-cache", dest="compile_cache", action="store_const", const="check",
                       help="compare a cache-enabled R0 with a cache-disabled R0, then screen without the cache")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--text-only", action="store_true", help="disable multimodal inputs in all Quick engines")
    mode.add_argument("--check-text-only", action="store_true", help="compare default and text-only R0 before screening")
    args = parser.parse_args()
    if args.list:
        if (args.submissions or args.devices or args.text_only or args.check_text_only or args.early_spawn
                or args.shared_baseline or args.reuse_model_info or args.compile_cache or args.lazy_weights
                or args.fast_start or args.tp2_reference or args.compact_graphs or args.overlap_model_info):
            parser.error("--list 仅列出待预筛分组")
        print(json.dumps(pending_groups(), indent=2))
    elif args.fast_start and (args.check_text_only or args.compile_cache == "check"):
        parser.error("--fast-start 不能与单项启动对照混用")
    elif args.check_text_only and args.compile_cache == "check":
        parser.error("一次只对照一项启动设置，编译缓存对照可与 --text-only 组合")
    elif not args.submissions or not args.devices:
        parser.error("预筛需要提交编号和 --devices")
    else:
        screen(args.submissions, args.devices, shared=args.shared_baseline, early_spawn=args.early_spawn,
               text_only=args.text_only, check_text=args.check_text_only, reuse_model_info=args.reuse_model_info,
               compile_cache=args.compile_cache, lazy_weights=args.lazy_weights, fast_start=args.fast_start,
               tp2_reference=args.tp2_reference, compact_graphs=args.compact_graphs,
               overlap_model_info=args.overlap_model_info)
