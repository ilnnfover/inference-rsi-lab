"""Screen compatible submitted workloads with one clean and one patched engine."""

import argparse
import json
import re
import tempfile
import time
from pathlib import Path

import lab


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


def compatible(ids):
    if not ids or len(set(ids)) != len(ids):
        raise ValueError("请提供不重复的提交编号")
    submissions = []
    pin = lab.catalog.read("baseline")
    for sid in ids:
        sub, path = lab.hub.load_submission(sid)
        task = lab.hub.get_task(sub["task_id"])
        lab.hub.check_baseline(task)
        if sub["base_commit"] != pin["development"] or sub["host_commit"] != pin["host"]:
            raise ValueError("预筛提交与当前引擎或宿主基线不一致")
        if sub["change"].get("numerical_passed") is not True or sub["change"]["flag"] != sub["flag"]:
            raise ValueError("缺少数值测试或开关不一致")
        lab.hub.assert_workload_matches(task, sub["workload"], context="预筛")
        if submissions:
            if group_key(sub) != group_key(submissions[0]):
                raise ValueError("只能在相同基线、补丁和开关下复用引擎")
        else:
            patch = path
        submissions.append(sub)
    return submissions, patch, pin


def results(folder, plan):
    rows = []
    for index, wl in enumerate(plan["screen_workloads"]):
        base = folder / str(index)
        pair = lab.compare(base / "R0.jsonl", base / "00-0-B1.jsonl", dict(wl, mode="live"))
        key = wl["primary"]
        rows.append({
            "submission_id": wl["submission_id"], "phase": wl["phase"], "primary": key,
            "requests": pair["requests"], "planned": pair["planned"], "mismatches": pair["mismatches"],
            "gain_vs_R0": None if pair["mismatches"] else lab.gain(key, pair["median"][key]),
            "next": "inspect_tokens" if pair["mismatches"] else "needs_full_verify",
        })
    return rows


def screen(ids, devices):
    device_ids = lab._parse_tp2_devices(devices)
    subs, path, pin = compatible(ids)
    cfg = lab.NODE_CFG
    root = lab.RUNS / ".quick" / "submissions"
    root.mkdir(parents=True, exist_ok=True)
    folder = Path(tempfile.mkdtemp(prefix="trial-", dir=root))
    print(folder, flush=True)
    workspaces = Path(cfg["workspaces_dir"])
    workspaces.mkdir(parents=True, exist_ok=True)
    with (
        lab.record_failure(folder, "quick-submissions"),
        tempfile.TemporaryDirectory(prefix="screen-", dir=workspaces) as workspace,
    ):
        engine = lab.node.prepare_workspace(Path(workspace).name, pin, cfg=cfg, seed_repo=lab.ENGINE)
        flag = subs[0]["flag"]
        workloads = []
        for index, sub in enumerate(subs):
            wl = lab.hub.canonical_workload(sub["workload"])
            review = lab.catalog.review(
                engine, sub["diagnosis"], sub["change"], wl["phase"],
                verification_patch_sha256=sub["patch_sha256"] if sub.get("patch_bytes") else None,
            )
            dest = folder / str(index)
            dest.mkdir()
            lab.save(dest / "review.json", review)
            workloads.append(dict(wl, submission_id=sub["submission_id"]))
        plan = {
            "mode": "live", "quick": True, "screen_workloads": workloads,
            "rounds": sum(w["rounds"] for w in workloads), "order": ["R0", "00-0-B1"],
            "node": lab.node.identity(cfg), "engine": lab.engine_config(), "devices": devices,
            "baseline": lab.catalog.switches(), "flag": flag, "patch_sha256": subs[0]["patch_sha256"],
        }
        if plan["engine"]["enable_prefix_caching"]:
            raise ValueError("复用引擎预筛需要禁用前缀缓存")
        plan["environment"] = lab.snapshot(plan, engine=engine)
        plan["screen_script_sha256"] = lab.digest(Path(__file__))
        runtime = Path(cfg["runtime_env"])
        plan["runtime_env_sha256"] = lab.digest(runtime)
        patch = lab._apply_patch(engine, path, plan["patch_sha256"])
        if flag.startswith("qwen35_"):
            config = (engine / "vllm_ascend/ascend_config.py").read_text()
            if not re.search(rf"^\s*{re.escape(flag)}:\s*bool\s*=\s*False\b", config, re.MULTILINE):
                raise ValueError("补丁未定义默认关闭的开关")
        (folder / "candidate.patch").write_bytes(patch)
        lab.save(folder / "plan.json", plan)
        lab.save(folder / "arms.json", {"reference": plan["baseline"], "B1": lab.catalog.switches(flag, True)})
        frozen = lab.evidence_files(folder)

        def check():
            lab.validate_files(folder, frozen)
            if (
                lab.snapshot(plan, engine=engine) != plan["environment"]
                or lab.digest(Path(__file__)) != plan["screen_script_sha256"]
                or lab.digest(runtime) != plan["runtime_env_sha256"]
                or lab.git(engine, "diff", "--binary", "HEAD") != patch
            ):
                raise ValueError("环境或补丁发生变化，停止预筛")

        owner = dict(plan["node"], run=folder.name, stage="quick-submissions", scope="experiment")
        with lab.reference_source(plan, engine=engine) as clean:
            check()
            with lab.node.acquire_devices(device_ids, owner, cfg["locks_dir"]):
                start = time.monotonic()
                lab.execute(folder, "R0", plan, source=clean, engine=engine)
                check()
                for i, wl in enumerate(workloads):
                    ref = folder / str(i) / "R0.jsonl"
                    lab.compare(ref, ref, dict(wl, mode="live"))
                    frozen[f"{i}/R0.jsonl"] = lab.digest(ref)
                lab.execute(folder, "00-0-B1", plan, engine=engine)
                check()
                wall = time.monotonic() - start
        summary = {
            "scope": "quick_screen", "acceptance_passed": None, "workloads": results(folder, plan),
            "engine_starts": 2, "separate_quick_starts": 2 * len(subs),
            "pair_wall_s": wall, "pair_card_minutes": wall / 30,
        }
        lab.save(folder / "quick.json", summary)
        print(json.dumps(summary, indent=2))
    return folder


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("submissions", nargs="*")
    parser.add_argument("--devices", help="two logical NPU IDs, e.g. 0,1")
    parser.add_argument("--list", action="store_true", help="list pending groups without using NPUs")
    args = parser.parse_args()
    if args.list:
        if args.submissions or args.devices:
            parser.error("--list 不接受提交编号或设备")
        print(json.dumps(pending_groups(), indent=2))
    elif not args.submissions or not args.devices:
        parser.error("预筛需要提交编号和 --devices")
    else:
        screen(args.submissions, args.devices)
