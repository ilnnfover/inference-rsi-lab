"""Lightweight paired B0/B1 mixed-traffic + deterministic QA serving smoke check."""

import argparse
import hashlib
import json
import os
import tempfile
import time
from contextlib import ExitStack
from pathlib import Path

from rsi_lab import hub
from rsi_lab.core import catalog, node
from rsi_lab.core.dynamic_workload import evaluate_serving_smoke, requests_for
import lab


def _portable_summary(trial_name, evaluation, *, patch_sha256, smoke_sha256, manifest_sha256, devices, flag):
    return {
        "trial": trial_name,
        "status": evaluation["status"],
        "flag": flag,
        "devices": devices,
        "patch_sha256": patch_sha256,
        "smoke_sha256": smoke_sha256,
        "manifest_sha256": manifest_sha256,
        "requests": evaluation["requests"],
        "qa_requests": evaluation["qa_requests"],
        "mixed_requests": evaluation["mixed_requests"],
        "mismatches_count": evaluation["mismatches_count"],
        "qa_mismatches_count": evaluation["qa_mismatches_count"],
        "mixed_mismatches_count": evaluation["mixed_mismatches_count"],
        "max_regression": evaluation["max_regression"],
        "long_input_threshold": evaluation["long_input_threshold"],
        "reasons": evaluation["reasons"],
        "metrics": evaluation["metrics"],
    }


def _resolve_target(submission_id, flag, workspace):
    if bool(submission_id) == bool(flag):
        raise ValueError("请二选一指定 --submission 或 --flag")
    pin = catalog.read("baseline")
    if submission_id:
        if workspace:
            raise ValueError("--submission 模式会自动创建临时干净工作区，不能同时指定 --workspace")
        sub, patch_path = hub.load_submission(submission_id)
        return {
            "kind": "submission",
            "submission": sub,
            "patch_path": patch_path,
            "patch_sha256": sub["patch_sha256"],
            "flag": sub["flag"],
            "pin": pin,
        }
    engine = node.workspace_engine(workspace, lab.NODE_CFG) if workspace else lab.ENGINE
    patch_bytes = lab.git(engine, "diff", "--binary", "HEAD") if (engine / ".git").exists() else b""
    return {
        "kind": "flag",
        "submission": None,
        "patch_path": None,
        "patch_sha256": hashlib.sha256(patch_bytes).hexdigest(),
        "flag": flag,
        "engine": engine,
        "workspace": workspace,
        "pin": pin,
    }


def run_smoke(
    *,
    submission_id=None,
    verify_id=None,
    flag=None,
    workspace=None,
    devices=None,
    batch=8,
    max_regression=0.02,
    long_input_threshold=2048,
    execute=False,
):
    """Preview or execute a paired B0/B1 mixed-traffic + deterministic QA smoke check."""
    if verify_id and not submission_id:
        raise ValueError("--verify-id 仅可与 --submission 配合使用")
    if type(batch) is not int or batch < 2:
        raise ValueError("--batch 必须为 >= 2 的整数")
    devices = devices or os.environ.get("ASCEND_RT_VISIBLE_DEVICES", "0,1")
    device_ids = lab._parse_tp2_devices(devices)
    target = _resolve_target(submission_id, flag, workspace)
    if verify_id:
        existing = [
            v for v in hub.list_verifications(submission_id=submission_id)
            if v["verify_id"] == verify_id
        ]
        if len(existing) != 1:
            raise ValueError(f"未找到唯一的复验记录: {submission_id}__{verify_id}")

    reqs = requests_for("SMOKE")
    engine_cfg = lab.engine_config()
    baseline = catalog.switches()
    arms = {
        "B0": catalog.switches(target["flag"], False),
        "B1": catalog.switches(target["flag"], True),
    }
    preview = {
        "scope": "serving_smoke",
        "acceptance_passed": None,
        "target_kind": target["kind"],
        "submission_id": submission_id,
        "verify_id": verify_id,
        "flag": target["flag"],
        "patch_sha256": target["patch_sha256"],
        "devices": devices,
        "batch": batch,
        "case": "SMOKE",
        "requests": len(reqs),
        "qa_requests": sum(1 for r in reqs if r.get("kind") == "qa"),
        "mixed_requests": sum(1 for r in reqs if r.get("kind") != "qa"),
        "max_regression": max_regression,
        "long_input_threshold": long_input_threshold,
        "engine_starts": 2,
        "arms": ["smoke-B0", "smoke-B1"],
        "engine": engine_cfg,
        "baseline": baseline,
    }
    if not execute:
        return preview

    cfg = lab.NODE_CFG
    root = lab.RUNS / ".smoke"
    root.mkdir(parents=True, exist_ok=True)
    folder = Path(tempfile.mkdtemp(prefix="smoke-", dir=root))
    print(folder, flush=True)

    with lab.record_failure(folder, "serving-smoke"), ExitStack() as stack:
        if target["kind"] == "submission":
            ws = stack.enter_context(
                node.temporary_workspace("smoke-", target["pin"], cfg=cfg, seed_repo=lab.ENGINE)
            )
            lab._apply_patch(ws.engine, target["patch_path"])
            target_engine = ws.engine
        else:
            target_engine = target["engine"]

        plan = {
            "mode": "serving_smoke",
            "case": "SMOKE",
            "batch": batch,
            "requests": reqs,
            "devices": devices,
            "engine": engine_cfg,
            "baseline": baseline,
            "flag": target["flag"],
            "submission_id": submission_id,
            "verify_id": verify_id,
            "patch_sha256": target["patch_sha256"],
            "max_regression": max_regression,
            "long_input_threshold": long_input_threshold,
            "node": node.identity(cfg),
            "sweep": folder.name,
            "profile_runtime": lab.profile_reuse.runtime_settings(cfg),
            "smoke_script_sha256": lab.digest(Path(__file__)),
            "runtime_env_sha256": lab.digest(Path(cfg["runtime_env"])),
        }
        plan["environment"] = lab.snapshot(plan, engine=target_engine)
        lab.save(folder / "plan.json", plan)
        lab.save(folder / "arms.json", arms)

        owner = dict(
            plan["node"],
            run=folder.name,
            sweep=folder.name,
            stage="serving-smoke",
            scope="experiment",
        )
        with node.acquire_devices(device_ids, owner, cfg["locks_dir"]):
            start = time.monotonic()
            try:
                lab.execute(folder, "smoke-B0", plan, engine=target_engine)
                lab.execute(folder, "smoke-B1", plan, engine=target_engine)
            finally:
                elapsed = time.monotonic() - start
                lab.save(folder / "cost.json", {"total_wall_s": elapsed, "total_card_minutes": elapsed / 30.0})

        b0_rows = lab.read(folder / "smoke-B0.requests.json")
        b1_rows = lab.read(folder / "smoke-B1.requests.json")
        evaluation = evaluate_serving_smoke(
            b0_rows,
            b1_rows,
            max_regression=max_regression,
            long_input_threshold=long_input_threshold,
        )
        b0_graph = folder / "smoke-B0.graph.json"
        b1_graph = folder / "smoke-B1.graph.json"
        graph_match = True
        if b0_graph.is_file() and b1_graph.is_file():
            graph_match = lab.read(b0_graph) == lab.read(b1_graph)
            if not graph_match:
                evaluation["status"] = "fail"
                evaluation["reasons"] = [*evaluation["reasons"], "incomparable_graph"]

        smoke_doc = {
            **preview,
            "trial": folder.name,
            "trial_dir": str(folder),
            "graph_match": graph_match,
            **lab.read(folder / "cost.json"),
            **evaluation,
        }
        lab.save(folder / "smoke.json", smoke_doc)
        lab.save(folder / "manifest.json", lab.evidence_files(folder))

        portable = _portable_summary(
            folder.name,
            evaluation,
            patch_sha256=target["patch_sha256"],
            smoke_sha256=lab.digest(folder / "smoke.json"),
            manifest_sha256=lab.digest(folder / "manifest.json"),
            devices=devices,
            flag=target["flag"],
        )
        attached = False
        if submission_id and verify_id:
            hub.attach_serving_smoke(submission_id, verify_id, portable)
            attached = True

    return {
        "trial": str(folder),
        "status": evaluation["status"],
        "attached": attached,
        "summary": portable,
        "total_wall_s": smoke_doc["total_wall_s"],
        "total_card_minutes": smoke_doc["total_card_minutes"],
    }


def add_arguments(parser):
    target = parser.add_mutually_exclusive_group(required=True)
    target.add_argument("--submission", help="hub 提交编号（将在隔离临时工作区打补丁执行 B0/B1 对照）")
    target.add_argument("--flag", help="直接对当前引擎或指定工作区的单开关执行 B0/B1 对照")
    parser.add_argument("--verify-id", help="执行完成后将 Serving Smoke 摘要绑定到指定复验记录")
    parser.add_argument("--workspace", help="与 --flag 配合使用的隔离工作区名")
    parser.add_argument("--devices", help="TP2 设备编号，默认读取 ASCEND_RT_VISIBLE_DEVICES 或 0,1")
    parser.add_argument("--batch", type=int, default=8, help="混合到达并发槽位数（默认 8）")
    parser.add_argument("--max-regression", type=float, default=0.02, help="TTFT/TPOT/长输入回退门槛（默认 0.02）")
    parser.add_argument("--long-input-threshold", type=int, default=2048, help="长输入分桶阈值（默认 2048）")
    parser.add_argument("--execute", action="store_true", help="获取设备锁并实际执行 B0/B1 Serving Smoke")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    add_arguments(parser)
    args = parser.parse_args(argv)
    result = run_smoke(
        submission_id=args.submission,
        verify_id=args.verify_id,
        flag=args.flag,
        workspace=args.workspace,
        devices=args.devices,
        batch=args.batch,
        max_regression=args.max_regression,
        long_input_threshold=args.long_input_threshold,
        execute=args.execute,
    )
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
