"""Capture one untimed, reference-matched TP2 profile per arm after formal verification."""

import argparse
import json
from contextlib import contextmanager

import alignment
import catalog
import evidence
import hub
import lab
import node
from evidence import digest, save
from lab import read


def bound_result(run):
    """Reconcile original measurements against the independently published Hub record."""
    plan = read(run / "plan.json")
    sid = plan["verification_of"]
    sub, _ = hub.load_submission(sid)
    rec = read(hub.HUB / "verifications" / f"{sid}__{run.name}.json")
    hub.validate_verification_record(rec, sub)
    result = lab.validate_result(run)
    if "R0.graph.json" not in read(run / "manifest.json") or not evidence.matching_graphs(run / "R0.graph.json"):
        raise ValueError("正式复验缺少已绑定的 R0 图配置")
    if not (
        rec["run_id"] == rec["verify_id"] == run.name
        and rec["independent"] is True
        and rec["verifier"] == plan["node"]
        and rec["verdict"] == result["verdict"] == "review_signal"
        and evidence.confirmation_signal(result, plan["blocks"])
        and rec["manifest_sha256"] == digest(run / "manifest.json")
        and rec["result_sha256"] == digest(run / "result.json")
        and rec["patch_sha256"] == plan["submission_patch_sha256"] == digest(run / "candidate.patch")
        and rec["workload_sha256"] == hub.workload_sha256(plan)
        and rec["environment_sha256"] == hub.canonical_sha256(plan["environment"])
        and rec["evidence_digests"] == hub.collect_evidence_digests(run, read(run / "manifest.json"))
        and read(run / "change.json")["numerical_passed"] is True
    ):
        raise ValueError("需要可复算、有独立正向信号的原始正式复验")
    return plan, rec, result


def bound_measurement(run):
    """Keep combination evidence local and distinct from independent Hub verification."""
    plan = read(run / "plan.json")
    if "combination" not in plan:
        return bound_result(run)
    if (len(plan["combination"]) != 1 or "verification_of" in plan or plan.get("quick")
            or plan["mode"] != "live" or plan["environment"].get("local_parent")):
        raise ValueError("组合采集只支持原基线上已独立晋升的单开关")
    sid = plan["combination"][0]["id"]
    parts, _, workload = lab._combination([sid], hub.HUB)
    sub, _ = hub.load_submission(sid)
    hub.validate_submission_change(sub["change"])
    flag = parts[0]["flag"]
    env = plan["environment"]
    arms = {"reference": catalog.switches(), "B0": catalog.switches(flag), "B1": catalog.switches(flag, True)}
    if (plan["combination"] != parts or hub.workload_sha256(plan) != hub.workload_sha256(workload)
            or plan["order"] != evidence.schedule(plan["blocks"]) or plan["baseline"] != arms["reference"]
            or read(run / "arms.json") != arms or read(run / "change.json") != {"flags": [flag]}
            or digest(run / "candidate.patch") != parts[0]["patch_sha256"] or sub["change"]["flag"] != flag
            or env["commit"] != sub["base_commit"] or env["host_commit"] != sub["host_commit"]
            or env["registry"] != catalog.fingerprint()):
        raise ValueError("组合的补丁、工作负载、开关或基线已变化")
    result = lab.validate_result(run)
    if not evidence.confirmation_signal(result, plan["blocks"]):
        raise ValueError("组合未完成正式验证或没有正向信号")
    manifest = read(run / "manifest.json")
    required = {"plan.json", "arms.json", "candidate.patch", "change.json", "result.json"}
    for arm in plan["order"]:
        required.update(f"{arm}.{suffix}" for suffix in ("graph.json", "settings.json", "jsonl", "command.json"))
    if not required <= manifest.keys():
        raise ValueError("组合缺少已绑定的逐臂证据")
    clean = read(run / "R0.command.json")["source"]
    if not clean or clean == env["source"]:
        raise ValueError("组合基线必须使用独立的干净源码")
    for arm in plan["order"]:
        reference = arm in ("R0", "R1")
        key = "reference" if reference else "B1" if evidence.candidate(arm) else "B0"
        cmd = read(run / f"{arm}.command.json")
        if (cmd["cmd"][-1] != arm or cmd["exit_code"] != 0 or cmd["devices"] != plan["devices"]
                or cmd["commit"] != env["commit"] or cmd["source_kind"] != ("clean" if reference else "candidate")
                or cmd["source"] != (clean if reference else env["source"])
                or read(run / f"{arm}.settings.json") != arms[key]
                or not evidence.matching_graphs(run / "R0.graph.json", run / f"{arm}.graph.json")):
            raise ValueError(f"组合 {arm} 的实测配置或来源不符")
    binding = {
        "scope": "combination", "run_id": run.name, "submission_id": sid, "flag": flag,
        "base_commit": env["commit"], "patch_sha256": parts[0]["patch_sha256"],
        "manifest_sha256": digest(run / "manifest.json"), "result_sha256": digest(run / "result.json"),
        "workload_sha256": hub.workload_sha256(plan), "requests": result["requests"],
        "acceptance_passed": result["acceptance_passed"], "numerical_passed": sub["change"]["numerical_passed"],
    }
    return plan, binding, result


def relocated(plan, source):
    if "combination" not in plan:
        raise ValueError("独立复验须使用原工作区")
    return dict(plan, environment=dict(plan["environment"], source=str(source)))


@contextmanager
def capture_workspace(plan):
    if "combination" not in plan:
        yield node.workspace_engine(plan["workspace"], lab.NODE_CFG), plan
        return
    # combine removes its temporary tree. Rebuild from the same reviewed bytes,
    # then let check_source compare every other field against the frozen snapshot.
    with node.temporary_workspace("l4-", catalog.read("baseline"), cfg=lab.NODE_CFG, seed_repo=lab.ENGINE) as ws:
        parts = plan["combination"]
        _, path = hub.load_submission(parts[0]["id"])
        lab._apply_combination(ws.engine, parts, [path])
        yield ws.engine, relocated(plan, ws.engine)


def check_source(run, plan, rec, engine):
    if (
        not engine.is_dir()
        or engine.resolve() == lab.ENGINE.resolve()
        or lab.snapshot(plan, engine=engine) != plan["environment"]
        or lab.engine_config() != plan["engine"]
        or lab.git(engine, "diff", "--binary", "HEAD") != (run / "candidate.patch").read_bytes()
        or digest(run / "candidate.patch") != rec["patch_sha256"]
    ):
        raise ValueError(f"原复验工作区缺失、补丁或环境不一致，请核对 {engine}")
    flag = rec["flag"]
    arms = {"reference": catalog.switches(), "B0": catalog.switches(flag, False), "B1": catalog.switches(flag, True)}
    if plan["baseline"] != arms["reference"] or read(run / "arms.json") != arms:
        raise ValueError("开关与复验不一致")
    return arms


def profile_plan(plan, rec, arm, settings):
    return dict(
        plan,
        baseline=settings,
        profile_rounds=1,
        sweep="l4-" + rec["run_id"],
        capture_for=rec["run_id"],
        activation_arm=arm,
        purpose="only post-measurement per-rank attribution, never an ABBA sample",
        original_manifest_sha256=rec["manifest_sha256"],
        original_result_sha256=rec["result_sha256"],
    )


def check_round(ref, trial, plan):
    if not (
        trial["prompt_sha256"] == ref["prompt_sha256"]
        and trial["round"] == ref["round"] == 0
        and trial["batch"] == ref["batch"] == plan["batch"] == len(trial["requests"]) == len(ref["requests"])
        and all(
            x["tokens"] == y["tokens"] and len(x["tokens"]) == plan["output_len"]
            for x, y in zip(trial["requests"], ref["requests"], strict=True)
        )
    ):
        raise ValueError("归因采集与 R0 首轮输入、请求数或输出不一致")


def check_graph(run, path):
    reference = run / "R0.graph.json"
    if (not evidence.matching_graphs(reference, path / "profile.graph.json")
            or read(run / "manifest.json").get(reference.name) != digest(reference)):
        raise ValueError(f"{path.name} 归因采集缺少图配置或与正式 R0 的图配置不一致")


def capture(run):
    plan, rec, _ = bound_measurement(run)
    if (plan["node"] != node.identity(lab.NODE_CFG)
            or ("combination" not in plan and rec["attribution_verdict"] is not None)):
        raise ValueError("请由原独立复验者或原组合实验者在归因前执行")
    sid = rec["submission_id"] if "combination" in plan else plan["verification_of"]
    sub, _ = hub.load_submission(sid)
    status = hub.evaluate_submission(sub, hub.list_verifications(sub["submission_id"]), hub.get_task(sub["task_id"]))
    if status["failures"]:
        raise ValueError(f"请先核对已知失败记录 {status['failures']}")
    root = run.parent / ".l4" / run.name
    with capture_workspace(plan) as (engine, active):
        _capture_pair(run, root, active, rec, engine)
    if bound_measurement(run)[:2] != (plan, rec):
        raise ValueError("采集期间原始正式测量已改变")
    save(root / "captured.json", {k: digest(root / k / "inputs.json") for k in ("B0", "B1")})
    print("Profiles only. Review activation and fallback before attribution.", root)


def _capture_pair(run, root, plan, rec, engine):
    owner = dict(plan["node"], scope="experiment", stage="L4-activation", sweep="l4-" + run.name, run=run.name)
    with (run / "R0.jsonl").open() as source:
        ref = json.loads(source.readline())
    devices = lab._parse_tp2_devices(plan["devices"])
    with (
        node.workspace_guard(engine, lab.NODE_CFG),
        node.acquire_devices(devices, owner, lab.NODE_CFG["locks_dir"]),
    ):
        arms = check_source(run, plan, rec, engine)
        root.mkdir(parents=True)
        for arm in ("B0", "B1"):
            path = root / arm
            path.mkdir()
            q = profile_plan(plan, rec, arm, arms[arm])
            save(path / "plan.json", q)
            print(lab.now(), "capture", path, flush=True)
            check_source(run, plan, rec, engine)
            lab.execute(path, "profile", q, engine=engine)
            check_source(run, plan, rec, engine)
            if read(path / "profile.settings.json") != arms[arm]:
                raise ValueError("采集开关不匹配")
            check_graph(run, path)
            check_round(ref, read(path / "profile-rounds.jsonl"), q)
            anchors = {str(i): read(path / "raw" / f"anchors-{i}.json") for i in range(2)}
            alignment.validate_capture(q, anchors)
            save(
                path / "crosscheck.json",
                {
                    "prompt_sha256": ref["prompt_sha256"],
                    "requests": q["batch"],
                    "vs_R0": [],
                    "steps": [len(x) for x in anchors.values()],
                },
            )
    for arm in ("B0", "B1"):
        path = root / arm
        print(lab.now(), "export", path, flush=True)
        lab.align_profile(path, path / "raw", True, engine)
        aligned = read(path / "alignment.json")
        if aligned["excluded"] or any(aligned["unmatched"].values()):
            raise ValueError("存在未映射的逻辑步")
        check_graph(run, path)
        save(path / "inputs.json", evidence.evidence_files(path))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=node.sanitize_id)
    capture(lab.RUNS / parser.parse_args().run)
