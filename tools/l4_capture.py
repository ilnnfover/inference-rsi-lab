"""Capture one untimed, reference-matched TP2 profile per arm after formal verification."""

import argparse
import json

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
    if rec["attribution_verdict"] is None:
        status = hub.verification_status(sub, hub.get_task(sub["task_id"]), plan["node"], runs_dir=run.parent)
        if status["stage"] != "attest":
            raise ValueError(f"当前阶段 {status['stage']}，暂停归因采集，请先核对已知失败记录 {status['failures']}")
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
    plan, rec, _ = bound_result(run)
    if plan["node"] != node.identity(lab.NODE_CFG) or rec["attribution_verdict"] is not None:
        raise ValueError("请由原独立复验者在归因前执行")
    sub, _ = hub.load_submission(plan["verification_of"])
    status = hub.evaluate_submission(sub, hub.list_verifications(sub["submission_id"]), hub.get_task(sub["task_id"]))
    if status["failures"]:
        raise ValueError(f"请先核对已知失败记录 {status['failures']}")
    engine = node.workspace_engine(plan["workspace"], lab.NODE_CFG)
    root = run.parent / ".l4" / run.name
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
    if bound_result(run)[:2] != (plan, rec):
        raise ValueError("采集期间原始正式复验已改变")
    save(root / "captured.json", {k: digest(root / k / "inputs.json") for k in ("B0", "B1")})
    print("Profiles only. Review activation and fallback before attest.", root)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=node.sanitize_id)
    capture(lab.RUNS / parser.parse_args().run)
