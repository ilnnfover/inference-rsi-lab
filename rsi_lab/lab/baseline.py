"""Preview and advance one explicit, local-only baseline lineage."""

import fcntl
import hashlib
import os
import re
import shutil
import sys
import tempfile
import time
from argparse import Namespace
from contextlib import contextmanager, nullcontext, redirect_stdout
from pathlib import Path
from types import ModuleType

import catalog
import hub
import node
import profile_reuse

from .baseline_checks import evidence_paths, proposals


def _pointer(lab):
    return Path(lab.NODE_CFG["workspaces_dir"]).resolve() / ".current.json"


def _version(lab):
    pin = catalog.read("baseline")
    catalog.audit(lab.ENGINE, lab.HOST)
    for repo in (lab.ENGINE, lab.HOST):
        if lab.git(repo, "status", "--porcelain").strip():
            raise ValueError("研发基线或宿主工作树不干净")
    version = dict(
        workspace=lab.NODE_CFG.get("local_parent"),
        development=pin["development"],
        host=pin["host"],
        enabled=pin["enabled"],
        switches_sha256=hub.canonical_sha256(catalog.switches()),
    )
    if version["workspace"]:
        path = lab.ENGINE.parent / "baseline-source.json"
        source = lab.read(path)["source"]
        if (
            lab.git(lab.ENGINE, "rev-parse", "HEAD^").decode().strip() != source["base_commit"]
            or lab.git(lab.ENGINE, "rev-parse", "HEAD^{tree}").decode().strip() != source["tree"]
        ):
            raise ValueError("父版本或源码树不符")
        version["source_sha256"] = lab.digest(path)
    return version


def _state(lab):
    path = _pointer(lab)
    if path.is_symlink():
        raise ValueError("当前指针不能是符号链接")
    if not path.exists():
        return {"revision": 0, "versions": [_version(lab)]}
    state = lab.read(path)
    if state.pop("sha256") != hub.canonical_sha256(state):
        raise ValueError("本机版本指针损坏")
    return state


def _select(lab, version):
    name = version["workspace"]
    if name is None:
        return nullcontext()
    engine = node.workspace_engine(name, lab.NODE_CFG)
    paths = (engine, engine.parent / "baseline-source.json", engine / ".git" / "registry")
    if any(path.resolve() != path for path in paths):
        raise ValueError("本机工作区不能使用符号链接")
    return lab.local_parent(name)


def _verify(lab, version):
    if _version(lab) != version:
        raise ValueError("当前版本与审批的源码或开关不符")


def _check_lineage(lab, versions):
    """Keep inherited optimizations subject to the original Hub's latest vetoes."""
    for previous, child in zip(versions, versions[1:]):
        with _select(lab, child):
            path = lab.ENGINE.parent / "baseline-source.json"
            if lab.digest(path) != child["source_sha256"]:
                raise ValueError("继承版本的来源已变化，请回滚")
            source = lab.read(path)["source"]
        if source["base_commit"] != previous["development"] or source["host"] != previous["host"]:
            raise ValueError("本机父版本链不完整")
        with _select(lab, previous):
            for part in source["parts"]:
                sub, _, _, _ = hub.promotion_evidence(part["id"], hub.HUB, runs_dir=lab.RUNS)
                if sub["patch_sha256"] != part["patch_sha256"]:
                    raise ValueError("继承优化与当轮补丁不符，请回滚")


def current_workspace(lab: ModuleType) -> str:
    """Resolve a validated private workspace. The original baseline uses ordinary commands."""
    versions = _state(lab)["versions"]
    _check_lineage(lab, versions)
    version = versions[-1]
    if not version["workspace"]:
        raise ValueError("当前为原始基线，请使用原命令")
    with _select(lab, version):
        _verify(lab, version)
    return version["workspace"]


def _plan(lab, state, request):
    versions = state["versions"]
    current = versions[-1]
    action = request["action"]
    target = versions[-2] if len(versions) > 1 else None
    report = dict(
        lab_commit=lab.git(lab.ROOT, "rev-parse", "HEAD").decode().strip(),
        request=request,
        revision=state["revision"],
        current=current,
        rollback=target,
        blockers=[],
        acceptance_passed=None,
        approval_sha256=None,
        cost=dict(engine_starts=0, combination_starts=0, profile_starts=0, card_minutes=0),
    )
    if action == "rollback" and not target:
        report["blockers"].append("已是原始版本")
        return report
    selected = target if action == "rollback" else current
    if action == "plan":
        _check_lineage(lab, versions)
    with _select(lab, selected):
        _verify(lab, selected)
        if action == "status":
            report["last_request"] = state.get("request")
            report["profile_reserved"] = state.get("attempted", False)
            return report
        if action == "plan":
            report.update(proposals(lab, request), rollback=current)
            _profile_budget(lab, request, report)
    if not report["blockers"]:
        report["approval_sha256"] = hub.canonical_sha256(report)
        if action == "plan":
            _check_destination(lab, report)
    return report


def _check_destination(lab, report):
    engine = node.workspace_engine(report["request"]["workspace"], lab.NODE_CFG)
    path = engine.parent / "baseline-source.json"
    if engine.resolve() != engine or path.is_symlink():
        raise ValueError("本机版本不接受符号链接")
    if engine.parent.exists():
        if (
            not path.is_file()
            or lab.read(path).get("local_approval_sha256") != report["approval_sha256"]
        ):
            report["blockers"].append("目标工作区已存在，请使用新名称")
            report["approval_sha256"] = None


def _profile_budget(lab, request, report):
    if not request["profile"]:
        return
    if request["max_starts"] < 1 or request["max_card_minutes"] < 1:
        report["blockers"].append("后续采集需要启动预算和双卡卡分钟预算")
    if not lab.analyst.binary():
        report["blockers"].append("未安装 msAgent")
    if (lab.RUNS / request["profile"]).exists() or (lab.RUNS / request["profile"]).is_symlink():
        report["blockers"].append("后续采集编号已存在")
    report["cost"].update(
        engine_starts=1,
        profile_starts=1,
        card_minutes=None,
        max_card_minutes=request["max_card_minutes"],
    )


def command(lab: ModuleType, args: Namespace) -> dict:
    """Return a JSON-ready preview. Only a matching explicit approval can change state."""
    request = {k: v for k, v in vars(args).items() if k != "approve"}
    if args.action == "plan":
        node.sanitize_id(args.workspace, "workspace")
        lab._parse_tp2_devices(args.devices)
        if args.profile == "auto" or (
            args.profile is not None
            and not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_-]*", args.profile)
        ):
            raise ValueError("无效实验编号")
    previous = os.environ.get("GIT_OPTIONAL_LOCKS")
    os.environ["GIT_OPTIONAL_LOCKS"] = "0"
    try:
        if getattr(args, "approve", None) is None:
            return _plan(lab, _state(lab), request)
        return _execute(lab, request, args.approve)
    finally:
        if previous is None:
            os.environ.pop("GIT_OPTIONAL_LOCKS")
        else:
            os.environ["GIT_OPTIONAL_LOCKS"] = previous


@contextmanager
def _registration(lab, report):
    pending = [row["id"] for row in report["candidates"] if not row["promoted"]]
    if not pending:
        yield
        return
    # Never register in the caller's shared or private Hub. Only the enabled
    # workspace overlay and the original provenance survive this transaction.
    original = catalog.REGISTRY, hub.HUB
    with tempfile.TemporaryDirectory() as tmp:
        try:
            for source in original:
                if any(p.is_symlink() for p in source.rglob("*")):
                    raise ValueError("晋升来源含符号链接")
            catalog.REGISTRY = shutil.copytree(catalog.REGISTRY, Path(tmp) / "registry")
            hub.HUB = shutil.copytree(hub.HUB, Path(tmp) / "hub")
            for sid in pending:
                hub.promote_submission(sid, runs_dir=lab.RUNS)
            yield
        finally:
            catalog.REGISTRY, hub.HUB = original


def _materialize(lab, report):
    request = report["request"]
    name = request["workspace"]
    engine = node.workspace_engine(name, lab.NODE_CFG)
    if engine.resolve() != engine:
        raise ValueError("不接受符号链接工作区")
    if engine.parent.exists():
        # A previous execution may have stopped between checkout and pointer replacement.
        return
    with _select(lab, report["current"]), _registration(lab, report):
        lab.NODE_CFG["baseline_approval"] = report["approval_sha256"]
        try:
            lab.advance_baseline(
                lab.RUNS / report["reuse_run"], name, evidence_paths(lab, request), confirm=True
            )
        finally:
            lab.NODE_CFG.pop("baseline_approval")


def _verify_new(lab, report):
    """Check a fresh checkout or an interrupted attempt against the exact approved run."""
    current = report["current"]
    request = report["request"]
    run = lab.RUNS / report["reuse_run"]
    with _select(lab, request):
        version = _version(lab)
        source = lab.read(lab.ENGINE.parent / "baseline-source.json")
        recipe = source["source"]
        if source.get("local_approval_sha256") != report["approval_sha256"]:
            raise ValueError("工作区与审批摘要不符")
        fields = {
            "base_commit": current["development"],
            "host": current["host"],
            "run": run.name,
            "manifest": report["manifest_sha256"],
            "switches_sha256": report["switches_sha256"],
            "attribution_sha256": report["attribution_sha256"],
            "patch_sha256": lab.digest(run / "candidate.patch"),
        }
        if any(recipe[k] != v for k, v in fields.items()):
            raise ValueError("目标工作区与审批的父版本、开关或原件不符")
        if hub.canonical_sha256(source["evidence"]) != fields["attribution_sha256"]:
            raise ValueError("目标工作区归因已变化")
        if [part["id"] for part in recipe["parts"]] != request["ids"]:
            raise ValueError("目标工作区与审批候选不一致")
        patch = lab.git(lab.ENGINE, "diff", "--binary", "HEAD^", "HEAD")
        if hashlib.sha256(patch).hexdigest() != fields["patch_sha256"]:
            raise ValueError("目标工作区源码与实测补丁不符")
        runtime = lab.doctor()
        original = lab.read(run / "plan.json")["environment"]["runtime"]
        for key in ("versions", "extensions", "logical_to_physical"):
            if runtime[key] != original[key]:
                raise ValueError(f"工作区执行环境发生变化 {key}")
    return version


def _publish(lab, state, report):
    versions = state["versions"].copy()
    request = report["request"]
    if request["action"] == "rollback":
        versions.pop()
    else:
        _materialize(lab, report)
        versions.append(_verify_new(lab, report))
    if _state(lab) != state or _plan(lab, state, request) != report:
        raise ValueError("审批后证据或当前版本已变化")
    committed = dict(
        revision=state["revision"] + 1,
        versions=versions,
        request=request,
        approval_sha256=report["approval_sha256"],
    )
    if request.get("profile"):
        committed["workload"] = report["workload"]
        with _select(lab, versions[-1]):
            committed["execution_sha256"] = _capture_settings(lab)
    _save_state(lab, committed)
    return committed


def _save_state(lab, state):
    if _pointer(lab).with_suffix(".json.tmp").is_symlink():
        raise ValueError("临时版本指针不能是符号链接")
    hub._write_atomic(_pointer(lab), dict(state, sha256=hub.canonical_sha256(state)))


def _execute(lab, request, approved):
    root = _pointer(lab).parent
    root.mkdir(exist_ok=True, parents=True)
    fd = os.open(root, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        state = _state(lab)
        if state.get("approval_sha256") != approved or state.get("request") != request:
            report = _plan(lab, state, request)
            if report["approval_sha256"] != approved:
                raise ValueError("审批不匹配或已失效，请重新预览并核对缺口")
            state = _publish(lab, state, report)
        current = state["versions"][-1]
        if request.get("profile"):
            _check_lineage(lab, state["versions"])
        with _select(lab, current):
            _verify(lab, current)
            result = dict(current=current, revision=state["revision"], acceptance_passed=None)
            if request.get("profile"):
                with redirect_stdout(sys.stderr):
                    result["profile"] = _follow_up(lab, state)
            return result
    finally:
        os.close(fd)


def _capture_settings(lab):
    snapshot = lab.snapshot({"engine": lab.engine_config()})
    return hub.canonical_sha256(
        [snapshot, lab.engine_config(), profile_reuse.runtime_settings(lab.NODE_CFG)]
    )


def _capture(lab, run, state):
    request = state["request"]
    workload = state["workload"]
    argv = [
        "profile",
        run.name,
        "--devices",
        request["devices"],
        "--msagent",
        "--discover",
        "--csv",
    ]
    for key, value in workload.items():
        if value is not None:
            argv.extend(["--" + key.replace("_", "-"), str(value)])
    if run.exists() or run.is_symlink():
        raise ValueError("采集编号已占用，请核对原件")
    # Reserve the single attempt before acquiring devices. An interrupted capture
    # cannot silently consume a second start under the same approval.
    _save_state(lab, dict(state, attempted=True))
    started = time.monotonic()
    lab.NODE_CFG["profile_deadline"] = started + request["max_card_minutes"] * 30
    try:
        lab._main(argv, capture_only=True)
    finally:
        lab.NODE_CFG.pop("profile_deadline")
        elapsed = time.monotonic() - started
        if run.is_dir() and not run.is_symlink():
            lab.save(run / "capture-cost.json", {"card_minutes_upper": elapsed / 30})
    with lab.record_failure(run, "profile"):
        lab.complete_profile(run, True)


def _follow_up(lab, state):
    request = state["request"]
    run = lab.RUNS / request["profile"]
    if _capture_settings(lab) != state["execution_sha256"]:
        raise ValueError("新版本执行环境与批准时不同，暂停采集或诊断")
    if not state.get("attempted"):
        _capture(lab, run, state)
    if run.is_symlink() or not (run / "inputs.json").is_file():
        raise ValueError("采集未完成，保留原件，不再启动")
    with lab.record_failure(run, "profile"):
        plan = lab.read(run / "plan.json")
        if (
            plan["environment"] != lab.snapshot(plan)
            or plan["devices"] != request["devices"]
            or plan["baseline"] != catalog.switches()
            or hub.canonical_workload(plan) != state["workload"]
            or plan["engine"] != lab.engine_config()
            or plan["profile_runtime"] != profile_reuse.runtime_settings(lab.NODE_CFG)
        ):
            raise ValueError("后续采集输入、环境或新版本不匹配")
        lab.validate_files(run, lab.read(run / "inputs.json"))
        source, _ = profile_reuse.select(lab.RUNS, plan, run.name)
        if not any(lab.read(run / "diagnosis.json").values()):
            lab.analyst.diagnose(run, lab.ENGINE)
        if not (run / "opportunities.json").exists():
            lab.analyst.discover(run, lab.ENGINE)
        found = lab.read(run / "opportunities.json")
        if found["run_id"] != run.name:
            raise ValueError("发现结果不属于本轮")
    return dict(
        starts=int(not state.get("attempted")),
        source=source,
        cost=lab.read(run / "capture-cost.json"),
        opportunities=found["published"],
        next="审核本机诊断和机会，未认领或启动下一轮",
    )
