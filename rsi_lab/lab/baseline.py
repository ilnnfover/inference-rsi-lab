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
import node

from . import baseline_capture, baseline_range
from .baseline_capture import follow_up as _follow_up
from .baseline_checks import INVALID, evidence_paths, proposals


def _pointer(lab):
    return Path(lab.NODE_CFG["workspaces_dir"]).resolve() / ".current.json"


def _locations(lab):
    roots = [lab.RUNS, lab.ENGINE, lab.HOST, lab.hub.HUB, catalog.REGISTRY]
    roots.extend(Path(lab.NODE_CFG[k]) for k in ("runs_dir", "workspaces_dir", "locks_dir"))
    return lab.hub.canonical_sha256([str(root.resolve()) for root in roots])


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
        switches_sha256=lab.hub.canonical_sha256(catalog.switches()),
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
        return {"revision": 0, "versions": [_version(lab)], "layers": []}
    state = lab.read(path)
    if state.pop("sha256") != lab.hub.canonical_sha256(state):
        raise ValueError("本机版本指针损坏")
    if state["locations_sha256"] != _locations(lab):
        raise ValueError("审批绑定的工作区、锁或证据目录已变化")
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


def _proof(lab, report):
    keys = (
        "id",
        "run",
        "binding_sha256",
        "patch_sha256",
        "manifest_sha256",
        "attribution_sha256",
        "scope",
    )
    originals = [{key: row[key] for key in keys} for row in report["candidates"]]
    return lab.hub.canonical_sha256(
        [
            originals,
            report["reuse_run"],
            report["manifest_sha256"],
            report["attribution_sha256"],
            report["switches_sha256"],
            report.get("combination", {}).get("scope"),
        ]
    )


def _selectors(report):
    return [
        dict(
            target=row["target"],
            flag=row["flag"],
            sha256=row["scope"][row["flag"]]["selector_sha256"],
        )
        for row in report["candidates"]
    ]


def _check_selectors(lab, selectors):
    """Check every approved selector against the chosen tree, including inherited switches."""
    for item in selectors:
        target = lab.ENGINE / "vllm_ascend" / item["target"]
        if target.resolve() != target or lab.digest(target) != item["sha256"]:
            raise ValueError(f"实际守卫与实测源码不一致 {item['flag']} {item['target']}")


def _check_lineage(lab, state, depth=None):
    """Reopen each approved ticket and its originals in the Hub of that specific parent."""
    versions = state["versions"][:depth]
    selectors = []
    if len(state["layers"]) != len(state["versions"]) - 1:
        raise ValueError("本机父版本链不完整")
    for previous, child, layer in zip(versions, versions[1:], state["layers"]):
        with _select(lab, child):
            path = lab.ENGINE.parent / "baseline-source.json"
            if lab.digest(path) != child["source_sha256"]:
                raise ValueError("继承版本的来源已变化，请回滚")
            source = lab.read(path)["source"]
        if source["base_commit"] != previous["development"] or source["host"] != previous["host"]:
            raise ValueError("本机父版本链不完整")
        with _select(lab, previous):
            _verify(lab, previous)
            checked = proposals(lab, layer["request"])
            if checked["blockers"]:
                raise ValueError("继承依据失效 " + "，".join(checked["blockers"]))
            if _proof(lab, checked) != layer["proof_sha256"]:
                raise ValueError("继承的独立票或实测原件已变化，请回滚")
            selectors.extend(_selectors(checked))
    with _select(lab, versions[-1]):
        _check_selectors(lab, selectors)
    return selectors


def _rollback(lab, state, report):
    versions = state["versions"]
    report["skipped"] = []
    for depth in range(len(versions) - 1, 0, -1):
        target = versions[depth - 1]
        try:
            _check_lineage(lab, state, depth)
            with _select(lab, target):
                _verify(lab, target)
            report["rollback"] = target
            return
        except INVALID as exc:
            report["skipped"].append(dict(workspace=target["workspace"], reason=str(exc)))
    report["rollback"] = None
    report["blockers"].append("没有通过复核的回滚目标" if len(versions) > 1 else "已是原始版本")


def current_workspace(lab: ModuleType) -> str:
    """Resolve a validated private workspace. The original baseline uses ordinary commands."""
    state = _state(lab)
    _check_lineage(lab, state)
    version = state["versions"][-1]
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
        locations_sha256=_locations(lab),
        revision=state["revision"],
        current=current,
        rollback=target,
        blockers=[],
        acceptance_passed=None,
        approval_sha256=None,
        cost=dict(engine_starts=0, combination_starts=0, profile_starts=0, card_minutes=0),
    )
    if action == "rollback":
        _rollback(lab, state, report)
    else:
        try:
            report["inherited_selectors"] = _check_lineage(lab, state)
        except INVALID as exc:
            report["blockers"].append(str(exc))
            return report
        with _select(lab, current):
            _verify(lab, current)
            if action == "status":
                report["last_request"] = state.get("request")
                report["profile_reserved"] = "profile_source" in state
                return report
            report.update(proposals(lab, request), rollback=current)
            _profile_budget(lab, request, report)
    if not report["blockers"]:
        report["approval_sha256"] = lab.hub.canonical_sha256(report)
        if action == "plan":
            _check_destination(lab, report)
            baseline_capture.check_destination(lab, report)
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
    report["cost"].update(
        engine_starts=1,
        profile_starts=1,
        card_minutes=None,
        max_card_minutes=request["max_card_minutes"],
    )


def command(lab: ModuleType, args: Namespace) -> dict:
    """Return a JSON-ready preview. Only a matching explicit approval can change state."""
    if args.action == "coverage":
        return baseline_range.compare(lab, args.reference, args.candidate)
    request = {k: v for k, v in vars(args).items() if k != "approve"}
    if args.action == "plan":
        node.sanitize_id(args.workspace, "workspace")
        lab._parse_tp2_devices(args.devices)
        if args.profile is not None:
            node.sanitize_id(args.profile, "实验编号")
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
    original = catalog.REGISTRY, lab.hub.HUB
    with tempfile.TemporaryDirectory() as tmp:
        try:
            for source in original:
                if any(p.is_symlink() for p in source.rglob("*")):
                    raise ValueError("晋升来源含符号链接")
            catalog.REGISTRY = shutil.copytree(catalog.REGISTRY, Path(tmp) / "registry")
            lab.hub.HUB = shutil.copytree(lab.hub.HUB, Path(tmp) / "hub")
            for sid in pending:
                lab.hub.promote_submission(sid, runs_dir=lab.RUNS)
            yield
        finally:
            catalog.REGISTRY, lab.hub.HUB = original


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
        if lab.hub.canonical_sha256(source["evidence"]) != fields["attribution_sha256"]:
            raise ValueError("目标工作区归因已变化")
        if [part["id"] for part in recipe["parts"]] != request["ids"]:
            raise ValueError("目标工作区与审批候选不一致")
        patch = lab.git(lab.ENGINE, "diff", "--binary", "HEAD^", "HEAD")
        if hashlib.sha256(patch).hexdigest() != fields["patch_sha256"]:
            raise ValueError("目标工作区源码与实测补丁不符")
        _check_selectors(lab, [*report["inherited_selectors"], *_selectors(report)])
        runtime = lab.doctor()
        original = lab.read(run / "plan.json")["environment"]["runtime"]
        for key in ("versions", "extensions", "logical_to_physical"):
            if runtime[key] != original[key]:
                raise ValueError(f"工作区执行环境发生变化 {key}")
    return version


def _approved(lab, state, report):
    if _state(lab) != state or _plan(lab, state, report["request"]) != report:
        raise ValueError("审批后证据或当前版本已变化")


def _publish(lab, state, report):
    request = report["request"]
    committed = dict(
        revision=state["revision"] + 1,
        request=request,
        locations_sha256=report["locations_sha256"],
        approval_sha256=report["approval_sha256"],
    )
    starts = 0
    if request["action"] == "rollback":
        index = state["versions"].index(report["rollback"])
        committed.update(versions=state["versions"][: index + 1], layers=state["layers"][:index])
    else:
        _materialize(lab, report)
        version = _verify_new(lab, report)
        layer = dict(request=request, proof_sha256=_proof(lab, report))
        committed.update(versions=[*state["versions"], version], layers=[*state["layers"], layer])
        if request.get("profile"):
            _approved(lab, state, report)
            with _select(lab, version), redirect_stdout(sys.stderr):
                _verify(lab, version)
                committed["workload"] = report["workload"]
                committed["profile_source"], starts = baseline_capture.capture(
                    lab, report, time.monotonic
                )
            if _verify_new(lab, report) != version:
                raise ValueError("采集后工作区与审批版本不符")
    _approved(lab, state, report)
    _save_state(lab, committed)
    return committed, starts


def _save_state(lab, state):
    if _pointer(lab).with_suffix(".json.tmp").is_symlink():
        raise ValueError("临时版本指针不能是符号链接")
    lab.hub._write_atomic(_pointer(lab), dict(state, sha256=lab.hub.canonical_sha256(state)))


def _execute(lab, request, approved):
    root = _pointer(lab).parent
    if not root.is_dir():
        raise ValueError("审批工作区根目录不存在")
    fd = os.open(root, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if not os.path.samestat(os.fstat(fd), root.stat(follow_symlinks=False)):
            raise ValueError("审批期间工作区根目录被替换")
        state = _state(lab)
        starts = 0
        if state.get("approval_sha256") != approved or state.get("request") != request:
            report = _plan(lab, state, request)
            if report["approval_sha256"] != approved:
                raise ValueError("审批不匹配或已失效，请重新预览并核对缺口")
            state, starts = _publish(lab, state, report)
        else:
            _check_lineage(lab, state)
        current = state["versions"][-1]
        with _select(lab, current):
            _verify(lab, current)
            result = dict(current=current, revision=state["revision"], acceptance_passed=None)
            if request.get("profile"):
                with redirect_stdout(sys.stderr):
                    result["profile"] = dict(_follow_up(lab, state), starts=starts)
            return result
    finally:
        os.close(fd)
