"""Reserve one start and verify the new private baseline's capture before switching."""

from collections.abc import Callable
from types import ModuleType

import catalog
import hub
import node
import profile_reuse

from .workspace import check_private_directory


def _reservation(lab, report):
    parent = node.workspace_engine(report["request"]["workspace"], lab.NODE_CFG).parent
    path = parent / ".baseline-profile.json"
    if path.is_symlink() or path.with_suffix(".json.tmp").is_symlink():
        raise ValueError("采集预约不接受符号链接")
    return path


def check_destination(lab: ModuleType, report: dict) -> None:
    """Forbid reusing unrelated runs, including any indirect private output path."""
    name = report["request"].get("profile")
    if not name:
        return
    run = lab.RUNS / name
    path = _reservation(lab, report)
    check_private_directory(run)
    if path.exists():
        saved = lab.read(path)
        if saved["approval_sha256"] == report["approval_sha256"] and saved["run"] == name:
            return
    if run.exists() or path.exists():
        report["blockers"].append("后续采集编号已存在")
        report["approval_sha256"] = None


def _prepare(lab, run, report):
    request = report["request"]
    argv = [
        "profile",
        run.name,
        "--devices",
        request["devices"],
        "--msagent",
        "--discover",
        "--csv",
    ]
    for key, value in report["workload"].items():
        if value is not None:
            argv.extend(["--" + key.replace("_", "-"), str(value)])
    args = lab.experiment_parser(lab.__doc__).parse_args(argv)
    args.profile_rounds = 1
    args.sweep = run.name
    plan = lab._profile_plan(args)
    if hub.canonical_workload(plan) != report["workload"] or plan["phase"] != "decode":
        raise ValueError("后续采集配置与批准的 Decode 负载不一致")
    return args, plan


def _start(lab, run, report, path, clock):
    args, plan = _prepare(lab, run, report)
    mark = dict(approval_sha256=report["approval_sha256"], run=run.name)
    hub._write_atomic(path, mark)
    lab._create_run(run)
    budget = dict(seconds=report["request"]["max_card_minutes"] * 30, elapsed=0)
    lab.NODE_CFG["profile_budget"] = budget
    started = clock()
    try:
        with lab.record_failure(run, "profile"):
            lab.start(run, args, capture_only=True, prepared=plan)
    finally:
        lab.NODE_CFG.pop("profile_budget")
        cost = {"card_minutes_upper": budget["elapsed"] / 30, "wall_seconds": clock() - started}
        lab.save(run / "capture-cost.json", cost)
    # Persist the exact raw inputs before any alignment or analysis writes.
    mark["originals"] = lab.evidence_files(run)
    hub._write_atomic(path, mark)


def _matches(lab, run, report):
    plan = lab.read(run / "plan.json")
    if (
        plan["environment"] != lab.snapshot(plan)
        or plan["devices"] != report["request"]["devices"]
        or plan["baseline"] != catalog.switches()
        or hub.canonical_workload(plan) != report["workload"]
        or plan["engine"] != lab.engine_config()
        or plan["profile_runtime"] != profile_reuse.runtime_settings(lab.NODE_CFG)
    ):
        raise ValueError("后续采集输入、环境或新版本不匹配")
    return plan


def _complete(lab, run, path):
    mark = lab.read(path)
    originals = mark.get("originals")
    if not originals:
        raise ValueError("采集未完成，保留原件，不再启动")
    lab.validate_files(run, originals)
    if not (run / "inputs.json").exists():
        if lab.evidence_files(run) != originals:
            raise ValueError("采集输出已变化或部分对齐，请核对原件，不再启动")
        try:
            lab.complete_profile(run, True)
        except Exception as exc:
            # The mutable failure record must remain outside the immutable capture inputs.
            hub._write_atomic(path, dict(mark, alignment_failure=str(exc)))
            raise


def _source(lab, run, plan):
    lab.validate_files(run, lab.read(run / "inputs.json"))
    source, _ = profile_reuse.select(lab.RUNS, plan, run.name)
    return source


def capture(lab: ModuleType, report: dict, clock: Callable[[], float]) -> tuple[dict, int]:
    """Verify one new or resumed capture. A failed or partial launch never grants another."""
    path = _reservation(lab, report)
    run = lab.RUNS / report["request"]["profile"]
    with node.workspace_guard(lab.ENGINE, lab.NODE_CFG):
        check_private_directory(run)
        fresh = not path.exists()
        if fresh:
            _start(lab, run, report, path, clock)
        plan = _matches(lab, run, report)
        _complete(lab, run, path)
        return _source(lab, run, plan), int(fresh)


def follow_up(lab: ModuleType, state: dict) -> dict:
    """Continue diagnosis and discovery on the verified private source, without starts."""
    run = lab.RUNS / state["request"]["profile"]
    check_private_directory(run)
    check_private_directory(hub.HUB)
    with lab.record_failure(run, "profile"):
        plan = _matches(lab, run, state)
        source = _source(lab, run, plan)
        if source != state["profile_source"]:
            raise ValueError("新版本采集已变化")
        if not any(lab.read(run / "diagnosis.json").values()):
            lab.analyst.diagnose(run, lab.ENGINE)
        if not (run / "opportunities.json").exists():
            check_private_directory(run)
            check_private_directory(hub.HUB)
            lab.analyst.discover(run, lab.ENGINE)
        found = lab.read(run / "opportunities.json")
        if found["run_id"] != run.name:
            raise ValueError("发现结果不属于本轮")
    return dict(
        source=source,
        cost=lab.read(run / "capture-cost.json"),
        opportunities=found["published"],
        next="审核本机诊断和机会，未认领或启动下一轮",
    )
