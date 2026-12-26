"""Durable matrix stages. A timed R0 is committed as one indivisible process."""
import fcntl
import json
import os
import tempfile
from contextlib import contextmanager
from pathlib import Path

import lab
from rsi_lab.core import node
from rsi_lab.core.evidence import digest, evidence_files, matching_graphs, save, validate_files
from tools.matrix import profile_matrix as matrix


def specification(args):
    engine = lab.engine_config()
    cases = args.cases or [*matrix.FIXED, *matrix.DYNAMIC]
    plans = matrix.scenarios(args.prefix, cases, engine)
    if args.resume:
        root = lab.RUNS / ".matrix" / args.prefix
        old = lab.read(root / "matrix.json")
        if root.is_symlink() or old.get("runner_version") != 1:
            raise ValueError("旧矩阵仅支持离线报告，请使用新编号")
        validate_files(root, {"matrix.json": lab.read(root / "matrix.sha256.json")})
        if args.cases is None:
            plans = matrix.scenarios(args.prefix, [r["case"] for r in old["plans"]], engine)
    else:
        old = {}
    spec = dict(engine=engine, plans=plans, devices=args.devices or old.get(
        "devices", os.getenv("ASCEND_RT_VISIBLE_DEVICES", "0,1")),
        workspace=args.workspace or old.get("workspace"), csv=args.csv or old.get("csv", False),
        reuse_r0=args.reuse_r0 or old.get("reuse_r0", False), runner_version=1,
        profile_runtime=lab.profile_reuse.runtime_settings(lab.NODE_CFG),
        runner_sha256=digest(Path(matrix.__file__)), stages_sha256=digest(Path(__file__)),
        code={p.name: digest(p) for p in lab.ROOT.glob("*.py")}, node=node.identity(lab.NODE_CFG))
    if args.reuse_profile or old.get("reuse_profile"):
        spec["reuse_profile"] = True
    if old and old.get("profile_runtime") != spec["profile_runtime"]:
        raise ValueError("矩阵采集运行环境、插件或继承的环境变量与原计划不一致")
    if old and spec != old:
        raise ValueError("场景、顺序、设备、工作区或代码与原矩阵不一致")
    if spec["reuse_r0"] and engine.get("enable_prefix_caching", True):
        raise ValueError("共享矩阵 R0 要求关闭前缀缓存")
    return spec


def profile_args(row, spec):
    args = matrix.fixed_args(row, spec["devices"], spec["csv"], spec["workspace"])
    if spec.get("reuse_profile"):
        args.extend(["--reuse-profile", "auto"])
    return args


def preview_sources(prefix, spec, resume):
    """Only fixed captures can be skipped. Independent R0 launches are still required."""
    root = lab.RUNS / ".matrix" / prefix
    progress = root / "progress"
    sources = {}
    starts = 0
    for row in spec["plans"]:
        case = row["case"]
        dynamic = case in matrix.DYNAMIC
        status = capture_status(root, row) if resume else "new"
        if status in ("captured", "ready"):
            sources[case] = {"resume_capture": True}
        elif dynamic:
            # Without a shared R0, dynamic_capture commits both launches together.
            starts += 1 if spec["reuse_r0"] else 2
        elif spec.get("reuse_profile"):
            retry = run_path(root, row) if status == "retry" else None
            item, = lab._main([*profile_args(row, spec), "--preview"], preview_retry=retry)
            sources[case] = {"profile_source": item["profile_source"]}
            starts += item["planned_engine_starts"]
        else:
            starts += 1
        if not dynamic and not spec["reuse_r0"] and not (resume and (progress / f"{case}-r0.json").exists()):
            starts += 1
    if spec["reuse_r0"] and not (resume and (progress / "shared-r0.json").exists()):
        starts += 1
    return sources, starts


def run_path(root, row):
    return (root if row["case"] in matrix.DYNAMIC else lab.RUNS) / row["run"]


def archive(root, path):
    if path.is_symlink():
        raise ValueError(f"不能恢复符号链接 {path}")
    if path.exists():
        dest = Path(tempfile.mkdtemp(prefix="interrupted-", dir=root))
        path.rename(dest / path.name)


def restore_capture(root, run, captured):
    """Keep incomplete exports together, preserving relative paths of both ranks."""
    validate_files(run, captured)
    check_source(lab.read(run / "plan.json"))
    products = ("export.log", "mcp.json", "alignment.json", "profile.json", "prefill_coverage.json",
                "ask-msagent.md", "diagnosis.json", "change.json", "inputs.json", "summary.json")
    paths = [run / name for name in products]
    paths.extend((run / "raw").rglob("*"))
    dest = None
    for path in paths:
        name = path.relative_to(run)
        if path.is_symlink():
            raise ValueError("采集目录不接受符号链接")
        if path.is_file() and name.as_posix() not in captured:
            if dest is None:
                dest = Path(tempfile.mkdtemp(prefix="interrupted-", dir=root)) / run.name
            (dest / name).parent.mkdir(parents=True, exist_ok=True)
            path.rename(dest / name)


@contextmanager
def stage(root, case, name):
    try:
        yield
    except (Exception, KeyboardInterrupt) as exc:
        message = str(exc)
        kind = lab.progress.failure_category(exc, name)
        with (root / "failures.jsonl").open("a") as f:
            print(json.dumps(dict(time=lab.now(), stage=case, operation=name, category=kind,
                                  error=message, exception=type(exc).__name__), ensure_ascii=False), file=f)
        raise


def check_source(plan):
    lab.profile_reuse.check_runtime(plan, lab.NODE_CFG)
    if (lab.git(lab.ENGINE, "status", "--porcelain").strip()
            or lab.snapshot(plan) != plan["environment"] or plan["baseline"] != lab.catalog.switches()):
        raise ValueError("矩阵要求保持干净源码、基线与采集环境一致")


def capture_status(root, row):
    """Use the same read-only recovery decision for preview and execution."""
    run = run_path(root, row)
    state = root / "progress" / row["case"]
    if run.is_symlink() or state.is_symlink() or (run / "raw").is_symlink():
        raise ValueError("实验目录不接受符号链接")
    if (state / "ready.json").is_file():
        return "ready"
    if (root / f"{row['case']}.json").exists():
        raise ValueError("已完成场景缺少恢复记录")
    if any((run / name).exists() for name in ("review.json", "arms.json", "manifest.json", "candidate.patch")):
        raise ValueError(f"不能覆盖已有研发或计时记录 {run}")
    if (state / "captured.json").is_file():
        return "captured"
    if not run.exists():
        return "new"
    if not state.is_dir():
        raise ValueError(f"编号已存在 {run}")
    if not (run / "scope.json").is_file() or (run / "inputs.json").exists():
        raise ValueError(f"无法安全恢复已有实验 {run}")
    return "retry"


def capture(root, spec, row):
    case = row["case"]
    run = run_path(root, row)
    state = root / "progress" / case
    dynamic = case in matrix.DYNAMIC
    raw = state / "captured.json"
    ready = state / "ready.json"
    status = capture_status(root, row)
    if status == "ready":
        with stage(root, case, "resume"):
            validate_files(run, {"inputs.json": lab.read(ready)})
            validate_files(run, lab.read(run / "inputs.json"))
        return
    with stage(root, case, "capture"):
        if status == "captured":
            restore_capture(root, run, lab.read(raw))
        else:
            state.mkdir(parents=True, exist_ok=True)
            if status == "retry":
                archive(root, run)
            if dynamic:
                matrix.dynamic_capture(run, row, spec["engine"], spec["devices"], spec["workspace"],
                                       reuse_r0=spec["reuse_r0"])
            else:
                lab._main(profile_args(row, spec), capture_only=True)
            lab.hub._write_atomic(raw, evidence_files(run))
    with stage(root, case, "analysis"):
        if dynamic:
            lab.align_profile(run, run / "raw", spec["csv"], lab.ENGINE)
            if not spec["reuse_r0"]:
                save(run / "summary.json", matrix.dynamic_observation(run, row))
            save(run / "inputs.json", evidence_files(run))
        else:
            lab.complete_profile(run, spec["csv"])
        validate_files(run, lab.read(raw))
        lab.hub._write_atomic(ready, digest(run / "inputs.json"))


def shared_plan(rows, plans):
    first = plans[0]
    common = {k: first[k] for k in ("node", "environment", "baseline", "devices", "engine")}
    if any(p.get("profile_runtime") != first.get("profile_runtime")
           or any(p[k] != v for k, v in common.items()) for p in plans):
        raise ValueError("跨场景基线或环境不一致")
    if "profile_runtime" in first:
        common["profile_runtime"] = first["profile_runtime"]
    workloads = []
    for row, plan in zip(rows, plans, strict=True):
        if row["case"] in matrix.DYNAMIC:
            workloads.append(row)
        else:
            workloads.append(dict(row, rounds=plan["rounds"]))
    return dict(common, mode="matrix_r0", matrix_workloads=workloads,
                profile_plans=[lab.hub.canonical_sha256(p) for p in plans])


def baseline(root, spec, rows):
    shared = spec["reuse_r0"]
    key = "shared" if shared else rows[0]["case"]
    runs = [run_path(root, r) for r in rows]
    for row, run in zip(rows, runs, strict=True):
        validate_files(run, {"inputs.json": lab.read(root / "progress" / row["case"] / "ready.json")})
        inputs = lab.read(run / "inputs.json")
        validate_files(run, {k: inputs[k] for k in ("plan.json", "profile.graph.json", "alignment.json")})
    plans = [lab.read(r / "plan.json") for r in runs]
    for run, original in zip(runs, plans, strict=True):
        lab.profile_reuse.check_runtime(original, lab.NODE_CFG)
        lab.profile_reuse.check_binding(run, original)
    plan = shared_plan(rows, plans) if shared else plans[0]
    ref = root / "baseline" / ("shared" if shared else runs[0].name)
    marker = root / "progress" / f"{key}-r0.json"
    if marker.exists():
        with stage(root, key, "resume"):
            validate_files(ref, {"inputs.json": lab.read(marker)})
            validate_files(ref, lab.read(ref / "inputs.json"))
            if lab.read(ref / "plan.json") != plan:
                raise ValueError("计时与采集计划不一致")
        return ref
    with stage(root, key, "R0"):
        if any((root / f"{row['case']}.json").exists() for row in rows):
            raise ValueError("已完成场景缺少计时恢复记录")
        if ref.exists():
            archive(root, ref)
        lab._create_run(ref)
        if shared:
            save(ref / "plan.json", plan)
            for i in range(len(rows)):
                (ref / str(i)).mkdir()
        else:
            (ref / "plan.json").write_bytes((runs[0] / "plan.json").read_bytes())
        graphs = [r / "profile.graph.json" for r in runs]
        if shared and not matching_graphs(*graphs):
            raise ValueError("共享 R0 要求各场景实测图配置完整且相同")
        (ref / "profile.graph.json").write_bytes(graphs[0].read_bytes())
        frozen = evidence_files(ref)
        # lab.execute re-enters the reservation with the R0 directory's basename.
        owner = dict(plan["node"], scope="experiment", stage="matrix_baseline", run=ref.name, matrix=root.name)
        with node.acquire_devices(lab._parse_tp2_devices(plan["devices"]), owner, lab.NODE_CFG["locks_dir"]):
            check_source(plan)
            with lab.reference_source(plan) as source:
                lab.execute(ref, "R0", plan, source=source)
            check_source(plan)
        validate_files(ref, frozen)
        validate_files(ref, {"R0.graph.json": digest(graphs[0])})
        if shared:
            command = lab.read(ref / "R0.command.json")
            stats = lab.read(ref / "R0.timing.json")["workloads"]
            if (command["exit_code"] != 0 or command["source_kind"] != "clean"
                    or command["devices"] != plan["devices"] or command["commit"] != plan["environment"]["commit"]
                    or lab.read(ref / "R0.settings.json") != plan["baseline"]
                    or [(w["case"], w["rounds"]) for w in stats] !=
                       [(w["case"], w.get("rounds", 1)) for w in plan["matrix_workloads"]]):
                raise ValueError("共享 R0 进程、基线或轮次不一致")
        for i, (run, row) in enumerate(zip(runs, rows, strict=True)):
            validate_files(run, {"inputs.json": lab.read(root / "progress" / row["case"] / "ready.json")})
            validate_files(run, lab.read(run / "inputs.json"))
            observe(run, row, ref / str(i) if shared else ref)
        save(ref / "inputs.json", evidence_files(ref))
        lab.hub._write_atomic(marker, digest(ref / "inputs.json"))
    return ref


def observe(run, row, target):
    if row["case"] in matrix.DYNAMIC:
        return matrix.dynamic_observation(run, row, target)
    return matrix.fixed_observation(run, target, lab.read(run / "plan.json"))


def publish(root, row, ref, index=None):
    run = run_path(root, row)
    case = row["case"]
    path = root / f"{case}.json"
    with stage(root, case, "publish"):
        target = ref / str(index) if index is not None else ref
        result = observe(run, row, target)
        if ref != run:
            result["baseline_inputs_sha256"] = digest(ref / "inputs.json")
        if index is not None:
            result["r0_index"] = index
        record = dict(result, run=run.name, inputs_sha256=digest(run / "inputs.json"), acceptance_passed=None)
        if path.exists():
            if lab.read(path) != record:
                raise ValueError("已完成场景摘要与原始证据不一致")
        else:
            lab.hub._write_atomic(path, record)


def execute(prefix, spec, *, resume):
    root = lab.RUNS / ".matrix" / prefix
    rows = spec["plans"]
    lab._parse_tp2_devices(spec["devices"])
    if not resume:
        for path in [root, *(run_path(root, r) for r in rows)]:
            if path.exists() or path.is_symlink():
                raise ValueError(f"编号已存在，请更换前缀 {path}")
        root.mkdir(parents=True)
    with (root / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if resume:
            if lab.read(root / "matrix.json") != spec:
                raise ValueError("矩阵计划已变化")
            if spec["workspace"]:
                lab._select_workspace(spec["workspace"])
            for row in rows:
                if (root / "progress" / row["case"] / "ready.json").is_file():
                    check_source(lab.read(run_path(root, row) / "plan.json"))
                    break
        else:
            save(root / "matrix.json", spec)
            save(root / "matrix.sha256.json", digest(root / "matrix.json"))
        for row in rows:
            capture(root, spec, row)
            if not spec["reuse_r0"]:
                ref = run_path(root, row) if row["case"] in matrix.DYNAMIC else baseline(root, spec, [row])
                publish(root, row, ref)
        if spec["reuse_r0"]:
            ref = baseline(root, spec, rows)
            for i, row in enumerate(rows):
                publish(root, row, ref, i)
