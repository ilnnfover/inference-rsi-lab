"""Shared dual-rank process launcher, device locking, isolated patch checkout, and atomic batch runner."""

from __future__ import annotations

import fcntl
import hashlib
import os
import signal
import subprocess
import sys
import tempfile
import time
import uuid
from contextlib import ExitStack, contextmanager, nullcontext, suppress
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from typing import Any, Callable

import lab
import node
import profile_reuse
from evidence import digest
from hub_records import canonical_sha256

from .artifacts import (
    check_version_header,
    load_json,
    load_jsonl,
    save_json,
    write_manifest,
)
from .batches import batch_inputs, selected_variants, verify_batch_inputs
from .contracts import GDN_TRIAL_FILE, gdn_trial_variants
from .dispatch.audit import _collect_stage_evals
from .dispatch.selector import select_discovery
from .probe_records import ProbeLaunch, record_attempt
from .registry import get_adapter
from .replay_inputs import load_batch_inputs
from .stats import load_and_validate_batch_samples

DEFAULT_LAUNCH_SCRIPT = """
set -eo pipefail
source "$RSI_RUNTIME_ENV"
cd /tmp
export VLLM_CACHE_ROOT="$RSI_REPLAY_CACHE"
export PYTHONPATH="$ASCEND_QWEN_SOURCE:$ASCEND_VLLM_HOST:${PYTHONPATH:-}"
export VLLM_WORKER_MULTIPROC_METHOD=spawn OMP_NUM_THREADS=1 VLLM_PLUGINS="$RSI_VLLM_PLUGINS"
exec python -B "$1" "$2" "$3"
"""


@dataclass(frozen=True)
class _LockDeadline:
    stop_s: float


def _wait_for_workers(processes, deadline, monotonic, sleep):
    while True:
        codes = [p.poll() for _, p in processes]
        if any(codes) or monotonic() >= deadline:
            raise RuntimeError("回放超时或某个 rank 失败，检查 rank-*.log")
        if None not in codes:
            return
        sleep(0.1)


def launch_dual_rank(
    folder: Path,
    *,
    env: dict[str, str],
    worker: Path,
    timeout_s: float | _LockDeadline = 240.0,
    ranks: tuple[int, ...] = (0, 1),
    script: str = DEFAULT_LAUNCH_SCRIPT,
    popen_fn: Callable[..., Any] | None = None,
    killpg_fn: Callable[[int, int], Any] | None = None,
    monotonic_fn: Callable[[], float] | None = None,
    sleep_fn: Callable[[float], Any] | None = None,
    use_env_wrapper: bool = True,
) -> dict[str, int]:
    """Launch rank 0 and rank 1 workers with isolated cache and guaranteed cleanup."""
    popen = popen_fn or subprocess.Popen
    killpg = killpg_fn or os.killpg
    monotonic = monotonic_fn or time.monotonic
    sleep = sleep_fn or time.sleep

    deadline = timeout_s.stop_s if isinstance(timeout_s, _LockDeadline) else None
    launch_env = dict(env)
    exit_codes: dict[str, int] = {}
    with ExitStack() as stack:
        launch_env["RSI_REPLAY_CACHE"] = stack.enter_context(tempfile.TemporaryDirectory(prefix="replay-cache-"))
        processes = []
        try:
            for rank in ranks:
                if deadline is not None and monotonic() >= deadline:
                    raise RuntimeError("启动双卡回放超时，检查 rank-*.log")
                log = stack.enter_context((folder / f"rank-{rank}.log").open("xb"))
                if use_env_wrapper:
                    cmd = ["bash", "-c", script, "replay", str(worker), str(folder), str(rank)]
                else:
                    cmd = [sys.executable, "-B", str(worker), str(folder), str(rank)]
                processes.append(
                    (
                        rank,
                        popen(
                            cmd,
                            env=launch_env,
                            stdout=log,
                            stderr=subprocess.STDOUT,
                            start_new_session=True,
                        ),
                    )
                )
            if deadline is None:
                deadline = monotonic() + timeout_s
            _wait_for_workers(processes, deadline, monotonic, sleep)
        finally:
            for rank, p in processes:
                if p.poll() is None:
                    with suppress(ProcessLookupError):
                        killpg(p.pid, signal.SIGKILL)
                rc = p.wait()
                exit_codes[str(rank)] = rc if isinstance(rc, int) and not isinstance(rc, bool) else -1
    return exit_codes


def _resolve_worker_path(adapter_id: str) -> Path:
    root = Path(__file__).resolve().parent / "workers"
    mapping = {
        "gdn_decode_preprocess": root / "gdn_preprocess_worker.py",
        "mm_allreduce": root / "mmar_lab_worker.py",
    }
    if adapter_id not in mapping:
        raise ValueError(f"适配器 {adapter_id!r} 尚未提供 S2 执行 worker")
    return mapping[adapter_id]


def _check_existing_stage_batch(root: Path, stage: str) -> None:
    batches_dir = root / "batches"
    if not batches_dir.is_dir():
        return
    for bdir in sorted(p for p in batches_dir.iterdir() if p.is_dir()):
        mpath = bdir / "manifest.json"
        if not mpath.is_file():
            raise ValueError(f"已发布批次目录缺少 manifest.json: {bdir.name}")
        meta = (load_json(mpath).get("batch") or {})
        if meta.get("stage") == stage:
            raise ValueError(f"阶段 {stage} 已有已发布批次 ({bdir.name})，禁止重复写入同一阶段")


def _validate_frozen_selection_for_heldout(root: Path, plan: dict[str, Any], workloads: list[dict[str, Any]]) -> tuple[dict[str, Any], str]:
    sel_path = root / "selection.json"
    if not sel_path.is_file():
        raise ValueError("执行 heldout 留出批次前必须先运行 fit 冻结 selection.json")
    selection = load_json(sel_path)
    check_version_header(selection)
    disc_evals, _, disc_digest, _ = _collect_stage_evals(plan, workloads, root, "discovery")
    if not disc_digest:
        raise ValueError("缺少已发布的 discovery 发现集批次，无法执行 heldout")
    expected = select_discovery(plan, workloads, disc_evals, discovery_digest=disc_digest)
    if selection != expected:
        raise ValueError("selection.json 与当前 discovery 发现集不一致，拒绝执行 heldout")
    return selection, digest(sel_path)


def _check_checkout(engine: Path, context: dict[str, Any], patch_sha: str | None) -> None:
    if lab.git(lab.HOST, "rev-parse", "HEAD").decode().strip() != context.get("host_commit"):
        raise ValueError("宿主 vLLM 提交与计划不符")
    if lab.git(lab.HOST, "status", "--porcelain").strip():
        raise ValueError("宿主 vLLM 工作树存在改动")
    if lab.git(engine, "rev-parse", "HEAD").decode().strip() != context.get("engine_commit"):
        raise ValueError("引擎提交与计划不符")
    if patch_sha is None:
        if lab.git(engine, "status", "--porcelain").strip():
            raise ValueError("无补丁引擎工作树存在改动")
    elif (lab.git(engine, "ls-files", "--others", "--exclude-standard").strip()
          or hashlib.sha256(lab.git(engine, "diff", "--binary", "HEAD")).hexdigest() != patch_sha):
        raise ValueError("引擎工作树与计划 candidate.patch 不一致")


def _trial_environment(plan, source, worker):
    """Only V may change. Bind the actual checkout, worker and runtime to the batch cost."""
    commit = plan["context"]["engine_commit"]
    if plan["variants"] != gdn_trial_variants(commit, plan["candidate_patch"]["sha256"]):
        raise ValueError("GDN F/V 版本与冻结计划不符")
    if lab.git(source, "diff", "--name-status", "HEAD").decode().splitlines() != [f"A\t{GDN_TRIAL_FILE}"]:
        raise ValueError(f"GDN 试验补丁只能新增 {GDN_TRIAL_FILE}")
    if digest(worker) != plan["code_digests"]["workers/gdn_preprocess_worker.py"]:
        raise ValueError("GDN 试验 worker 与冻结计划不符")
    return _gdn_runtime(plan, source)


def _gdn_runtime(plan, source):
    runtime = lab.doctor(engine=source)
    return {
        "node_id": runtime["node"]["node_id"], "hardware_tag": runtime["node"]["hardware_tag"],
        "devices": [runtime["logical_to_physical"][d] for d in plan["devices"].split(",")],
        "versions": runtime["versions"], "extensions": runtime["extensions"],
        "runtime": profile_reuse.runtime_settings(lab.NODE_CFG),
        "f_sha256": digest(source / "vllm_ascend/ops/triton/gdn_decode_preprocess.py"),
    }


@contextmanager
def _prepare_patched_checkout(root: Path, plan: dict[str, Any], *, engine_override: Path | None = None):
    """Validate the exact source and host before launch and before publishing."""
    patch_info = plan.get("candidate_patch")
    if plan["operator_id"] == "mm_allreduce" and not patch_info:
        raise ValueError("mm_allreduce 实测需要已绑定的 candidate.patch")
    ctx = plan["context"]
    patch_sha = patch_info["sha256"] if patch_info else None
    expected_sha = patch_sha or hashlib.sha256(b"").hexdigest()
    if any(v.get("patch_sha256", expected_sha) != expected_sha for v in plan.get("variants", [])):
        raise ValueError("候选实现的补丁摘要与计划不一致")
    if patch_info:
        patch_file = root / "candidate.patch"
        if (patch_info["file"] != patch_file.name or patch_file.is_symlink()
                or not patch_file.is_file() or digest(patch_file) != patch_sha):
            raise ValueError("candidate.patch 缺失或摘要与计划不符")
    with ExitStack() as stack:
        if engine_override is not None:
            engine = Path(engine_override).resolve()
            if not engine.is_dir():
                raise ValueError(f"engine_override 目录不存在: {engine_override}")
        elif patch_info:
            pin = dict(lab.catalog.read("baseline"), development=ctx["engine_commit"])
            ws = stack.enter_context(node.temporary_workspace("oplab-patch-", pin, cfg=lab.NODE_CFG, seed_repo=lab.ENGINE))
            engine = ws.engine
            lab._apply_patch(engine, patch_file, patch_sha)
        else:
            engine = lab.ENGINE
        _check_checkout(engine, ctx, patch_sha)
        yield engine
        _check_checkout(engine, ctx, patch_sha)


def preview_batch(root: Path, *, devices: str, stage: str = "discovery") -> dict[str, Any]:
    """Build a zero-side-effect preview for `operator_lab run`."""
    root = root.resolve()
    plan, workloads = load_batch_inputs(root)
    adapter_id = plan["operator_id"]
    _check_launch(root, plan, workloads, None)
    spec = get_adapter(adapter_id)
    inputs = batch_inputs(plan, workloads, stage)
    rounds, repeats = inputs["rounds"], inputs["repeats"]
    variants = [v for v in plan.get("variants") or [] if v["variant_id"] not in ("baseline", "__aa__")]
    return {
        "status": "preview",
        "will_execute": False,
        "adapter_id": adapter_id,
        "adapter_version": spec.adapter_version,
        "backend": spec.backend,
        "context_id": plan["context_id"],
        "source_kind": plan.get("source_kind"),
        "devices": devices,
        "stage": stage,
        "cases_count": len(workloads),
        "variants_count": len(variants),
        "rounds": rounds,
        "repeats": repeats,
        "estimated_pairs": len(workloads) * (len(variants) + 1) * rounds,
        "model_starts": 0,
        "candidate_patch": plan.get("candidate_patch"),
        "worker": str(_resolve_worker_path(adapter_id)),
    }


def _launch_env(plan, source_engine, env_override):
    devices = plan["devices"]
    if env_override is not None:
        env = dict(env_override)
    else:
        baseline = plan["context"]["baseline"]
        env = lab.runtime_env({"devices": devices, "baseline": baseline}, source_engine)
        env.update(baseline.get("env") or {})
    env.update(
        ASCEND_QWEN_SOURCE=str(source_engine),
        ASCEND_VLLM_HOST=str(lab.HOST),
        ASCEND_RT_VISIBLE_DEVICES=devices,
    )
    return env


def _check_launch(root, plan, workloads, probe):
    nested = root.parent.name == "probes" and (root.parent.parent / "plan.json").is_file()
    if probe is None:
        if "probe" in plan or nested:
            raise ValueError("补测子批次只能通过父目录 probe 命令执行")
        return
    if not nested or "probe" not in plan:
        raise ValueError("probe 仅能执行已冻结的补测子计划")
    if (
        canonical_sha256(plan) != probe.plan_sha256
        or canonical_sha256(workloads) != probe.workloads_sha256
    ):
        raise ValueError("补测启动前计划或输入已变化")
    if not probe.environment or probe.remaining_s < 1:
        raise ValueError("补测缺少环境绑定或预算不足")


def _bind_environment(plan, source, worker, *, cpu_only, probe):
    if plan["operator_id"] != "gdn_decode_preprocess":
        return {}
    if cpu_only:
        environment = {"backend": "cpu_test_worker"}
    elif plan["variants"][0].get("role") == "F":
        environment = _trial_environment(plan, source, worker)
    else:
        environment = _gdn_runtime(plan, source)
    if probe and environment != probe.environment:
        raise ValueError("补测与发现集运行环境不一致，已在锁卡前停止")
    return {"trial_environment": environment}


def _time_locked(launch, cost, *, timeout_s, probe):
    start = time.monotonic()
    if probe:
        timeout_s = _LockDeadline(start + min(timeout_s, probe.remaining_s - 0.5))
    try:
        cost["rank_exit_codes"] = launch(timeout_s=timeout_s)
    finally:
        locked_s = max(0.0, time.monotonic() - start)
        cost.update(locked_s=locked_s, card_minutes=locked_s / 30.0)
        if probe:
            cost["budget_overrun_s"] = max(0.0, locked_s - probe.remaining_s)
    if cost.get("budget_overrun_s"):
        raise RuntimeError("补测清理后占用时间超出剩余预算")


def _save_failure(attempt_dir, cost, manifest, error, *, probe):
    save_json(attempt_dir / "cost.json", dict(cost, status="failed", error=str(error)))
    if probe:
        files = ["batch_plan.json", "cost.json"]
        files.extend(p.name for p in attempt_dir.glob("rank-*.numerical"))
        files.extend(f"samples/{p.name}" for p in (attempt_dir / "samples").glob("rank-*.jsonl"))
        write_manifest(attempt_dir, files, kind="operator_lab_failed_probe")
    elif manifest is not None:
        manifest["files"]["cost.json"] = digest(attempt_dir / "cost.json")
        save_json(attempt_dir / "manifest.json", manifest)


def _batch_plan(root, plan, workloads, stage, selected_variants_only):
    # Enforce discovery-before-heldout ordering [125-P2-1].
    selection_sha256: str | None = None
    discovery_digest: str | None = None
    if stage == "heldout":
        sel, selection_sha256 = _validate_frozen_selection_for_heldout(root, plan, workloads)
        discovery_digest = sel["discovery_digest"]
        frozen = selected_variants(sel)
        if selected_variants_only is not None and selected_variants_only != frozen:
            raise ValueError("留出批次的执行候选与冻结选择不一致")
        selected_variants_only = frozen
    elif selected_variants_only is not None:
        raise ValueError("发现批次必须测量计划中的所有候选")

    # Stage execution inside root/attempts/<batch_id> so failures never pollute root/batches/ [125-P2-2].
    short_id = uuid.uuid4().hex[:8]
    batch_id = f"batch-{stage}-{short_id}"
    return {
        **batch_inputs(plan, workloads, stage),
        "batch_id": batch_id,
        "selected_variants_only": selected_variants_only,
        "selection_sha256": selection_sha256,
        "discovery_digest": discovery_digest,
    }


def run_batch(
    root: Path,
    *,
    devices: str = "0,1",
    stage: str | ProbeLaunch = "discovery",
    execute: bool = False,
    timeout_s: float = 240.0,
    worker_override: Path | None = None,
    env_override: dict[str, str] | None = None,
    acquire_lock: bool = True,
    use_env_wrapper: bool = True,
    selected_variants_only: dict[str, str] | None = None,
    engine_override: Path | None = None,
) -> dict[str, Any]:
    """Preview or publish a TP2 batch. A probe needs the parent loop's bound launch and lock.

    Ordinary discovery and heldout accept the original string stages. Probe failures keep
    their input and cost digests alongside their diagnostics for explicit retry.
    """
    probe = stage if isinstance(stage, ProbeLaunch) else None
    if probe:
        stage = "discovery"
    if stage not in ("discovery", "heldout"):
        raise ValueError(f"非法 stage: {stage!r}")
    root = root.resolve()
    ids = lab._parse_tp2_devices(devices)
    if not execute:
        return preview_batch(root, devices=devices, stage=stage)

    plan, workloads = load_batch_inputs(root)
    _check_launch(root, plan, workloads, probe)
    adapter_id = plan["operator_id"]
    worker = worker_override or _resolve_worker_path(adapter_id)
    if not worker.is_file():
        raise ValueError(f"worker 脚本不存在: {worker}")

    if devices != plan["devices"]:
        raise ValueError("执行设备与冻结计划不一致")
    _check_existing_stage_batch(root, stage)

    batch_plan = _batch_plan(root, plan, workloads, stage, selected_variants_only)
    batch_id = batch_plan["batch_id"]
    attempt_dir = root / "attempts" / batch_id
    (attempt_dir / "samples").mkdir(parents=True, exist_ok=False)
    save_json(attempt_dir / "batch_plan.json", batch_plan)

    if probe:
        record_attempt(attempt_dir)
    cpu_only = engine_override is None and worker_override is not None and env_override is not None
    if cpu_only:
        patch_cm = nullcontext(lab.ENGINE)  # CPU-only test worker without an engine.
    else:
        patch_cm = _prepare_patched_checkout(root, plan, engine_override=engine_override)

    published_dir = root / "batches" / batch_id
    cost = {
        "batch_id": batch_id, "stage": stage, "model_starts": 0,
        "locked_s": 0.0, "card_minutes": 0.0, "rank_exit_codes": {},
    }
    manifest = None
    try:
        with patch_cm as source_engine:
            cost.update(
                _bind_environment(plan, source_engine, worker, cpu_only=cpu_only, probe=probe)
            )
            env = _launch_env(plan, source_engine, env_override)
            owner = dict(
                node.identity(lab.NODE_CFG),
                scope="experiment",
                stage=f"operator-lab-{stage}",
                run=batch_id,
            )
            lock = (
                node.acquire_devices(ids, owner, lab.NODE_CFG["locks_dir"])
                if acquire_lock
                else nullcontext()
            )
            launch = partial(
                launch_dual_rank,
                attempt_dir,
                env=env,
                worker=worker,
                use_env_wrapper=use_env_wrapper,
            )
            with lock:
                _time_locked(launch, cost, timeout_s=timeout_s, probe=probe)

        save_json(attempt_dir / "cost.json", dict(cost, status="completed"))
        relpaths = ["batch_plan.json", "cost.json", "samples/rank-0.jsonl", "samples/rank-1.jsonl"]
        manifest = write_manifest(attempt_dir, relpaths, kind="operator_lab_batch")
        manifest["batch"] = {
            key: batch_plan[key]
            for key in ("batch_id", "stage", "fixture_only", "selection_sha256", "discovery_digest")
        }
        save_json(attempt_dir / "manifest.json", manifest)
        _, samples = load_and_validate_batch_samples(attempt_dir)
        verify_batch_inputs(attempt_dir, manifest, samples, plan, workloads)

        # Even serialized device access can leave concurrent attempts past preflight.
        with (root / f".{stage}.lock").open("a") as publish_lock:
            fcntl.flock(publish_lock, fcntl.LOCK_EX)
            _check_existing_stage_batch(root, stage)
            if load_json(root / "plan.json") != plan or load_jsonl(root / "workloads.jsonl") != workloads:
                raise ValueError("执行期间计划或工作负载已变化")
            published_dir.parent.mkdir(exist_ok=True)
            os.replace(attempt_dir, published_dir)
    except (Exception, KeyboardInterrupt) as exc:
        _save_failure(attempt_dir, cost, manifest, exc, probe=probe)
        if cost.get("budget_overrun_s"):
            raise RuntimeError(
                f"补测超出预算 {cost['budget_overrun_s']:.6f} 秒，已记账: {exc}"
            ) from exc
        raise
    return {
        "status": "completed",
        "batch_id": batch_id,
        "batch_dir": str(published_dir),
        "stage": stage,
        "sample_count": len(samples),
        "card_minutes": cost["card_minutes"],
        "model_starts": 0,
        "rank_exit_codes": cost["rank_exit_codes"],
    }
