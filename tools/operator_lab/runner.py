"""Shared dual-rank process launcher, device locking, isolated patch checkout, and atomic batch runner."""

from __future__ import annotations

import os
import signal
import subprocess
import sys
import tempfile
import time
import uuid
from contextlib import ExitStack, nullcontext, suppress
from pathlib import Path
from typing import Any, Callable

import lab
import node
from evidence import digest

from .artifacts import check_version_header, load_json, load_jsonl, save_json, write_manifest
from .dispatch.audit import _collect_stage_evals
from .dispatch.selector import select_discovery
from .registry import get_adapter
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


def launch_dual_rank(
    folder: Path,
    *,
    env: dict[str, str],
    worker: Path,
    timeout_s: float = 240.0,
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

    launch_env = dict(env)
    exit_codes: dict[str, int] = {}
    with ExitStack() as stack:
        launch_env["RSI_REPLAY_CACHE"] = stack.enter_context(tempfile.TemporaryDirectory(prefix="replay-cache-"))
        processes = []
        try:
            for rank in ranks:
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
            deadline = monotonic() + timeout_s
            while True:
                codes = [p.poll() for _, p in processes]
                if any(codes) or monotonic() > deadline:
                    raise RuntimeError("回放超时或某个 rank 失败，检查 rank-*.log")
                if None not in codes:
                    break
                sleep(0.1)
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


def _prepare_patched_checkout(root: Path, plan: dict[str, Any]):
    """Context manager yielding an isolated engine checkout with verified candidate.patch applied."""
    patch_info = plan.get("candidate_patch")
    adapter_id = plan["operator_id"]
    if adapter_id == "mm_allreduce" and not patch_info:
        raise ValueError("mm_allreduce 实测需要已绑定的 candidate.patch")
    if not patch_info:
        return nullcontext(lab.ENGINE)
    patch_file = root / patch_info["file"]
    if not patch_file.is_file() or digest(patch_file) != patch_info["sha256"]:
        raise ValueError("candidate.patch 缺失或摘要与计划不符")
    ctx = plan.get("context") or {}
    expected_commit = ctx.get("engine_commit")
    expected_host = ctx.get("host_commit")
    if expected_host and lab.git(lab.HOST, "rev-parse", "HEAD").decode().strip() != expected_host:
        raise ValueError("宿主 vLLM 提交与计划不符")
    pin = dict(lab.catalog.read("baseline"))
    if expected_commit:
        pin["development"] = expected_commit

    class _PatchedContext:
        def __enter__(self) -> Path:
            self._cm = node.temporary_workspace("oplab-patch-", pin, cfg=lab.NODE_CFG, seed_repo=lab.ENGINE)
            ws = self._cm.__enter__()
            try:
                lab._apply_patch(ws.engine, patch_file, patch_info["sha256"])
            except BaseException:
                self._cm.__exit__(*sys.exc_info())
                raise
            return ws.engine

        def __exit__(self, exc_type, exc, tb):
            return self._cm.__exit__(exc_type, exc, tb)

    return _PatchedContext()


def preview_batch(root: Path, *, devices: str, stage: str = "discovery") -> dict[str, Any]:
    """Build a zero-side-effect preview for `operator_lab run`."""
    root = root.resolve()
    plan = load_json(root / "plan.json")
    check_version_header(plan)
    workloads = load_jsonl(root / "workloads.jsonl")
    adapter_id = plan["operator_id"]
    spec = get_adapter(adapter_id)
    thresholds = plan.get("thresholds") or {}
    rounds = int(thresholds.get("min_rounds", 8))
    repeats = int(thresholds.get("repeats", 1))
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


def run_batch(
    root: Path,
    *,
    devices: str = "0,1",
    stage: str = "discovery",
    execute: bool = False,
    timeout_s: float = 240.0,
    worker_override: Path | None = None,
    env_override: dict[str, str] | None = None,
    acquire_lock: bool = True,
    use_env_wrapper: bool = True,
    selected_variants_only: dict[str, str] | None = None,
    engine_override: Path | None = None,
) -> dict[str, Any]:
    """Preview or execute one immutable TP2 discovery/held-out batch with atomic publishing."""
    if stage not in ("discovery", "heldout"):
        raise ValueError(f"非法 stage: {stage!r}")
    root = root.resolve()
    ids = lab._parse_tp2_devices(devices)
    if not execute:
        return preview_batch(root, devices=devices, stage=stage)

    plan = load_json(root / "plan.json")
    check_version_header(plan)
    workloads = load_jsonl(root / "workloads.jsonl")
    adapter_id = plan["operator_id"]
    worker = worker_override or _resolve_worker_path(adapter_id)
    if not worker.is_file():
        raise ValueError(f"worker 脚本不存在: {worker}")

    # Prevent duplicate published batches for the same stage [125-P2-2].
    _check_existing_stage_batch(root, stage)

    # Enforce discovery-before-heldout ordering [125-P2-1].
    selection_sha256: str | None = None
    discovery_digest: str | None = None
    if stage == "heldout":
        sel, selection_sha256 = _validate_frozen_selection_for_heldout(root, plan, workloads)
        discovery_digest = sel["discovery_digest"]
        if selected_variants_only is None:
            selected_variants_only = {rk: dec["frozen_winner"] for rk, dec in sel["decisions"].items()}

    # Stage execution inside root/attempts/<batch_id> so failures never pollute root/batches/ [125-P2-2].
    short_id = uuid.uuid4().hex[:8]
    batch_id = f"batch-{stage}-{short_id}"
    attempt_dir = root / "attempts" / batch_id
    attempt_dir.mkdir(parents=True, exist_ok=False)
    (attempt_dir / "samples").mkdir(parents=True, exist_ok=True)

    batch_plan: dict[str, Any] = {
        "scope": plan["scope"],
        "schema_version": plan["schema_version"],
        "batch_id": batch_id,
        "stage": stage,
        "adapter_id": adapter_id,
        "context_id": plan["context_id"],
        "fixture_only": bool(plan.get("fixture_only", False)),
        "source_kind": plan.get("source_kind", "unknown"),
        "devices": devices,
        "seed": int(plan.get("seed", 42)) + (10000 if stage == "heldout" else 0),
        "warmups": int((plan.get("thresholds") or {}).get("warmups", 3)),
        "rounds": int((plan.get("thresholds") or {}).get("min_rounds", 8)),
        "repeats": int((plan.get("thresholds") or {}).get("repeats", 1)),
        "use_graph": bool(plan.get("use_graph", True)),
        "variants": plan["variants"],
        "workloads": workloads,
        "selected_variants_only": selected_variants_only,
        "selection_sha256": selection_sha256,
        "discovery_digest": discovery_digest,
    }
    save_json(attempt_dir / "batch_plan.json", batch_plan)

    if engine_override is not None:
        eng_path = Path(engine_override).resolve()
        if not eng_path.is_dir():
            raise ValueError(f"engine_override 目录不存在: {engine_override}")
        patch_info = plan.get("candidate_patch")
        if patch_info:
            import hashlib

            actual_sha = hashlib.sha256(lab.git(eng_path, "diff", "--binary", "HEAD")).hexdigest()
            if actual_sha != patch_info["sha256"]:
                raise ValueError("engine_override 当前补丁摘要与计划 candidate_patch 不一致")
        patch_cm = nullcontext(eng_path)
    elif worker_override is not None and env_override is not None:
        patch_cm = nullcontext(lab.ENGINE)
    else:
        patch_cm = _prepare_patched_checkout(root, plan)

    locked_s = 0.0
    exit_codes: dict[str, int] = {}
    status = "failed"
    err_msg: str | None = None
    start = time.monotonic()
    with patch_cm as source_engine:
        if env_override is not None:
            env = dict(env_override)
        else:
            env = lab.runtime_env(
                {"devices": devices, "baseline": plan.get("context", {}).get("baseline", {"env": {}})},
                source_engine,
            )
            env.update((plan.get("context", {}).get("baseline") or {}).get("env") or {})
            env["ASCEND_RT_VISIBLE_DEVICES"] = devices

        owner = dict(node.identity(lab.NODE_CFG), scope="experiment", stage=f"operator-lab-{stage}", run=batch_id)
        try:
            if acquire_lock:
                with node.acquire_devices(ids, owner, lab.NODE_CFG["locks_dir"]):
                    start = time.monotonic()
                    exit_codes = launch_dual_rank(
                        attempt_dir,
                        env=env,
                        worker=worker,
                        timeout_s=timeout_s,
                        use_env_wrapper=use_env_wrapper,
                    )
            else:
                exit_codes = launch_dual_rank(
                    attempt_dir,
                    env=env,
                    worker=worker,
                    timeout_s=timeout_s,
                    use_env_wrapper=use_env_wrapper,
                )
            status = "completed"
        except Exception as exc:
            err_msg = str(exc)
            raise
        finally:
            locked_s = max(0.0, time.monotonic() - start)
            cost: dict[str, Any] = {
                "batch_id": batch_id,
                "stage": stage,
                "status": status,
                "locked_s": locked_s,
                "card_minutes": locked_s / 30.0,
                "model_starts": 0,
                "rank_exit_codes": exit_codes,
            }
            if err_msg:
                cost["error"] = err_msg
            save_json(attempt_dir / "cost.json", cost)

    relpaths = ["batch_plan.json", "cost.json", "samples/rank-0.jsonl", "samples/rank-1.jsonl"]
    manifest = write_manifest(attempt_dir, relpaths, kind="operator_lab_batch")
    manifest["batch"] = {
        "batch_id": batch_id,
        "stage": stage,
        "fixture_only": bool(plan.get("fixture_only", False)),
        "selection_sha256": selection_sha256,
        "discovery_digest": discovery_digest,
    }
    save_json(attempt_dir / "manifest.json", manifest)
    try:
        _, samples = load_and_validate_batch_samples(attempt_dir)
        by_rank: dict[int, set[str]] = {0: set(), 1: set()}
        for s in samples:
            if s.get("batch_id") != batch_id or s.get("stage") != stage:
                raise ValueError(f"样本 batch_id/stage 与当前批次不符: {s.get('batch_id')}/{s.get('stage')}")
            rk = int(s["rank"])
            if rk in by_rank:
                by_rank[rk].add(s["case_id"])
        if not by_rank[0] or not by_rank[1]:
            raise ValueError("批次缺少有效样本（至少一侧 rank 为空），拒绝发布")
        expected_cases = {w["case_id"] for w in workloads}
        for r in (0, 1):
            missing = sorted(expected_cases - by_rank[r])
            if missing:
                raise ValueError(f"rank-{r} 缺少必要 case 样本: {', '.join(missing)}")
    except Exception as exc:
        cost_data = load_json(attempt_dir / "cost.json")
        cost_data["status"] = "failed"
        cost_data["error"] = str(exc)
        save_json(attempt_dir / "cost.json", cost_data)
        raise

    # Atomic publish to root/batches/<batch_id> only after full validation succeeds.
    batches_root = root / "batches"
    batches_root.mkdir(parents=True, exist_ok=True)
    published_dir = batches_root / batch_id
    os.replace(attempt_dir, published_dir)
    return {
        "status": "completed",
        "batch_id": batch_id,
        "batch_dir": str(published_dir),
        "stage": stage,
        "sample_count": len(samples),
        "card_minutes": locked_s / 30.0,
        "model_starts": 0,
        "rank_exit_codes": exit_codes,
    }
