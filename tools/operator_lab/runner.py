"""Shared dual-rank process launcher, device locking, and batch runner (A1)."""

from __future__ import annotations

import os
import signal
import subprocess
import sys
import tempfile
import time
import uuid
from contextlib import ExitStack, suppress
from pathlib import Path
from typing import Any, Callable

import lab
import node

from .artifacts import check_version_header, load_json, load_jsonl, save_json, write_manifest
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
    """Launch rank 0 and rank 1 workers with isolated cache and guaranteed cleanup.

    Callers may pass module-level popen/killpg/monotonic functions so existing
    monkeypatches in legacy tests intercept cleanly.
    """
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
) -> dict[str, Any]:
    """Preview or execute one immutable TP2 discovery/held-out batch."""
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

    # Load frozen selection when running held-out automatically if not supplied.
    if stage == "heldout" and selected_variants_only is None:
        sel_path = root / "selection.json"
        if sel_path.is_file():
            sel = load_json(sel_path)
            selected_variants_only = {rk: dec["frozen_winner"] for rk, dec in sel["decisions"].items()}

    short_id = uuid.uuid4().hex[:8]
    batch_id = f"batch-{stage}-{short_id}"
    batch_dir = root / "batches" / batch_id
    batch_dir.mkdir(parents=True, exist_ok=False)
    (batch_dir / "samples").mkdir(parents=True, exist_ok=True)

    batch_plan = {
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
    }
    save_json(batch_dir / "batch_plan.json", batch_plan)

    if env_override is not None:
        env = dict(env_override)
    else:
        env = lab.runtime_env(
            {"devices": devices, "baseline": plan.get("context", {}).get("baseline", {"env": {}})},
            lab.ENGINE,
        )
        env.update((plan.get("context", {}).get("baseline") or {}).get("env") or {})
        # Pin visible logical devices to the requested TP2 pair.
        env["ASCEND_RT_VISIBLE_DEVICES"] = devices

    owner = dict(node.identity(lab.NODE_CFG), scope="experiment", stage=f"operator-lab-{stage}", run=batch_id)
    locked_s = 0.0
    exit_codes: dict[str, int] = {}
    status = "failed"
    err_msg: str | None = None
    start = time.monotonic()
    try:
        if acquire_lock:
            with node.acquire_devices(ids, owner, lab.NODE_CFG["locks_dir"]):
                start = time.monotonic()
                exit_codes = launch_dual_rank(
                    batch_dir,
                    env=env,
                    worker=worker,
                    timeout_s=timeout_s,
                    use_env_wrapper=use_env_wrapper,
                )
        else:
            exit_codes = launch_dual_rank(
                batch_dir,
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
        cost = {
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
        save_json(batch_dir / "cost.json", cost)

    relpaths = ["batch_plan.json", "cost.json", "samples/rank-0.jsonl", "samples/rank-1.jsonl"]
    manifest = write_manifest(batch_dir, relpaths, kind="operator_lab_batch")
    manifest["batch"] = {"batch_id": batch_id, "stage": stage, "fixture_only": bool(plan.get("fixture_only", False))}
    save_json(batch_dir / "manifest.json", manifest)
    # Validate written samples strictly before returning success.
    _, samples = load_and_validate_batch_samples(batch_dir)
    return {
        "status": "completed",
        "batch_id": batch_id,
        "batch_dir": str(batch_dir),
        "stage": stage,
        "sample_count": len(samples),
        "card_minutes": locked_s / 30.0,
        "model_starts": 0,
        "rank_exit_codes": exit_codes,
    }
