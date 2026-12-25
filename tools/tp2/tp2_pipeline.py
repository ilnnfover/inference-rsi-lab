"""One-shot preparation and scoped reuse for isolated TP2 startup and Quick runs."""

import json
import os
import sys
import tempfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack, contextmanager
from pathlib import Path
from unittest.mock import patch

import lab
from tools.tp2 import tp2_pack

STATUS = "RSI_TP2_STATUS"
MARKER = "RSI CPU shard gate "
SCRIPTS = ("tp2_cache.py", "tp2_cpu.py", "tp2_pack.py", "tp2_pipeline.py", "tp2_ready.py", "tp2_slices.py")


def cpu_runtime():
    """Initialize only the supervisor's CPU backend before starting any threads."""
    begin = time.monotonic()
    with patch.dict(os.environ, TORCH_DEVICE_BACKEND_AUTOLOAD="0", OPENBLAS_NUM_THREADS="1",
                    OMP_NUM_THREADS=os.environ.get("OMP_NUM_THREADS", "4")):
        import torch

        if "torch_npu" in sys.modules:
            raise ValueError("CPU 分片控制进程已加载 torch_npu，请使用新进程")
        # OMP_NUM_THREADS alone is insufficient after restoring the launch
        # environment. New rank threads can otherwise select all host CPUs.
        threads = min(4, torch.get_num_threads())
        torch.set_num_threads(threads)
    return {"setup_s": time.monotonic() - begin, "threads": threads, "torch": str(torch.__version__)}


@contextmanager
def memory_sample():
    """Include the supervisor's anonymous files and children, which RSS alone misses."""
    usage = Path("/sys/fs/cgroup/memory.current")
    stop = threading.Event()
    samples = []

    def sample():
        while True:
            try:
                samples.append(int(usage.read_text()))
            except (OSError, ValueError):
                samples.clear()
                return
            if stop.wait(0.5):
                return

    result = {}
    observer = threading.Thread(target=sample, daemon=True)
    observer.start()
    try:
        yield result
    finally:
        stop.set()
        observer.join()
        if samples:
            result.update(start_bytes=samples[0], peak_bytes=max(samples), samples=len(samples))


def reference(root, engine, devices, env, workloads):
    """Bind each freshly verified CPU export to the clean reference on this node."""
    manifest = lab.read(root / "probe.json")
    plan = lab.read(root / "native" / "plan.json")
    original = plan["environment"]
    expected = dict(engine, language_model_only=True, safetensors_load_strategy="lazy",
                    worker_cls="tools.tp2.tp2_native.NativeAuditWorker")
    if (manifest["order"] != ["native"] or manifest["workloads"] != workloads or plan["devices"] != devices
            or plan["engine"] != expected or plan["baseline"] != lab.catalog.switches()
            or plan["quick_compile_cache"] is not False or plan["startup_compiler"] != "aot"
            or plan["runtime_env_sha256"] != lab.digest(Path(lab.NODE_CFG["runtime_env"]))):
        raise ValueError("原生对照与当前双卡配置或负载不一致")
    for key in ("commit", "host_commit", "registry", "code", "model_files", "weights_stat", "runner", "launcher"):
        if env[key] != original[key]:
            raise ValueError(f"原生对照环境发生变化 {key}")
    for key in ("pin", "versions", "extensions", "logical_to_physical", "devices"):
        if original["runtime"][key] != env["runtime"][key]:
            raise ValueError(f"原生对照运行时发生变化 {key}")
    index = Path(engine["model"]) / "model.safetensors.index.json"
    if lab.digest(index) != manifest["scripts"][index.name]:
        raise ValueError("权重索引变化")
    return tp2_pack.native_records(root)


def publish(path, root):
    # Never expose partial JSON. Both ranks must see exactly one decision.
    decision = {"fallback": True} if root is None else {"root": str(root)}
    draft = path.with_suffix(".pending")
    lab.save(draft, decision)
    os.link(draft, path)
    draft.unlink()


def gates(log, *, ready=True):
    rows = [json.loads(line.split(MARKER, 1)[1]) for line in log.read_text(errors="replace").splitlines()
            if MARKER in line]
    if sorted(r["rank"] for r in rows) != [0, 1] or any(r["ready"] is not ready for r in rows):
        raise ValueError("分片未在两卡全部就绪，保留原始加载回退，不纳入加速对比")
    return {str(r["rank"]): r["wait_s"] for r in rows}


class Pipeline(ExitStack):
    """Keep only the parallel run's sealed files alive for exactly one more launch."""

    def __init__(self, engine, records, workers):
        super().__init__()
        self.engine = engine
        self.records = records
        self.workers = workers
        self.held = None
        self.results = {}

    def prepare(self, scope, status, name):
        start = time.monotonic()
        cpu = time.process_time()
        try:
            shards, measured = scope.enter_context(tp2_pack.prepared(self.engine, self.records, self.workers))
            shards.check()
        except Exception as error:  # noqa: BLE001 - native reader errors must also unblock both ranks
            # A diagnostic rejects a fallback. Quick can run both arms natively.
            self.results[name] = {"fallback": type(error).__name__, "error": str(error)}
            publish(status, None)
            return
        self.results[name] = {**measured, "prepare_s": time.monotonic() - start,
                              "prepare_cpu_s": time.process_time() - cpu}
        if name == "parallel":
            self.held = shards
        publish(status, shards.root)

    @contextmanager
    def release_after_load(self, status, result):
        """Only the final consumer may trigger release. Join before unlocking, even on failure."""
        status.with_name("release-on-load").touch(exist_ok=False)
        loaded = [status.with_name(f"loaded-{r}") for r in (0, 1)]
        stop = threading.Event()

        def release():
            while True:
                finished = stop.wait(0.05)
                if all(p.is_file() for p in loaded):
                    break
                if finished:
                    return None
            begin = time.monotonic()
            self.close()
            self.held = None
            return begin, time.monotonic()

        with ThreadPoolExecutor(max_workers=1) as pool:
            future = pool.submit(release)
            try:
                yield
            finally:
                returned = time.monotonic()
                stop.set()
            times = future.result()
        if times is None:
            raise ValueError("末轮缺少两卡加载完成信号")
        begin, end = times
        result.update(release_s=end - begin, release_tail_s=max(0, end - returned),
                      release_lead_s=max(0, returned - end))

    @contextmanager
    def arm(self, folder, *, quick_arm=None):
        name = folder.name if quick_arm is None else {"R0": "parallel", "00-0-B1": "again"}[quick_arm]
        if name not in ("serial", "parallel", "again") or STATUS in os.environ:
            raise ValueError("非法分片启动顺序或已有分片状态变量")
        with tempfile.TemporaryDirectory(prefix="tp2-barrier-") as temp, ExitStack() as local:
            status = Path(temp) / "status.json"
            os.environ[STATUS] = str(status)
            try:
                if quick_arm and name == "again" and self.results.get("parallel", {}).get("fallback"):
                    self.results[name] = {"fallback": "native_reference", "prepare_s": 0.0}
                    publish(status, None)
                elif name == "again":
                    if self.held is None:
                        raise ValueError("不存在前一轮已校验的分片")
                    self.held.check()
                    self.results[name] = {"prepare_s": 0.0}
                    if quick_arm:
                        local.enter_context(self.release_after_load(status, self.results[name]))
                    publish(status, self.held.root)
                elif name == "serial":
                    self.prepare(local, status, name)
                else:
                    pool = local.enter_context(ThreadPoolExecutor(max_workers=1))
                    preparation = pool.submit(self.prepare, self, status, name)
                    local.callback(preparation.result)
                yield
            finally:
                del os.environ[STATUS]
        if name == "again" and not quick_arm:
            before_release = time.monotonic()
            self.close()
            self.held = None
            self.results[name]["release_s"] = time.monotonic() - before_release
        result = self.results[name]
        log = folder / f"{quick_arm or 'R0'}.log"
        expect_shards = not (quick_arm and result.get("fallback"))
        try:
            result["wait_s"] = gates(log, ready=expect_shards)
        finally:
            lab.save(folder / (f"{quick_arm}.preparation.json" if quick_arm else "preparation.json"), result)
        if ("[sharded_state_loader.py:" in log.read_text(errors="replace")) != expect_shards:
            raise ValueError("原生分片加载证据与两卡决定不符")
