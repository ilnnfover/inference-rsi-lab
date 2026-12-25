"""Resume a named local Quick request only at verified batch boundaries."""

import fcntl
import os
from contextlib import contextmanager
from pathlib import Path

import lab


@contextmanager
def request_lock(name):
    # Wait on this request, never on a device. Concurrent retries then read
    # the first invocation's completed batches instead of starting them again.
    root = lab.RUNS / ".quick" / "requests" / lab.node.sanitize_id(name, "预筛请求编号")
    root.mkdir(parents=True, exist_ok=True)
    if root.resolve() != lab.RUNS.resolve() / ".quick" / "requests" / name:
        raise ValueError("预筛请求目录不能是符号链接")
    fd = os.open(root, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX)
        if not os.path.samestat(os.fstat(fd), root.stat(follow_symlinks=False)):
            raise ValueError("预筛请求目录已被替换")
        yield root
    finally:
        os.close(fd)


def fingerprint(ids, compact):
    scripts = ["quick_batches.py", "quick_requests.py", "quick_submissions.py", "quick_value.py"]
    if compact:
        scripts.extend(["quick_graphs.py", "quick_graph_worker.py"])
    engine = lab.engine_config()
    return {
        "submissions": [lab.hub.canonical_sha256(lab.hub.load_submission(sid)[0]) for sid in ids],
        "engine": engine, "baseline": lab.catalog.switches(),
        "environment": lab.snapshot({"engine": engine}),
        "runtime": lab.digest(Path(lab.NODE_CFG["runtime_env"])),
        "plugins": lab.NODE_CFG["vllm_plugins"],
        "scripts": {name: lab.digest(Path(__file__).with_name(name)) for name in scripts},
    }


class Request:
    """One immutable input binding and a contiguous prefix of completed batches."""

    def __init__(self, root, ids, devices, fast_start, compact_graphs, schedule):
        self.path = root / "state.json"
        self.specs = schedule["batches"]
        self.ids = ids
        self.devices = devices
        self.fast_start = fast_start
        self.compact = compact_graphs
        self.inputs = fingerprint(ids, self.compact)
        self.binding = lab.hub.canonical_sha256({
            "id": root.name, "ids": ids, "devices": devices, "fast_start": fast_start,
            "compact_graphs": compact_graphs, "schedule": schedule, "inputs": self.inputs,
        })
        self.done = []
        if self.path.is_symlink() or self.path.with_suffix(".json.tmp").is_symlink():
            raise ValueError("预筛请求记录不能是符号链接")
        if not self.path.exists():
            self._save()
            return
        state = lab.read(self.path)
        if state.get("binding") != self.binding:
            raise ValueError("预筛请求参数、提交或环境已变化，请使用新请求编号")
        self.done = state.get("completed")
        if (not isinstance(self.done, list) or len(self.done) > len(self.specs)
                or state != self._state()):
            raise ValueError("预筛请求记录校验失败")

    def _state(self):
        value = {"binding": self.binding, "completed": self.done}
        return dict(value, sha256=lab.hub.canonical_sha256(value))

    def _save(self):
        lab.hub._write_atomic(self.path, self._state())

    def folder(self, index):
        if index == len(self.done):
            return None
        record = self.done[index]
        trial = lab.node.sanitize_id(record["trial"], "预筛批次")
        kind = "shared" if self.specs[index]["shared_baseline"] else "submissions"
        folder = lab.RUNS / ".quick" / kind / trial
        if (not trial.startswith("trial-") or not folder.is_dir()
                or folder.resolve() != lab.RUNS.resolve() / ".quick" / kind / trial):
            raise ValueError("已完成的预筛批次缺失或证据已变化")
        return folder

    def evidence(self, index, folder):
        digest = lab.hub.canonical_sha256(lab.evidence_files(folder))
        if index < len(self.done) and digest != self.done[index]["files_sha256"]:
            raise ValueError("已完成的预筛批次证据已变化")
        return digest

    def verify(self, index, folder, result, digest):
        # The caller has already replayed tokens, settings, gains and billing.
        # Bind every original file including logs and optional controls.
        spec = self.specs[index]
        plan = lab.read(folder / "baseline" / "plan.json" if spec["shared_baseline"] else folder / "plan.json")
        summary = lab.read(folder / "quick.json")
        if (plan["devices"] != self.devices or plan["sweep"] != folder.name
                or summary.get("fast_start", False) != self.fast_start
                or summary.get("compact_graphs") != spec.get("capture_sizes")
                or any(row["next"] != saved["next"] or row["gain"] != saved["gain_vs_R0"]
                       for row, saved in zip(result["rows"], summary["workloads"], strict=True))):
            raise ValueError("预筛配置或复算结果与原始批次不符")
        env = plan["environment"]
        if (env != dict(self.inputs["environment"], source=env["source"])
                or plan["runtime_env_sha256"] != self.inputs["runtime"]
                or plan["screen_script_sha256"] != self.inputs["scripts"]["quick_submissions.py"]
                or fingerprint(self.ids, self.compact) != self.inputs):
            raise ValueError("预筛期间提交或环境已变化，停止记录")
        if self.evidence(index, folder) != digest:
            raise ValueError("预筛复算期间证据已变化")
        record = {"trial": folder.name, "batch_id": result["batch_id"], "files_sha256": digest}
        if index < len(self.done):
            if self.done[index] != record:
                raise ValueError("预筛复算期间证据已变化")
        else:
            if any(row["batch_id"] == result["batch_id"] for row in self.done):
                raise ValueError("重复的预筛启动记录")
            self.done.append(record)
            self._save()
