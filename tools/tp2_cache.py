"""One local startup probe owns all anonymous, sealed TP2 checkpoint parts."""

import fcntl
import os
import tempfile
from contextlib import ExitStack, contextmanager
from pathlib import Path


PART = "model-rank-{rank}-part-{part}.safetensors"
GIB = 1 << 30
SEALS = fcntl.F_SEAL_GROW | fcntl.F_SEAL_SHRINK | fcntl.F_SEAL_WRITE | fcntl.F_SEAL_SEAL


def memory_available():
    lines = Path("/proc/meminfo").read_text().splitlines()
    available = next(int(line.split()[1]) * 1024 for line in lines if line.startswith("MemAvailable:"))
    group = Path("/sys/fs/cgroup")
    limit = (group / "memory.max").read_text().strip()
    if limit != "max":
        available = min(available, int(limit) - int((group / "memory.current").read_text()))
    return available


class Shards:
    def __init__(self, root, files):
        self.root = root
        self.files = files
        self.sizes = {}

    def seal(self):
        for path, fd in self.files.items():
            fcntl.fcntl(fd, fcntl.F_ADD_SEALS, SEALS)
            size = os.fstat(fd).st_size
            if size:
                self.sizes[path] = size
            else:
                path.unlink()
        self.check()
        return {"parts": len(self.sizes), "bytes": sum(self.sizes.values())}

    def check(self):
        if any(self.root / PART.format(rank=r, part=0) not in self.sizes for r in range(2)):
            raise ValueError("缺少 TP2 权重分片")
        if set(self.root.iterdir()) != self.sizes.keys():
            raise ValueError("TP2 分片目录发生变化")
        for path, size in self.sizes.items():
            fd = self.files[path]
            stat = path.stat()
            if (not os.path.samestat(stat, os.fstat(fd)) or stat.st_size != size
                    or fcntl.fcntl(fd, fcntl.F_GET_SEALS) & SEALS != SEALS):
                raise ValueError("TP2 分片发生变化")

    @contextmanager
    def exporting(self):
        key = "RSI_TP2_EXPORT_DIR"
        if key in os.environ:
            raise ValueError("探测环境中已有 TP2 导出目录")
        os.environ[key] = str(self.root)
        try:
            yield
        finally:
            del os.environ[key]


@contextmanager
def temporary_shards(engine, parts=96):
    if (engine.get("tensor_parallel_size") != 2 or engine.get("dtype") != "bfloat16"
            or engine.get("enable_expert_parallel") or engine.get("load_format", "auto") != "auto"
            or engine.get("model_weights") or engine.get("worker_cls")):
        raise ValueError("仅支持默认加载器的 BF16 TP2 基线")
    size = sum(p.stat().st_size for p in Path(engine["model"]).glob("*.safetensors"))
    if not size or memory_available() < 2 * size + 12 * GIB:
        raise ValueError("缺少原始权重或可用内存不足，拒绝导出 TP2 分片")
    with ExitStack() as stack:
        root = Path(stack.enter_context(tempfile.TemporaryDirectory(prefix="rsi-tp2-")))
        files = {}
        for rank in range(2):
            for part in range(parts):
                path = root / PART.format(rank=rank, part=part)
                fd = os.memfd_create(f"rsi-tp2-{rank}-{part}", os.MFD_CLOEXEC | os.MFD_ALLOW_SEALING)
                stack.callback(os.close, fd)
                path.symlink_to(f"/proc/{os.getpid()}/fd/{fd}")
                files[path] = fd
        yield Shards(root, files)
