"""One local startup probe owns all anonymous, sealed TP2 checkpoint parts."""

import fcntl
import json
import math
import os
import re
import sys
import tempfile
from contextlib import ExitStack, contextmanager
from pathlib import Path

PART = "model-rank-{rank}-part-{part}.safetensors"
GIB = 1 << 30
SEALS = fcntl.F_SEAL_GROW | fcntl.F_SEAL_SHRINK | fcntl.F_SEAL_WRITE | fcntl.F_SEAL_SEAL


def write_safetensors(fd, tensors):
    """Write a single BF16/F32 part without building a second full-size bytes object."""
    if sys.byteorder != "little" or not tensors or "__metadata__" in tensors:
        raise ValueError("不支持的 TP2 分片格式")
    header = {}
    buffers = []
    offset = 0
    for name, (dtype, shape, data) in tensors.items():
        data = data.cast("B")
        width = {"BF16": 2, "F32": 4}.get(dtype)
        if not width or data.nbytes != math.prod(shape) * width:
            raise ValueError("TP2 张量类型或尺寸无效")
        end = offset + data.nbytes
        header[name] = {"dtype": dtype, "shape": list(shape), "data_offsets": [offset, end]}
        buffers.append(data)
        offset = end
    # Safetensors starts with a little-endian u64 and a space-padded JSON header.
    encoded = json.dumps(header, separators=(",", ":")).encode()
    encoded += b" " * (-len(encoded) % 8)
    vectors = [len(encoded).to_bytes(8, "little"), encoded, *buffers]
    limit = os.sysconf("SC_IOV_MAX")
    for i in range(0, len(vectors), limit):
        chunk = vectors[i:i + limit]
        if os.writev(fd, chunk) != sum(len(v) for v in chunk):
            raise OSError("TP2 分片未完整写入")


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

    def seal(self, log):
        if not log.is_file():
            raise ValueError("缺少 TP2 双卡导出日志")
        exports = re.findall(r"TP2 export rank=(\d+) parts=(\d+) export_s=([\d.]+)", log.read_text(errors="replace"))
        if sorted(r for r, _, _ in exports) != ["0", "1"]:
            raise ValueError("缺少 TP2 双卡导出计时")
        stats = self.seal_parts({int(r): int(n) for r, n, _ in exports})
        stats["export_s"] = {rank: float(seconds) for rank, _, seconds in exports}
        return stats

    def seal_parts(self, counts):
        if set(counts) != {0, 1} or any(type(n) is not int or n < 1 for n in counts.values()):
            raise ValueError("无效的 TP2 双卡分片数量")
        for path, fd in self.files.items():
            fcntl.fcntl(fd, fcntl.F_ADD_SEALS, SEALS)
            size = os.fstat(fd).st_size
            if size:
                self.sizes[path] = size
            else:
                path.unlink()
        self.check()
        expected = {self.root / PART.format(rank=r, part=i) for r, n in counts.items() for i in range(n)}
        if self.sizes.keys() != expected:
            raise ValueError("TP2 导出分片数量不一致")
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
