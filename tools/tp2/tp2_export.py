"""Imported only by the clean reference workers of the TP2 export arm."""

import json
import os
import time
from pathlib import Path

import torch
from safetensors import safe_open
from vllm.distributed import get_tensor_model_parallel_rank
from vllm.model_executor.model_loader import (
    DefaultModelLoader,
    ShardedStateLoader,
    register_model_loader,
)
from vllm_ascend.worker.worker import NPUWorker

from tools.tp2 import tp2_slices
from tools.tp2.tp2_cache import GIB, PART, write_safetensors


def write_part(root, rank, part, tensors):
    path = root / PART.format(rank=rank, part=part)
    with path.open("r+b") as out:
        target = os.readlink(f"/proc/self/fd/{out.fileno()}")
        if target != f"/memfd:rsi-tp2-{rank}-{part} (deleted)" or os.fstat(out.fileno()).st_size:
            raise ValueError("需要空的匿名 TP2 分片")
        views = {
            name: (
                {torch.float32: "F32", torch.bfloat16: "BF16"}[t.dtype],
                t.shape,
                memoryview(t.reshape(-1).view(torch.uint8).numpy()),
            )
            for name, t in tensors.items()
        }
        write_safetensors(out.fileno(), views)
    # Ask the native reader to validate the header and offsets before reuse.
    with safe_open(path, framework="pt", device="cpu") as saved:
        if set(saved.keys()) != tensors.keys():
            raise ValueError("TP2 分片张量名称不一致")
        for key, tensor in tensors.items():
            restored = saved.get_tensor(key)
            if restored.dtype != tensor.dtype or restored.shape != tensor.shape:
                raise ValueError(f"TP2 分片张量类型或尺寸不一致 {key}")


@register_model_loader("rsi_tp2_export")
class ExportLoader(DefaultModelLoader):
    def __init__(self, load_config):
        # Restore normal HF checkpoint discovery for DefaultModelLoader.
        load_config.load_format = "auto"
        super().__init__(load_config)

    def load_weights(self, model, model_config):
        super().load_weights(model, model_config)
        # BaseModelLoader will apply device-specific transformations after this
        # hook, both here and when the native sharded_state loader replays it.
        start = time.monotonic()
        root = Path(os.environ["RSI_TP2_EXPORT_DIR"])
        rank = get_tensor_model_parallel_rank()
        raw = model.state_dict()
        state = ShardedStateLoader._filter_subtensors(raw)
        shared = tp2_slices.aliases(raw)
        samples = {}
        part = size = 0
        tensors = {}
        for name, tensor in state.items():
            if tensors and size + tensor.nbytes > GIB:
                write_part(root, rank, part, tensors)
                tensors.clear()
                part += 1
                size = 0
            tensors[name] = tensor.detach().cpu().contiguous()
            if name in tp2_slices.NAMES:
                samples[name] = {**tp2_slices.describe(tensors[name]), "aliases": shared[name]}
            size += tensor.nbytes
        write_part(root, rank, part, tensors)
        print(tp2_slices.MARKER + json.dumps({"rank": rank, "samples": samples}), flush=True)
        print(f"TP2 export rank={rank} parts={part + 1} export_s={time.monotonic() - start:.3f}", flush=True)


class ExportWorker(NPUWorker):
    def load_model(self):
        config = self.vllm_config.load_config
        if config.load_format != "auto" or not os.environ.get("RSI_TP2_EXPORT_DIR"):
            raise ValueError("TP2 分片仅用于独立导出探测")
        config.load_format = "rsi_tp2_export"
        try:
            super().load_model()
        finally:
            config.load_format = "auto"
