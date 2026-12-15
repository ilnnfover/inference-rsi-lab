"""Isolated traversal diagnostic for native, sealed sharded_state checkpoints."""

import os
from unittest.mock import patch

from safetensors import safe_open
from vllm.distributed import get_tensor_model_parallel_rank
from vllm.model_executor.model_loader import ShardedStateLoader
from vllm_ascend.worker.worker import NPUWorker


class OrderWorker(NPUWorker):
    offset_order = False

    def load_model(self):
        if self.vllm_config.load_config.load_format != "sharded_state":
            raise ValueError("读取顺序仅限独立分片探测")
        offset = self.offset_order

        def iterate(loader, paths):
            count = 0
            for path in paths:
                if not os.path.realpath(path).startswith("/memfd:rsi-tp2-"):
                    raise ValueError("需要用已封存的 TP2 匿名分片")
                with safe_open(path, framework="pt") as part:
                    for name in (part.offset_keys() if offset else part.keys()):
                        yield name, part.get_tensor(name)
                        count += 1
            rank = get_tensor_model_parallel_rank()
            print(f"RSI TP2 order rank={rank} offset={int(offset)} tensors={count}", flush=True)

        with patch.object(ShardedStateLoader, "iterate_over_files", iterate):
            return super().load_model()


class OffsetWorker(OrderWorker):
    offset_order = True
