"""Capture the two native state dicts for an isolated, pre-layout checkpoint audit."""

import json
import os
import time
from collections import defaultdict
from pathlib import Path
from unittest.mock import patch

from vllm.distributed import get_tensor_model_parallel_rank
from vllm.model_executor.model_loader import DefaultModelLoader, ShardedStateLoader
from vllm_ascend.worker.worker import NPUWorker

from tools.tp2.tp2_cpu import fingerprint


def capture(model, rank, root):
    # The ordinary loader has completed, but BaseModelLoader has not run
    # backend-specific transformations. This is where sharded_state would load.
    start = time.monotonic()
    raw = model.state_dict()
    state = ShardedStateLoader._filter_subtensors(raw)
    groups = defaultdict(list)
    for key, t in raw.items():
        if t.numel():
            groups[t.device, t.untyped_storage().data_ptr()].append(key)
    records, size = fingerprint(state.items(), workers=3)
    for name, tensor in state.items():
        aliases = sorted(groups[tensor.device, tensor.untyped_storage().data_ptr()])
        exact = all(raw[k].data_ptr() == tensor.data_ptr() and raw[k].dtype == tensor.dtype
                    and raw[k].shape == tensor.shape and raw[k].stride() == tensor.stride() for k in aliases)
        records[name].update(aliases=aliases, exact_aliases=exact)
    complete = sorted(raw) == sorted(k for row in records.values() for k in row["aliases"])
    path = root / f"rank-{rank}.json"
    with path.open("x") as sink:
        json.dump({"rank": rank, "tensors": records, "complete": complete, "bytes": size,
                   "capture_s": time.monotonic() - start}, sink)
    print(f"RSI TP2 native rank={rank} tensors={len(state)} raw={len(raw)}", flush=True)


class NativeAuditWorker(NPUWorker):
    def load_model(self):
        root = Path(os.environ["RSI_TP2_AUDIT"])
        if self.vllm_config.load_config.load_format != "auto" or not root.is_dir():
            raise ValueError("仅限默认加载器独立校验")
        original = DefaultModelLoader.load_weights

        def load(loader, model, model_config):
            result = original(loader, model, model_config)
            capture(model, get_tensor_model_parallel_rank(), root)
            return result

        with patch.object(DefaultModelLoader, "load_weights", load):
            return super().load_model()
