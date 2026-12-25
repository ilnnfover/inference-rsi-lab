"""Worker-side barrier for one batch of clean TP2 startup diagnostics."""

import json
import os
import time
from pathlib import Path

from vllm_ascend.worker.worker import NPUWorker


class PreparedWorker(NPUWorker):
    def load_model(self):
        from tools.tp2.tp2_pack import wait_for_shards

        cfg = self.vllm_config
        model = cfg.model_config
        loader = cfg.load_config
        if loader.load_format != "auto" or model.model_weights or cfg.parallel_config.tensor_parallel_size != 2:
            raise ValueError("CPU 分片探测只支持默认 TP2 加载器")
        start = time.monotonic()
        status = Path(os.environ["RSI_TP2_STATUS"])
        root = wait_for_shards(status)
        print("RSI CPU shard gate " + json.dumps({
            "rank": self.rank, "wait_s": time.monotonic() - start, "ready": root is not None,
        }), flush=True)
        if root is None:
            # Both workers observe the same immutable decision. Never fall back
            # independently once one rank has entered the sharded loader.
            return super().load_model()
        previous = model.model_weights
        try:
            loader.load_format = "sharded_state"
            model.model_weights = str(root)
            loaded = super().load_model()
        finally:
            loader.load_format = "auto"
            model.model_weights = previous
        # ShardedStateLoader copies the tensors. Only acknowledge the final
        # consumer after successful loading and restoration of its config.
        if status.with_name("release-on-load").exists():
            status.with_name(f"loaded-{self.rank}").touch(exist_ok=False)
        return loaded
