"""Worker-local diagnostics, only imported by the independent shutdown probe."""

import os
from pathlib import Path

from vllm_ascend.worker.worker import NPUWorker

from tools.exit_trace import timed


class ExitWorker(NPUWorker):
    def init_device(self):
        from vllm.v1.executor import multiproc_executor as executor

        root = Path(os.environ["RSI_EXIT_TRACE"])
        for obj, method, name in (
            (executor.MessageQueue, "shutdown", "queue"),
            (executor.WorkerProc, "shutdown", "worker"),
            (executor, "destroy_model_parallel", "model_parallel"),
            (executor, "destroy_distributed_environment", "distributed"),
            (NPUWorker, "shutdown", "npu_worker"),
            (NPUWorker, "_init_worker_distributed_environment", "init_distributed"),
            (NPUWorker, "load_model", "load_model"),
        ):
            setattr(obj, method, timed(getattr(obj, method), name, root, self.rank))
        return timed(super().init_device, "init_device", root, self.rank)()
