"""Profile-only worker for the pinned v1 engine. Never loaded by timed arms."""

import json
from pathlib import Path

from torch.autograd.profiler import record_function
from vllm_ascend.worker.worker import NPUWorker

from alignment import scheduler_anchor


class StepWorker(NPUWorker):
    def profile(self, is_start=True, profile_prefix=None):
        super().profile(is_start, profile_prefix)
        if is_start:
            self._anchors = {}
        else:
            anchors = getattr(self, "_anchors", None)
            self._anchors = None
            if anchors is not None:
                path = Path(self.profiler_config.torch_profiler_dir) / f"anchors-{self.rank}.json"
                with path.open("x") as f:
                    json.dump(anchors, f)

    def execute_model(self, scheduler_output):
        anchors = getattr(self, "_anchors", None)
        if anchors is None:
            return super().execute_model(scheduler_output)
        step = str(len(anchors) + 1)
        anchors[step] = scheduler_anchor(
            scheduler_output, self.vllm_config.compilation_config.cudagraph_mode
        )
        with record_function(f"ProfilerStep#{step}"):
            return super().execute_model(scheduler_output)
