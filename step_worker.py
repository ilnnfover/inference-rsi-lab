"""Profile-only worker for the pinned v1 engine. Never loaded by timed arms."""

import json
from pathlib import Path

import torch_npu
from torch.autograd.profiler import record_function
from vllm_ascend.worker.worker import NPUWorker

from alignment import ProfileWindow, scheduler_anchor


class StepWorker(NPUWorker):
    def profile(self, is_start=True, profile_prefix=None):
        raw = Path(self.profiler_config.torch_profiler_dir)
        if is_start:
            # Arm profiling only. Prompt work must not enter the NPU operator tables.
            raw.mkdir(parents=True, exist_ok=True)
            self._window = ProfileWindow(json.loads((raw.parent / "plan.json").read_text()))
            self._prefix = profile_prefix
            self._recording = False
            self._closed = False
            return
        window = getattr(self, "_window", None)
        if window is None:
            return
        self._stop_window()
        self._window = None
        with (raw / f"anchors-{self.rank}.json").open("x") as out:
            json.dump(window.anchors, out)
        with (raw / f"skipped-{self.rank}.json").open("x") as out:
            json.dump(window.skipped, out)

    def _stop_window(self):
        if self._recording:
            torch_npu.npu.synchronize()
            # This torch_npu release cannot parse inside daemon TP workers.
            # Keep native trace finalization, leave table export to launch.sh.
            wrapper = getattr(self, "profiler", None)
            controller = getattr(getattr(wrapper, "profiler", None), "action_controller", None)
            if controller is not None:
                controller.on_trace_ready = None
            super().profile(False, self._prefix)
            self._recording = False
        self._closed = True

    def execute_model(self, scheduler_output):
        window = getattr(self, "_window", None)
        if window is None or self._closed:
            return super().execute_model(scheduler_output)
        anchor = scheduler_anchor(
            scheduler_output, self.vllm_config.compilation_config.cudagraph_mode, window.prompt_lengths
        )
        action = window.select(anchor)
        if action == "stop":
            self._stop_window()
        if action != "record":
            return super().execute_model(scheduler_output)
        if not self._recording:
            torch_npu.npu.synchronize()
            super().profile(True, self._prefix)
            self._recording = True
        with record_function(f"ProfilerStep#{len(window.anchors)}"):
            return super().execute_model(scheduler_output)
