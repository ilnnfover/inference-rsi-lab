"""Opt-in v1 diagnostic workers. Never loaded by timed Lab arms."""

import json
import os
import time
from contextlib import contextmanager
from pathlib import Path

import torch_npu
from torch.autograd.profiler import record_function
from vllm_ascend.worker.worker import NPUWorker

from rsi_lab.core.alignment import ProfileWindow, scheduler_anchor


def _layout(tensor):
    return {"shape": list(tensor.shape), "stride": list(tensor.stride()),
            "dtype": str(tensor.dtype).removeprefix("torch.")}


@contextmanager
def _gdn_probe(records, logical_step=None):
    """Observe the two Python branches in ops.gdn, retaining no tensors or graph objects."""
    from vllm_ascend.ops import gdn

    split, device = gdn._rearrange_mixed_qkv, gdn.DeviceOperator
    fused = gdn.fused_gdn_decode_preprocess
    packed = None

    def observe(branch, layout, a, b):
        ctx = gdn.get_forward_context()
        mode = ctx.cudagraph_runtime_mode.name
        uniform = getattr(ctx.batch_descriptor, "uniform", None)
        # NONE dummy warmups are not evidence of the recorded Decode window.
        if logical_step is None and (mode != "FULL" or uniform is not True):
            return
        record = dict(logical_step=logical_step, runtime_mode=mode, uniform=uniform, branch=branch,
                      op_rows=layout["shape"][0], mixed_qkv_non_spec=layout, a=_layout(a), b=_layout(b))
        if not records or records[-1] != record:
            records.append(record)

    def unpack(layer, mixed_qkv):
        nonlocal packed
        packed = _layout(mixed_qkv) if mixed_qkv is not None else None
        return split(layer, mixed_qkv)

    class ObservedDevice(device):
        @staticmethod
        def fused_gdn_gating(a_log, a, b, dt_bias):
            if packed is not None:
                observe("unfused", packed, a, b)
            return device.fused_gdn_gating(a_log, a, b, dt_bias)

    def preprocess(mixed_qkv, a, b, *args):
        observe("fused", _layout(mixed_qkv), a, b)
        return fused(mixed_qkv, a, b, *args)

    gdn._rearrange_mixed_qkv, gdn.DeviceOperator = unpack, ObservedDevice
    gdn.fused_gdn_decode_preprocess = preprocess
    try:
        yield
    finally:
        gdn._rearrange_mixed_qkv, gdn.DeviceOperator = split, device
        gdn.fused_gdn_decode_preprocess = fused


class ScheduleWorker(NPUWorker):
    """Log one TP scheduler view during a B0 service run, without arming a profiler."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._schedule = None
        if getattr(self.profiler_config, "profiler", None) is not None:
            raise ValueError("ScheduleWorker 仅用于无 Profiler 的 B0 诊断")
        if self.rank == 0:
            self._schedule = Path(os.environ["RSI_SCHEDULE_LOG"]).open("x", encoding="utf-8")
            self._prompts = {}
            self._step = 0

    def execute_model(self, scheduler_output):
        if self._schedule is not None:
            stamp = time.perf_counter_ns()
            graph = self.vllm_config.compilation_config.cudagraph_mode
            anchor = scheduler_anchor(scheduler_output, graph, self._prompts)
            self._step += 1
            row = {key: anchor[key] for key in ("phase", "batch", "tokens", "graph")}
            row.update(step=self._step, time_ns=stamp)
            for key in ("kv", "prompt"):
                lengths = anchor[key + "_lengths"]
                if None in lengths:
                    lengths = []
                row[key + "_min"] = min(lengths, default=None)
                row[key + "_max"] = max(lengths, default=None)
            self._schedule.write(json.dumps(row) + "\n")
            if not row["batch"] or scheduler_output.finished_req_ids:
                self._schedule.flush()
        return super().execute_model(scheduler_output)

    def shutdown(self):
        try:
            if self._schedule is not None:
                self._schedule.close()
        finally:
            super().shutdown()


class StepWorker(NPUWorker):
    def compile_or_warm_up_model(self) -> object:
        """Observe FULL graph capture before the frontend starts profiling."""
        raw = Path(self.profiler_config.torch_profiler_dir)
        if json.loads((raw.parent / "plan.json").read_text()).get("gdn_meta") is True:
            self._gdn_records = []
            with _gdn_probe(self._gdn_records):
                return super().compile_or_warm_up_model()
        return super().compile_or_warm_up_model()

    def profile(self, is_start: bool = True, profile_prefix: str | None = None) -> None:
        """Arm the window or finalize rank-local evidence once per profile."""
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
        if window.plan.get("gdn_meta") is True:
            tokens = {a["logical_step"]: a["tokens"] for a in window.anchors.values()}
            with (raw / f"gdn-meta-{self.rank}.json").open("x") as out:
                json.dump(dict(schema_version=1, rank=self.rank, valid_tokens=tokens,
                               replay_descriptor="unknown", records=self._gdn_records), out)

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

    def execute_model(self, scheduler_output: object) -> object:
        """Mark only steps accepted by the scheduler window."""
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
            if window.plan.get("gdn_meta") is True:
                with _gdn_probe(self._gdn_records, anchor["logical_step"]):
                    return super().execute_model(scheduler_output)
            return super().execute_model(scheduler_output)
