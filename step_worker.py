"""Profile-only worker for the pinned v1 engine. Never loaded by timed arms."""

import json
from contextlib import contextmanager
from dataclasses import asdict
from pathlib import Path
from unittest.mock import patch
from weakref import ref

import torch_npu
from torch.autograd.profiler import record_function
from vllm_ascend.worker.worker import NPUWorker

from alignment import ProfileWindow, scheduler_anchor


def _layout(tensor):
    return {"shape": list(tensor.shape), "stride": list(tensor.stride()),
            "dtype": str(tensor.dtype).removeprefix("torch.")}


@contextmanager
def _gdn_probe(records, logical_step=None, *, count_calls=False):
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
        if count_calls or not records or records[-1] != record:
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


def _selection(tokens, result):
    mode, descriptor = result
    return dict(dispatch_tokens=tokens, runtime_mode=mode.name, descriptor=asdict(descriptor))


def _dispatch_map(runner):
    # The pinned dispatcher's lookup is CPU only. No dummy forward or new graph.
    table = []
    for valid in range(1, 129):
        padded = runner._pad_for_sequence_parallelism(valid)
        result = runner.cudagraph_dispatcher.dispatch(num_tokens=padded, uniform_decode=True)
        table.append(_selection(padded, result))
    return table


class _GraphTrace:
    """Scope instance ordinals to this rank and worker lifetime. Keep no graph alive."""

    def __init__(self):
        self.instances = {}
        self.captures = []
        self.events = []
        self.tail = []

    def _capture(self, descriptor, entry, layouts):
        instance = len(self.captures) + 1
        self.instances[descriptor] = (ref(entry), id(entry.aclgraph), instance)
        if layouts and any(layout != layouts[0] for layout in layouts):
            raise ValueError("同一 GDN 图内布局或分支不一致")
        self.captures.append(dict(event="capture", graph_instance=instance,
                                  descriptor=asdict(descriptor), calls=len(layouts),
                                  layout=layouts[0] if layouts else None))
        return instance

    def _replay(self, descriptor, entry):
        captured = self.instances.get(descriptor)
        if captured and captured[0]() is entry and captured[1] == id(entry.aclgraph):
            return captured[2]
        return None

    @contextmanager
    def _wrapper(self, model, records, event):
        from vllm_ascend.ops import gdn

        original = type(model).__call__

        def observe(wrapper, *args, **kwargs):
            if wrapper is not model:
                return original(wrapper, *args, **kwargs)
            ctx = gdn.get_forward_context()
            mode, desc = ctx.cudagraph_runtime_mode, ctx.batch_descriptor
            if mode.name != "FULL" or mode != wrapper.runtime_mode:
                return original(wrapper, *args, **kwargs)
            entries = wrapper.concrete_aclgraph_entries
            before = entries.get(desc)
            graph = before.aclgraph if before is not None else None
            start = len(records)
            result = original(wrapper, *args, **kwargs)
            entry = entries[desc]
            if graph is None:
                instance = self._capture(desc, entry, records[start:])
                kind = "capture"
            else:
                if before is not entry or graph is not entry.aclgraph or len(records) != start:
                    raise ValueError("GDN 重放期间图实例变化或重复执行 Python 分支")
                instance = self._replay(desc, entry)
                kind = "replay"
            if event is not None:
                if "event" in event:
                    raise ValueError("同一 GDN 调度步多次调用 FULL 主图")
                event.update(event=kind, runtime_mode=mode.name, descriptor=asdict(desc),
                             graph_instance=instance)
            return result

        with patch.object(type(model), "__call__", observe):
            yield

    @contextmanager
    def capture(self, runner):
        records = []
        with _gdn_probe(records, count_calls=True), self._wrapper(runner.model, records, None):
            yield

    @contextmanager
    def observe(self, runner, anchor, *, tail=False):
        event = dict(logical_step=anchor["logical_step"], valid_tokens=anchor["tokens"])
        dispatcher = runner.cudagraph_dispatcher
        dispatch = dispatcher.dispatch

        def selected(num_tokens, *args, **kwargs):
            result = dispatch(num_tokens, *args, **kwargs)
            if "selected" in event:
                raise ValueError("同一 GDN 调度步多次分发主图")
            event["selected"] = _selection(num_tokens, result)
            return result

        records = []
        with (
            patch.object(dispatcher, "dispatch", selected),
            _gdn_probe(records, anchor["logical_step"], count_calls=True),
            self._wrapper(runner.model, records, event),
        ):
            yield
        if "event" not in event:
            event.update(event="direct" if records else "unknown", records=records)
        (self.tail if tail else self.events).append(event)


class StepWorker(NPUWorker):
    def compile_or_warm_up_model(self) -> object:
        """Observe FULL graph capture before the frontend starts profiling."""
        raw = Path(self.profiler_config.torch_profiler_dir)
        if json.loads((raw.parent / "plan.json").read_text()).get("gdn_meta") is True:
            runner = getattr(self, "model_runner", None)
            if hasattr(getattr(runner, "model", None), "concrete_aclgraph_entries"):
                self._gdn_graph = _GraphTrace()
                with self._gdn_graph.capture(runner):
                    return super().compile_or_warm_up_model()
            # Older engines without this FULL wrapper can only report v1 layouts.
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
            trace = getattr(self, "_gdn_graph", None)
            if trace is None:
                meta = dict(schema_version=1, replay_descriptor="unknown", records=self._gdn_records)
            else:
                meta = dict(schema_version=2, captures=trace.captures, events=trace.events,
                            tail=trace.tail, dispatch_map=_dispatch_map(self.model_runner))
            with (raw / f"gdn-meta-{self.rank}.json").open("x") as out:
                json.dump(dict(meta, rank=self.rank, valid_tokens=tokens), out, sort_keys=True)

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
        if window is None:
            return super().execute_model(scheduler_output)
        if self._closed:
            return self._after_window(window, scheduler_output)
        anchor = scheduler_anchor(
            scheduler_output, self.vllm_config.compilation_config.cudagraph_mode, window.prompt_lengths
        )
        action = window.select(anchor)
        if action == "stop":
            self._stop_window()
            return self._after_window(window, scheduler_output, anchor)
        if action != "record":
            return super().execute_model(scheduler_output)
        if not self._recording:
            torch_npu.npu.synchronize()
            super().profile(True, self._prefix)
            self._recording = True
        with record_function(f"ProfilerStep#{len(window.anchors)}"):
            if window.plan.get("gdn_meta") is True:
                trace = getattr(self, "_gdn_graph", None)
                probe = (trace.observe(self.model_runner, anchor) if trace else
                         _gdn_probe(self._gdn_records, anchor["logical_step"]))
                with probe:
                    return super().execute_model(scheduler_output)
            return super().execute_model(scheduler_output)

    def _after_window(self, window, scheduler_output, anchor=None):
        # Fixed-window profiling ends before staggered requests drain. The first
        # pure decode at each smaller width witnesses graph reuse, never CSV coverage.
        trace = getattr(self, "_gdn_graph", None)
        if trace is not None and window.plan.get("gdn_meta") is True:
            if anchor is None:
                mode = self.vllm_config.compilation_config.cudagraph_mode
                anchor = scheduler_anchor(scheduler_output, mode, window.prompt_lengths)
            last = trace.tail[-1]["valid_tokens"] if trace.tail else window.plan["batch"]
            if anchor["phase"] == "decode" and not anchor["spec_tokens"] and anchor["tokens"] < last:
                with trace.observe(self.model_runner, anchor, tail=True):
                    return super().execute_model(scheduler_output)
        return super().execute_model(scheduler_output)
