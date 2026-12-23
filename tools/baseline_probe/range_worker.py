"""Diagnostic worker. Attribute FULL replays to captured operators on the same worker only."""

import json
import os
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import patch

from vllm_ascend.ops.fused_moe.token_dispatcher import TokenDispatcherWithAllGather as Dispatcher

from alignment import scheduler_anchor
from step_worker import NPUWorker, _GraphTrace, _layout


def summary(records):
    if not records:
        return {"calls": 0, "layout": None}
    return dict(
        calls=len(records), layout=records[0], consistent=all(r == records[0] for r in records)
    )


class Trace(_GraphTrace):
    def __init__(self):
        super().__init__()
        self.moe = []

    def _capture(self, descriptor, entry, layouts):
        ident = super()._capture(descriptor, entry, layouts)
        self.captures[-1]["moe"] = summary(self.moe)
        return ident

    @contextmanager
    def _wrapper(self, model, records, event):
        dispatch = Dispatcher.token_dispatch
        self.moe.clear()

        def checked(obj, token_dispatch_input):
            out = dispatch(obj, token_dispatch_input)
            self.moe.append(
                dict(
                    x=_layout(token_dispatch_input.hidden_states),
                    ids=_layout(token_dispatch_input.topk_ids),
                    groups=_layout(out.group_list),
                    kind=int(out.group_list_type),
                )
            )
            return out

        with super()._wrapper(model, records, event):
            original = type(model).__call__

            def trace_call(obj, *args, **kwargs):
                if obj is model:
                    self.moe.clear()
                return original(obj, *args, **kwargs)

            with (
                patch.object(Dispatcher, "token_dispatch", checked),
                patch.object(type(model), "__call__", trace_call),
            ):
                yield
        if event is not None:
            event["moe_direct"] = summary(self.moe)


class TraceWorker(NPUWorker):
    def compile_or_warm_up_model(self):
        self.trace = Trace()
        self.prompt_lengths = {}
        self.folder = Path(os.environ["SCOPE_CAPTURE"])
        with self.trace.capture(self.model_runner):
            result = super().compile_or_warm_up_model()
        with (self.folder / f"graphs-{self.rank}.json").open("x") as f:
            json.dump(self.trace.captures, f)
        return result

    def execute_model(self, scheduler_output):
        if not getattr(self, "trace", None) or not scheduler_output.total_num_scheduled_tokens:
            return super().execute_model(scheduler_output)
        anchor = scheduler_anchor(
            scheduler_output,
            self.vllm_config.compilation_config.cudagraph_mode,
            self.prompt_lengths,
        )
        cases = sorted(set(rid.split(":")[0] for rid in scheduler_output.num_scheduled_tokens))
        with self.trace.observe(self.model_runner, anchor):
            result = super().execute_model(scheduler_output)
        event = self.trace.events.pop()
        with (self.folder / f"events-{self.rank}.jsonl").open("a") as f:
            print(
                json.dumps(
                    dict(
                        cases=cases,
                        anchor=anchor,
                        observed=event,
                        captures=len(self.trace.captures),
                    )
                ),
                file=f,
            )
        return result
