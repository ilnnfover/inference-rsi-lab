"""Opt-in Ascend worker for non-timed Qwen3.5 MoE TP2 diagnostics only."""

import json
import os
import re
from collections import Counter
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import patch
from weakref import WeakKeyDictionary

from vllm.forward_context import get_forward_context
from vllm_ascend.compilation.acl_graph import ACLGraphWrapper
from vllm_ascend.ops.fused_moe.token_dispatcher import (
    EXPERT_TOKEN_NUMS_TYPE_COUNT,
    EXPERT_TOKEN_NUMS_TYPE_SPARSE,
    TokenDispatcherWithAllGather,
)
from vllm_ascend.worker.worker import NPUWorker

from rsi_lab.core.alignment import scheduler_anchor


class RouteWorker(NPUWorker):
    """Write rank-local JSONL in a fresh RSI_MOE_ROUTE_DIR, one row per nonempty step."""

    def compile_or_warm_up_model(self):
        if getattr(self.profiler_config, "profiler", None) or os.getenv("VLLM_HUST_GMM_ROUTE_TRACE_DIR"):
            raise ValueError("MoE routing requires an isolated run without profiler or GMM tracing")
        self._enabled = os.getenv("VLLM_HUST_MOE_DECODE_DISPATCH", "0") == "1"
        self._captures = WeakKeyDictionary()
        self._prompts = {}
        self._step = 0
        path = Path(os.environ["RSI_MOE_ROUTE_DIR"]) / f"rank{self.rank}.jsonl"
        self._log = path.open("x", encoding="utf-8", buffering=1)
        try:
            with self._observe():
                return super().compile_or_warm_up_model()
        except BaseException:
            self._log.close()
            raise

    @contextmanager
    def _observe(self):
        dispatch = TokenDispatcherWithAllGather.token_dispatch
        run = ACLGraphWrapper.__call__
        events = []
        self._replayed = False

        def observe(dispatcher, token_dispatch_input):
            out = dispatch(dispatcher, token_dispatch_input)
            rows = token_dispatch_input.hidden_states.shape[0]
            if out.group_list_type == EXPERT_TOKEN_NUMS_TYPE_SPARSE:
                branch = "hit"
            elif out.group_list_type != EXPERT_TOKEN_NUMS_TYPE_COUNT:
                branch = "unknown"
            elif not self._enabled:
                branch = "disabled"
            elif not dispatcher.use_decode_dispatch:
                branch = "config"
            else:
                branch = "multi" if rows > 1 else "layout"
            events.append((get_forward_context().cudagraph_runtime_mode.name, rows, branch))
            return out

        def graph(wrapper, *args, **kwargs):
            ctx = get_forward_context()
            if ctx.cudagraph_runtime_mode != wrapper.runtime_mode:
                return run(wrapper, *args, **kwargs)
            key = ctx.batch_descriptor
            entries = wrapper.concrete_aclgraph_entries
            previous = getattr(entries.get(key), "aclgraph", None)
            start = len(events)
            result = run(wrapper, *args, **kwargs)
            if previous is None:
                self._captures[entries[key].aclgraph] = events[start:]
            else:
                self._replayed = True
                missing = [(wrapper.runtime_mode.name, None, "unknown")]
                events.extend(self._captures.get(previous, missing))
            return result

        with (
            patch.object(TokenDispatcherWithAllGather, "token_dispatch", observe),
            patch.object(ACLGraphWrapper, "__call__", graph),
        ):
            yield events

    def execute_model(self, scheduler_output):
        anchor = scheduler_anchor(scheduler_output, None, self._prompts)
        scheduled = sorted(scheduler_output.num_scheduled_tokens.items())
        ids = [re.fullmatch(r"(\d+:-?\d+-\d+)(?:-[0-9a-f]{8})?", rid)
               for rid, _ in scheduled]
        with self._observe() as events:
            out = super().execute_model(scheduler_output)
        if anchor["batch"]:
            self._step += 1
            expected = self.model_config.hf_text_config.num_hidden_layers
            modes = {mode for mode, _, _ in events}
            rows = {n for _, n, _ in events}
            branches = Counter(branch for _, _, branch in events)
            row = {k: anchor[k] for k in ("batch", "tokens", "phase", "kv_lengths", "prompt_lengths")}
            row.update(rank=self.rank, pid=os.getpid(), step=self._step, enabled=self._enabled,
                       mode=modes.pop() if len(modes) == 1 else "unknown", replayed=self._replayed,
                       scheduled=[n for _, n in scheduled],
                       request_ids=[m[1] if m else "unknown" for m in ids], expected=expected,
                       rows=rows.pop() if len(rows) == 1 else None, hit=branches.pop("hit", 0),
                       unknown=branches.pop("unknown", 0) + max(expected - len(events), 0),
                       fallback=branches)
            self._log.write(json.dumps(row) + "\n")
        return out

    def shutdown(self):
        try:
            if hasattr(self, "_log"):
                self._log.close()
        finally:
            super().shutdown()
