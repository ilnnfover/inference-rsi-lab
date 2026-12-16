"""Process-local GC diagnostics for clean compact Quick startup probes."""

import json

from tools import compile_gc
from tools.quick_graph_worker import CompactGraphWorker


class ProfileWorker(CompactGraphWorker):
    tune = False

    def determine_available_memory(self):
        with compile_gc.profile_collections(self.tune) as row:
            available = super().determine_available_memory()
        row.update(rank=self.rank, kv_bytes=available)
        print(compile_gc.MARKER + json.dumps(row, separators=(",", ":")), flush=True)
        return available


class TunedWorker(ProfileWorker):
    tune = True
