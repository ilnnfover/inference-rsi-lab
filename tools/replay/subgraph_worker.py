"""Only selected by the isolated --subgraphs diagnostic."""

import json

from vllm_ascend.worker.worker import NPUWorker

from tools.replay import subgraphs


class SubgraphWorker(NPUWorker):
    def init_device(self):
        result = super().init_device()
        from torch._functorch._aot_autograd import autograd_cache
        from vllm.compilation.backends import CompilerManager, StopCompiling

        def emit(event):
            print(subgraphs.MARKER + json.dumps(event, separators=(",", ":")), flush=True)

        CompilerManager.compile = subgraphs.trace(
            CompilerManager.compile, autograd_cache, StopCompiling, self.rank, emit
        )
        return result
