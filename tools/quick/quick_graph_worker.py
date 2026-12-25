"""Guard compact Quick runs against unexpected mixed or chunked steps."""

from vllm_ascend.worker.worker import NPUWorker

from tools.quick.quick_graphs import check_step


class CompactGraphWorker(NPUWorker):
    def execute_model(self, scheduler_output):
        check_step(scheduler_output.total_num_scheduled_tokens,
                   self.vllm_config.compilation_config.cudagraph_capture_sizes)
        return super().execute_model(scheduler_output)
