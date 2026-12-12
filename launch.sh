#!/usr/bin/env bash
set -eo pipefail
root="$(cd "$(dirname "$0")" && pwd)"
source /root/.venvs/vllm-ascend-npu.env
cd /tmp
export PYTHONPATH="$ASCEND_QWEN_SOURCE:/root/npu-stack/git/vllm-partial:$root:${PYTHONPATH:-}"
export VLLM_WORKER_MULTIPROC_METHOD=spawn OMP_NUM_THREADS=1
export VLLM_PLUGINS=ascend,ascend_kv_connector,ascend_model,ascend_model_loader,ascend_service_profiling,aot-cache-guard
exec python -u "$root/worker.py" "$@"
