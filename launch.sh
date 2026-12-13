#!/usr/bin/env bash
set -eo pipefail
root="$(cd "$(dirname "$0")" && pwd)"
runtime_env="${RSI_RUNTIME_ENV:-/root/.venvs/vllm-ascend-npu.env}"
vllm_host="${ASCEND_VLLM_HOST:-/root/npu-stack/git/vllm-partial}"
source "$runtime_env"
cd /tmp
export PYTHONPATH="$ASCEND_QWEN_SOURCE:$vllm_host:$root:${PYTHONPATH:-}"
export VLLM_WORKER_MULTIPROC_METHOD=spawn OMP_NUM_THREADS=1
export VLLM_PLUGINS="${RSI_VLLM_PLUGINS:-ascend,ascend_kv_connector,ascend_model,ascend_model_loader,ascend_service_profiling,aot-cache-guard}"
if [[ "$2" != profile ]]; then
    exec python -u "$root/worker.py" "$@"
fi
python -u "$root/worker.py" "$@"
# Export both ranks synchronously outside the daemon workers before handoff.
python -u -c 'import sys
from torch_npu.profiler.profiler import analyse
analyse(sys.argv[1])' "$1/raw"
