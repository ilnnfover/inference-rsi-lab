#!/usr/bin/env bash
set -eo pipefail
root="$(cd "$(dirname "$0")" && pwd)"
runtime_env="${RSI_RUNTIME_ENV:-/root/.venvs/vllm-ascend-npu.env}"
vllm_host="${ASCEND_VLLM_HOST:-/root/npu-stack/git/vllm-partial}"
source "$runtime_env"
# The pinned host gives the Ascend alias priority over the controlled HUST flag.
if [[ -n "${VLLM_HUST_GDN_QKV_NORM:-}" ]]; then
    unset VLLM_ASCEND_GDN_QKV_NORM
    if [[ "$VLLM_HUST_GDN_QKV_NORM" == 1 && "${USE_DEFAULT_FLA_NORM-0}" != 0 ]]; then
        echo "USE_DEFAULT_FLA_NORM conflicts with VLLM_HUST_GDN_QKV_NORM=1" >&2
        exit 2
    fi
fi
cd /tmp
export PYTHONPATH="$ASCEND_QWEN_SOURCE:$vllm_host:$root:${PYTHONPATH:-}"
export VLLM_WORKER_MULTIPROC_METHOD=spawn OMP_NUM_THREADS=1
export VLLM_PLUGINS="${RSI_VLLM_PLUGINS:-ascend,ascend_kv_connector,ascend_model,ascend_model_loader,ascend_service_profiling,aot-cache-guard}"
if [[ "$2" != export ]]; then
    # Isolate vLLM torch.compile cache per arm so repeated runs on the same
    # workspace do not load stale dynamo graphs with missing Triton kernel_idx
    # entries in kernel_side_table.id_to_kernel (seen in r-gdn-pre-01 AA0).
    if [[ $# == 4 && "$3" == --cache-probe && "$2" =~ ^[0-9]+-[01]-B[01]$ && -d "$4" ]]; then
        export VLLM_CACHE_ROOT="$4"
        echo "probe VLLM_CACHE_ROOT=$VLLM_CACHE_ROOT"
    else
        arm_cache="$(mktemp -d "${TMPDIR:-/tmp}/vllm-arm-cache-XXXXXX")"
        trap 'rm -rf "$arm_cache"' EXIT
        export VLLM_CACHE_ROOT="$arm_cache"
    fi
    python -u "$root/worker.py" "$1" "$2"
    exit $?
fi
# Export both ranks synchronously outside the daemon workers before handoff.
python -u -c 'import sys
from torch_npu.profiler.profiler import analyse
analyse(sys.argv[1])' "$1/raw"
