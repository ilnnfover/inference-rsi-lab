#!/usr/bin/env bash
# Prepare an independent shallow checkout from the local Ascend source mirror.
set -euo pipefail
cd "$(dirname "$0")"
base=/root/npu-stack/git/va-partial
commit=74f0c0a272376412b51e1c1864803d5f3a0f1b5f
if [[ ! -e engine ]]; then
    stage=$(mktemp -d .engine-XXXXXXXX)
    git init -q -b baseline "$stage"
    git -C "$stage" remote add origin "$base"
    git -C "$stage" fetch --no-tags --depth=1 origin "$commit"
    git -C "$stage" switch -c baseline FETCH_HEAD
    mv -T "$stage" engine
fi
[[ "$(git -C engine rev-parse HEAD)" == "$commit" ]] || {
    echo 'engine 已偏离固定基线，保留现场，跳过配置' >&2
    exit 1
}
for file in "$base"/vllm_ascend/{_version.py,*.so}; do
    dest="engine/vllm_ascend/${file##*/}"
    [[ -e "$dest" ]] || cp "$file" "$dest"
done
