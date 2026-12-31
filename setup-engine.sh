#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
py="${RSI_PYTHON:-python3}"
pin() { "$py" -c 'import json,sys; print(json.load(open("registry/baseline.json"))[sys.argv[1]])' "$1"; }
node_val() { "$py" -c 'from rsi_lab.core import node; import sys; print(node.load_config()[sys.argv[1]])' "$1"; }
base="${RSI_VA_BASE:-$(node_val va_base)}"
dest_engine="${1:-${RSI_ENGINE_DIR:-engine}}"
commit=$(pin development)
ref=$(pin reference)
url=$(pin repository)
# Never follow a moving branch or replace a user checkout.
if [[ ! -e "$dest_engine" ]]; then
    mkdir -p "$(dirname "$dest_engine")"
    stage=$(mktemp -d "$(dirname "$dest_engine")/.engine-XXXXXXXX")
    git init -q -b rsi-dev "$stage"
    git -C "$stage" remote add origin "$url"
    git -C "$stage" fetch --no-tags --depth=30 "$url" "$commit"
    git -C "$stage" switch -c rsi-dev "$commit"
    git -C "$stage" branch baseline "$ref"
    mv -T "$stage" "$dest_engine"
fi
head=$(git -C "$dest_engine" rev-parse HEAD)
if [[ "$head" == "$ref" && -z "$(git -C "$dest_engine" status --porcelain)" ]]; then
    git -C "$dest_engine" fetch --no-tags --depth=30 "$url" "$commit"
    git -C "$dest_engine" switch -c rsi-dev "$commit"
elif [[ "$head" != "$commit" ]]; then
    echo '非固定提交或有未保存改动，保留现场，跳过切换' >&2
    exit 1
fi
git -C "$dest_engine" merge-base --is-ancestor "$ref" "$commit"
for file in "$base"/vllm_ascend/{_version.py,*.so}; do
    [[ -e "$file" ]] || continue
    dest="$dest_engine/vllm_ascend/${file##*/}"
    [[ -e "$dest" ]] || cp "$file" "$dest"
done
ASCEND_QWEN_SOURCE="$dest_engine" "$py" -c 'import json, lab; print(json.dumps(lab.doctor(), indent=2))'
