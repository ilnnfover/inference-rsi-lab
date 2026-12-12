#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
pin() { python -c 'import json,sys; print(json.load(open("registry/baseline.json"))[sys.argv[1]])' "$1"; }
base=/root/npu-stack/git/va-partial
commit=$(pin development)
ref=$(pin reference)
url=$(pin repository)
# Never follow a moving branch or replace a user checkout.
if [[ ! -e engine ]]; then
    stage=$(mktemp -d .engine-XXXXXXXX)
    git init -q -b rsi-dev "$stage"
    git -C "$stage" remote add origin "$url"
    git -C "$stage" fetch --no-tags --depth=30 "$url" "$commit"
    git -C "$stage" switch -c rsi-dev "$commit"
    git -C "$stage" branch baseline "$ref"
    mv -T "$stage" engine
fi
head=$(git -C engine rev-parse HEAD)
if [[ "$head" == "$ref" && -z "$(git -C engine status --porcelain)" ]]; then
    git -C engine fetch --no-tags --depth=30 "$url" "$commit"
    git -C engine switch -c rsi-dev "$commit"
elif [[ "$head" != "$commit" ]]; then
    echo '非固定提交或有未保存改动，保留现场，跳过切换' >&2
    exit 1
fi
git -C engine merge-base --is-ancestor "$ref" "$commit"
for file in "$base"/vllm_ascend/{_version.py,*.so}; do
    dest="engine/vllm_ascend/${file##*/}"
    [[ -e "$dest" ]] || cp "$file" "$dest"
done
python lab.py doctor
