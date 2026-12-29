# 多服务器、多 Agent、多 NPU 并行协作

[返回实验室首页](../README.md) · 协作规则见 [AGENTS.md](../AGENTS.md) · 状态仓拆分见 [独立状态仓指南](state-repo.md)。

每台服务器通过本机 `node.local.json`（已 gitignore）配置路径与卡组；同机通过独立 `workspaces/<ws>/engine` 和实验级 `fcntl.flock` NPU 锁隔离；跨机通过独立状态仓 `hub/` 同步轻量 JSON，支持 fast-forward CAS 推送（`--push`）。

## 本机初始化与多 NPU 隔离

```bash
python lab.py node init \
  --node-id srv-b --agent-id agent-decode --hardware-tag Ascend910B2 \
  --model-provider <provider> --model-name <model> --agent-harness <harness> \
  --host-vllm /path/to/vllm-partial --va-base /path/to/va-partial \
  --runtime-python /path/to/venv/bin/python --runtime-env /path/to/venv.env \
  --model-path /path/to/Qwen3.5-35B-A3B --npu-slots 0,1 2,3
python lab.py node slots
python lab.py workspace create ws-decode
python lab.py doctor --workspace ws-decode
```

- 同机并行 Agent 必须各自使用不同的 `--workspace` 与 `--devices`（逻辑卡号见 `npu-smi info -m`）。
- 运行中的工作区受共享锁保护，`workspace remove --force` / `create --replace` 会立即报忙，切勿用 `rm` 直接删除在用工作区。

## 模式 A / B / C 常用命令

单机共用一份 Hub 时，可先在本地完成创建和认领。同一份状态仓的写入与同步请依次执行，实验仍可在不同工作区和卡组并行。跨机协作时，先用 `sync --pull` 取回最新记录，再从干净的状态仓执行各写命令的 `--push`。如果上一步只写了本地文件，请先核对 `git -C hub status --short`，确认全部变更都需要共享后再用 `sync --push` 批量推送。使用外部 Hub 时请替换目录。

### 从已有机会或新采集开始

`opp claim` 会自动创建或加入关联任务。竞争认领需要填写 `--approach`。参数有误时修正后可直接重试。用 `opp show` 的 `active_claims` 查看所有有效认领，旧机会的 `claimed_by` 不再参与显示或写入。

```bash
python lab.py sync --pull
python lab.py board
python lab.py explore --phase decode

# 本地发现新机会，已有机会可跳过发现
python lab.py opp discover s1-kv1024 --max 5
python lab.py opp list --status open --phase decode
python lab.py opp claim <opp_id> --workspace ws-a --devices 0,1 --approach fuse
python lab.py opp show <opp_id>
python lab.py profile d01 --task <task_id> --use-task-workload --workspace ws-a --devices 0,1
```

### 直接创建共享任务

没有关联机会时可以单独创建任务。以下示例从干净的独立状态仓开始。创建和认领分别推送，另一台服务器也可在同步后加入竞争。

```bash
python lab.py task create <task_id> --title "GDN" --mode competitive --phase decode --target ops/gdn.py --push
python lab.py task claim <task_id> --workspace ws-a --devices 0,1 --approach fuse --claim-id a --push
```

同一 Agent 可用不同的认领编号尝试多种方案。提交时可用 `--claim-id` 或唯一匹配的 `--approach` 选择一项，只有一项时可省略。两者同时传入时必须指向同一方案。提交不会结束其他认领。释放或放弃请用 `task release <task_id> --claim-id <id> --status released` 或 `--status abandoned`，只有实际提交才会将认领标为 `submitted`。

### 预筛、交接和晋升

以下示例假设任务和认领都已同步。只在本机探索时，去掉各命令的 `--push`，待核对变更后再批量同步。

```bash
# 模式 C（开发 Quick 交接 → 独立复验 → 归因 → 审查 → 晋升）
python lab.py pipeline screen d01
python lab.py submit d01 --task <task_id> --from-quick --failed "失败尝试说明" --push
python lab.py verify-submission <submission_id> --devices 2,3 --push
python lab.py attest <verify_run_id> --evidence runs/<verify_run_id>/l4.json --push
python lab.py review add <submission_id> --verdict approve --summary "审查结论" --push
python lab.py task compare <task_id>
python lab.py task promote <submission_id> --reject-others --push

# 共享经验与死胡同
python lab.py note add <note_id> --kind dead_end --phase decode --target ops/... --title "..." --body "..." --push
# 如本地已有未推改动，也可手动批量同步
python lab.py sync --push -m "sync: state updates"
```

- **多机并发防撞车**：高频写入口（`opp claim`、`task create`、`task claim`、`task release`、`submit`、`verify-submission`、`attest`、`review add`、`task promote`、`note add`）均支持 `--push`，写前校验状态仓干净、仅精确暂存本次写入路径，并以 fast-forward CAS 推送；若遇 `solo` 抢占、同思路冲突或并发晋升失败，仅回滚本次单个 commit 并报错，保留前序未推送提交。
- **区域预筛异常**。同一实验目录中，`board`、`explore`、复验和晋升都会检查匹配候选的区域预筛记录。遇到 `inspect_tokens` 先核对 token 首差，遇到 `inspect` 先复查证据。阻断期间，复验预览的 `planned_starts` 为 0。
- **单仓原子晋升**：独立状态仓模式下，`task promote` 只写状态仓 `hub/tasks/`、`hub/opportunities/` 与单实体台账 `hub/registry/{local,rejected}/<id>.json`，不改代码仓。
- **数值反例拦截**：复验后发现数值错误，先 `note add --kind dead_end --evidence patch_sha256=<完整摘要> <证据>`，再运行 `python lab.py task counterexample <submission_id> --note <note_id>`；同补丁改名重提仍会被晋升与交付拦截。

## 跨副本经验检索

```bash
python lab.py node init --history-hub /mnt/verifier/lab/hub --history-hub /mnt/dev/lab/hub
python lab.py history <run_id> --limit 10
```

- `verify`、`verify-submission`、`attest`、`pipeline screen` 及失败记录会自动在 `runs/.experience/` 沉淀脱敏摘要，供 `diagnose`、`opp discover`、`agent` 检索（每轮最多 3 条、单条 ≤ 240 字，不参与晋升或验收计分）。可用 `--clear-history-hubs` 或 `RSI_HISTORY_HUBS` 调整外部只读来源。

## 从初筛到独立复验

```bash
python lab.py task create t-gdn --title "GDN" --mode competitive --phase decode \
  --blocks 1 --confirm-blocks 2 --confirm-rounds 7 --confirm-noise-floor 0.01
python lab.py verify-submission sub-gdn --run verify-gdn-b --devices 0,1
```

- **启动协议**：开发默认 2 次启动 Quick 交接（可选 1 组 ABBA = 8 次启动）；独立复验至少 2 组 ABBA（补丁 10 次、空补丁已有开关 8 次，命中 [宿主证据](verification.md#先查宿主证据) 可免测）。开发与复验数据不可拼接。
- **晋升门槛**：有效复验中 `review_signal` 过半且至少 1 条通过逐卡 L4 归因（`verified_faster`），且无 token 分歧、退化、未命中或 `serving_smoke.status == "fail"` 否决；加 `--require-smoke` 进一步要求至少 1 条通过的 Serving Smoke。
- **重复噪声与清理**：同机同条件连续两次 `within_noise` 标为 `paused`（须说明条件变化并用 `--recheck-reason` 手动复测）；正向复验默认保留工作区供 L4 归因，归因完成后可用 `workspace remove <ws> --force` 清理。
- **双阶段同补丁**：同一开关在 Prefill 与 Decode 分别通过后，`local.json` 保留单一开关条目并用 `by_phase` 分存两阶段证据。

## 组合实测与可选研发基线

### 直接复用单开关独立复验

独立复验完成 `attest` 与 `task promote` 后，在原复验节点可直接从原件推进研发基线（`combine` 亦会返回 `reuse_run`、`engine_starts=0`）：

```bash
python lab.py advance-baseline verify-gdn-b --workspace next01 --confirm
```

- 推进前自动重算原结果、归因、反例、源码与实测图；需主动重测时显式执行 `combine <id> --run <run> --remeasure`。

### 单开关组合实测后的双卡归因

仅当已显式运行 `combine --remeasure` 并获得 `review_signal` 时，由原组合实验者在原节点采集组合 L4（不执行 `attest`）：

```bash
python -m tools.matrix.l4_capture single01
# GDN Prefill 首块专用解析器
python -m tools.matrix.gdn_prefill_l4 single01 --write
python lab.py advance-baseline single01 --workspace next01 --confirm --evidence runs/single01/l4.json
```

### 自复验与多开关组合

- **自复验**：同一身份跑完 `verify-submission` + `attest` 后可用 `task promote <id> --allow-self` 晋升为 `self` 级（仅限本机推进，补独立复验后重跑 `task promote` 可原地升级为 `independent`）。
- **多开关组合**：选择同基线、同场景的多个已晋升 `patch_only` 提交，按顺序在隔离工作区打补丁实测并为每个开关提供本次组合的双卡 L4 证据：

```bash
python lab.py combine sub-gdn sub-moe --run combo01 --devices 0,1
python lab.py advance-baseline combo01 --workspace next01 --confirm \
  --evidence runs/combo01/gdn.json runs/combo01/moe.json
```

## 在下一台服务器继续研发

给通过独立复验的 `advance-baseline` 加 `--share <version>` 发布只读版本清单到 `hub/baselines/<version>.json`（不推引擎与原始测量）：

```bash
# 服务器 A：创建只读基准 base-v2 并共享清单
python lab.py advance-baseline combo01 --workspace base-v2 --share v2 --confirm \
  --evidence runs/combo01/gdn.json runs/combo01/moe.json
python lab.py sync --push -m "share baseline v2"

# 为新任务从 v2 单独拉出开发工作区（保持 base-v2 只读干净）
python lab.py checkout-baseline v2 --workspace ws-task1
python lab.py task claim t-on-v2 --workspace ws-task1 --devices 0,1 --push

# 服务器 B：重建只读基准复验
python lab.py sync --pull
python lab.py checkout-baseline v2 --workspace review-v2
python lab.py verify-submission sub-on-v2 --workspace review-v2 --devices 0,1
```

发布下一代版本时加 `--from-workspace base-v2 --workspace base-v3 --share v3`。发布不会改变[本机采集默认版本](profiling.md#选择本机研发父版本)。

## 在本机基线上连续优化

基于私有父工作区 `v1`（未 `--share`）继续迭代时，给命令统一加 `local v1` 前缀，所有任务与 Hub 状态隔离在 `runs/.local-hubs/v1/<commit>/`，禁止推送或发布共享版本：

```bash
python lab.py local v1 task create t2 --title "Decode MoE" --phase decode --mode solo
python lab.py local v1 task claim t2
python lab.py local v1 profile d2 --task t2 --use-task-workload --csv
python lab.py local v1 check d2
python lab.py local v1 verify d2
python lab.py local v1 submit d2 --task t2 --id s2
python lab.py local v1 verify-submission s2 --run check2
python lab.py local v1 attest check2 --evidence runs/check2/l4.json
python lab.py local v1 task promote s2 --allow-self
python lab.py local v1 combine s2 --run combined2
python lab.py local v1 advance-baseline combined2 --workspace v2 --confirm --evidence runs/combined2/l4.json
```
