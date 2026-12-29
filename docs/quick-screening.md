# 算子回放与 Quick 预筛

[返回实验室首页](../README.md) · 独立复验与 Serving Smoke 见 [验证与复盘](verification.md#从研发补丁到独立复验) · 编译缓存对照见 [编译缓存探针](probes/cache_probe.md) · 完整算子实验台见 [Operator Lab](operator_lab/README.md)。

> 所有算子回放与 Quick 预筛结果均仅用于排错与排序（`acceptance_passed: null`），不参与晋升投票，不替代独立复验或正式服务验收。

## 在复验前检查状态和启动预算

```bash
python lab.py sync --pull
python lab.py pipeline confirm "$submission_id" --devices 0,1 --run v01 --preview
# 携带已完成的提交预筛批次复算后再决定是否执行（暂缓项抽检加 --audit）
python lab.py pipeline confirm "$submission_id" --devices 0,1 --run v01 --quick-batch "$batch" --preview
python lab.py pipeline confirm "$submission_id" --devices 0,1 --run v01 --quick-batch "$batch" --execute
```

- `confirm`：当前阶段允许复验（指定 `--quick-batch` 时至少有一次可比收益超噪声下限）。
- `defer`：收益未超噪声或上一次同负载独立复验为 `within_noise`，可用 `--audit` 抽检。
- `blocked`：存在输出分歧、图配置/顺序不可比、基线漂移或已知失败，`--audit` 不可绕过。
- `paused` 或票数冲突的 `inspect` 排查后可用 `verify-submission --run <新编号> --recheck-reason '<条件变化>'` 手动复测。

## 单步算子回放

无需加载大模型权重，直接从固定 BF16 TP2 采集提取双卡对齐步做合成张量对拍与微基准：

```bash
python -m tools.replay.subgraph_replay runs/fixed01-D3 --op gdn attention --step 1
python -m tools.replay.subgraph_replay runs/fixed01-P1 --op gdn moe_router rmsnorm rope attention --execute
python -m tools.replay.subgraph_replay runs/fixed01-D3 --op rmsnorm --candidate ./candidate.py --execute
```

| `--op` | 覆盖算子与限制 |
|---|---|
| `gdn` | Prefill `ChunkGatedDeltaRule` / Decode `RecurrentGatedDeltaRule`，逐请求构造索引与状态（拒填充行） |
| `moe_router` | FP32、256 专家 Top-8 路由 |
| `rmsnorm` | BF16 `AddRmsNormBias`（输出、逆均方根与残差和） |
| `rope` | 仅查询 64 维局部旋转部分 |
| `attention` | TND `FusedInferAttentionScore`（连续或紧凑分页 KV，拒填充行） |

- `--candidate` 仅接受本机可信 Python 文件，按 [subgraph_replay_worker.py](../tools/replay/subgraph_replay_worker.py) 实现 `run(case, inputs)`；结果落盘在 `runs/.operator-replay/subgraph-*/`。
- MM-AllReduce 影子回放：`python -m tools.replay.operator_replay --devices 0,1 --case <sub_id> <run_dir> [--extract-only]`。

## 同一补丁的多负载预筛

同一补丁/开关的多个待复验提交可合并在单次 R0 + B1 内顺序测量（减少重复引擎启动）：

```bash
python -m tools.quick.quick_submissions --list
python -m tools.quick.quick_submissions --devices 0,1 [--fast-start] [--compact-graphs] [--overlap-model-info] \
  <sub_id_1> <sub_id_2>
```

- **单实验快速预筛**：`python lab.py verify d01 --quick`（仅跑干净 R0 + 开启补丁 B1，落盘 `runs/.quick/d01/trial-*/`）。
- **多补丁共享基线与自动排批**：
  - `--shared-baseline`：G 组不同补丁共享首尾干净基线 R0/R1（共 G+2 次启动，3 组以上省卡）；基线漂移超 `noise_floor` 标 `unstable_reference`，图/顺序不匹配标 `incomparable_graph` / `incomparable_order`。
  - `python -m tools.quick.quick_batches --pending` 与 `--run --devices 0,1 [--request-id <id>] <sub_ids...>`：自动按负载顺序分组避免顺序冲突，支持 `--request-id` 断点续跑。
- **加速选项（仅限固定文本 Quick）**：
  - `--fast-start` 等价于 `--text-only --reuse-model-info --lazy-weights --no-compile-cache`（首次可用 `--check-text-only` / `--check-compile-cache` 做基线对照；编译缓存复用排查见 [编译缓存探针](probes/cache_probe.md)）。
  - `--compact-graphs` 仅捕获批内负载所需图档位；`--overlap-model-info` 并行检查 R0 模型类。
  - 同补丁双负载的只读 CPU 权重分片复用（`--tp2-reference`）与原生校准见 [TP2 启动交接](probes/startup_handoff.md#同一补丁的两次-quick-启动) 与 [直接从原始权重生成 CPU 分片](probes/startup_handoff.md#直接从原始权重生成-cpu-分片)。

## 按固定场景复测已有优化（Region Screen）

先排除当前服务无法触发的分支，再按服务负载选点。用相同顺序的固定场景筛查多个提交或上游开关。跨场景 token 分歧会触发 `inspect_tokens` 告警。

```bash
python -m tools.quick.region_screen --devices 0,1 --cases P1 P2 P3 D1 D4 [--compact-text] \
  [--submission <sub_id>] [--switch <upstream_id>] [--workspace <父工作区>] [--execute]
python -m tools.quick.region_report runs/.regions/trial-<id>
# 仅在排查确认非候选原因后解除告警
python -m tools.quick.region_report runs/.regions/trial-<id> --resolve <flag> --reason "<复核证据>"
```

至少指定一个提交或开关。例如，`v1` 已启用 GDN Decode 预处理时，先运行以下预览，核对 `parent` 中的工作区、引擎和宿主提交、已启用项及开关摘要。

```bash
python -m tools.quick.region_screen --workspace v1 --devices 0,1 --cases D1 D4 --switch gdn-unpack
```

预览不占卡。加 `--execute` 后本例启动 3 次。R0/R1 都保留父版本的 GDN Decode 预处理，候选臂在此基础上仅增加 `gdn-unpack`。离线报告保留同一 `parent`，历史批次缺该字段时显示 `null`。

`--workspace` 指定干净的只读父工作区。本机私有版本只读取自己的提交，共享版本核对共享清单。指定的工作区缺失、基线不匹配或开关已启用时停止。切回原始版本可显式指定由 `lab.py workspace create` 新建的根基线工作区。省略参数时继承[本机选定的研发父版本](profiling.md#选择本机研发父版本)，从未选定时使用仓库根基线。

## 核算 Quick 的成本和漏检风险

```bash
python -m tools.quick.quick_value runs/.quick/shared/trial-<id> [--audit-count 1] [--verify-minutes 30]
python -m tools.quick.quick_value --compare runs/.quick/submissions/trial-BEFORE runs/.quick/submissions/trial-AFTER
python -m tools.quick.quick_history --case <sub_id> <run_dir> ...
```

- `quick_value` 只读复算原始 JSONL，输出 `screen_card_minutes`、`break_even_card_minutes_per_avoided` 与 `miss_rate_before_audit`（含反例与票数冲突的提交归入 `excluded_from_savings`）。

## Coding 阶段有界自动修复与 Operator Lab 微基准反馈

在 `lab.py agent <run> code` 阶段可启用有界自动迭代闭环，在不启动完整模型引擎的情况下，将单元/数值测试失败与 Operator Lab 逐 shape 微基准结果直接反馈给下一轮编码：

```bash
python lab.py agent <run_id> code \
  --prompt prompt.md \
  --max-iters 3 \
  --test-cmd "pytest tests/ut/ops/test_gdn.py -q" \
  --op-lab \
  --workspace <ws> \
  --devices 0,1
```

- 默认 `--max-iters 1` 保持原有单轮行为不变；启用 `--max-iters > 1` / `--test-cmd` / `--op-lab` 后，每轮按 `code1`、`code2`… 写入完整可验回执并记录 `.coding/<run>/loop.json`。
- 单测失败时截取末尾报错注入下一轮；单测通过且存在匹配的 Operator Lab 适配器时，自动运行 discovery 微基准并回传逐 shape 增益/噪声表；无匹配适配器时自动透传（`unsupported`）。
- 如果连续两轮的 pytest 或 unittest 输出都能确定同一项失败测试和同一异常类型，下一轮在 3000 字符反馈预算内保留最新报错，并附最近两轮去重的答复节选和来源。答复只反映报告的尝试，实际改动与根因仍需核实。超时、测试身份不明或出现多个失败时沿用普通反馈。
- 全部门禁通过即提前终止（`ready_for_quick: true`）；达到预算上限仍未通过时，自动追加 `failures.jsonl` 并写入 `runs/.experience/` 防止后续重复踩坑。
