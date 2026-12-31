# Operator Lab

用于已有对齐算子输入的独立回放和 CPU 演示。旧版采集目录由归档提供，R11 短窗不提供相同的算子输入和步级锚点。
可用 [R11 GDN 输入探针](../../examples/r11_inputs/README.md) 从独立诊断运行采集真实输入并复核递归状态。使用 r11-gdn 子命令，普通 Profiling 摘要仍不能代替张量。

## 1. 纯 CPU 快速演示

在仓库根目录执行（不依赖 `torch`、`torch_npu`、vLLM 或 NPU 设备）：

```bash
ROOT=runs/.operator-lab/demo01
python -m tools.operator_lab demo --out "$ROOT"
python -m tools.operator_lab fit "$ROOT"
python -m tools.operator_lab explain "$ROOT" --case demo-5
python -m tools.operator_lab audit "$ROOT"
python -m tools.operator_lab render "$ROOT" --test-only
```

预期结果（任务书第 10.1 节确定性样例）：
- `demo-1`（1 档）→ `v1`
- `demo-2`（2 档）→ `baseline`（改善恰好 1.0%，未严格大于噪声地板 `δ = 0.01`）
- `demo-3`、`demo-4`（4 档）→ `v2`（最差裕量 `4% > v1 的 3%`）
- `demo-5..8`（8 档）→ `baseline`（`explain --case demo-5` 同时列出 `v1@demo-5` 与 `v2@demo-8` 两处冲突）
- 命中 `3 / 8`，局部加权降幅 `2.75%`，`acceptance_passed: null`、`fixture_only: true`（`render --experiment` 会拒绝导出测试夹具）。

## 2. 真实 NPU 算子实验（build / run / fit / audit / render）

```bash
ROOT=runs/.operator-lab/gdn01

# 1) 严格提取（缺失动态 stride/graph_key 时保持 source_kind=unknown、envelope_closed=false）
python -m tools.operator_lab build --op gdn_decode_preprocess \
  --profile runs/opt01-D4 --profile runs/opt01-D5 --devices 0,1 --out "$ROOT"
python -m tools.operator_lab run "$ROOT" --devices 0,1

# 2) 在可用 Ascend NPU 节点上执行探索性实测（source_kind=derived，仍禁止 --experiment 导出）
python -m tools.operator_lab build --op gdn_decode_preprocess \
  --profile runs/opt01-D4 --profile runs/opt01-D5 --devices 0,1 \
  --rounds 8 --repeats 20 --allow-derived-layout --out "${ROOT}-explore"
python -m tools.operator_lab run "${ROOT}-explore" --devices 0,1 --stage discovery --execute
python -m tools.operator_lab fit "${ROOT}-explore"
python -m tools.operator_lab run "${ROOT}-explore" --devices 0,1 --stage heldout --execute
python -m tools.operator_lab fit "${ROOT}-explore"
python -m tools.operator_lab audit "${ROOT}-explore"
python -m tools.operator_lab render "${ROOT}-explore" --test-only
```

说明：
- `run` 默认仅预览，显式传 `--execute` 才获取设备锁并拉起双卡 worker。
- 省略 `run --devices` 时沿用构建时的设备。要更换设备，请在新目录重新构建。
- 旧版双卡批次缺少 `batch_plan.json` 中的 `plan_sha256` 时，无法核对原始计划。请保留旧归档，在新目录重新构建并执行回放。
- `mm_allreduce` 必须额外传入 `--patch <path/to/candidate.patch>`（非空真实补丁）。
- 仅当 `source_kind` 完整、`envelope_closed=true`、非 `fixture_only` 且非 `replay_only` 时，才允许 `render --experiment`。

### 2.1 GDN 增量试验

以下命令使用已有的 D4 采集（含两卡 GDN 元数据）。

```bash
ROOT=runs/.operator-lab/gdn-v1
python -m tools.operator_lab build --op gdn_decode_preprocess --profile runs/gdn-d4 \
  --gdn-trial --patch v1.patch --rounds 8 --repeats 20 --devices 0,1 --out "$ROOT"
python -m tools.operator_lab run "$ROOT" --stage discovery --execute
python -m tools.operator_lab fit "$ROOT"
python -m tools.operator_lab compare "$ROOT"
# 第二份补丁在独立目录按相同参数测试后，可一起比较
python -m tools.operator_lab compare "$ROOT" runs/.operator-lab/gdn-v2
```

复盘时在原记录中写一行即可，无需采集 msProf。

> 假设与唯一改动｜主测和对照的 gain、δ、AB/BA、正向比例｜证据能解释什么｜下一步或停止条件

`compare` 对实际测到 V 的行以小数输出 `ab_median`、`ba_median`、`pos_fraction`、`p10_gain`、`p90_gain` 和 `margin`（`gain − noise_floor`）。只测 F 的留出回退行这六项均为 `null`。例如 #136 D2/V1 的 `gain=+1.63%` 低于 `δ=9.87%`，`ab=+2.56%`、`ba=-1.06%` 方向相反，正向比例 5/8，`margin≈-0.0824`。证据不足以判胜，停止沿此方案推进。

- **元数据**只在 Decode 采集进程内观察。结束时写入 `raw/gdn-meta-{0,1}.json`（版本 1），由 `inputs.json` 绑定。每卡记录三路输入的形状、类型和元素步长、执行行数、分支、图模式及 `uniform`。有效 token 按逻辑步取自调度锚点。优先取同一步的实测布局。FULL 图回放不经过 Python 时，只匹配当前采集内行数相符且布局唯一的捕获记录，`layout_source=capture`，逐步图描述符仍为 `unknown`。两卡不齐、冲突、摘要变化或布局有歧义时拒绝使用。布局实测不会自动闭合覆盖范围。
- **补丁**只新增 `vllm_ascend/ops/triton/gdn_decode_preprocess_trial.py`，在其中定义 `trial_gdn_decode_preprocess(packed, a, b, a_log, dt_bias, key_heads)`，返回 `(query, key, value, g, beta)`。在隔离开发副本用 `git add -N` 标记新文件后导出 `git diff --binary HEAD > v1.patch`。只执行可信补丁。构建不导入代码，执行时在临时检出中应用补丁。`--candidate` 保留给合成子图。
- **计时**以未融合的 R 做数值对照，固定提交的融合版 F 做基线和 A/A 双臂，补丁入口 V 做候选。F 和 V 分别对拍 R，检查有限值、形状、类型、输入保护和图回放。失败立即停止，诊断留在 `attempts/`。关闭试验时沿用原 R/F 对比。
- **计时外检查**仅在实际执行 V 时增加。逐卡用相同头数、头维和类型对拍 1、33、128 行，129 行只查越界拒绝。原 case 按观测到的有效 token 数、满行和一个 Padding 边界去重检查下游状态。逐卡 `rank-*.log` 中 `recurrent=skipped` 表示下游算子不可用，`recurrent=passed` 表示检查通过。合成边界不参与统计或覆盖判定。#136 原 V1 补丁只接受 8、32 行，无法通过新增边界检查，历史批次仍可只读复算。

## 3. 旧合成子图薄适配器（`replay_only`）

五类旧子图（对应 6 个适配器 ID：`gdn_chunk`、`gdn_recurrent`、`moe_router`、`rmsnorm`、`rope`、`attention`；其中 `gdn` 按阶段自动解析为 `gdn_chunk`/`gdn_recurrent`）已通过 `tools/operator_lab/adapters/subgraphs.py` 接入统一 `build` / `run` 入口：

```bash
# 多算子联合构建（--candidate 仅记录 SHA-256，build 绝不导入或执行候选代码）
python -m tools.operator_lab build \
  --op gdn rmsnorm --step 1 --candidate /path/to/trusted_candidate.py \
  --profile runs/fixed01-D3 --devices 0,1 --out runs/.operator-lab/sub01

# 仅预览或显式双卡回放
python -m tools.operator_lab run runs/.operator-lab/sub01 --devices 0,1
python -m tools.operator_lab run runs/.operator-lab/sub01 --devices 0,1 \
  --candidate /path/to/trusted_candidate.py --execute
```

构建和预览均不导入候选。若构建时指定了候选，执行时需再次传入可信文件，摘要与冻结计划一致后才会启动 worker。只测基线时，两条命令均省略 `--candidate`。多份采集按输入顺序各执行一次旧子图回放，输出的 `replays` 逐项给出结果和 `runs/.operator-replay/` 下的归档目录。该协议每轮计时一次，仅支持 `--repeats 1` 和默认阶段。

旧版合成子图计划缺少清单或执行脚本摘要，请在新目录重新运行 `build`。

> **⚠️ `replay_only` 限制**：合成子图适配器设置 `backend="tp2_synthetic"`、`replay_only=true`，仅用于只读/委托回放对比：
> - `fit` 会直接返回 `{"status": "replay_only", "export_allowed": false}`，不执行选路拟合；
> - `render --experiment` 会被硬拒绝（抛出 `ValueError`）；
> - 不能替代真实算子证据或整机验收。


固定形状选点见 [selection.py](../../tools/operator_lab/selection.py)。仅做离线选点，无整机矩阵执行入口。
