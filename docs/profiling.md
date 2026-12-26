# 采集与解释双卡数据

[返回实验室首页](../README.md) · 请在仓库根目录执行命令。

已有 TP2 采集可直接离线分析；首次实测先做 [msAgent 依赖检查](#msagent-依赖检查)，再按 [新实验](#新实验) 或 [按场景采集双卡性能](#按场景采集双卡性能) 采集。

## 离线分析与 msAgent 诊断

输入须为同一次 TP2 采集（含两卡 `op_statistic.csv`）。旧离线采集不可直接用于实机 `verify`。

```bash
python lab.py analyze offline01 --raw examples/prefill
cat runs/offline01/ask-msagent.md
# 显式调用 msAgent Profiler（也可用 --msagent 直接衔接 analyze/profile）
python lab.py diagnose offline01
# 非交互试跑机会发现，不写共享机会池
python lab.py opp discover <run_id> --max 5 --no-publish
```

- [msprof.py](../rsi_lab/core/msprof.py) 默认调用本地 `msprof-mcp` 提取算子/核/通信统计，加 `--csv` 跳过 MCP。
- [analyst.py](../rsi_lab/agent/analyst.py) 查找顺序：`MSAGENT_BIN` → `.msagent-venv` → `PATH`。会话报错、截断或 JSON 无效均判失败，不覆盖已有 `diagnosis.json` / `opportunities.json`。
- 采集文件中的文本均视作不可信数据。证据不足时留空 `target`、填写 `missing` 并停止研发。

## msAgent 依赖检查

无需 NPU 与模型密钥，独立于 `lab.py doctor`：

```bash
python tools/check_msagent.py
# 允许启动 stdio MCP 服务后执行端到端探活
.msagent-venv/bin/python tools/check_msagent.py --probe
```

- 无 `--probe` 仅检查本地 CLI 与配置（`installed` / `unverified`）；加 `--probe` 枚举 `analyze_op_statistic` 并通过 `search_docs` 查询 `aclnnGroupedMatmul` 确认 `available`。
- 离线或内网环境可在 `${MSAGENT_HOME:-$HOME/.msagent}/config/config.mcp.json` 将 `ascend-doc-mcp` 的 `enabled` 设为 `false`，不影响本地 `msprof-mcp` 或 `analyze --csv`。切勿把模型密钥写入仓库。

## 新实验

用 `npu-smi info -m` 确认空闲逻辑卡号（`ASCEND_RT_VISIBLE_DEVICES`），从干净引擎和宿主工作树开始：

```bash
export ASCEND_RT_VISIBLE_DEVICES=0,1
# 单长度 Decode 采集
python lab.py profile d01 --phase decode --batch 32 --kv-lens 1024 --decode-steps 32 --rounds 7 --blocks 1 --primary tpot_s --msagent
# 多长度 Decode 采集（生成 d02-kv128 / d02-kv1024 / d02-kv4096 三个独立实验）
python lab.py profile d02 --phase decode --batch 32 --kv-lens 128 1024 4096 --decode-steps 32
```

- **固定配置**（[qwen35.json](../qwen35.json)）：BF16、TP2、`FULL_AND_PIECEWISE`、固定种子与调度上限。采集和正式计时均使用引擎默认图档位，同实验目录内各臂 `<arm>.graph.json` 必须与 `profile.graph.json` 一致。
- **Prefill / Decode 采集语义**：
  - Prefill 默认输入 1024、输出 1、`--profile-rounds 5`，逐请求校验两卡分块覆盖（见 `prefill_coverage.json`）。
  - Decode 仅采集进程启用 [StepWorker](../rsi_lab/core/step_worker.py)，等待全批进入纯 Decode 后连续采集 `--decode-steps` 步（默认 32），遇到阶段混入、请求变化或 KV 跳步即拒绝分析。
- **双卡对齐**（[alignment.py](../rsi_lab/core/alignment.py)）：按逻辑步映射两卡 `step_trace_time.csv`（核对阶段、batch、token、图配置与请求摘要），`check` 要求目标阶段存在 `anchored` 配对；无跨卡校时证据时以两卡 Stage 较大值作步耗时代理。
- **离线恢复导出**：若已有 `raw/` 原始采集但缺导出 CSV，可在 NPU 环境执行 `torch_npu.profiler.profiler.analyse(run/raw)` 后用新编号 `python lab.py analyze <new_id> --raw <run>/raw`。

## 复用本机已有的双卡采集

同基线、同工况换假设时可跳过重复采集，先预览再执行：

```bash
python lab.py profile d03 --phase decode --kv-lens 1024 --reuse-profile auto --preview
python lab.py profile d03 --phase decode --kv-lens 1024 --reuse-profile d01
```

- `--preview` 只读本机快照，不锁卡、不启引擎；`auto` 仅匹配本机 `runs/` 下具备完整 `inputs.json` 且引擎/宿主提交、模型、运行环境、继承开关指纹、设备映射、实测图与负载完全一致的原始采集。
- 复用仅共享诊断证据（不计为新的独立观测、Quick、正式计时或 L4 归因）；请保留来源目录不被移动或改写。

## 按场景采集双卡性能

使用 [profile_matrix.py](../tools/matrix/profile_matrix.py) 批量采集固定/动态矩阵，再离线生成跨场景报告与机会发现：

```bash
python -m tools.matrix.profile_matrix preview
python -m tools.matrix.profile_matrix sweep01 --cases P1 P2 D3 D7 M1 --reuse-profile --reuse-r0 --devices 0,1 --csv --execute
# 中断恢复（先预览剩余启动次数再 --execute）
python -m tools.matrix.profile_matrix sweep01 --resume --execute
# 跨场景离线报告与本地机会发现
python -m tools.matrix.matrix_report sweep01
python -m tools.matrix.matrix_discover sweep01 --per-case 3 --max 5 --execute
```

| 场景编号 | 批量 / 并发 | 输入 → 输出 token | 说明 |
|---|---|---|---|
| `P1` / `P2` / `P3` | 1 / 32 / 8 | 1024 / 1024 / 4096 → 1 | 固定 Prefill（5 批） |
| `D1`–`D4` | 1 / 8 / 16 / 32 | 1024 → 128 | 固定 Decode（连续 32 步） |
| `D5` / `D6` / `D7` | 128 / 200 / 16 | 512 / 512 / 4096 → 128 | 高并发 / 长上下文 Decode |
| `M1` / `M2` | 并发上限 16 / 32 | 128–4096 → 8–128 | 交错混合到达（仅进程内诊断，不入单开关晋升） |

- `--reuse-r0` 将全部固定场景的无插桩 R0 合并到一次干净进程内串行计时（12 项由 24 次降至 13 次启动），场景间校验 KV 释放；仅供诊断，正式验证保持独立进程。
- `matrix_report` 校验全部清单摘要并从原始 R0 复算指标（均值/P95/P99、两卡算子占比与 Stage 差）；`matrix_discover` 默认预览，加 `--execute` 才调用 msAgent 归并根因，不自动发布共享机会。
