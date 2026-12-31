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

### 只用 CSV 复算双卡逐步热点

在仓库根目录指定已有实验目录。命令不占卡、不调用模型、不读 Trace，也不改写实验目录。成功时向标准输出写 JSON，原件冲突或无法配对时向标准错误报告原因并以非零状态退出。

```bash
python -m rsi_lab.core.step_hotspots runs/d01 > /tmp/d01-hotspots.json
```

- 输入为已锚定的 `alignment.json` 和同一次采集两卡的 `step_trace_time.csv`、`kernel_details.csv`。先核对适用的清单摘要和配对结果，再按 rank 与本地 `Step Id` 关联 Kernel。离线副本缺少 `step_map.json` 时在临时目录中用内嵌锚点复算。无清单、单卡缺 Kernel 表等局限见 `gaps`，缺失值不按零计。
- 报告版本 1 的 `sources` 保留逐卡 CSV 路径、摘要和未分配的行数与耗时。`groups` 沿用对齐分组，`steps[].ranks` 包含每步算子调用数、累计 μs、可用的输入输出形状频次和 CSV 行号（表头为 1）。`rank1_minus_rank0` 给出同一步卡 1 减卡 0 的差值，`vs_p50` 给出近 P95 和最慢实际步减近 P50 实际步的差值。仅对共有类型计算差值，其余列入 `unpaired_types`。
- `statistics` 按卡和类型列出覆盖步数、总耗时、逐步耗时样本标准差和与同卡 Stage 的 Pearson 相关系数。少于两步时标准差为 `null`，少于三步、序列无方差或覆盖不完整时相关系数为 `null` 并附原因。保留首步和异常步。Kernel 与宏观耗时有重叠，不相加，不据此推断因果、关键路径或优化收益。
- `diagnose` 和 `opp discover` 默认附上有界摘要，从全部配对中选代表步，按最慢步耗时降序展示负载组。未锚定、缺少原始目录或逐步 CSV 的旧采集保留原有宏观提示并注明缺口。已绑定文件摘要不符时拒绝送出。`MSAGENT_EVIDENCE_MODE=files` 仍使用原文件提示。

## msAgent 依赖检查

无需 NPU 与模型密钥，独立于 `lab.py doctor`：

```bash
python tools/check_msagent.py
# 允许启动 stdio MCP 服务后执行端到端探活
.msagent-venv/bin/python tools/check_msagent.py --probe
```

- 无 `--probe` 仅检查本地 CLI 与配置（`installed` / `unverified`）；加 `--probe` 枚举 `analyze_op_statistic` 并通过 `search_docs` 查询 `aclnnGroupedMatmul` 确认 `available`。
- 离线或内网环境可在 `${MSAGENT_HOME:-$HOME/.msagent}/config/config.mcp.json` 将 `ascend-doc-mcp` 的 `enabled` 设为 `false`，不影响本地 `msprof-mcp` 或 `analyze --csv`。切勿把模型密钥写入仓库。

## 选择本机研发父版本

从未选定时沿用初始 C₀。用 [advance-baseline](collaboration.md#直接复用单开关独立复验) 创建已验证的工作区后，显式选择一次。普通采集、采集复用、固定与动态矩阵及区域预筛都先核对该工作区。预览的 `parent` 列出来源、工作区、版本、提交和实际开关摘要。

```bash
python lab.py workspace select next01
python lab.py profile d-next --phase decode --kv-lens 1024 --reuse-profile auto --preview
python -m tools.matrix.profile_matrix check-next --cases D1 M1
python -m tools.quick.region_screen --devices 0,1 --cases D1 --switch gdn-unpack

# 一次性 C₀ 对照。下一次省略工作区仍使用 next01
python lab.py workspace create control0
python lab.py profile d-control --workspace control0 --phase decode --kv-lens 1024 --preview
```

`parent.source` 中 `initial` 表示初始 C₀，`default` 表示本机选择，`explicit` 表示本次显式指定。未设默认时，恢复已有矩阵可沿用原工作区（`resume`）。恢复矩阵、`opp discover` 和 `matrix_discover` 都会核对父版本。选定版本后，其他版本的对照和 `analyze` 导入的未绑定数据只能单独分析，不能附加 `--discover` 直接选题。未绑定的旧矩阵仍可用 `matrix_report` 离线查看。

选择只保存在本机 `runs/.profile-parent/current.json`，不会随晋升、测试或一次性指定而切换。记录损坏、工作区消失或同名重建时，核对后重新执行 `workspace select`。持久回到根工作区用 `python lab.py workspace select control0`。任务、提交、晋升和状态仓命令保持原有用法，私有任务仍在 [local 工作区](collaboration.md#在本机基线上连续优化) 内管理。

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

## 从真实 B0 调度分布推荐采集工况

在单机 TP2 的 **B0 诊断压测** 中观察实际 Batch、调度 token 和 KV 范围。正式服务计时和 Quick / ABBA 保持原启动方式。每个场景使用新文件，只在诊断服务启动时指定 [ScheduleWorker](../rsi_lab/core/step_worker.py)。它与硬件 Profiler 互斥。

在仓库根目录激活原 B0 环境，保留原引擎、设备锁、服务参数与请求客户端。下例中 `B0_ARGS` 是已有的 Bash 参数数组，含模型和 TP2 服务参数。不要同时指定其他 Worker。

```bash
mkdir -p runs
PYTHONPATH="$PWD:${PYTHONPATH:-}" RSI_SCHEDULE_LOG="$PWD/runs/b0-4k.jsonl" \
  vllm serve "${B0_ARGS[@]}" --worker-cls rsi_lab.core.step_worker.ScheduleWorker
```

Rank 0 独占新建 JSONL，缓冲写入，正常关服时关闭。每行记录从 1 起的 `step`、同机 `time.perf_counter_ns()` 时间戳 `time_ns`、`phase`、`batch`、`tokens`、`kv_min/max`、`prompt_min/max`（单位 token，缺失为 null）及配置的 `graph`。不记录请求 ID、原文或 token 序列。配置图模式不能证明实际回放档位。

同机客户端在预热排空后、正式发起前记录 `START_NS`，本场景排空后记录 `END_NS`，均用 `time.perf_counter_ns()`。关服后按左闭右开区间汇总。仅当日志中只有目标流量时才省略时间范围。

```bash
python -m tools.matrix.schedule_report runs/b0-4k.jsonl \
  --start-ns "$START_NS" --end-ns "$END_NS" --top-k 3
```

- [汇总脚本](../tools/matrix/schedule_report.py)只向标准输出打印 JSON。空窗口、截断行、步序中断或格式错误时非零退出。只读完整运行的日志，整行丢失的尾部无法凭日志自身识别。
- `distribution` 按阶段、实际 Batch、调度 token、KV 最小和最大值所在的 1024-token 桶计数。`kv_bucket` 给出覆盖两端桶的左闭右开范围。`share` 的分母是全部非空测量步，含单列的 `unknown_steps`。未知步不参与推荐。
- `recommendations` 默认按步数降序取前三，同频按工况键升序，重复命令仅保留首项。每组优先选出现次数最多的可预览工况，同频取最早出现的，引用该工况的首个实测步。整组均无法近似时引用首步并说明原因。`preview_steps` 仅统计组内满足同一预览条件的步数，避免把同桶的深 KV 也算作可近似。`matrix_case` 只匹配 P/D 的阶段、Batch 和原始输入长度，null 表示没有可用匹配。占比不代表耗时或预期收益。
- `preview` 仅供手动预览。完整等长 Prefill 或等长 prompt 的起始 32 步普通 Decode 可近似，必要时补 `--workspace` 和 `--devices` 并换新编号。分块、异长、深 KV、混合阶段及超容量保留原因，不强行转换。复核采集后的 [逐步热点](#只用-csv-复算双卡逐步热点) 和实际形状，诊断结果不进入服务验收。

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

## 本机选定版本的实机检查

使用完全隔离的 runs 和 Hub 副本。选择一个干净、所有开关关闭的 `ctl224-c0`，省略工作区参数运行默认矩阵。该检查只证明实际工作区绑定和复用逻辑，未验证晋升后的 C₁。实测矩阵 `n224-real-select` 采用 4 次采集和 1 次共享 R0，较四个独立对照节省 3 次启动。五个进程共 59.722 卡分钟。复算四个场景的共享对照清单 SHA-256 前缀均为 `c014e6e717dd`。

| 工况 | 记录的步 | 与共享 R0 核对输出 |
| --- | --- | --- |
| D3，16×1024 | 32 步 Decode | 16/16 一致 |
| D7，16×4096 | 32 步 Decode | 16/16 一致 |
| P3，8×4096 | 20 步 Prefill | 40/40 一致 |
| M1，动态 | 1 步 Prefill，3 步混批，44 步 Decode | 15/16 一致。请求 13 同为 4096 输入，分别于 112、93 个输出 token 后停止。保留未知，不用于验收 |

原始 D3 在默认选择和显式工作区两种复用预览中均命中同一采集，inputs.json 摘要前缀为 `313b3fc97a39`，预计新增引擎均为 0。随后按编号实际复用该 D3 原件，重验清单与记录来源通过，新增启动 0。复制该真实选择记录后，分别只改开关摘要和检出标识，常规采集、矩阵和区域预筛的三种预览全部拒绝失效记录。显式选择 C₀ 不改默认记录。另用隔离的失效、损坏、同名重建及开关不同案例确认预览会阻断或拒用旧缓存。真实 C₀ → C₁ 的新热点和回滚仍待合格项。

以下命令假定已建好隔离的 ctl224-c0。选择命令会写入本机默认工作区。先预览矩阵，确认后在矩阵命令末尾加 `--execute` 运行。第三条命令用于矩阵完成后检查复用。编号需未被使用。

```bash
python lab.py workspace select ctl224-c0
python -m tools.matrix.profile_matrix n224-real-select --cases D3 D7 P3 M1 --devices 0,1 --csv --reuse-profile --reuse-r0
python lab.py profile n224-reuse-selected-d3 --phase decode --batch 16 --input-len 1024 --output-len 128 --decode-steps 32 --devices 0,1 --reuse-profile auto --csv --preview
```

## 官方 R11 研究验证

[共享专家门控插件示例](../examples/r11_gate/README.md)包含独立安装、工作区预览、两卡证据、回退和本地交接命令。
