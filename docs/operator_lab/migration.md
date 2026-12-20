# Operator Lab 现状冻结与迁移台账（S0）

> 对应任务书 v2.1（2026-12-20）S0 阶段。记录实施前的实际基线、调用方扫描结果、旧制品与脚本摘要约束，以及 A1–A5、B1–B4、C1–C5 的迁移状态。

## 1. 冻结基线快照

| 项目 | 值 |
| --- | --- |
| 分支 | `feat/operator-lab-s0-s1`（基于 `main`） |
| 仓库 `HEAD` | `d7f4cbbe677d77bf444982131c14c8b7613da589`（PR #123 `codex/entropy-gc-lab`） |
| 引擎基线 `engine/` | `432430529560260f942b880c609c590fe2ba7752`（`based/split-batch-baseline`） |
| 宿主 vLLM | `f18cf803c5f63625e2c71253ddaf8b0bad0bad1a` |
| Python | `3.12.13`（`/usr/local/python3.12.13/bin/python3`） |
| 本机硬件标签 | `Ascend910B2`，单卡组 `0,1`（节点 `coder_50-auto`） |
| 已有 `runs/opt01-*` | `runs/opt01-D4`、`runs/opt01-D5`、`runs/opt01-P2`（无 `opt01-D2/D3/D6/D7`） |
| S0 全量离线测试基线 | `python -m unittest discover -s tests` → **Ran 494 tests in 142.517s, OK** |

## 2. 模块边界与最新约定

对齐 [ARCHITECTURE.md](../../ARCHITECTURE.md)：

- **CLI 拆分**：`lab_cli.py` 定义参数与互斥选项，`lab.py` 负责分派和编排；新增 CLI 参数必须改 `lab_cli.py` 并补充 `tests/test_lab_cli.py`。
- **Hub 拆分**：`hub_records.py` 定义记录格式、`canonical_bytes`、`canonical_sha256`；`hub_views.py` 与 `hub_capabilities.py` 分别处理看板与能力统计；`hub.py` 负责协作写入、认领与晋升。
- **测试夹具**：新增协作测试优先复用 `tests/hub_fixture.py` / `tests/multiagent_fixture.py`；多 Agent 场景拆分为 11 个 `test_multiagent*.py`。
- **脚本 SHA 强绑定**：`tools/pipeline.py` 的 `_confirmation_row`（约 L632）校验 `plan.get("screen_script_sha256") != digest(Path(quick.__file__))`；`tools/subgraph_replay.py` 校验 `scripts`（含 `subgraph_replay_worker.py`、`subgraph_replay.py`、`operator_replay.py`）；`tools/quick_graphs.py` 校验 `compact_graphs`。

## 3. 旧制品格式与公开 CLI 副作用

| 制品 / 入口 | `scope` / 识别字段 | 副作用 |
| --- | --- | --- |
| `python -m tools.operator_replay --case SID PROFILE --devices 0,1 [--extract-only]` | `scope="operator_replay"`、`acceptance_passed=null` | 省略 `--extract-only` 时会获取 TP2 锁并在隔离检出中执行双卡 HCCL 回放，写入 `runs/.operator-replay/` |
| `python -m tools.subgraph_replay PROFILE --op ... --step N [--candidate C] [--execute]` | `scope="synthetic_subgraph"`、`acceptance_passed=null` | 默认只提取并打印 JSON；传 `--execute` 才双卡执行单步合成回放，导入可信 `--candidate`；聚合方式为“先各卡取中位再取最大” |
| `python lab.py verify RUN --quick` | `scope="quick_screen"`、`quick.json` | 实测 `R0 → 00-0-B1`，写诊断结果，**不登记** Pipeline attempt、不授予 `submit --from-quick` 资格 |
| `python lab.py pipeline plan/screen/report/verify/confirm` | `pipeline_screen` / `pipeline.json` | `plan` 预览，`screen` 实测，`report` 只读复算，`confirm` 强校验 `screen_script_sha256` |

## 4. 仓库内调用方扫描快照（排除 `.git/`、`runs/`、`engine/`、`hub/`、`.engine-ref-*`、`.msagent`）

- `tools/operator_replay.py`：被 `tools/pipeline.py`、`tools/pipeline_matrix.py`、`tools/subgraph_replay.py`、`tools/matrix_report.py`、`tests/test_operator_replay.py`、`tests/test_dev_pipeline.py`、`tests/test_matrix_report.py` 导入。
- `tools/mmar_worker.py`：由 `tools/operator_replay.py:21` 以路径 `WORKER` 启动。
- `tools/subgraph_replay.py`：被 `tests/test_operator_replay.py` 导入；文档见 `docs/quick-screening.md`。
- `tools/subgraph_replay_worker.py`：由 `tools/subgraph_replay.py:15` 以路径 `WORKER` 启动并写入 `scripts` 摘要。
- `tools/pipeline_matrix.py`：被 `tools/pipeline.py:19` 导入。
- `operator_replay_gain_by_rows`：由 `experience.py:154` 写入、`history.py:291-292` 读取、`tests/test_dev_pipeline.py:886` 断言。

## 5. 迁移与清理台账（A1–A5、B1–B4、C1–C5）

| 编号 | 旧路径与符号 | 新位置 | 直接和间接调用者 | 旧格式 | 期望差异 | 对照证据 | 未覆盖风险 | 状态 | 删除范围 | 回滚命令或提交 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| A1 | `tools/operator_replay.py` `profile_inputs`, `launch` | `tools/operator_lab/sources.py`, `runner.py`（已迁） | `tools/subgraph_replay.py:111,188`, `tools/operator_replay.py`（已转发） | `sources` 摘要与双进程日志 | 无行为变化；保留 `replay.subprocess/os/time` patch 兼容 | `test_operator_replay.py` 16/16 + `test_operator_lab_s2.py` 5/5 OK | 旧符号继续转发 | **已迁移并兼容（S2）** | 仅删重复函数体（已完成转发，保留导入符号） | 回退本 S2 提交 |
| A2 | `tools/operator_replay.py`, `tools/mmar_worker.py` | `adapters/mm_allreduce.py` + `workers/mmar_lab_worker.py` + `compat/legacy.py` | `tools/pipeline.py`, `tools/pipeline_matrix.py`, `tests/test_operator_replay.py`, `tests/test_dev_pipeline.py` | `scope=operator_replay` | 保持逐轮慢卡配对与 TP2 HCCL；新 worker 输出 v1 JSONL | `test_operator_lab_s2.py` 提取 40 投影通过 + `legacy_operator_replay.json` 复算通过 | 当前节点无 `/dev/davinci*`，真机 HCCL 实测待有卡节点补验 | **已迁移并兼容（待真机复验）** | 旧 CLI/worker 保留 | 回退本 S2 提交 |
| A3-gdn | `tools/subgraph_replay.py`, `subgraph_replay_worker.py` (`gdn`) | `registry.py` (`gdn_chunk`, `gdn_recurrent`)；新预处理核独立为 `gdn_decode_preprocess` | `tests/test_operator_replay.py`, `docs/quick-screening.md` | `scope=synthetic_subgraph` | 新预处理不复用旧 `gdn` 计时 | S1 已有注册边界与 T13 兼容测试 | S4 独立后续阶段迁执行器 | 保留（S4 后续独立） | 无 | 本分支回退 |
| A3-moe_router | `tools/subgraph_replay.py`, `subgraph_replay_worker.py` (`moe_router`) | `registry.py` (`moe_router`) | 同上 | `scope=synthetic_subgraph` | 无 | S1 注册声明 | S4 后续独立 | 保留（S4 后续独立） | 无 | 本分支回退 |
| A3-rmsnorm | `tools/subgraph_replay.py`, `subgraph_replay_worker.py` (`rmsnorm`) | `registry.py` (`rmsnorm`) | 同上 | `scope=synthetic_subgraph` | 无 | S1 注册声明 | S4 后续独立 | 保留（S4 后续独立） | 无 | 本分支回退 |
| A3-rope | `tools/subgraph_replay.py`, `subgraph_replay_worker.py` (`rope`) | `registry.py` (`rope`) | 同上 | `scope=synthetic_subgraph` | 无 | S1 注册声明 | S4 后续独立 | 保留（S4 后续独立） | 无 | 本分支回退 |
| A3-attention | `tools/subgraph_replay.py`, `subgraph_replay_worker.py` (`attention`) | `registry.py` (`attention`) | 同上 | `scope=synthetic_subgraph` | 无 | S1 注册声明 | S4 后续独立 | 保留（S4 后续独立） | 无 | 本分支回退 |
| A4 | `operator_replay.summarize`, `subgraph_replay.summarize` | 新口径：`tools/operator_lab/stats.py`；旧口径：`tools/operator_lab/compat/legacy.py` | `tools/pipeline.py`, `tests/test_operator_replay.py` | `synthetic_subgraph` 先中位后最大；新格式逐轮慢卡+A/A 噪声 | T13 手算：`[10,30,10]` vs `[30,10,10]` 旧=10，新=30 | S1 `tests/test_operator_lab_compat.py` | 既有归档不重算不覆盖 | 已迁移并兼容（S1 只读与新统计就绪，旧写入未删） | 无 | 本分支回退 |
| A5 | `tools/operator_replay.shadow` | 历史方向比较：`tools/operator_lab/compat/legacy.py`；运行时 shadow：`dispatch/` | `tests/test_operator_replay.py` | 四向 `same_direction / would_miss_positive / would_miss_regression / unknown` | 与引擎真实命中严格分列 | S1 `tests/test_operator_lab_compat.py` | 运行时 shadow 待 S2/S5 | 已迁移并兼容（旧函数保留） | 无 | 本分支回退 |
| B1 | `tools/pipeline_matrix.py` `select` (`flag == replay.FLAG and target == "ops/linear.py"`) | `tools/operator_lab/registry.py` `resolve`（S3 切换调用） | `tools/pipeline.py:19` | `replay_supported: bool` | 由静态注册表派生并记录适配器与原因 | S1 已有 `resolve` 正反例与歧义测试 | S3 接入 `pipeline_matrix` | **已迁移并兼容（S3）** | 无 | 本分支回退 |
| B2 | `tools/pipeline.py` `run_replay`, `replay_result` | `tools/operator_lab/service.py`（S3） | `tools/pipeline.py`, `tests/test_dev_pipeline.py` | `scope=operator_replay` | 新增版本化 `scope=operator_lab` 记录，保留旧档解码 | S0 冻结说明，待 S3 实施 | 旧 trial 复算需逐项对齐 | **已迁移并兼容（S3）** | 无 | 本分支回退 |
| B3 | `experience.py:154`, `history.py:291-292` | S3 增加版本化 `operator_replay_summary` | `tests/test_dev_pipeline.py:886`, `tests/test_experience.py`, `tests/test_history_refs.py` | `operator_replay_gain_by_rows` | 新格式不再强依赖按行数聚合 | 待 S3 实施 | 兼容旧读取 | **已迁移并兼容（S3）** | 无 | 本分支回退 |
| B4 | `tools/pipeline_matrix.py` `controls` | `planner.py`（S3/S4） | `tools/pipeline.py` | 固定关键词排序 | 有真实映射时证据优先，无映射回退 `keyword_fallback` | 待 S3/S4 实施 | 无映射时保留关键词兜底 | 保留（S3/S4 迁移） | 无 | 本分支回退 |
| C1 | `lab.py` `quick_screen`, `verify`, `_screen_pair` | 无（延后） | `lab.py`, `tests/test_multiagent_quick.py` | `scope=quick_screen`, `quick.json` | 保留无交接资格语义 | 基线 494 测试通过 | 见 C2 强约束 | **保留（延后至独立课题）** | 禁止删除 | 无改动 |
| C2 | `tools/pipeline.py`, `tools/quick_submissions.py` | 无（延后） | `lab.py`, `tools/pipeline.py:632` | `screen_script_sha256` | 修改 `quick_submissions.py` 会破坏未 confirm 的历史 Quick 批次 | `tools/pipeline.py:632` 已核实 | SHA 强绑定 | **保留（延后至独立课题）** | 禁止删除 | 无改动 |
| C3 | `tools/quick_batches.py` | 无（延后） | `tests/test_quick_batches.py` | 批次元数据 | 不降级为单条 screen | 基线 494 测试通过 | 依赖 C2 | **保留（延后至独立课题）** | 禁止删除 | 无改动 |
| C4 | `tools/region_screen.py`, `tools/region_report.py` | 无（延后） | `hub.py:2231`, `tests/test_region_screen.py` | K+2 首尾基线与反例追踪 | 保留人工解除边界 | 基线 494 测试通过 | 依赖 C2 | **保留（延后至独立课题）** | 禁止删除 | 无改动 |
| C5 | `tools/quick_value.py`, `quick_history.py`, `quick_graphs.py` | 无（延后） | `tools/pipeline.py`, `tests/test_quick_*.py` | 历史口径与图档压缩 | 独立于 Shape Dispatch | 基线 494 测试通过 | `compact_graphs` SHA 强绑定 | **保留（延后至独立课题）** | 禁止删除 | 无改动 |

## 6. S0 冻结的脱敏兼容样例

- `tests/fixtures/operator_lab/legacy_operator_replay.json`：覆盖旧 `scope=operator_replay` 的 MM-AllReduce 计划、双卡逐轮样本、预期汇总与四向历史方向比较用例。
- `tests/fixtures/operator_lab/legacy_subgraph_replay.json`：覆盖旧 `scope=synthetic_subgraph` 计划与 T13 交替慢卡数组（rank 0: `[10, 30, 10]`, rank 1: `[30, 10, 10]`）。

## 7. S2 实施与真机阻塞记录

- **PR #124**（S0 + S1）：`feat/operator-lab-s0-s1` → `main`（commit `c319f71`）。
- **S2 分支**：`feat/operator-lab-s2`（本地提交，未推送）。
- **已完成（CPU / 真实采集离线验证）**：
  - `tools/operator_lab/sources.py` + `runner.py`：迁移 `profile_inputs` 与双进程 `launch_dual_rank`；`tools/operator_replay.py` 已改为转发并保持 `test_operator_replay.py` 16/16 OK。
  - `tools/operator_lab/adapters/gdn_decode_preprocess.py`：在真实 `runs/opt01-D4`、`runs/opt01-D5`（含重复传入 `opt01-D4`）上实测去重 1 份，提取 `op_rows=32` 与 `op_rows=128` 共 1920 次业务调用（均识别为 `baseline_7_chain`），并显式标注 5 项动态缺失字段（`packed_stride`, `a_stride`, `b_stride`, `runtime_mode`, `graph_key`）。
  - `tools/operator_lab/adapters/mm_allreduce.py` + `workers/mmar_lab_worker.py` + `workers/gdn_preprocess_worker.py` + `build`/`run` CLI。
- **PR #125 审查修复与真机 910B2 TP2 NPU 冒烟通过**：
  - 已修复全部 6 项审查意见（4 P1 + 2 P2）：`mm_allreduce` 强制 `--patch` 与隔离检出应用校验；`gdn_preprocess_worker.py` 修复 `actual_seq_lengths` 为逐段长度 `[0, 1, ..., 1, 0]` 并同时核对有效更新状态槽与未触碰槽；按 workload 显式步长分配并校验计时张量；`mmar_lab_worker.py` 支持留出回退对与 `--no-graph`；`runner.py` 强制 discovery 冻结后才允许 held-out（绑定 `selection_sha256`）并将执行隔离在 `attempts/` 校验后原子发布至 `batches/`。
  - **Ascend 910B2 双卡（逻辑 `0,1` → 物理 `6,7`，`rounds=8, repeats=20, allow_derived_layout=True, model_starts=0`）实测**（`acceptance_passed: null`, `source_kind: derived`, `audit: ok`, `verified_files: 17`）：
    - `op_rows=32`（`opt01-D4`，960 调用）：基线 `30.23 μs` → 融合 `13.72 μs`，配对慢卡中位降幅 **`+54.60%`**（`2.20×`，节省 `16.51 μs`，`δ=0.0300`，AB `+54.71%` / BA `+53.98%`，8/8 轮正向）；五输出对拍、独立非连续视图、NPUGraph 二次重放、`npu_recurrent_gated_delta_rule` 消费链与状态槽检查全通过。
    - `op_rows=128`（`opt01-D5`，960 调用）：基线 `33.68 μs` → 融合 `17.95 μs`，配对慢卡中位降幅 **`+46.91%`**（`1.88×`，节省 `15.72 μs`，`δ=0.0100`，AB `+46.75%` / BA `+47.08%`，8/8 轮正向）；上述全部检查通过。
    - 留出回退：`runtime_mode=UNKNOWN`、`envelope_closed=false` 使两键均保守回退基线（`unsafe_or_incomplete`），留出回退实测 `31.95 → 31.76 μs` / `32.98 → 33.02 μs`，`coverage_by_weight=1.0`。发现集 `42.75s`（`1.43` 卡分钟）+ 留出集 `28.68s`（`0.96` 卡分钟）。注意 `cache_hot_warning: true`（`repeats=20` 热缓存近似提示）。

## 8. S3 实施记录（B1–B3 + Pipeline CLI）

- **B1** (`tools/pipeline_matrix.py`)：已移除 `flag == replay.FLAG and target == "ops/linear.py"` 全局特判，改为调用 `tools.operator_lab.registry.resolve` 派生 `replay_supported` 与 `replay_adapter`。
- **B2** (`tools/pipeline.py`)：`replay_result` 按版本分派只读复算（兼容旧 `scope=operator_replay` 与新 `scope=operator_lab, schema_version=1`）；`run_replay` 严格区分“缺失覆盖跳过”与“篡改/冲突/数值失败阻断”；新增 `build_parser()` 与 `lab.py pipeline replay / analyze / dispatch`。
- **B3** (`experience.py`, `history.py`)：新增写入/读取带版本的 `operator_replay_summary`，同时保留旧 `operator_replay_gain_by_rows` 兼容，明确标注“仅局部”。
