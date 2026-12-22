# Operator Lab 现状冻结与迁移台账（S0–S6）

> 对应任务书 v2.1（2026-12-20）。记录冻结基线、最新全仓调用方扫描结果、旧制品与脚本摘要约束、PR #124/#125/#126 与 S4/S5/S6 进展，以及 A1–A5、B1–B4、C1–C5 的完整迁移状态与回滚方法。

## 1. 冻结基线快照

| 项目 | 值 |
| --- | --- |
| 当前分支 | `feat/operator-lab-s4-s6` |
| 初始基线（S0 `HEAD`） | `d7f4cbbe677d77bf444982131c14c8b7613da589`（PR #123 `codex/entropy-gc-lab`） |
| 当前 `HEAD`（含 S0–S3 提交） | `4b2b7e27c81443c1d11f1a525a3e4e6643f26079`（S4/B4 工作区变更待提交） |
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
- **脚本 SHA 强绑定（已按当前代码行号核实）**：
  - `screen_script_sha256` 校验/写入点位于：`tools/pipeline.py:160,806`（原 S0 文档注记的 `632` 已因 S3 新增逻辑后移至 `806`）、`tools/operator_replay.py:213`、`tools/quick_requests.py:113`、`tools/quick_submissions.py:74,324`、`tools/region_screen.py:92`、`tools/startup_probe.py:190`。
  - `tools/subgraph_replay.py` 校验 `scripts` 摘要（含 `subgraph_replay_worker.py`、`subgraph_replay.py`、`operator_replay.py`）。
  - `compact_graphs` / `quick_graphs` 摘要强绑定跨越 `tools/quick_graphs.py`、`tools/quick_submissions.py:70-71`、`tools/quick_requests.py:30-32`、`tools/quick_value.py:103-104`、`tools/region_report.py:37-46`、`tools/region_screen.py:72-81`、`worker.py:95`、`hub_records.py:392-397`、`profile_reuse.py:12`、`report.py:360-361`。

## 3. 旧制品格式与公开 CLI 副作用

| 制品 / 入口 | `scope` / 识别字段 | 副作用 |
| --- | --- | --- |
| `python -m tools.operator_replay --case SID PROFILE --devices 0,1 [--extract-only]` | `scope="operator_replay"`、`acceptance_passed=null` | 省略 `--extract-only` 时会获取 TP2 锁并在隔离检出中执行双卡 HCCL 回放，写入 `runs/.operator-replay/` |
| `python -m tools.subgraph_replay PROFILE --op ... --step N [--candidate C] [--execute]` | `scope="synthetic_subgraph"`、`acceptance_passed=null` | 默认只提取并打印 JSON；传 `--execute` 才双卡执行单步合成回放，导入可信 `--candidate`；聚合方式为“先各卡取中位再取最大” |
| `python lab.py verify RUN --quick` | `scope="quick_screen"`、`quick.json` | 实测 `R0 → 00-0-B1`，写诊断结果，**不登记** Pipeline attempt、不授予 `submit --from-quick` 资格 |
| `python lab.py pipeline plan/screen/report/verify/confirm` | `pipeline_screen` / `pipeline.json` | `plan` 预览，`screen` 实测，`report` 只读复算，`confirm` 强校验 `screen_script_sha256`（`tools/pipeline.py:806`） |
| `python lab.py pipeline replay/analyze/dispatch` | `scope="operator_lab"`, `schema_version=1` | `replay` 默认预览（`--execute` 才双卡执行）；`analyze` 转发 `fit`；`dispatch` 转发 `audit + render` |

## 4. 全仓调用方扫描结果（排除 `.git/`、`runs/`、`engine/`、`hub/`、`.engine-ref-*`、`.msagent`、`docs/operator_lab/`）

覆盖范围：`tools/`、`tests/`、根目录 `*.py`、`docs/`、`AGENTS.md`、`ARCHITECTURE.md`、`README.md`。其中 `AGENTS.md`、`ARCHITECTURE.md`、`README.md` 均无上述旧/新符号命中。

| 符号 / 模块 | 实际调用与引用位置 | 关键发现 |
| --- | --- | --- |
| `profile_inputs` | `tools/operator_lab/sources.py:30,123`（定义/内部调用）；`tools/operator_replay.py:51-52,56`（转发/调用）；`tools/subgraph_replay.py:111`；`tests/test_operator_lab_s2.py:193-194` | 已由 `sources.py` 承接，旧符号保留转发 |
| `launch` / `launch_dual_rank` | `tools/operator_lab/runner.py:37,303,311`（定义/调用）；`tools/operator_replay.py:147,150`（转发）；`tools/subgraph_replay.py:188`；`tests/test_operator_lab_s2.py:207`；`tests/test_operator_replay.py:368` | 其余 `def launch`（如 `quick_submissions.py:213`、`tp2_quick.py:79` 等）为独立模块同名函数，非回放 `launch` |
| `operator_replay` | `tools/pipeline.py:19`、`tools/matrix_report.py:14,63,68`、`tools/subgraph_replay.py:13,111,188,219`、`tools/mmar_worker.py:1`、`tools/operator_lab/compat/legacy.py:43-47,90`、`docs/quick-screening.md:94`；测试：`test_dev_pipeline.py:17`、`test_matrix_report.py:143,147`、`test_operator_lab_compat.py:34`、`test_operator_lab_s2.py:14`、`test_operator_lab_s3.py:17`、`test_operator_replay.py:10` | `mmar_worker.py` 仅由 `tools/operator_replay.py:22` 启动 |
| `subgraph_replay` / `subgraph_replay_worker` | `tools/operator_lab/adapters/subgraphs.py:8,52,90,215`、`tools/subgraph_replay.py:15,162-163`、`tests/test_operator_replay.py:11`、`docs/quick-screening.md:57,60-62,75` | `subgraph_replay_worker.py` 仍为唯一合成子图 worker（由 `SubgraphAdapter.worker_path()` 复用） |
| `summarize`（回放语义） | `tools/operator_replay.py:88`、`tools/subgraph_replay.py:136`、`tests/test_operator_replay.py:302,309,322` | 其余同名函数（`lab.py:1159`、`cache_audit.py:119`、`import_probe.py:48`、`quick_history.py:77`、`spawn_probe.py:81`、`subgraphs.py:140`）属不同职责 |
| `shadow`（回放语义） | `tools/operator_replay.py:118`、`tests/test_operator_replay.py:337` | 仅旧回放与单测引用 |
| `pipeline_matrix` / `select` | `tools/pipeline.py:19,61`、`tools/pipeline_matrix.py:32`、`tests/test_operator_lab_s3.py:17,58,65,71,74,79` | `select` 已支持可选 `evidence_map=None` |
| `pipeline_matrix.controls` | `tools/pipeline_matrix.py:14`（仅内部作为 `fallback_controls_fn=controls` 传给 `op_planner.plan_controls`） | **无外部直接调用方** |
| `run_replay` | `tools/pipeline.py:227,505`、`tests/test_operator_lab_s3.py:96,100,107,112,117` | 严格区分缺失跳过与篡改/冲突/数值失败阻断 |
| `replay_result` | `tools/pipeline.py:255,282,368,638`、`tests/test_operator_lab_s3.py:130,141,147,156` | 按版本只读分派旧 `operator_replay` 与新 `operator_lab` v1 |
| `operator_replay_summary` | `experience.py:157`、`history.py:294-295`、`tests/test_operator_lab_s3.py:159,193-194` | 新格式写入/读取路径，标注仅局部证据 |
| `gain_by_rows` / `operator_replay_gain_by_rows` | `tools/pipeline.py:380`、`experience.py:154-155`、`history.py:291-292`、`tests/test_dev_pipeline.py:884,886`、`tests/test_operator_lab_s3.py:136,159,192` | 仅旧格式路径读写；新 v1 格式不再写出该字段 |
| `quick_submissions` | 70 处引用：`tools/pipeline.py:27`、`tools/operator_replay.py:19`、`tools/quick_batches.py:11`、`tools/quick_requests.py:30,113`、`tools/quick_value.py:14,384`、`tools/region_report.py:14`、`tools/region_screen.py:15`、`tools/startup_probe.py:12`、`docs/quick-screening.md`、`docs/startup.md`、`tools/startup_handoff.md`、`tests/multiagent_fixture.py` 及 8 个测试文件 | 高耦合核心入口，受 C2 `screen_script_sha256` 强保护 |
| `screen_script_sha256` | `tools/pipeline.py:160,806`、`tools/operator_replay.py:213`、`tools/quick_requests.py:113`、`tools/quick_submissions.py:74,324`、`tools/region_screen.py:92`、`tools/startup_probe.py:190` | **关键约束**：修改 `quick_submissions.py` 会使历史未 confirm 批次失配 |
| `quick_screen` / `_screen_pair` | `lab.py:473,565,582,2095`、`hub.py:2213`、`hub_records.py:414`、`hub_views.py:101`、`report.py:228`、`tools/quick_submissions.py:385`、`tools/quick_value.py:85,144`、`docs/verification.md:125`、`tests/test_dev_pipeline.py`、`tests/test_loop.py`、`tests/test_quick_value.py` | 保持“无交接资格”语义 |
| `quick_batches` | `tools/quick_requests.py:30`、`docs/quick-screening.md:182-205`、`tests/test_multiagent_batches.py`、`tests/test_quick_batches.py` | 依赖 C2 |
| `region_screen` / `region_report` | `hub.py:2231,2233`、`tools/quick_submissions.py:154`、`tools/region_report.py:13,110-153`、`tools/region_screen.py:75,90`、`docs/quick-screening.md:152-259`、`tests/test_region_screen.py` | 依赖 C2，保留人工解除边界 |
| `quick_value` / `quick_history` / `quick_graphs` / `compact_graphs` | 192 处引用（跨 `worker.py:95`、`hub_records.py:392-397`、`profile_reuse.py:12`、`report.py:360-361`、`tools/pipeline.py` 等 8 个工具及 10 个测试文件） | 独立于 Shape Dispatch，禁止混改 |

## 5. 迁移与清理台账（A1–A5、B1–B4、C1–C5）

| 编号 | 旧路径与符号 | 新位置 | 直接和间接调用者 | 旧格式 | 期望差异 | 对照证据 | 未覆盖风险 | 状态 | 删除范围 | 回滚命令或提交 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| A1 | `tools/operator_replay.py` `profile_inputs`, `launch` | `tools/operator_lab/sources.py`, `runner.py` | `tools/subgraph_replay.py:111,188`, `tools/operator_replay.py`（转发）, `tests/test_operator_lab_s2.py`, `tests/test_operator_replay.py` | `sources` 摘要与双进程日志 | 无行为变化；保留 `replay.subprocess/os/time` patch 兼容 | `test_operator_replay.py` 16/16 + `test_operator_lab_s2.py` | 旧符号继续转发，保持双入口 | **已迁移并兼容（S2）** | 仅删重复函数体（已改为转发） | `git revert 8e863c2` |
| A2 | `tools/operator_replay.py`, `tools/mmar_worker.py` | `adapters/mm_allreduce.py` + `workers/mmar_lab_worker.py` + `compat/legacy.py` | `tools/pipeline.py:19`, `tools/matrix_report.py:14`, `tests/test_operator_replay.py`, `tests/test_dev_pipeline.py` | `scope=operator_replay` | 保持逐轮慢卡配对与 TP2 HCCL；新 worker 输出 v1 JSONL；强制 `--patch` | PR #125 修复 + `legacy_operator_replay.json` 复算 | 旧 CLI/worker 并存 | **已迁移并兼容（S2 / PR #125）** | 旧 CLI/worker 保留 | `git revert 99df84d 8e863c2` |
| A3-gdn_decode_preprocess | 新增独立预处理核（不复用旧 `gdn` 计时） | `adapters/gdn_decode_preprocess.py` + `workers/gdn_preprocess_worker.py` | `tools/operator_lab/service.py`, `tests/test_operator_lab_s2.py` | 无（新算子） | 独立五输出对拍、状态槽核对、NPUGraph 二次重放 | 910B2 冒烟（`+54.60%` / `+46.91%`）+ S5 扫描（见 [s5_gdn_sweep.md](s5_gdn_sweep.md)） | 动态 stride/图键仍为 `derived`，禁止 `--experiment` | **已实现并实测（S2 / S5）** | 无 | `git revert 99df84d 8e863c2` |
| A3-gdn_chunk | `tools/subgraph_replay.py`, `subgraph_replay_worker.py` (`gdn`, prefill) | `adapters/subgraphs.py` (`SubgraphAdapter("gdn_chunk")`) | `tools/operator_lab/adapters/__init__.py`, `tests/test_operator_replay.py`, `docs/quick-screening.md` | `scope=synthetic_subgraph` | 仅委托提取与回放；强制 `replay_only=true`、`backend=tp2_synthetic`、禁止 `--experiment` 与 `fit` | `SUBGRAPH_SPECS["gdn_chunk"]` 绑定 `prefill` 与 `ChunkGatedDeltaRule` | 仍委托旧 `subgraph_replay.py` 执行器 | **已接入薄适配器（S4，`replay_only`）** | 无（旧脚本保留） | 回退 `tools/operator_lab/adapters/subgraphs.py` 变更 |
| A3-gdn_recurrent | `tools/subgraph_replay.py`, `subgraph_replay_worker.py` (`gdn`, decode) | `adapters/subgraphs.py` (`SubgraphAdapter("gdn_recurrent")`) | 同上 | `scope=synthetic_subgraph` | 同上；与 `gdn_decode_preprocess` 严格分离 | `SUBGRAPH_SPECS["gdn_recurrent"]` 绑定 `decode` 与 `RecurrentGatedDeltaRule` | 仍委托旧 `subgraph_replay.py` 执行器 | **已接入薄适配器（S4，`replay_only`）** | 无（旧脚本保留） | 同上 |
| A3-moe_router | `tools/subgraph_replay.py`, `subgraph_replay_worker.py` (`moe_router`) | `adapters/subgraphs.py` (`SubgraphAdapter("moe_router")`) | 同上 | `scope=synthetic_subgraph` | 同上；支持 `prefill`/`decode` | `SUBGRAPH_SPECS["moe_router"]` 绑定 `MoeGatingTopK` | 仍委托旧 `subgraph_replay.py` 执行器 | **已接入薄适配器（S4，`replay_only`）** | 无（旧脚本保留） | 同上 |
| A3-rmsnorm | `tools/subgraph_replay.py`, `subgraph_replay_worker.py` (`rmsnorm`) | `adapters/subgraphs.py` (`SubgraphAdapter("rmsnorm")`) | 同上 | `scope=synthetic_subgraph` | 同上；支持 `prefill`/`decode` | `SUBGRAPH_SPECS["rmsnorm"]` 绑定 `AddRmsNormBias` | 旧单步和联合回放保持原样 | **单步 `replay_only`，Decode 可显式选多步配对（见 5.2）** | 无（旧脚本保留） | 同上 |
| A3-rope | `tools/subgraph_replay.py`, `subgraph_replay_worker.py` (`rope`) | `adapters/subgraphs.py` (`SubgraphAdapter("rope")`) | 同上 | `scope=synthetic_subgraph` | 同上；支持 `prefill`/`decode` | `SUBGRAPH_SPECS["rope"]` 绑定 `split_qkv_rmsnorm_mrope_kernel` | 仍委托旧 `subgraph_replay.py` 执行器 | **已接入薄适配器（S4，`replay_only`）** | 无（旧脚本保留） | 同上 |
| A3-attention | `tools/subgraph_replay.py`, `subgraph_replay_worker.py` (`attention`) | `adapters/subgraphs.py` (`SubgraphAdapter("attention")`) | 同上 | `scope=synthetic_subgraph` | 同上；支持 `prefill`/`decode` | `SUBGRAPH_SPECS["attention"]` 绑定 `FusedInferAttentionScore` | 仍委托旧 `subgraph_replay.py` 执行器 | **已接入薄适配器（S4，`replay_only`）** | 无（旧脚本保留） | 同上 |
| A4 | `operator_replay.summarize`, `subgraph_replay.summarize` | 新口径：`tools/operator_lab/stats.py`；旧口径：`tools/operator_lab/compat/legacy.py` | `tools/operator_replay.py:88`, `tools/subgraph_replay.py:136`, `tests/test_operator_replay.py` | `synthetic_subgraph` 先中位后最大；新格式逐轮慢卡+A/A 噪声 | T13 手算：`[10,30,10]` vs `[30,10,10]` 旧=10，新=30 | `tests/test_operator_lab_compat.py` | 既有归档不重算不覆盖 | **已迁移并兼容（S1）** | 无 | `git revert c8d290c c319f71` |
| A5 | `tools/operator_replay.shadow` | 历史方向比较：`compat/legacy.py`；运行时策略：`dispatch/` | `tools/operator_replay.py:118`, `tests/test_operator_replay.py:337` | 四向 `same_direction / would_miss_positive / would_miss_regression / unknown` | 与引擎真实命中严格分列 | `tests/test_operator_lab_compat.py` | 运行时全模型 shadow 仍未接引擎 | **已迁移并兼容（S1，旧函数保留）** | 无 | `git revert c8d290c c319f71` |
| B1 | `tools/pipeline_matrix.py` `select`（旧硬编码 `flag == replay.FLAG and target == "ops/linear.py"`） | `tools/operator_lab/registry.py` `resolve` | `tools/pipeline.py:61`, `tests/test_operator_lab_s3.py` | `replay_supported: bool` | 由静态注册表派生 `replay_supported` 与 `replay_adapter` | `tests/test_operator_lab_s3.py` | 无 | **已迁移并兼容（S3）** | 已删硬编码特判 | `git revert 4b2b7e2` |
| B2 | `tools/pipeline.py` `run_replay`, `replay_result` | `tools/pipeline.py` + `tools/operator_lab/service.py` | `tools/pipeline.py:227,255,282,368,505,638`, `tests/test_operator_lab_s3.py` | `scope=operator_replay` | 按版本分派只读复算；区分缺失跳过与篡改/冲突阻断；新增 `lab.py pipeline replay/analyze/dispatch` | `tests/test_operator_lab_s3.py` | 旧 trial 仍走 legacy 解码 | **已迁移并兼容（S3）** | 无 | `git revert 4b2b7e2` |
| B3 | `experience.py:154-155`, `history.py:291-292` | `experience.py:157`, `history.py:294-295` | `tools/pipeline.py:380`, `tests/test_dev_pipeline.py:884,886`, `tests/test_operator_lab_s3.py:192-194` | `operator_replay_gain_by_rows` | 新格式写/读 `operator_replay_summary`（不写出 `gain_by_rows`）；旧格式保留兼容 | `tests/test_operator_lab_s3.py` + `tests/test_dev_pipeline.py` | 旧字段需待全部历史经验淘汰后才可删 | **已迁移并兼容（S3）** | 无 | `git revert 4b2b7e2` |
| B4 | `tools/pipeline_matrix.py` `controls` | `tools/operator_lab/planner.py`（`plan_controls`, `coverage_for_selected`, `validate_evidence_map`） | `tools/pipeline_matrix.py:32`（`select(..., evidence_map=None)`；无其他外部调用方） | 固定关键词排序 | 有真实 `evidence_map` 时按 `(priority_tag_count, weight_sum)` 贪心覆盖，输出 `selection_source="evidence"` 与 `covered_cases`/`uncovered_cases`；否则回退 `keyword_fallback` | `planner.py` 强校验 `context_id` 与 `evidence_digest` | 未传 `evidence_map` 时保持原关键词兜底 | **已实现并接入（S4）** | 无（保留 `controls` 作为兜底） | 回退 `tools/operator_lab/planner.py` 与 `tools/pipeline_matrix.py` 变更 |
| C1 | `lab.py` `quick_screen`, `verify`, `_screen_pair` | 无（延后） | `lab.py:473,565,582,2095`, `hub.py:2213`, `hub_records.py:414`, `hub_views.py:101`, `report.py:228` | `scope=quick_screen`, `quick.json` | 保留无交接资格语义 | 基线 494 测试通过 | 见 C2 强约束 | **保留（延后至独立课题）** | 禁止删除 | 无改动 |
| C2 | `tools/pipeline.py`, `tools/quick_submissions.py` | 无（延后） | `tools/pipeline.py:160,806`, `tools/operator_replay.py:213`, `tools/quick_requests.py:113`, `tools/quick_submissions.py:74,324`, `tools/region_screen.py:92`, `tools/startup_probe.py:190` | `screen_script_sha256` | 修改 `quick_submissions.py` 会破坏未 confirm 的历史 Quick 批次 | 6 处 SHA 校验点已全部核实 | **SHA 强绑定** | **保留（延后至独立课题）** | 禁止删除 | 无改动 |
| C3 | `tools/quick_batches.py` | 无（延后） | `tools/quick_requests.py:30`, `tests/test_quick_batches.py`, `tests/test_multiagent_batches.py` | 批次元数据 | 不降级为单条 screen | 基线 494 测试通过 | 依赖 C2 | **保留（延后至独立课题）** | 禁止删除 | 无改动 |
| C4 | `tools/region_screen.py`, `tools/region_report.py` | 无（延后） | `hub.py:2231,2233`, `tools/quick_submissions.py:154`, `tests/test_region_screen.py` | K+2 首尾基线与反例追踪 | 保留人工解除边界 | 基线 494 测试通过 | 依赖 C2 | **保留（延后至独立课题）** | 禁止删除 | 无改动 |
| C5 | `tools/quick_value.py`, `quick_history.py`, `quick_graphs.py` | 无（延后） | `worker.py:95`, `hub_records.py:392-397`, `profile_reuse.py:12`, `report.py:360-361`, `tools/pipeline.py` 等 | 历史口径与图档压缩 | 独立于 Shape Dispatch | 基线 494 测试通过 | `compact_graphs` SHA 强绑定 | **保留（延后至独立课题）** | 禁止删除 | 无改动 |

### 5.1 旧子图适配器的输入和剩余缺口

旧入口从双卡对齐采集选一步，按下表重建合成张量并依参考输出对拍。除明确选择的 RMSNorm 多步诊断外，均保留 `replay_only`。
表中顺序按补齐输入、状态和下游消费证据所需的工作量排列。每项单独验证后再登记能力。

| 顺序与适配器 | 输入与布局 | 状态、正确性与下游 | 仍缺的图或实值证据 |
| --- | --- | --- | --- |
| 试点 `rmsnorm` | `AddRmsNormBias`，BF16 的 x、残差各为 [N,2048]，gamma 为 [2048]，无 bias | 输出 y 供后续投影，残差和传给下一层，另验 FP32 rstd。禁止输入写入及存储别名 | 仅 Decode eager 多步对拍。需补激活、gamma、缺失的 stride、本调用图键和填充行为 |
| 1 `moe_router` | `MoeGatingTopK`，FP32 logits [N,256] | 无跨步状态，校对 top-8 权重与 INT32 专家编号，供路由重排消费 | 需真实分数、并列值和图填充验证。局部路由不代表稀疏 GMM |
| 2 `rope` | 从 FIA 的 [N,8,256] 推导 query 局部 64 维，合成 cos、sin | 无跨步状态，检查 query 旋转输出。下游还需 key、位置与 KV 写入验证 | 需真实位置、分段、stride、图键。不能外推至完整 MRoPE |
| 3 `gdn_chunk` | Prefill 的 ChunkGatedDeltaRule，Q/K 为 8 头，V 为 16 头，维数 128 | 按分块长度传入 BF16 初始状态，比较输出和最终状态，后续 Decode 消费 | 需真实分块、状态槽、跨块连续性。仅未填充序列 |
| 4 `gdn_recurrent` | Decode 的 RecurrentGatedDeltaRule，Q/K/V 同上，FP32 门值与状态池 | 每次复位合成槽，检查输出与原地状态，下一步继续读槽 | 需真实索引、未写槽与跨步复用，图填充未验证。与 GDN 预处理分开 |
| 5 `attention` | FIA，TND，8 个 Q 头、1 个 KV 头，维数 256，支持直接 KV 或 128 行分页 | 合成遮罩和紧凑页表，仅比较注意力输出，后接输出投影 | 需真实缓存页、上下文长度、页复用和未写槽验证。仅未填充序列 |

### 5.2 RMSNorm 多步配对和回退

`build --op rmsnorm --step all --no-graph --candidate FILE` 选择适配器 2.0 的 `paired_eager`。
限定为当前配置的 Qwen3.5-35B-A3B、BF16、TP2、静态 Decode、无推测且有效行等于算子行数。
复用 `ops/layernorm.py:AddRmsNormBias` 的旧 ABI `run(case, inputs)`。
两个 rank 的每个逻辑步都要有 80 次相同签名调用，按实际步号保留来源，每步一个 case。
CSV 中实际记录的形状、ND 格式和类型标为 `observed`。缺失的输入或输出 stride 标为 `unknown`，
回放假设连续布局，x 和残差的 stride 为 [2048,1]，gamma 为 [1]。
激活与 gamma 标为 `synthetic`，整体 `source_kind=derived`。
配置的图模式和别的算子的图键都不能证明本调用的运行图，`runtime_mode=UNKNOWN`，图键为空。

在仓库根目录设置 `D4`、`TAIL` 指向同上下文的两份采集，`OUT` 指向新实验目录。
以下预览只做文件校验和计划构建。省略 `--step all` 时沿用旧单步行为。

```bash
C=examples/operator_lab/rmsnorm_split.py
python -m tools.subgraph_replay "$D4" --op rmsnorm --step 1 --candidate "$C"
python -m tools.operator_lab build --op rmsnorm --step all --no-graph \
  --profile "$D4" --profile "$TAIL" --out "$OUT" --candidate "$C" \
  --devices 0,1 --rounds 8 --warmups 3 --repeats 1
python -m tools.operator_lab run "$OUT" --candidate "$C"
```

只有下列两条 `run --execute` 占用双卡。显式指定可信文件，按构建 SHA 校验，
仅发现阶段在隔离的 rank 进程加载候选。示例先在 BF16 下计算残差和，
再以该结果和 gamma 调用独立的 `npu_rms_norm`，同时返回这份残差和。
参考为旧 worker 的 `npu_add_rms_norm`，epsilon 为 1e-6。对 BF16 y、FP32 rstd、
BF16 残差和依次使用旧绝对与相对容差 0.016、1e-5、0.016。
检查形状、类型、步幅、有限性、别名与输入不变性，连续调用时保留前次输出以发现覆盖或复用。
预览、执行、拟合和审计都从原始 CSV 和对齐文件重建完整逐步用例、路由覆盖和版本身份。
`build_report.json` 中的 `rmsnorm_inputs_sha256` 同时绑定计划与工作负载。缺少该回执的多步试点需另建目录。
每臂在计时外对拍并记录三项 `max_abs_error` 和 `max_scaled_error`，
后者为各元素绝对误差除以 `atol + rtol * abs(reference)` 后取最大值，超过 1 即失败。
复算时用每个参考输出的 `reference_max_abs` 核对两种误差的上下界。逐卡记录
`rmsnorm_runtime` 中的进程设备序号、可见设备和 PyTorch、torch_npu 版本，
并复核成本文件中的批次、阶段、零模型启动和双卡退出状态。离线夹具的审计通过只验证数据契约。

保留 `examples/operator_lab/rmsnorm_fp32.py` 作为不合格反例。
在 `rms143-discovery-01` 中，双卡首例预热的 rstd 绝对误差为 0.000169575，
归一化误差为 9.857，超过 1，发现阶段停止。该批次不参与拟合。
更换候选需另建目录并重新绑定摘要，沿用同一容差和采样方案。

```bash
python -m tools.operator_lab run "$OUT" --candidate "$C" --execute
python -m tools.operator_lab fit "$OUT"
python -m tools.operator_lab run "$OUT" --stage heldout --candidate "$C" --execute
python -m tools.operator_lab fit "$OUT"
python -m tools.operator_lab audit "$OUT"
python -m tools.operator_lab explain "$OUT" --case "$CASE_ID"  # 从 workloads.jsonl 取 case_id
```

发现阶段每对共用种子和原始输入，A/A 与候选对照均按 AB/BA 均衡，要求偶数轮、每臂一次调用。
沿用 `stats.py` 逐轮取慢卡再取中位数。留出阶段种子加 10000，单阶段 case 数乘轮数不超过 10000。
因缺真实激活和图证据，发现阶段冻结基线，留出只测基线与回退。解释时查看
`selection.json` 的逐例候选结果和 `policy.json` 的回退原因。此时留出收益仅反映回退开销和噪声。
`cost.json` 记录占锁秒数与卡分钟，异常尝试保留在 `attempts/`。复算保留采集原件和冻结目录。
禁止 `render --experiment`，不提供整机或服务验收结论。旧归档仍按每卡中位数取最大值。

## 6. S0 冻结的脱敏兼容样例

- `tests/fixtures/operator_lab/legacy_operator_replay.json`：覆盖旧 `scope=operator_replay` 的 MM-AllReduce 计划、双卡逐轮样本、预期汇总与四向历史方向比较用例。
- `tests/fixtures/operator_lab/legacy_subgraph_replay.json`：覆盖旧 `scope=synthetic_subgraph` 计划与 T13 交替慢卡数组（rank 0: `[10, 30, 10]`, rank 1: `[30, 10, 10]`）。

## 7. PR #124 / #125 / #126 与 S4 / S5 / S6 进度总览

- **PR #124（S0 + S1）**：`c319f71`（初始基线与纯 CPU 闭环）+ `c8d290c`（修复全部 P1/P2 审查意见）。完成 `contracts`/`artifacts`/`registry`/`stats`/`compat/legacy`/`dispatch`/`analysis`/`report`/`service`/`__main__` 及 `tests/test_operator_lab*.py`。
- **PR #125（S2）**：`8e863c2`（公共 `sources.py`/`runner.py` 抽取、`mm_allreduce` 与 `gdn_decode_preprocess` 适配及 worker）+ `99df84d`（修复全部 6 项审查意见并完成 Ascend 910B2 TP2 NPU 冒烟）。
  - 910B2 冒烟（逻辑 `0,1` → 物理 `6,7`，`rounds=8, repeats=20, allow_derived_layout=True, model_starts=0, acceptance_passed: null`）：
    - `op_rows=32`（`opt01-D4`，960 调用）：`30.23 → 13.72 μs`（**`+54.60%`**，`2.20×`，`δ=0.0300`，AB `+54.71%` / BA `+53.98%`，8/8）
    - `op_rows=128`（`opt01-D5`，960 调用）：`33.68 → 17.95 μs`（**`+46.91%`**，`1.88×`，`δ=0.0100`，AB `+46.75%` / BA `+47.08%`，8/8）
    - 留出回退：`31.95 → 31.76 μs` / `32.98 → 33.02 μs`，`coverage_by_weight=1.0`，`audit: ok`（`verified_files: 17`）。
- **PR #126 / S3（B1–B3）**：`4b2b7e2` 完成 `pipeline_matrix.py` 去特判（B1）、`tools/pipeline.py` 双格式复算与 `lab.py pipeline replay/analyze/dispatch`（B2）、`experience.py`/`history.py` 新增 `operator_replay_summary`（B3）。
- **S4（A3 薄适配器 + B4 证据规划器）**：当前工作区新增 `tools/operator_lab/adapters/subgraphs.py`（6 个薄适配器、`replay_only=true`、`render --experiment` 与 `fit` 硬拒绝）与 `tools/operator_lab/planner.py`（证据驱动场景规划，接入 `tools/pipeline_matrix.py:select`）。
- **S5（真实 NPU GDN decode preprocess 形状扫描）**：完成 `repeats=20`（12 档 + `129`）与 `repeats=1`（8 档 + `129`）扫描，正式结论 **`no_incremental_value`**，`engine/` 零改动；详见 [s5_gdn_sweep.md](s5_gdn_sweep.md)。
- **S6（文档、调用方审计与收尾）**：完成本台账更新、`README.md` 命令补全与 `s5_gdn_sweep.md` 归档。

## 8. 仍保留的双轨实现（Dual Implementations）

以下双轨刻意保留以保证向后兼容与历史归档可复算，**未获独立课题批准前不得删除**：

1. **采集与启动转发**：`tools/operator_replay.py` 的 `profile_inputs` / `launch` 保留薄转发壳至 `sources.py` / `runner.py`，供 `tools/subgraph_replay.py` 与旧单测调用。
2. **MM-AllReduce 回放与汇总**：`tools/operator_replay.py` + `tools/mmar_worker.py`（`scope=operator_replay`）与 `adapters/mm_allreduce.py` + `workers/mmar_lab_worker.py`（`scope=operator_lab, schema_version=1`）并存。
3. **合成子图回放**：`adapters/subgraphs.py` 薄封装并委托 `tools/subgraph_replay.py` + `tools/subgraph_replay_worker.py`（`replay_only=true`），聚合口径“先中位后最大”与新 `stats.py` 逐轮慢卡口径并存（见 `compat/legacy.py`）。
4. **Pipeline 证据字段**：`tools/pipeline.py:380`、`experience.py:154-155`、`history.py:291-292` 仍保留旧 `operator_replay_gain_by_rows` 读写路径，与新 `operator_replay_summary` 并存。
5. **控制场景选择**：`tools/pipeline_matrix.py:controls` 保留为 `planner.plan_controls` 在未提供 `evidence_map` 时的 `keyword_fallback`。
6. **C1–C5 Quick 体系**：`lab.py quick_screen`、`tools/quick_submissions.py`、`quick_batches.py`、`region_screen.py`/`region_report.py`、`quick_value.py`/`quick_history.py`/`quick_graphs.py` 完整保留。

## 9. 精确回滚命令

```bash
# 仅撤销当前未提交的 S4 工作区改动（保留 S0-S3 提交与 docs/operator_lab 文档）
git checkout -- tools/operator_lab/__main__.py \
  tools/operator_lab/adapters/__init__.py \
  tools/operator_lab/analysis.py \
  tools/operator_lab/dispatch/render.py \
  tools/operator_lab/service.py \
  tools/pipeline_matrix.py
rm -f tools/operator_lab/adapters/subgraphs.py tools/operator_lab/planner.py

# 按阶段整笔回滚（需按从新到旧顺序执行）
git revert 4b2b7e2            # 回滚 S3 (B1-B3 + Pipeline CLI)
git revert 99df84d 8e863c2    # 回滚 S2 (PR #125 修复与 S2 适配/worker)
git revert c8d290c c319f71    # 回滚 S0-S1 (PR #124 修复与纯 CPU 框架)
```
