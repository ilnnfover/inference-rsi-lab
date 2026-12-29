# 实验室代码导航

[使用指南](README.md)按实验步骤组织。修改工具时，从对应的模块和离线测试开始。

| 变更内容 | 代码入口 | 回归测试 |
| --- | --- | --- |
| 新增参数、帮助文本或互斥选项 | [rsi_lab/lab/cli.py](rsi_lab/lab/cli.py) 定义参数，[lab.py](lab.py) 分派命令、选择工作区并运行实验 | [命令解析和分派](tests/test_lab_cli.py) |
| 修改任务协作或认领 | [rsi_lab/hub/__init__.py](rsi_lab/hub/__init__.py) 与 [rsi_lab/hub/claims.py](rsi_lab/hub/claims.py) 管理任务和认领，[rsi_lab/core/node.py](rsi_lab/core/node.py) 管理本机工作区和设备锁 | [认领与复验工作区](tests/test_multiagent_claims.py)、[工作区隔离](tests/test_multiagent_workspaces.py)、[独立状态仓](tests/test_state_repo.py) |
| 比较历史实验工况 | [experiment_scope.py](rsi_lab/core/experiment_scope.py) 从已校验计划提取按 TP rank 排列的物理卡、运行标识和摘要，供选题、历史和复验比较。纯函数不读设备，缺证列为未知，冲突时报错，无落盘 | [离线对照](tests/test_experiment_scope.py)、[逐例预期](docs/experiment-scope.md) |
| 检查提交、负载和证据 | [rsi_lab/hub/records.py](rsi_lab/hub/records.py) 定义记录格式和核心摘要校验，[rsi_lab/core/evidence.py](rsi_lab/core/evidence.py) 处理逐臂结果 | [提交、复验和晋升](tests/test_multiagent.py) |
| 观察 B0 调度与推荐采集工况 | [ScheduleWorker](rsi_lab/core/step_worker.py) 在诊断服务 rank 0 新建本地 JSONL（单调时间 ns、长度 token），中断保留现场。[schedule_report](tools/matrix/schedule_report.py) 只读完整日志，输出分布和预览，非法输入非零退出 | [调度与推荐](tests/test_schedule_report.py) |
| [复核连续服务波动](docs/verification.md#连续服务复核) | [service_review.py](tools/matrix/service_review.py) 与本机试用共用[服务判据](rsi_lab/core/service_review.py)，只读已审计的三臂计划与汇总，按吞吐 token/s 和平均延迟 ms 计算倍率，输出 JSON。缺臂、非法数值或已存倍率不符时非零退出，无文件和状态写入 | [服务复核](tests/test_service_review.py) |
| [解释 Decode 噪声](docs/verification.md#只读解释-decode-噪声) | [decode_noise.py](rsi_lab/pipeline/decode_noise.py) 独立命令复用 `lab.validate_result`，按冻结的逐轮秒数打印 TPOT 门槛及阶段贡献（百分点）。成功或失败都不写原件或 Hub | [合成复验](tests/test_decode_noise.py) |
| 复算双卡逐步热点 | [step_hotspots.py](rsi_lab/core/step_hotspots.py) 只读校验采集目录中的对齐记录和 CSV（μs），输出 JSON 或供 [analyst.py](rsi_lab/agent/analyst.py) 摘要引用。失败不写实验目录 | [离线复算与两个提示入口](tests/test_step_hotspots.py) |
| 核对单行 MoE 开关的适用范围 | [RouteWorker](tools/probes/moe_route.py) 只在独立诊断进程逐卡新建 JSONL，每步记录 token 数、物理行和分支次数。中断保留现场。[moe_scope](rsi_lab/pipeline/moe_scope.py) 只读原件，缺证时输出 `keep_disabled`，不写 Hub。参见[复现步骤](docs/moe-scope.md) | [探针](tests/test_moe_route.py)、[范围核对](tests/test_moe_scope.py) |
| 保留经验适用条件 | [experience.py](rsi_lab/agent/experience.py) 在原有本机摘要中记录实际工况和来源。[progress.py](rsi_lab/agent/progress.py) 供 [learn --draft](docs/verification.md#在本机恢复实验和复盘) 新建草稿，保留人工编辑和原件，失败不覆盖旧稿 | [工况和事实](tests/test_experience_scope.py)、[写入恢复](tests/test_rsi.py) |
| 复盘编码失败 | [proposals.py](rsi_lab/agent/proposals.py) 供 `coding.report` 与 `progress.draft_lesson` 根据绑定回执和本地清单分类，按不同任务与补丁去重。只返回建议，由 `progress` 在原工作区原子更新草稿。证据不足不提案，写入失败保留原稿 | [调用记录](tests/test_coding.py)、[复盘](tests/test_rsi.py) |
| [回放检索和编码反馈](docs/rsi-replay.md) | 独立复核者运行 [rsi_replay.py](tests/rsi_replay.py)，在临时目录从本地 Git 和脱敏样例生成新旧提示，输出逐例 JSON 和耗时（秒）。失败保留停止依据及未执行项，不写 Hub | [隔离、复算与停止](tests/test_rsi_replay.py) |
| 调整看板视图 | [rsi_lab/hub/views.py](rsi_lab/hub/views.py) 生成任务看板和后续建议 | [查询隔离](tests/test_hub_views.py) |
| 调整基线选择和交付 | [lab.py](lab.py) 切换本机父版本，[rsi_lab/delivery/delivery.py](rsi_lab/delivery/delivery.py) 和 [rsi_lab/delivery/split_batch.py](rsi_lab/delivery/split_batch.py) 处理交付 | [私有基线](tests/test_multiagent_baselines.py)、[宿主交付](tests/test_multiagent_delivery.py) |

## 目录与子包结构

仓库根目录只保留两个入口脚本（`lab.py`、`worker.py`）；`tools/` 顶层只保留两个 CLI 入口（`tools/pipeline.py`、`tools/check_msagent.py`）。其余模块按职责收拢至子包，并由 [模块边界测试](tests/test_module_boundaries.py) 强制校验：

| 目录 | 职责 |
| --- | --- |
| `rsi_lab/core/` | 节点隔离、基线注册表、证据校验、对齐、复用与动态负载 |
| `rsi_lab/hub/` | 协作入口、核心摘要校验、轻量任务认领、提交复验、晋升、机会池与看板 |
| `rsi_lab/lab/` | CLI 参数定义、命令分派、工作区与基线管理、实验执行 |
| `rsi_lab/agent/` | msAgent 分析、Astra 编码交互、有界自修复与 Operator Lab 反馈闭环（`feedback_loop.py`）、历史引用、经验与进度提示 |
| `rsi_lab/delivery/` | Split-Batch 与宿主交付校验 |
| `rsi_lab/pipeline/` | 算子回放编排与 Quick 预筛流水线 |
| `tools/probes/` | 一次性启动、缓存、HBM、进程派生与存储诊断探针 |
| `tools/quick/` | Quick 预筛批次、紧缩图、区域筛选、价值核算与晋升前 Serving Smoke（`serving_smoke.py`） |
| `tools/tp2/` | TP2 分片、打包、导出与原生对照 |
| `tools/matrix/` | Profiling 矩阵、发现报告与 L4 采集脚本 |
| `tools/replay/` | 算子与子图独立回放驱动及 Worker |
| `tools/operator_lab/` | 算子隔离评测实验室 |

动态协作状态（原 `hub/`）已拆分至独立私仓 `ilnnfover/inference-rsi-state`，详见 [独立状态仓指南](docs/state-repo.md)。

## 入口与实现子包

核心入口与实现子包的单向依赖关系如下：

| 入口 / 门面 | 实现子包 | 职责 |
| --- | --- | --- |
| `rsi_lab/hub/__init__.py` | `rsi_lab/hub/` | 协作记录、认领与状态变更 |
| `lab.py` | `rsi_lab/lab/` | 命令分派、工作区选择与实验执行 |
| `tools/pipeline.py` | `rsi_lab/pipeline/` | 编排预筛和复验步骤 |

`rsi_lab/hub/__init__.py` 直接导出子包函数（无 `MethodType` 包装），调用时使用当前 Hub 路径与读写函数。
在 [rsi_lab/hub/](rsi_lab/hub/) 中，`claims.py` 管理任务与轻量认领，`submissions.py` 处理提交、复验、归因与比较，
`promotion.py` 评估证据并执行晋升，`opportunities.py` 负责机会、评审、笔记与看板。

`lab.py` 保留 CLI 和原有 Python 接口，调用时传入当前配置和工作区上下文。
在 [rsi_lab/lab/](rsi_lab/lab/) 中，`commands.py` 分派 Hub 命令，`workspace.py` 管理工作区和基线，
`execution.py` 执行实验并校验证据，`submissions.py` 负责提交、独立复验与归因。

`tools/pipeline.py` 保留 CLI、批次规划、候选交接与复验入口。
在 [rsi_lab/pipeline/](rsi_lab/pipeline/) 中，`operators.py` 负责算子回放与结果核验，
`screening.py` 执行 Quick 预筛、登记批次并复算归档报告。

门面调用对应子包，子包不反向导入门面。跨子包调用按
`pipeline → lab → hub` 单向依赖。底层需要上层选定的路径或参数时，
由调用方显式传入。

顶层模块直接双向循环已清零，并由 [模块边界测试](tests/test_module_boundaries.py) 在 CI 中强制防回潮。

## 状态边界

调用方通过 `hub` 访问协作数据。默认根目录为 `hub/`，显式传入的 `hub_root` 优先。使用 `lab.py local` 时，`lab.local_parent` 在一次调用内切换引擎、节点配置、登记表和 Hub，并在退出时恢复。新模块不要在导入时保存当前 Hub 路径。

看板在查询时加载任务、提交和复验记录。展示层复用 Hub 的证据判断，晋升仍由 Hub 校验。数据共享范围见[协作协议](AGENTS.md)。

## 离线检查

从仓库根目录运行。推荐与 CI 保持一致使用 `pytest -n auto` 和 `ruff check`（也保留标准库 `unittest` 零依赖直跑）：

```bash
# 与 CI 一致的并行全量离线回归 + 静态检查
pytest -n auto tests -q
ruff check rsi_lab tools tests lab.py worker.py

# 零依赖标准库定向或全量运行
python -m unittest discover -s tests -p 'test_multiagent*.py' -v
python -m unittest discover -s tests -v
```

新增测试优先复用 [HubFixture](tests/hub_fixture.py)。需要模型文件、模拟候选或双卡归因样例时，复用 [MultiAgentFixture](tests/multiagent_fixture.py)。新建实验记录和模拟远端仓库时使用测试临时目录。离线测试通过后，实机结论仍需按[验证流程](docs/verification.md)单独取得。
