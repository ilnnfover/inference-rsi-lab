# 实验室代码导航

[使用指南](README.md)按实验步骤组织。修改工具时，从对应的模块和离线测试开始。

| 变更内容 | 代码入口 | 回归测试 |
| --- | --- | --- |
| 新增参数、帮助文本或互斥选项 | [rsi_lab/lab/cli.py](rsi_lab/lab/cli.py) 定义参数，[lab.py](lab.py) 分派命令、选择工作区并运行实验 | [命令解析和分派](tests/test_lab_cli.py) |
| 修改任务协作、认领或交接 | [rsi_lab/hub/__init__.py](rsi_lab/hub/__init__.py) 管理状态变更和 Git 同步，[rsi_lab/core/node.py](rsi_lab/core/node.py) 管理本机工作区和锁 | [跨机认领及租约](tests/test_multiagent_claims.py)、[工作区隔离](tests/test_multiagent_workspaces.py)、[独立状态仓](tests/test_state_repo.py) |
| 检查提交、负载和证据 | [rsi_lab/hub/records.py](rsi_lab/hub/records.py) 定义记录格式和一致性检查，[rsi_lab/core/evidence.py](rsi_lab/core/evidence.py) 处理逐臂结果 | [提交、复验和晋升](tests/test_multiagent.py) |
| 调整看板或统计 | [rsi_lab/hub/views.py](rsi_lab/hub/views.py) 生成任务看板和后续建议，[rsi_lab/hub/capabilities.py](rsi_lab/hub/capabilities.py) 按身份汇总贡献 | [查询隔离](tests/test_hub_views.py)、[能力统计](tests/test_capabilities_and_discovery.py) |
| 调整基线选择和交付 | [lab.py](lab.py) 切换本机父版本，[rsi_lab/delivery/delivery.py](rsi_lab/delivery/delivery.py) 和 [rsi_lab/delivery/split_batch.py](rsi_lab/delivery/split_batch.py) 处理交付 | [私有基线](tests/test_multiagent_baselines.py)、[宿主交付](tests/test_multiagent_delivery.py) |

## 目录与子包结构

仓库根目录只保留两个入口脚本（`lab.py`、`worker.py`）；`tools/` 顶层只保留两个 CLI 入口（`tools/pipeline.py`、`tools/check_msagent.py`）。其余模块按职责收拢至子包，并由 [模块边界测试](tests/test_module_boundaries.py) 强制校验：

| 目录 | 职责 |
| --- | --- |
| `rsi_lab/core/` | 节点隔离、基线注册表、证据校验、对齐、复用与动态负载 |
| `rsi_lab/hub/` | 协作门面、记录校验、认领租约、提交复验、晋升、机会池、看板与能力统计 |
| `rsi_lab/lab/` | CLI 参数定义、命令分派、工作区与基线管理、实验执行 |
| `rsi_lab/agent/` | msAgent 分析、Astra 编码交互、历史引用、经验与进度提示 |
| `rsi_lab/delivery/` | Split-Batch 与宿主交付校验 |
| `rsi_lab/pipeline/` | 算子回放编排与 Quick 预筛流水线 |
| `tools/probes/` | 一次性启动、缓存、HBM、进程派生与存储诊断探针 |
| `tools/quick/` | Quick 预筛批次、紧缩图、区域筛选与价值核算 |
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

`hub.py` 保留公开接口和共享查询，调用时使用当前 Hub 路径与读写函数。
在 [rsi_lab/hub/](rsi_lab/hub/) 中，`claims.py` 管理任务、认领和租约，`submissions.py` 处理提交、复验、归因与比较，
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

迁移时用[模块边界测试](tests/test_module_boundaries.py)核对顶层模块的直接双向依赖。
每消除一组循环，同步删除测试中的对应登记。

## 状态边界

调用方通过 `hub` 访问协作数据。默认根目录为 `hub/`，显式传入的 `hub_root` 优先。使用 `lab.py local` 时，`lab.local_parent` 在一次调用内切换引擎、节点配置、登记表和 Hub，并在退出时恢复。新模块不要在导入时保存当前 Hub 路径。

看板与能力统计各自在查询时加载任务、提交和复验记录。一次报告内使用同一组复验记录，下一次查询重新读取。展示层复用 Hub 的证据判断，晋升仍由 Hub 校验。数据共享范围见[协作协议](AGENTS.md)。

## 离线检查

从仓库根目录运行。第一条覆盖拆分后的全部多 Agent 场景，第二条覆盖全部离线用例。

```bash
python -m unittest discover -s tests -p 'test_multiagent*.py' -v
python -m unittest discover -s tests -v
```

新增测试优先复用 [HubFixture](tests/hub_fixture.py)。需要模型文件、模拟候选或双卡归因样例时，复用 [MultiAgentFixture](tests/multiagent_fixture.py)。新建实验记录和模拟远端仓库时使用测试临时目录。离线测试通过后，实机结论仍需按[验证流程](docs/verification.md)单独取得。
