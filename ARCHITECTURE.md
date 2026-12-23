# 实验室代码导航

[使用指南](README.md)按实验步骤组织。修改工具时，从对应的模块和离线测试开始。

| 变更内容 | 代码入口 | 回归测试 |
| --- | --- | --- |
| 新增参数、帮助文本或互斥选项 | [lab_cli.py](lab_cli.py) 定义参数，[lab.py](lab.py) 分派命令、选择工作区并运行实验 | [命令解析和分派](tests/test_lab_cli.py) |
| 修改任务协作、认领或交接 | [hub.py](hub.py) 管理状态变更和 Git 同步，[node.py](node.py) 管理本机工作区和锁 | [跨机认领及租约](tests/test_multiagent_claims.py)、[工作区隔离](tests/test_multiagent_workspaces.py) |
| 检查提交、负载和证据 | [hub_records.py](hub_records.py) 定义记录格式和一致性检查，[evidence.py](evidence.py) 处理逐臂结果 | [提交、复验和晋升](tests/test_multiagent.py) |
| 调整看板或统计 | [hub_views.py](hub_views.py) 生成任务看板和后续建议，[hub_capabilities.py](hub_capabilities.py) 按身份汇总贡献 | [查询隔离](tests/test_hub_views.py)、[能力统计](tests/test_capabilities_and_discovery.py) |
| 调整基线选择和交付 | [lab.py](lab.py) 切换本机父版本，[delivery.py](delivery.py) 和 [split_batch.py](split_batch.py) 处理交付 | [私有基线](tests/test_multiagent_baselines.py)、[宿主交付](tests/test_multiagent_delivery.py) |

## 入口与实现子包

三个入口的实现按职责放入 `rsi_lab/`，原路径保留为兼容门面，继续支持已有的命令行调用和公开导入。

| 兼容门面 | 实现子包 | 职责 |
| --- | --- | --- |
| `hub.py` | `rsi_lab/hub/` | 协作记录、认领与状态变更 |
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

## 本机统一研发版本

[本机审批与恢复](docs/local-baseline.md)由 `lab.py baseline` 调用
[`baseline_checks.py`](rsi_lab/lab/baseline_checks.py) 只读复核候选、逐卡原件、图和边界，
并调用 [`baseline_guard.py`](rsi_lab/lab/baseline_guard.py) 对原复验源码、图模式和输入布局做静态核验。
已被拒绝的单项通过 [历史证据复核](rsi_lab/lab/baseline_evidence.py) 读取绑定的逐卡回执或派发索引，
报告计数和缺口，不能据此生成审批摘要。见[范围与回退反例](tests/test_baseline_scope.py)。
独立的 [TP2 开发探针](tools/baseline_probe/collect.py) 复用 #152 图采集器。
[`baseline coverage`](rsi_lab/lab/baseline_range.py) 只读复算两臂原件，
按[物理图和调度阶段](rsi_lab/lab/baseline_coverage.py)报告覆盖缺口。此数据不进入晋升或审批。
[`baseline.py`](rsi_lab/lab/baseline.py) 计算审批摘要、复核继承证据并管理唯一的工作区指针。
获批后可调用 [`baseline_capture.py`](rsi_lab/lab/baseline_capture.py) 在新工作区预约一次启动、
记录占卡成本并返回已校验采集摘要。采集失败保留旧指针、预约和现场，不重复启动。
这些模块通过 `lab.py` 传入的运行上下文使用当前 Hub 和工作区检查，保留私有父版本切换与恢复时的隔离。
输入为提交、目标工作区和可选的后续采集预算（启动次数与双卡卡分钟），输出为本机 JSON。
仅匹配批准后才在隔离环境登记、建版和切换。切换前失败保留原指针，
诊断中断可从已校验采集继续。见[本机 CLI 回归](tests/test_local_baseline.py)。
