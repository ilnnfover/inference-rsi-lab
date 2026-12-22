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
`plan_batch` 调用 [coverage.py](rsi_lab/pipeline/coverage.py) 只读复核本机原始采集和算子归档，
把固定场景映射到实际 case，按业务调用次数和双卡基线微秒数计权。自动发现时列出不兼容原因，
同身份归档损坏或显式来源无效时在登记前报错。归档复算只读冻结的选点记录。见[选点回归](tests/test_dev_pipeline_coverage.py)。

门面调用对应子包，子包不反向导入门面。跨子包调用按
`pipeline → lab → hub` 单向依赖。底层需要上层选定的路径或参数时，
由调用方显式传入。

迁移时用[模块边界测试](tests/test_module_boundaries.py)核对顶层模块的直接双向依赖。
每消除一组循环，同步删除测试中的对应登记。

## GDN 双卡提取与回放校验

[采集读取](tools/operator_lab/sources.py) 校验采集原件并提供 `LoadedProfile` 和
`ExtractionResult`。适配器仍从 [adapters/base.py](tools/operator_lab/adapters/base.py)
导出相同的结果类型。以下两个模块均只读本地文件，失败时抛出异常，启动器不会因此创建批次目录。

- [gdn_workloads.py](tools/operator_lab/gdn_workloads.py) 供
  [GDN 适配器](tools/operator_lab/adapters/gdn_decode_preprocess.py) 和回放校验共用。
  输入为对齐后的两卡采集、上下文标识及布局选项。按逻辑步配对 CSV 窗口，记录有效 token 数、
  物理行数、调用次数和中间算子耗时（微秒），返回负载、图键覆盖范围和缺证清单。
  身份冲突时停止提取，无法证明的类保持缺证。见[图键测试](tests/test_operator_lab_gdn_graph.py)。
- [replay_inputs.py](tools/operator_lab/replay_inputs.py) 供构建服务计算计划和负载的联合摘要。
  批次预览、执行及导出审计传入实验目录，返回已读计划和负载。涉及实测 GDN 时重读原件，
  从同一提取入口复算证据和覆盖范围。摘要或复算结果冲突时拒绝继续，保留原目录。
  见[批次测试](tests/test_operator_lab_batches.py)和[模块边界测试](tests/test_module_boundaries.py)。

图元数据绑定 [step_worker.py](step_worker.py) 的文件摘要。修改采集脚本后必须重新核验
已有原件的适用性。仅凭行为相似不能复用旧的执行身份。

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

## Operator Lab 有界补测

[`probe`](docs/operator_lab/probes.md) 通过 `analysis.read_probe_evidence` 只读复算双卡发现集和可选留出，由 `tools/operator_lab/probe_planner.py` 根据 GDN 物理行数、生产调用次数与单次基线微秒数生成独立探索点。`tools/operator_lab/probes.py` 校验轮数、点数和卡分钟，默认只预览。显式执行通过 `service.run_experiment` 和 `runner` 在 `probes/round-NNNN` 发布子批次和独立选择，失败保留 `attempts`，恢复按原件复算成本。父实验导出复查补测反例。覆盖见 [CLI 离线测试](tests/test_operator_lab_probes.py)。

`tools/operator_lab/probe_records.py` 由补测、执行器和导出审计共用。执行器锁卡前登记批次摘要，恢复和导出时只读核实索引、失败清单和双卡成本。缺证时保留原件并拒绝执行或导出，见上述 CLI 测试。
