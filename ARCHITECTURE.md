# 功能树与代码导航

[报告规范](docs/reporting.md) · [门控实验复盘](docs/experiment-guide.md) · [内部审查与原文定位](rsi_lab/lab/learning.py)

学习路线从[服务收益与边界](docs/baselines/lessons.md)开始，再看[初测与整步推导](docs/autonomous.md#如何读一轮实验)，最后对照[选题回放](docs/selection-replay.md)和[报告生成代码](rsi_lab/lab/report.py)。

按任务查入口，完整操作见 [README](README.md)。**日常使用看 1–6，实验能力看 7，旧版恢复看 8。** 「主线」表示本版本包含的实现，预算、打包、近邻检索及形状和日志校验见 [PR #247](https://github.com/ilnnfover/inference-rsi-lab/pull/247)（目标分支 `main`），「人工」和「外部验收」表示还需另行操作。

```text
inference-rsi-lab
├─ 1 环境与组合     工作区 · R11 校验 · 设备锁 · 回退
├─ 2 研发前检查     官方查重 · 相似实验 · 工具提示
├─ 3 热点与预筛     固定请求 · 证据复用 · 预算规划 · 双卡对照 · 回退
├─ 4 算子实验       输入与状态 · 计划与计时 · 分派与审计 · MOD 示例
├─ 5 诊断与验收     流水线 · 调度 · 启动 · 服务指标 · 输出分歧
├─ 6 研究交接       只读复核 · 原包重装核验 · RSI Ops 交接与版本追溯
├─ 7 实验分支       规划 · 经验 · 计数器 · 搜索 · 策略评测 · 负载 · 打包
└─ 8 历史与兼容     旧采集分析 · 算子回放 · 基线归档
```

下表的 `lab` 代表 `python lab.py`，`op` 代表 `python -m tools.operator_lab`。入口列给出子命令或示例，参数见对应的 `--help`。点击测试名可查看验证逻辑，运行单项可用 `pytest -q tests/test_r11.py`。离线用例验证工具行为，设备性能和服务质量需另看实测。

## 1 环境与组合

| 功能与状态 | 使用入口 | 代码入口 | 验证方式 |
|---|---|---|---|
| 主线 · 选择、继承和恢复对照 | `lab workspace select r11-off`、`lab workspace show` | [命令分派](lab.py) | [选择与回退](tests/test_r11.py)检查失效组合停止，恢复时显式选择原工作区 |
| 主线 · 官方 R11 与独立 MOD 校验 | [准备同包开关两组](docs/profiling.md)，启动计划用 `python -m rsi_lab.lab.r11_serve` | [启动](rsi_lab/lab/r11_serve.py)、[身份校验](rsi_lab/core/r11.py) | [工作区用例](tests/test_r11.py)检查模型、设备顺序、已验证插件及安装内容漂移 |
| 主线 · 设备互斥 | `lab locks` 查看，真实采集时加锁 | [设备锁](rsi_lab/core/node.py)、[采集](rsi_lab/lab/r11_run.py) | [锁冲突用例](tests/test_r11.py)检查部分加锁失败后释放 |

工作区、实验、设备锁和本机配置分别保存在 `workspaces/`、`runs/`、`.locks/` 和 `node.local.json`。多个副本共用设备时应共用锁目录。

## 2 研发前检查

| 功能与状态 | 使用入口 | 代码入口 | 验证方式 |
|---|---|---|---|
| 主线 · 官方清单、注册表、开放 PR、RSI Ops 与本机组合查重 | `lab r11 inspect gdn --refresh`，后续可用缓存或指定 `--target` | [查重](rsi_lab/lab/r11_inspect.py) | [查重用例](tests/test_r11_inspect.py)单列外部候选、官方收录、登记、开发中和本机选择，实际命中看第 3 节 |
| 主线 · 关键词检索与人工复盘 | `lab history gate`、[12 项优化经验](docs/baselines/lessons.md) | [摘要检索](rsi_lab/runs.py) | [检索用例](tests/test_r11.py)检查跳过链接和原始轨迹。复用前重放原目录，不凭搜索结果启用 |
| 主线 · 相似双卡实验和工具提示 | `lab r11 inspect gate --rows 24`，GMM 也查 MoE 登记 | [查询](rsi_lab/lab/r11_inspect.py)、[摘要遍历](rsi_lab/runs.py) | [检索测试](tests/test_r11_inspect.py)检查同行数、同分支、两卡配对，提示只用于安排复验 |

## 3 热点与双卡增量预筛

[独立写作与审稿](rsi_lab/lab/articles.py) 在设备循环退出后使用受限材料生成草稿与成稿。[只补写入口](docs/autonomous.md#只补写不再做实验)复用相同流程，跳过设备与选题。

[限时多轮实验](docs/autonomous.md) 由 `lab.py optimize` 复用下方预算规划及同窗口初测记录，支持[跨流事件配对、关键路径与硬件上限估算](rsi_lab/core/opportunity.py)、[独立提案与研发前审查](rsi_lab/lab/selection.py)和中断恢复。[历史回放](tools/probes/selection_replay.py)按冻结选择评分。[验证与局限](docs/selection-replay.md) · [回归测试](tests/test_opportunity.py)。[执行入口](rsi_lab/lab/optimize.py) · [验收测试](tests/test_optimize.py)

| 功能与状态 | 使用入口 | 代码入口 | 验证方式 |
|---|---|---|---|
| 主线 · 固定请求采集和逐卡热点 | `lab r11 profile runs/control`，场景可选 `short`、`4k`、`16k`、`decode` | [请求窗口](rsi_lab/core/r11_window.py)、[轨迹](rsi_lab/core/r11_trace.py) | [场景用例](tests/test_r11.py)核对长度、两卡记录和窗口一致性 |
| 主线 · 只读复算与缺失补采 | `profile` 和 `screen` 默认重放，添加 `--execute` 才可补采 | [窗口管理](rsi_lab/lab/r11_run.py) | [复用与失败用例](tests/test_r11.py)拒绝混用场景、身份变化与残缺目录，保留现场 |
| 主线 · 单候选开关对照 | `lab r11 screen runs/control --candidate r11-on --candidate-run runs/trial --summary` | [两组配对](rsi_lab/core/r11_trace.py) | [预筛用例](tests/test_r11.py)核对同包单开关、输出文本摘要和调度变化 |
| 主线 · 单内核或同流连续融合归因 | 按[预筛规则](docs/profiling.md)提供 `screen.json`，查看逐卡命中和同形状回退耗时 | [事件匹配](rsi_lab/core/r11_screen.py) | [融合链用例](tests/test_r11_screen.py)核对顺序、形状和相邻关系，缺少对照的回退单列 |
| 主线 · 原生完整输入校验 | `screen.json` 可设 `native_input_shape` | [预筛匹配](rsi_lab/core/r11_screen.py) | [形状测试](tests/test_r11_native_shape.py)排除同锚点、不同广播宽度或行数的调用 |
| 主线 · 预算规划 | `lab r11 plan runs/control --card-minutes 90 --reserve 80 --probe 5`，见[参数](docs/profiling.md) | [只读规划](rsi_lab/core/r11_plan.py) | [预算测试](tests/test_r11_plan.py)检查优先级、停测、预留和证据身份，不自动占卡 |

覆盖率只计算能归因的事件。出现原生调用仍需查明触发条件。双卡累计耗时不可相加推算用户收益，固定请求也不能证明动态服务达标。

## 4 算子实验与 MOD 示例

[Operator Lab](docs/operator_lab/README.md) 的通用计划需要对齐后的算子输入。R11 Profiling 窗口摘要不含可直接回放的张量。

| 功能与状态 | 使用入口 | 代码入口 | 验证方式 |
|---|---|---|---|
| 主线 · CPU 演示 | `op demo --out runs/demo` | [命令入口](tools/operator_lab/__main__.py) | [端到端样例](tests/test_operator_lab_dispatch.py)复算 8 个样例的分派、冲突和回退 |
| 主线 · R11 GDN 真实输入与状态 | [独立探针](examples/r11_inputs/README.md)，`op r11-gdn capture` 和 `op r11-gdn replay` | [采集](tools/operator_lab/r11_gdn.py)、[回放](tools/operator_lab/r11_worker.py) | [输入用例](tests/test_r11_inputs.py)检查采集批次和来源绑定，实际回放另核对局部输出与递归状态写回 |
| 主线 · 冻结计划、发现和留出批次 | `op build`、`op run`，执行前先预览 | [计划](tools/operator_lab/planner.py)、[批次](tools/operator_lab/batches.py) | [批次用例](tests/test_operator_lab_batches.py)拒绝计划、输入或宿主漂移，检查中断恢复 |
| 主线 · GDN 试验比较与分派选择 | `op compare`、`op fit`、`op explain` | [比较与拟合](tools/operator_lab/analysis.py)、[分派](tools/operator_lab/dispatch/selector.py) | [GDN](tests/test_operator_lab_gdn.py)、[分派](tests/test_operator_lab_dispatch.py)检查步幅、噪声、图冲突和留出退化 |
| 主线 · 复算与导出白名单 | `op audit`、`op render` | [审计](tools/operator_lab/dispatch/audit.py)、[导出](tools/operator_lab/dispatch/render.py) | [导出用例](tests/test_operator_lab_dispatch.py)验证篡改和未覆盖条件，导出不会启用插件 |
| 主线示例 · 共享专家门控和 GDN 四行预处理 | [门控](examples/r11_gate/README.md)、[GDN](examples/r11_gdn/README.md) | [门控对拍](examples/r11_gate/component.py)、[GDN 检查](examples/r11_gdn/check.py) | 按示例测输出、分支与回退开销，再用第 3 节确认真实命中。另见 [GDN 用例](tests/test_r11_gdn.py) |

旧算子回放环境按需使用 [setup-engine.sh](setup-engine.sh) 准备固定源码。R11 启动不依赖该脚本。

## 5 诊断与服务验收

| 功能与状态 | 使用入口 | 代码入口 | 验证方式 |
|---|---|---|---|
| 主线工具 · [双卡流水线与离线调度诊断](docs/r11-diagnosis.md) | `python -m tools.probes.r11_pipes runs/control GroupedMatmul SwiGlu`，可选 CANNBot 核对 | [流水线](tools/probes/r11_pipes.py) | [计数与失败用例](tests/test_r11_pipes.py)检查摘要、缺卡、缺计数和部分解析 |
| 主线工具 · 调度、启动与缓存诊断 | `python -m tools.probes.schedule_report`，旧实验目录用 `startup.report` | [调度](tools/probes/schedule_report.py)、[启动](tools/probes/startup.py)、[缓存](tools/probes/cache_audit.py) | [调度](tests/test_schedule_report.py)、[启动](tests/test_startup.py)、[离线样例](tests/test_offline_probes.py)检查输入格式与阶段拆分 |
| 主线 · R11 启动与缓存日志 | `python -m tools.probes.cache_audit control.log`，见[统计口径](docs/verification.md) | [共享计时解析](tools/probes/startup.py)、[缓存事件](tools/probes/cache_audit.py) | [日志测试](tests/test_startup.py)分别核对引擎编译汇总、单次最大值、缺失字段 |
| 主线工具 · 只读复核旧 C8 服务摘要 | `python -m tools.probes.service_review 目录` | [指标复核](rsi_lab/core/service_review.py) | [服务用例](tests/test_service_review.py)用已有计划和报告复算，不发请求 |
| 人工 · 输出分歧排查 | [排查步骤](.agents/skills/ascend-inference-loop/references/token-mismatch.md) | [固定窗口](rsi_lab/core/r11_window.py)只提供部分证据 | 暂停性能判定，重复关闭组，核对输入、调度及首个分歧 token。只有文本摘要时需补证 |
| 外部验收 · 生产质量与性能 | [验收要求](docs/quality-gates.md)、[测量方法](docs/verification.md) | 主线无统一生产验收命令 | 独立服务环境检查质量、长窗口混批、吞吐、TTFT、TPOT、尾延迟、资源和回退 |

## 6 研究交接与外部发布

实验室负责查重、原型、实测和交接。已交付实现以私有仓库 [vllm-hust-rsi-ops](https://github.com/vLLM-HUST/vllm-hust-rsi-ops) 为准。实验室不镜像其源码，也不自动提交、发布、登记 Engine 或更改工作区。

| 功能与状态 | 使用入口 | 代码入口 | 验证方式 |
|---|---|---|---|
| 主线 · 交付版本追溯 | `lab delivery handoff r11-on`、`lab delivery pack --help` | [版本匹配](rsi_lab/delivery/ops.py)、[离线索引](registry/rsi-ops.json) | [匹配测试](tests/test_r11_inspect.py)按扩展 ID、版本、Wheel 哈希区分实测原包、发布包与未知构建 |
| 外部 · MOD 维护与发布 | [候选版与安装包](https://github.com/vLLM-HUST/vllm-hust-rsi-ops/releases/tag/v0.2.0-rc.1) | [MoE 与 GDN 实现](https://github.com/vLLM-HUST/vllm-hust-rsi-ops/tree/c4202002c2312c8913a3f945a82641113ccf3c0c/mods) | 外部仓库运行 `bash scripts/check.sh` 检查包，`python scripts/summary.py` 复算[实测报告](https://github.com/vLLM-HUST/vllm-hust-rsi-ops/tree/c4202002c2312c8913a3f945a82641113ccf3c0c/reports)。[历史复现步骤](docs/delivery.md) |
| 主线 · 只读复核与生成交接记录 | `lab delivery status r11-on`、`lab delivery handoff r11-on`，按[交接指南](docs/delivery.md)附上 `--screen` 对照 | [R11 交接](rsi_lab/delivery/r11.py) | [交接用例](tests/test_r11.py)核对两组身份、证据和研究状态。交接不会发布或启用 |
| 主线 · 离线打包与恢复核验 | `lab delivery pack --help`，见[组件证据与重装](docs/delivery.md) | [原包核验](rsi_lab/delivery/bundle.py)、[GDN 输入](rsi_lab/core/r11_inputs.py) | [打包测试](tests/test_delivery_bundle.py)拒绝错包、缺卡、分支不符或重装身份漂移。仅生成研究包 |
| 人工 · 保留原件、恢复组合 | 保留 Wheel、工作区、运行目录和对应轨迹，重新选择原对照 | [工作区检查](rsi_lab/core/r11.py) | `lab workspace show` 后只读重放原窗口，打包不改变已选组合 |

## 7 八个实验方向及接入情况

**主线已接入 Hyperloom 的预算规划、EvoInfer 的打包核验，并借鉴 InferRSI 的近邻检索。其余能力保留在实验分支。** 表里写的是各分支实际提供的能力。分支名为 `research/短名`，路径、命令和测试均相对该分支根目录。每项报告在 `docs/research/短名.md`。无需切换当前工作区即可查看，例如 `git show research/hyperloom:docs/research/hyperloom.md`。实验分支只保存在原实验机器上。其他克隆可直接使用第 1–6 节的功能，无需这些分支。

| 分支短名和核对版本 | 功能、状态与使用入口 | 代码入口 | 验证方式与限制 |
|---|---|---|---|
| `hyperloom` · `72ec139` | 主线已接入 · `lab r11 plan` 从已采窗口按卡时预算推荐测点 | `rsi_lab/core/r11_plan.py` | 主线 `tests/test_r11_plan.py`，分支另有 `tests/test_gate_budget.py`。固定名额比较覆盖和收益，只给建议 |
| `inferrsi` · `55b2a43` | 部分借鉴 · `python -m tools.history_trial test --read docs/research/inferrsi/test.jsonl` 评估历史经验 | `tools/history_trial/screen.py` | `tests/test_history_trial.py`。留出题换序，对比有无历史和简单规则。主线近邻查询见第 2 节，完整评测留在分支 |
| `forge` · `b40c885` | P1 实验 · `op transfer` 按布局和操作找跨算子反例 | `tools/operator_lab/transfer.py` | `tests/test_transfer.py`。排除目标算子后统计退化发现率，不能据此移植分派阈值 |
| `cannbot` · `a06a24b` | P0 实验 · `python -m tools.probes.cannbot` 提取目标调用，配合外部官方工具 | `tools/probes/cannbot.py` | `tests/test_cannbot.py`。交叉核对逐卡调用、形状和硬件计数器缺失情况 |
| `cake2` · `264a252` | P1 实验 · `python -m tools.operator_lab.gate_search` 只搜索共享专家门控分块 | `tools/operator_lab/gate_search.py`、`examples/r11_gate_tiles/` | `tests/test_gate_search.py`、`tests/test_gate_tiles.py`。独立卡复核、逐位对拍和回退计时。插件默认关闭，不能与旧门控同时启用 |
| `arena` · `0a31321` | P1 实验 · `python -m tools.probes.arena` 比较 Agent 和固定策略 | `tools/probes/arena.py` | `tests/test_arena.py`、`tests/test_arena_replay.py`。同题同预算，封存选择后按实测计分，不能给模型作总体排名 |
| `redrsi` · `e0e13d2` | P1 实验 · `python -m tools.probes.burst` 按真实到达间隔与长度发送合成 token | `tools/probes/burst.py`、`tools/probes/burst_review.py` | `tests/test_burst.py`、`tests/test_burst_review.py`。核对请求完成与延迟。长请求输出分歧待归因，不能用于正式验收 |
| `evoinfer` · `8d191f0` | 主线已接入 · `lab delivery pack` 保留受测 Wheel 和交接记录 | `rsi_lab/delivery/bundle.py` | `tests/test_delivery_bundle.py`。空目录离线重装，比对摘要与开关两组启动身份，仍需匹配宿主 |

## 8 历史兼容与归档

| 功能与状态 | 使用入口 | 代码入口 | 验证方式 |
|---|---|---|---|
| 兼容 · 旧采集的工况、步级热点与可选 msAgent 分析 | [工况说明](docs/experiment-scope.md)，读取有对齐记录的旧数据 | [工况](rsi_lab/core/experiment_scope.py)、[步级分析](rsi_lab/core/step_hotspots.py)、[分析器](rsi_lab/agent/analyst.py) | [工况](tests/test_experiment_scope.py)、[热点](tests/test_step_hotspots.py)、[msAgent](tests/test_msagent.py)。R11 预筛不依赖它 |
| 兼容 · 旧算子、子图、图档与 TP2 工具 | [Operator Lab 复核说明](docs/operator_lab/README.md)，按原格式读取 | [回放](tools/replay/)、[图档](tools/quick/)、[TP2](tools/tp2/) | [兼容测试](tests/test_operator_lab_compat.py)、[图档](tests/test_quick_graphs.py)、[分片](tests/test_tp2_pipeline.py)核对旧格式与对照 |
| 已归档 · 旧开发版矩阵、补丁与基线晋升 | [历史基线索引及恢复步骤](docs/baselines/README.md) | 使用归档中的对应版本，当前 CLI 已移除 | 按索引核对引擎提交与开关摘要，在独立副本复核。旧结果不能直接授予 R11 启用资格 |
