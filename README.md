# Qwen3.5 推理优化实验室

一个编号跟踪一个阶段、一个负载和一个可证伪假设。msprof-mcp 提取数据，msAgent 解释证据，Coding Agent 查重、写代码和测试，实验脚本判定候选，人工复核后把可迁移经验写入 [Skill](.agents/skills/ascend-inference-loop/SKILL.md)。正式服务验收边界见 [质量门禁 §7](docs/quality-gates.md#7-正式服务验收边界)。

## 按任务查找

| 当前任务 | 操作指南 |
| --- | --- |
| 了解每次基线为何晋级、有哪些风险、如何回退 | [晋级报告总览](docs/baselines/README.md)、[新报告模板](docs/baselines/TEMPLATE.md) |
| 检查 msAgent、采集 Prefill 或 Decode、比较多个场景 | [双卡采集与分析](docs/profiling.md) |
| 判断已有 12 项优化在哪些场景值得启用、何时回退 | [范围探索](docs/optimization-exploration.md)、[原始守卫](docs/optimization-scope.md)、[服务窗口](docs/optimization-windows.md) |
| 回放算子、筛选补丁、核算启动成本 | [Quick 预筛](docs/quick-screening.md) |
| 独立复验、排查中断、逐卡归因、记录经验 | [验证与复盘](docs/verification.md) |
| 认领任务、跨服务器交接、使用本机基线 | [多机协作](docs/collaboration.md)、[独立状态仓](docs/state-repo.md) |
| 导出候选、检查研发证据、核对宿主交付状态 | [Split-Batch 与宿主交付](docs/delivery.md) |
| 对照权重加载、编译缓存和 TP2 分片 | [启动诊断](docs/startup.md) |

## 离线回放

在仓库根目录使用 Python 3.12。离线回放和单元测试只需标准库，每次回放选一个新编号。

```bash
python lab.py demo first-replay --csv
cat runs/first-replay/result.json
python -m unittest discover -s tests -v
```

[样例](examples/prefill/) 使用真实双卡汇总 CSV 和合成 A/B 请求。预期第二轮首个请求出现分歧，得到 **reject_tokens，1/6**。demo 不调用模型、不测性能、不写入 Skill。

新增 Hub 离线测试时，复用 [HubFixture、init_git_repo 和 write_arm](tests/hub_fixture.py) 创建隔离环境和模拟测量数据。各场景的 Agent 身份、模型文件和采集样例留在对应测试中。见[代码导航和分组测试](ARCHITECTURE.md)及[维护记录](docs/tech-debt-tracker.md)。

## 1. 核对研发基线与已有实现

```bash
bash setup-engine.sh
python lab.py doctor
python lab.py inventory
```

[基线清单](registry/baseline.json) 固定当前 `based/split-batch-baseline` 开发提交、宿主 vLLM 提交与 Triton Ascend 版本（实际锁定值以 `registry/baseline.json` 和 `python lab.py doctor` 输出为准，分支后续前移不会改变既有实验）。B0 与 B1 使用同一候选构建。

- [setup-engine.sh](setup-engine.sh) 准备独立的 engine/，复用 va-partial 的原生扩展和版本文件。已安装包可能仍显示旧提交。doctor 检查源码 HEAD、登记标识、依赖和扩展哈希。运行时兼容性仍需双卡验证，编译型改动须匹配重建。可用 ASCEND_QWEN_SOURCE 指向另一份同提交源码。
- [upstream.json](registry/upstream.json) 登记上游开关、内部条件分派和诊断路径。以当前分支的 `python lab.py inventory` 输出为准。初始 enabled 为空，可选优化均关闭。[选定本机研发父版本](docs/profiling.md#选择本机研发父版本)后，常规采集和预筛继承其开关。清单区分源码存在、配置启用、运行命中和性能验证。后两项为空表示尚无验证证据。
- 动态晋升与淘汰台账（`local.json`、`rejected.json`）在独立状态仓模式下保存在状态仓 `hub/registry/`（详见 [独立状态仓指南](docs/state-repo.md)），未启用独立状态仓时回退代码仓 [local.json](registry/local.json) 与 [rejected.json](registry/rejected.json)。查重覆盖开关、方法和文件，语义重复仍需复查调用链。修改清单需另开实验编号。

## 2. 采集与解释双卡数据

### msAgent 依赖检查

在运行 Lab 的终端执行 `python tools/check_msagent.py` 检查本地配置。[依赖准备和连接检查](docs/profiling.md#msagent-依赖检查)列出了各项检查的运行条件。

已有 TP2 数据可[离线分析](docs/profiling.md)。实机实验先按[协作协议](AGENTS.md)同步状态，选用独立工作区和空闲设备，再按[新实验](docs/profiling.md#新实验)采集。相同工况下可先检查[本机采集能否复用](docs/profiling.md#复用本机已有的双卡采集)。下文的 `d01` 指该步骤生成的实验编号。

## 3. 先查重，再实施

根据 [协作协议](AGENTS.md) 复核 diagnosis.json。先填写 change.json 的 flag、action、review，在**修改代码之前**运行以下命令。

```bash
python lab.py check d01
```

- reuse 复用已有开关，要求阶段、方法和路径匹配，保留空补丁。例如 Decode 的 `vllm_ascend/ops/gdn.py`、`pack-norm-gates` 可直接复用 `VLLM_HUST_GDN_DECODE_PREPROCESS`。
- extend 增强已有路径，说明差异和回退条件。new 新增候选，禁止重复既有开关或同路径同方法。两者均需实际补丁并在 `vllm_ascend/envs.py` 中注册独立的默认关闭 `VLLM_HUST_*` 大写环境变量（仅 `"1"` 开启）。新增文件用 `git -C engine add -N 文件路径` 纳入 diff。
- check 冻结 review.json 和诊断摘要。随后完成实现、数值和边界测试，补写 change、test 及 numerical_passed。保留未提交补丁。只有 numerical_passed 为 true 才进入计时。这是研发者对独立数值测试的确认，命令、容差与结果应可复核。

### 给 Astra 的选题和编码提示注入经验

在[提示预览与复盘](docs/verification.md#给-astra-的选题和编码提示注入经验)中核对历史来源和采取的动作。编码前可[估算收益](docs/verification.md#编码前先估算收益)，实测后再核对误差。

## 4. 无插桩验证

默认先做 Quick，达到任务条件后直接交接给独立验证者。新任务只在确需额外开发对照时要求开发 ABBA。
已有宿主实现先用 `python lab.py evidence lookup gdn-decode-preprocess --case D4` [核对历史证据](docs/verification.md#先查宿主证据)。
默认两组 ABBA，新增或增强补丁复验 10 次，空补丁开关 8 次，匹配历史归档时无需新增计时。
从首次采集、Quick 到正向复验和两次 L4，未复用历史时分别共 15 或 13 次启动。
[已晋升的单开关](docs/collaboration.md#直接复用单开关独立复验)可从原件直接建研发基线。服务实验、重试和额外组另计。

### 从初筛到独立复验

查看[预筛交接与可选开发验证](docs/verification.md#从研发补丁到独立复验)选择提交路径。独立复验按[正式参数](docs/collaboration.md#从初筛到独立复验)重新测量，再做[逐卡归因](docs/verification.md#归因与复盘)。进程内诊断结果不能替代正式服务验收。

## 5. 多服务器、多 Agent、多 NPU 并行协作

新节点先做[本机配置与设备隔离](docs/collaboration.md#本机初始化与多-npu-隔离)。实验间可查看[历史决策](docs/verification.md#可选的历史决策和研发改进)。

### 在下一台服务器继续研发

按[跨机交接步骤](docs/collaboration.md#在下一台服务器继续研发)共享已验证的版本清单。原始测量留在实测机器。私有父版本使用[本机连续优化流程](docs/collaboration.md#在本机基线上连续优化)。

### 将已晋升的优化交给宿主与 Split-Batch

按[交付指南](docs/delivery.md#将已晋升的优化交给宿主与-split-batch)分别准备宿主补丁和证据预览。两项发布均需单独授权。
