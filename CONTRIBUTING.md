# 参与 inference-rsi-lab 开发

人和 Agent 使用相同的代码规范和证据要求。准备改动时，先找到谁负责判断结果、谁可以改变状态，以及可以复现旧行为的最小用例。

[代码规范](CODING_STANDARDS.md) · [模块导航](ARCHITECTURE.md) · [质量门禁](docs/quality-gates.md) · [自改进验收](docs/rsi-validation.md) · [PR 模板](.github/PULL_REQUEST_TEMPLATE.md)

## 1 选择变更路径

| 这次改变了什么 | 开始前先读 | 提交时交付 |
| --- | --- | --- |
| 纯说明、导航、拼写 | 对应模块和命令帮助 | 链接、字段、示例和命令的核对结果 |
| Python、脚本、接口、重构 | [代码规范](CODING_STANDARDS.md)和[模块导航](ARCHITECTURE.md) | 行为契约、变更范围、回归测试、兼容与恢复方式 |
| Agent 的信息、工具、提示、排序、预算或判定 | [自改进验收](docs/rsi-validation.md) | 冻结计划、旧版与候选对照、独立复核和明确结论 |
| 引擎候选 | [协作协议](AGENTS.md)、[预筛](docs/quick-screening.md)和[验证流程](docs/verification.md) | 查重结果、适用范围、候选补丁、命中与回退测试、对应阶段的证据 |
| 共享认领、交接、复验、晋升或基线 | [多机协作](docs/collaboration.md)和[共享状态检查](docs/quality-gates.md#5-共享状态检查) | 一次合法转换、完整关联文件、执行身份、失败恢复记录 |

同一改动影响多项时，验证要求取并集，风险取最高级。**Agent 修改优化系统自身，必须在合并前通过适用测试，并用可复查的对照证明明确改进。** 证据不足、收益不明确或回退未解决时保持草稿。审批不能代替验证。

## 2 从问题到提交

1. **描述可复现的问题。** 指明输入、旧行为、期望结果和会推翻改进假设的观察。缺陷用最小失败用例复现，保留一个应继续通过的合法对照。重构先列出必须保持的输出、错误与副作用。
2. **找到已有入口。** 查找真实调用者、规则所有者和最近的测试。记录为什么复用、扩展或新增。新模块、依赖或开关写明默认值、影响范围和移除条件。
3. **冻结验收条件。** 在看到候选结果之前确定比较对象、主指标、预算、失败条件和回滚方法。涉及门槛或校验器时，由独立复核者保存旧规则与对照样本。
4. **一次解决一个问题。** 系统自改、引擎补丁、共享状态独立提交。机械格式化、协议迁移和行为修改分开评审。有关联 PR 时列出顺序与整体影响，禁止拆分降级。
5. **同步维护调用契约。** 更改 CLI、模块名、开关、字段或目录时，搜索旧引用，同步维护帮助、导航、测试、示例及 Agent 读取的说明。冻结记录保留原始引用，必要时补版本映射。
6. **交付复核材料。** PR 说明使用者会看到什么变化、运行了哪些命令、哪些没有运行、如何撤销。失败和无收益的实验也要保留。原始数据和私有路径留在实验机。

### Agent / 自动化开发自查清单（防过度设计与回归）

派发给 Codex / Agent 开发及评审 PR 时，除上述流程外须逐项核对：

- **先方案后编码**：中等以上改动先给 10 行内方案（改动文件、状态落点、失败回滚方式），先砍掉多余抽象再写代码。
- **小团队复杂度预算**：默认面向 2–4 台服务器直接维护的最简实现，不为假想的百节点分布式场景加状态机；若新逻辑替代旧机制，**在同一 PR 内删掉旧代码、旧脚本与旧文档**。
- **盯紧 3 个红灯信号**：单文件逼近 700 行、出现运行时动态绑定/猴子补丁（如 `MethodType`）、同一事实落两份文件（代码仓与状态仓双写）。
- **单源事实与规范代码化**：动态基线/台账不手抄进 Markdown；每踩一次目录、链接或分层坑，优先在 [test_module_boundaries.py](tests/test_module_boundaries.py) 或 [pyproject.toml](pyproject.toml) 补机器守卫，而不是堆长文规范。
- **必测负面路径与联动副作用**：除正常路径外，必须覆盖半途失败/并发冲突回滚（不毁无关脏文件与前序 commit）以及单条命令涉及的全部写入路径（如 `submit --push` 同时写 `submissions/` 与 `claims/`）。
- **主目标校准**：脚手架改动须明确回答它缩短了开发内循环耗时、降低了无效 NPU 浪费，还是提升了真实优化产出；三者不沾则不做。

### 分支与提交

- 稳定代码通过 PR 进入 `main`。新分支使用 `feature/<主题>`、`fix/<主题>`、`refactor/<主题>` 或 `docs/<主题>`。每次提交只包含能一起解释和撤销的改动。
- PR 标题采用 `[类型] 范围：具体效果`，例如 `[Fix] Hub：拒绝已过期的认领续期`。提交说明写出原因和影响，涉及兼容性时说明旧调用者如何迁移。
- 当前多机共享按 [AGENTS.md](AGENTS.md) 以 `origin/main` 为事实源。共享状态单独同步。代码评审、引擎候选晋升、共享基线推进分别授权、分别记录。
- `experiments` 是待迁移的设计目标。读写路径、历史快照、版本绑定、竞争回滚和接收端验证全部就绪后，才可另行评审启用。此前禁止自行切换共享分支、双写状态或合并整个状态分支。
- `lab.py local` 的私有父版本只在本机隔离目录内使用。不得将私有工作区、引擎源码或原始测量推送到共享仓库。

## 3 提交前验证

从仓库根目录运行。开发中先运行最近的测试。全量离线基线和干净环境示例见[离线测试](docs/quality-gates.md#3-离线测试)。

```bash
# 命令解析、分派与互斥选项
python -m unittest discover -s tests -p 'test_lab_cli.py' -v

# 协作、交接、复验与晋升
python -m unittest discover -s tests -p 'test_multiagent*.py' -v

# 全量离线回归（与 CI 一致，推荐并行）
pytest -n auto tests -q
# 或零依赖标准库运行
python -m unittest discover -s tests -v

# 静态检查（与 CI 一致）
ruff check rsi_lab tools tests lab.py worker.py
```

纯说明核对路径、示例和语义。自动进入提示的文档、影响评分的样例和决定测试范围的配置按实际行为评审。用例未发现、导入出错或必要检查被跳过时，明确记录原因和未验证范围。

## 4 规范的维护依据

本仓库自行定义阈值、风险等级、验证级别与审批条件。修改规范时同步更新本地检查、CI 和相关模板。下表链接固定到参考版本，便于核对设计来源。

| 参考项目 | 采用的做法 |
| --- | --- |
| GEAK 的[设计原则](https://github.com/AMD-AGI/GEAK/blob/db10da9d9e1539bc0114da4ce0419a4d03dbfe42/geakx/PRINCIPLES.md)、[模块契约](https://github.com/AMD-AGI/GEAK/blob/db10da9d9e1539bc0114da4ce0419a4d03dbfe42/geakx/stages/CONTRACT.md)和[基础检查](https://github.com/AMD-AGI/GEAK/blob/db10da9d9e1539bc0114da4ce0419a4d03dbfe42/.github/workflows/ci-l0-checks.yml) | 判据归属明确、编排层保持简单、报告实际配置和缺失证据，先拦截高置信度错误 |
| InferRSI 的[贡献指南](https://github.com/InferMatrixLab/InferRSI/blob/d7249a3412a6554926e304b2bb59c08b56aba41d/docs/contributing.md)、[导入边界](https://github.com/InferMatrixLab/InferRSI/blob/d7249a3412a6554926e304b2bb59c08b56aba41d/tests/repository/test_target_module_import_gate.py)和[行为测试](https://github.com/InferMatrixLab/InferRSI/blob/d7249a3412a6554926e304b2bb59c08b56aba41d/tests/repository/test_module_boundaries.py) | 分阶段验证、保存冻结证据，同时检查依赖和真实调用行为 |
| Hyperloom 的[编码指南](https://github.com/AMD-AGI/Hyperloom/blob/d33cf14696b19ae70d4056735657204deca7cd43/docs/contributing/style-guide.md)、[依赖约束](https://github.com/AMD-AGI/Hyperloom/blob/d33cf14696b19ae70d4056735657204deca7cd43/.importlinter)和[度量工作流](https://github.com/AMD-AGI/Hyperloom/blob/d33cf14696b19ae70d4056735657204deca7cd43/.github/workflows/code-metrics.yml) | 逐单元增量比较，使用可信版本的检查程序，要求说明重构保持了哪些契约 |
