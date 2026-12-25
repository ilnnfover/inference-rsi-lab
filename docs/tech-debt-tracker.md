# 仓库维护记录

## 2026-12-20 · 协作代码、测试和操作指南

| 已处理的问题 | 改动与复查方式 |
| --- | --- |
| 三套测试重复搭建 Git 仓库、节点环境和模拟测量数据 | 复用 [HubFixture](../tests/hub_fixture.py)。每个用例仍有独立临时目录，身份、模型配置和采集样例由对应场景指定。 |
| 多种协作场景集中在同一测试类 | 88 个用例按场景分到 11 个文件。用 `python -m unittest discover -s tests -p 'test_multiagent*.py'` 运行整组。 |
| 命令行参数和执行逻辑混在一起 | [lab_cli.py](../lab_cli.py) 集中定义参数，任务和机会共用负载选项。[命令行测试](../tests/test_lab_cli.py) 覆盖帮助、分派、缺省值和互斥选项。 |
| 看板、统计、记录校验与状态更新耦合 | 按[模块职责](../ARCHITECTURE.md)拆分，保留原有 Hub 调用方式。[查询测试](../tests/test_hub_views.py) 检查私有状态隔离及复验记录的读取和刷新。 |
| 首页过长，登记项数量和章节引用已过期 | [首页](../README.md) 按任务链接到六份指南，上游路径以当前清单为准。再移动章节时检查相对路径、章节锚点和协作协议中的引用。 |

## Phase 0–2 · 模块拆分与依赖边界

本轮将实验编排、协作和预筛实现按职责迁入 `rsi_lab/`，保留原有入口。`lab.py`、`hub.py`、`tools/pipeline.py` 均已降至 500 行以下，顶层模块的 3 组直接循环依赖已清零，由[模块边界测试](../tests/test_module_boundaries.py)持续检查。

## 2026-12-25 · 状态仓拆分、目录收拢与 CI 护栏

- **代码与协作状态分家**：将 `hub/`（134 文件、182 个提交）完整拆出至独立私仓 `ilnnfover/inference-rsi-state`，代码仓新增 `hub_dir` / `RSI_HUB_DIR` 与 `hub.git_root()` 支持，并将 `/hub/` 加入 `.gitignore`。
- **根目录与 `tools/` 收拢**：根目录 `.py` 从 25 个收敛至 2 个（`lab.py`、`worker.py`），其余迁入 `rsi_lab/{core,hub,lab,agent,delivery}/`；`tools/` 顶层 `.py` 从 50 个收敛至 2 个（`pipeline.py`、`check_msagent.py`），其余按职责迁入 `tools/{probes,quick,tp2,matrix,replay}/`。
- **CI 与目录白名单**：新增 `.github/workflows/ci.yml` 自动运行全量离线测试，并在 [模块边界测试](../tests/test_module_boundaries.py) 强制卡死根目录、`tools/` 顶层白名单及 `hub/` 不可入代码仓。

## 后续复查

本轮按有效行计（排除签名、首部文档字符串、空行和纯注释），`select_discovery` 从 160 增至 161 行，`evaluate_submission` 从 59 增至 61 行，`recompute` 从 79 增至 82 行。下次修改各自逻辑时，按职责简化对应函数，并补齐改动涉及的公开接口类型标注。

改动协作或实验编排流程时，重点复查跨机竞态、私有基线与回滚路径。相关用例见[代码导航](../ARCHITECTURE.md)。

静态扫描应排除本机引擎、工作区和实验原始数据。对临时目录变量和 [analyst.py](../analyst.py) 提示词中的示例路径先核对上下文，避免把示例和变量名计为待修复问题。
