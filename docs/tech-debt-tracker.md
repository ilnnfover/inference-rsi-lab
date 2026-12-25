# 仓库维护记录

## 2026-12-20 · 协作代码、测试和操作指南

| 已处理的问题 | 改动与复查方式 |
| --- | --- |
| 三套测试重复搭建 Git 仓库、节点环境和模拟测量数据 | 复用 [HubFixture](../tests/hub_fixture.py)。每个用例仍有独立临时目录，身份、模型配置和采集样例由对应场景指定。 |
| 多种协作场景集中在同一测试类 | 88 个用例按场景分到 11 个文件。用 `python -m unittest discover -s tests -p 'test_multiagent*.py'` 运行整组。 |
| 命令行参数和执行逻辑混在一起 | [cli.py](../rsi_lab/lab/cli.py) 集中定义参数，任务和机会共用负载选项。[命令行测试](../tests/test_lab_cli.py) 覆盖帮助、分派、缺省值和互斥选项。 |
| 看板、统计、记录校验与状态更新耦合 | 按[模块职责](../ARCHITECTURE.md)拆分，保留原有 Hub 调用方式。[查询测试](../tests/test_hub_views.py) 检查私有状态隔离及复验记录的读取和刷新。 |
| 首页过长，登记项数量和章节引用已过期 | [首页](../README.md) 按任务链接到六份指南，上游路径以当前清单为准。再移动章节时检查相对路径、章节锚点和协作协议中的引用。 |

## Phase 0–2 · 模块拆分与依赖边界

本轮将实验编排、协作和预筛实现按职责迁入 `rsi_lab/`，保留原有入口。`lab.py`、`hub.py`、`tools/pipeline.py` 均已降至 500 行以下，顶层模块的 3 组直接循环依赖已清零，由[模块边界测试](../tests/test_module_boundaries.py)持续检查。

## 2026-12-25 · 状态仓拆分、目录收拢与 CI 护栏

- **代码与协作状态分家**：将 `hub/`（134 文件、182 个提交）完整拆出至独立私仓 `ilnnfover/inference-rsi-state`，代码仓新增 `hub_dir` / `RSI_HUB_DIR` 与 `hub.git_root()` 支持，并将 `/hub/` 加入 `.gitignore`。
- **根目录与 `tools/` 收拢**：根目录 `.py` 从 25 个收敛至 2 个（`lab.py`、`worker.py`），其余迁入 `rsi_lab/{core,hub,lab,agent,delivery}/`；`tools/` 顶层 `.py` 从 50 个收敛至 2 个（`pipeline.py`、`check_msagent.py`），其余按职责迁入 `tools/{probes,quick,tp2,matrix,replay}/`。
- **CI 与目录白名单**：新增 `.github/workflows/ci.yml` 自动运行全量离线测试，并在 [模块边界测试](../tests/test_module_boundaries.py) 强制卡死根目录、`tools/` 顶层白名单及 `hub/` 不可入代码仓。

## 2026-12-25 · 全仓质量巡检与安全清理

### 已完成清理
- **消除 3 处分层反向依赖**：提取纯无依赖模块 `rsi_lab/core/workload.py` 与 `rsi_lab/core/graphs.py`，彻底清零 `core → hub`（`evidence._gdn_rank_context`）、`core → tools.quick`（`profile_reuse`）与 `hub → tools.quick.quick_graphs`（`hub.records`）的反向依赖，并在 `tests/test_module_boundaries.py` 中固化 `core`/`hub`/`delivery` 层级边界检查。
- **清理生产代码未使用导入并接入 CI 门禁**：删除 `opportunity.py`、`tools/pipeline.py`、`tools/replay/operator_replay.py` 中 6 处死导入，规范化 `lab.py` 与 `rsi_lab/hub/__init__.py` 显式重导出和折行，在 `.github/workflows/ci.yml` 中开启 `ruff --select E9,F63,F7,F82,F401`。
- **统一换行符基线**：新增 `.gitattributes` 锁定 LF 换行符，匹配 `CODING_STANDARDS.md §2.1`。

### 已完成清理（第二批：P1 清零）
- **清理 10 个一次性历史诊断探针**：删除未接入主流程的 `early_spawn`、`spawn_entry`、`spawn_probe`、`exit_trace`、`exit_worker`、`hbm_probe`（含 `.md`）、`hbm_recovery`、`import_probe`、`import_workers`、`storage_probe` 及其 5 个专属测试文件（共减重 3000+ 行）。
- **彻底清零 `hub/` 剩余 2 处延迟反向依赖**：`rsi_lab/hub/capabilities.py` 改用 `rsi_lab.runs.review_parent` 与注册回调替代 `agent.{coding,progress}`，`rsi_lab/hub/__init__.py` 改用 `register_region_alerts` 回调替代延迟导入 `tools.quick.region_report`，并在 `tests/test_module_boundaries.py` 取消 `hub/` 层的全部豁免。
- **清零生产代码运行时 `assert`**：将 `tools/matrix/gdn_prefill_l4.py` 全部 83 处 `assert` 替换为显式 `_require()` / `ValueError` 校验，使其在 `python -O` 下依然完整生效，并在 `tests/test_module_boundaries.py` 新增全仓生产代码禁止 `assert` 的 CI 护栏。

### 已完成清理（第三批：架构轻量化瘦身）
- **移除四维 Agent 能力画像**：删除 `rsi_lab/hub/capabilities.py`、`capabilities` 命令与 `tests/test_rsi_stats.py`，将复用的 `local_result`/`local_attribution` 下沉至 `rsi_lab/core/evidence.py`。
- **简化嵌套 SHA256 绑定链**：删除 `submission`/`verification`/`attribution`/`review`/`report`/`live_binding_sha256` 及旧格式暴力哈希还原，仅保留核心 `patch_sha256`、`workload_sha256`、`result_sha256`、`manifest_sha256` 与 `attribution_sha256` 校验，同时保持对既有 `inference-rsi-state` 历史记录的读兼容。
- **简化 Git 分布式锁与本地回滚**：删除 `rsi_lab/hub/tx.py`、Git CAS 抢锁推送、`verification_lease`、转交链、续期与冲突仲裁，回归轻量本地 `claims/` 写入 + 常规状态仓 `git commit && push`。
- **拆除全部 89 处 `MethodType` 门面绑定**：`lab.py`、`rsi_lab/hub/__init__.py`、`tools/pipeline.py` 改为直接导入子包函数并清理冗余标准库重导出，在 `tests/test_module_boundaries.py` 新增全仓禁止 `MethodType` 门面绑定的 CI 护栏。
- **精简文档与测试夹具**：删除 `docs/quick-screening.md` 与 `docs/startup.md` 中已删除历史探针的残留章节，更新协议与操作指南，并清理 `tests/fixtures/hub/submissions/*/` 下未被任何测试读取的 10 份生成报告文件（-137 KB）。

### 登记待决策 / 增量治理技术债（按优先级）
- **P2 · 规模与风格旧债**：部分源文件超过 500 行、部分函数 >= 70 行、公开函数类型标注覆盖率偏低、部分 `.read_text()`/`.write_text()` 未显式声明 `encoding="utf-8"`，按 `CODING_STANDARDS.md` 增量规则在触及对应模块时收口。

## 后续复查

本轮按有效行计（排除签名、首部文档字符串、空行和纯注释），`select_discovery` 从 160 增至 161 行，`evaluate_submission` 从 59 增至 61 行，`recompute` 从 79 增至 82 行。下次修改各自逻辑时，按职责简化对应函数，并补齐改动涉及的公开接口类型标注。

改动协作或实验编排流程时，重点复查私有基线与证据校验路径。相关用例见[代码导航](../ARCHITECTURE.md)。

静态扫描应排除本机引擎、工作区和实验原始数据。对临时目录变量和 [analyst.py](../rsi_lab/agent/analyst.py) 提示词中的示例路径先核对上下文，避免把示例和变量名计为待修复问题。
