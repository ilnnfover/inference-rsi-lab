# 质量门禁与合并规则

[贡献指南](../CONTRIBUTING.md) · [代码规范](../CODING_STANDARDS.md) · [自改进验收](rsi-validation.md) · [PR 模板](../.github/PULL_REQUEST_TEMPLATE.md)

本文规定合并前需要哪些证据。仓库已有 `unittest` 入口。下文的检查名、Hooks、CI 阶段、时限、分支保护和状态分支属于接入目标。加入本文件不会自动启用它们。尚未自动化的必查项须提供可独立复核的等价记录。

## 1 变更分级

从可信基点读取规则，按路径、行为、权限和影响范围取最高风险，覆盖新增、删除、改名、模式变化、自动读取内容和关联 PR。自动分类只设最低等级，作者不得自行降级。无法确认范围时暂停，由维护者核实。

| 风险 | 适用范围 | 合并条件 |
| --- | --- | --- |
| R0 | 已证明无行为影响的说明、注释、排版 | 链接、示例、变更范围和无行为影响检查，可自动放行 |
| R1 | 纯新增测试、独立离线分析、未进入决策链的知识整理 | 相关检查、合法对照及针对性效果证据，可自动放行 |
| R2 | 普通功能、内部重构、报告生成、非核心工具修复 | 全量 CPU 回归、适用的改进证据、独立 Agent 审查 |
| R3 | 公共接口、数据协议、架构、核心依赖、机会排序、策略、预算和调度 | 满足 R2，增加设计、兼容与撤销说明及人工批准。涉及策略须有同预算实机对照 |
| R4 | 评价指标、晋升与准入门槛、判定器、基准与留出集、权限、CI 或门禁本身 | 满足 R3，增加独立验证和专项审计。新旧规则对同批正反例并行判定，逐项解释差异 |

- 纯新增回归用例可以是 R1。移除断言、扩大跳过范围、替换黄金结果、放宽阈值、修改准入样本或合并规则均为 R4。
- 只改 `lab.py` 帮助文案与改候选准入的风险不同。只看文件名无法分辨时按最高可能影响处理。改变 `AGENTS.md`、Skill、提示模板、自动检索内容或示例对行为的影响也须计入。
- 风险决定审批要求，[自改进验收](rsi-validation.md)决定需要何种效果证据。风险 R0、R1 与测量臂 R0、R1 独立。自动放行仅免额外人工批准，仍须符合仓库权限。
- 审查者与作者身份分离。独立 Agent 可在同机另开干净会话顺序复核，记录身份、版本和复算依据。不得直接复述候选的结论。提交、基线、评测集、规则或验证器摘要改变后，受影响的结果与审批失效。
- 审查遵循[轻量与克制原则](../CODING_STANDARDS.md#0-轻量与克制原则)。要求增加防御代码时，说明缺陷的具体触发条件和实际影响。

## 2 触发时机与结果

| 阶段 | 运行范围 | 目标耗时 |
| --- | --- | --- |
| 开发中 | 修改文件的语法、格式、导入与最近的单测 | 10 秒内 |
| pre-commit | 暂存快照的语法、空白、模式、禁入路径、变更单元规模 | 5 秒内 |
| pre-push | 待推送范围的变更分类、依赖、相关回归或状态事务检查 | 30 秒内 |
| 草稿 PR | 范围、基础静态检查、受影响 CPU 冒烟用例 | 尽早反馈 |
| 待合并 PR | 可信规则复算、全量离线测试、兼容性、证据与审批 | 常规 CPU 检查 5 分钟内 |
| 合并后与定期审计 | 主线冒烟、已发布状态一致性、历史证据清单、过期例外和慢测试 | 合并后检查，建议每周复查旧债 |
| 独立验证 | 受控回放、必要的同预算实机对照、引擎复验或专项审计 | 按冻结计划 |

时限用于定位慢检查。超时、取消、读取失败、未触发和零用例不得记为通过。纯说明仅运行适用的轻量检查。纯共享状态按第 5 节处理。普通 CI 不占 NPU，不运行真实模型，不接触真实远端 Hub。

合并判断必须逐项展示实际结果。区分通过、失败、未执行和不适用。写明不适用理由。必要项失败或未执行时保留草稿。不可用一个绿色汇总覆盖缺失的子项。

## 3 离线测试

### 本地入口

在已配置且隔离的环境中，从仓库根目录运行以下命令。按影响范围选择针对性测试，不能代替应执行的全量回归。

```bash
python -m unittest discover -s tests -p 'test_lab_cli.py' -v
python -m unittest discover -s tests -p 'test_hub_views.py' -v
python -m unittest discover -s tests -p 'test_multiagent*.py' -v
python -m unittest discover -s tests -p 'test_profile_reuse.py' -v
python -m unittest discover -s tests -p 'test_rsi*.py' -v
python -m unittest discover -s tests -v
```

记录 Python 构建、Git 版本、发现用例数、失败、错误、跳过与耗时。确认关键测试模块均能导入。用例数意外减少须核对测试选择与导入错误。测试依赖 Linux 能力时，明确检测所用 API。基础环境不具备必要能力时，改用兼容环境完成必查项。

### 干净环境示例

普通用户在 Linux 和 Python 3.12 下可用以下命令跑全量离线测试。示例给测试提供临时 HOME、Git 身份和默认节点配置，只允许 Git 使用本地文件协议。它不会修改用户 Git 配置。请在独立的干净检出中执行，CI 另行隔离网络与凭据。

用 `RSI_NODE_CONFIG` 指向临时配置，避免访问实验机默认路径。不要把 `RSI_RUNTIME_ENV` 全局指向同一文件，因为环境变量会覆盖测试夹具中的独立路径，影响漂移检测。

```bash
python - <<'PY'
import fcntl
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

if sys.version_info[:2] != (3, 12):
    raise SystemExit("全量离线基线需要 Python 3.12")
for module, names in (
    (os, "memfd_create MFD_CLOEXEC MFD_ALLOW_SEALING"),
    (fcntl, "F_ADD_SEALS F_GET_SEALS F_SEAL_GROW F_SEAL_SHRINK F_SEAL_WRITE F_SEAL_SEAL"),
):
    for name in names.split():
        if not hasattr(module, name):
            raise SystemExit(f"缺少 {module.__name__}.{name}，请更换 Linux Python 构建")

with tempfile.TemporaryDirectory() as folder:
    home = Path(folder)
    config = home / "node.local.json"
    config.write_text(json.dumps({"runtime_env": str(home / "runtime.env")}), encoding="utf-8")
    env = {
        "PATH": os.environ["PATH"], "HOME": folder, "TMPDIR": folder,
        "RSI_NODE_CONFIG": str(config), "GIT_ALLOW_PROTOCOL": "file",
        "GIT_CONFIG_NOSYSTEM": "1", "PYTHONDONTWRITEBYTECODE": "1",
    }
    (home / ".gitconfig").write_text(
        "[user]\n    name = Offline Test\n    email = offline@example.invalid\n", encoding="utf-8"
    )
    subprocess.run(
        [sys.executable, "-m", "unittest", "discover", "-s", "tests", "-v"],
        env=env, check=True,
    )
PY
```

### 基础静态检查

以下命令用于已检出的提交，示例采用 Ruff 0.16.2。开发工具独立于离线运行依赖。首组用于发现语法与高置信度错误。第二组输出格式、导入和常见缺陷，需对比基点区分新增与存量。命令本身不实现增量判断。

```bash
set -eo pipefail
git ls-files -z -- '*.py' | xargs -0 -r ruff check --isolated --target-version py312 --select E9,F63,F7,F82
git ls-files -z -- '*.sh' | xargs -0 -r -n1 bash -n
```

```bash
git ls-files -z -- '*.py' | xargs -0 -r ruff check --isolated --target-version py312 --select F,I,B006,B012,RUF100,PGH004
git ls-files -z -- '*.py' | xargs -0 -r ruff format --isolated --target-version py312 --line-length 100 --check
```

同时核验已跟踪的 JSON、TOML、YAML 语法与相应字段契约。对 Shell 除语法外检查引用与管道失败。修改工作流时检查触发条件、权限和未运行分支。所有检查须覆盖应检查的文件，空文件列表不能证明扫描成功。

## 4 代码 PR 的必查项

| 检查名 | 阻断条件 |
| --- | --- |
| `scope` | 分类错误、状态与代码混交、私有文件或凭据泄漏、变更范围无法解释 |
| `style` | 解析失败、新增未定义名称或无用导入、公共类型契约缺失、修改行违反格式或阻断宽度 |
| `complexity` | 新增超限、加重旧超限、扩大豁免或擅自刷新基线 |
| `boundaries` | 新增禁用依赖、循环、复制核心判据或从真实入口绕过校验 |
| `cpu-tests` | 缺少必要用例、回归失败、意外跳过、发现集合为空或离线测试依赖真实共享环境 |
| `evidence` | 缺必要字段、版本不一致、自改进未达标、回退未解释或超范围宣称收益 |
| `review` | 缺独立审查、人工批准、专项审计，或仍有阻断意见 |

### 增量比较

1. **确定输入。** PR 比较目标分支与候选的合并基点和候选提交。记录目标、基点、候选三个 SHA。拟合并结果还要结合最新目标分支重新检查。不可用本地未提交内容代替提交快照。
2. **隔离检查。** 从可信目标版本加载检查程序、配置与豁免。候选脚本和测试在无写库权限、无实验机凭据的环境运行。修改检查程序的 PR 同时展示旧版判断和新版试跑结果。首次接入须由独立审查者核对规则与对照样本。
3. **锁定度量口径。** 阈值统一引用[规模与复杂度](../CODING_STANDARDS.md#5-规模与复杂度)。首轮校准可用 Radon 6.0.1 测圈复杂度，complexipy 8.0.1 测认知复杂度，标准库 AST 与 tokenize 测函数体和参数。以装饰器、内部函数、同名方法、短路、匹配和推导式为校准样本。Ruff 的 PLR1702 只能提示其覆盖的嵌套。未能定位的符号标为未测，禁止记零或据此放行。
4. **逐项判定。** 新增单元超过阻断线，或同一指标超过阻断线且高于基点值，均阻断。新文件全量检查。存量文件只对新增或实质修改的行检查格式。Ruff 的 100 列用于排版，120 列阻断按仓库字符口径另查。禁止把整文件格式化结果直接作为旧文件阻断清单。
5. **输出可复核差异。** 每条结果写明文件与行号、限定符号、规则、旧值、新值、阈值、工具版本和复现方法。未校准的代理分数只作提示。确需判断时人工按已定义口径复核。更换工具、算法、阈值或放宽检查范围单独走 R4。

规则、实现与文档不一致时，记录冲突，按可信版本复核。不得临时选择较宽松的口径。若修改了规则，同一变更须更新规范、配置和正反例，并由旧规则或独立审查验证。

### 边界与行为必须一起验证

| 改动 | 静态核对 | 必须从真实入口观察的行为 |
| --- | --- | --- |
| 参数与分派 | `lab_cli.py` 不依赖 `lab.py` 执行入口 | 帮助可用，互斥参数在启动、写状态或占卡之前失败。见[命令测试](../tests/test_lab_cli.py) |
| 候选与复验 | 新入口复用已有准入和证据判断 | 同一非法候选在每个计时入口都被拒绝。Quick 不得直接进入独立晋升。见[晋升测试](../tests/test_multiagent_promotion.py) |
| 看板与能力统计 | 视图不引入写入或推送能力 | 私有查询不污染默认 Hub，查询内复用快照，下一次刷新。见[查询测试](../tests/test_hub_views.py) |
| 采集与复用 | 检查哪些依赖写入计划、哪些变化使复用失效 | 相关配置漂移或证据损坏时停止，不复制测量结论。见[复用测试](../tests/test_profile_reuse.py) |
| 状态变更 | 写集合、所有权、恢复入口明确 | 并发互斥、失败时无部分可消费状态、重试不重复登记。参考[认领测试](../tests/test_multiagent_claims.py) |

导入边界检查必须识别函数内导入、别名和跨模块转发。动态加载无法静态确认时列入人工核查。对已有反向依赖逐条登记来源、目标、调用位置与退出条件。增加新的反向调用点仍须审查。

## 5 共享状态检查

依照 [AGENTS.md](../AGENTS.md) 的现行同步协议逐操作校验。私有父版本不参与共享。禁止把整个 `hub/**` 或 `registry/**` 一概视为可写状态。

| 操作 | 最低检查 |
| --- | --- |
| 任务、机会、认领、锁和租约 | 身份、前置状态、版本、有效期、合法转换，互斥竞争至多一个成功 |
| 提交、审查、复验、归因、反例与报告 | 关联 ID、补丁、负载、环境、基线、证据摘要与独立身份，保留失败记录 |
| 候选补丁传输 | `hub/submissions/<id>/candidate.patch` 只作为绑定数据。限制路径与模式，应用前重新核验 |
| 晋升 | 同次同步任务、关联机会、`registry/local.json` 及按需变更的 `registry/rejected.json`。核对恢复与幂等重试 |
| 共享基线 | `hub/baselines/` 仅接受经验证并显式确认的版本，不把自验宣称为独立复验 |
| 经验共享 | 观察和失败记录须脱敏，标明历史来源。进入提示、通用指令或判定流程的内容按实际影响另行评审 |

1. 按操作限制路径、文件模式、字段、大小和删除权限。禁止上传 `node.local.json`、`runs/`、`workspaces/`、`engine/`、`.locks/`、凭据、原始日志或私有路径。
2. `learn --share-note` 可能同时产生笔记和 Markdown 引用。按现行协议核对两个产物的范围。禁止利用“纯状态”标签跳过对自动加载内容的审查。若流程需要改变，先修改并验证工具与协作协议，再切换写法。
3. 仅允许快进推送。竞争失败时重新拉取并重新判断，保护无关改动。禁止强推或清理用户工作区。远端修正通过可追踪的补偿提交完成。推送后 CI 只能发现问题，写前阻断须依靠可信入口或服务端规则。接收方消费前重新验证，隔离异常状态。
4. 启用独立状态分支前，必须把代码版本、状态父提交、登记表快照与协议版本一起绑定。测试 Git 根目录、Hub 和动态登记表的一致性、旧快照解析、跨机竞争和失败回滚。禁止只更改 `HUB` 或同时写两份状态。

## 6 例外与维护

沿用[技术债记录](tech-debt-tracker.md)。每项静态例外记录同一事项编号、路径、符号、规则、当前值、阈值、范围、原因、责任人、到期条件、替代验证与复查结果。修改频率和缺陷记录未知时写 `null`。到期后重新评审。

禁止目录级永久豁免、无具体规则编号的抑制、自动刷新基线或用测试数量抵消行为缺口。正确性、身份隔离、证据完整性、审批和明确改进要求不可豁免。优先治理误晋升、证据丢失、跨机冲突及错误收益判断。
