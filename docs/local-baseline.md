# 审批一次本机研发基线推进

已有 `combine` 在找不到可复用原件时会启动测量。需要只读核对时使用 `baseline plan`。此命令不会启动模型、获取设备锁、写入工作区、创建远端租约或发布状态。比对执行环境会查询当前设备映射和依赖。命令将 JSON 写到标准输出，诊断写到标准错误。预览成功返回 0，仍须检查 `blockers` 和 `approval_sha256`。无效参数返回 2，执行校验失败或外部工具中断返回非零。

## 查看当前版本和候选

在同一个节点配置下，从可信的 Lab 检出运行。各工作区应共用同一套 `runs_dir`、`workspaces_dir` 和 `locks_dir`。首次使用时，当前版本是原始引擎和 `registry/baseline.json` 固定的宿主。缺少指针时只读查看不会创建文件。

```bash
python -B lab.py baseline status
python -B lab.py baseline plan sub-a --workspace v1 --devices 0,1
python -B lab.py baseline plan sub-a sub-b --workspace together --devices 0,1 \
    --run combo01 --evidence a.json b.json
```

单项可用 `--run` 指定原复验编号，默认选指定卡组最近的合格独立票。多个提交必须已登记，交给同一父版本、同一场景的原组合实测，`--evidence` 为该轮目录内的文件名。组合试验仍需事先单独批准和测量。缺证时查看 `candidates[].minimum_evidence` 和 `additional_evidence`。测量成本没有可靠上界时卡分钟写作 `null`。不要把各单项增益相加，也不要通过刷新旧记录来满足新字段。

- `current`、`rollback`、`request.workspace` 和 `switch_changes` 给出当前版本、回滚目标、拟建工作区和开关差异。开关原值为 `null` 表示原配置没有该项。
- `history` 展示历史票。`promoted` 和 `patch_only` 展示登记状态。`reusable` 须通过最新的晋升检查、原件复算、环境比对、图与守卫检查。完整历史票仍可能无法在当前检出复用。服务验收保持 `acceptance_passed=null`。
- `differences` 列出执行条件的旧值和当前值。原始命令的启动脚本和实验路径也要匹配。只在可信本机查看输出，向外提供结果前去除路径、身份和设备映射。

## 自动推进的范围

沿用 `promotion_evidence`、逐臂实测检查和 [逐卡 L4](../AGENTS.md#4-逐卡归因格式l4)。自动路径只接收可复算的独立复验。自复验、Quick、人工 CSV、文字 guard、缺少逐臂图和仍有反例的候选不能推进。旧的手动命令保留原契约。

首版仅支持固定 Decode 输入，FULL 图档位必须只覆盖一种有效行数。两卡、两臂每步须对应相同预期层数、图键和布局。图内可能共用多种填充输入、未知路径、不可区分的混合路径和缺少边界的开关保持关闭。该检查不推断其他负载的收益，也不创建分发策略。

静态守卫检查要求保留独立复验工作区。它只读取完整源文件和 Git 差异，不执行候选。当前能自动证明的范围很窄，目标为只含一个无副作用选择函数的 Python 模块，输入为已登记的布尔开关和整数物理行数 `rows`。仅当开关打开且 `rows` 等于实测行数时才能选择新路径，所有其他整数行数都须返回关闭路径。返回值为两个不同的非空路径名。配置只能增加一个默认关闭的同名布尔字段。组合还要逐项匹配单项的已验范围。含其他分支、跨模块分发、真实融合内核或不能静态证明此条件的提交均拒绝自动启用。相邻边界和独立评审均为必要证据，不能代替守卫证明。

自动复核复用归因中已绑定的两个逐卡 JSON 原件，身份、实测清单、模型、首轮请求、数值与逐步命中按 `evidence.activation_receipts` 检查。自动路径还读取以下实测信息，缺项即阻断。现有采集若不能生成这些信息，需先补充相应采集能力和新证据。不得根据计划、请求并发或手写判断填补旧原件。

| 逐卡原件位置 | 复核内容 |
| --- | --- |
| `B0.steps`、`B1.steps` | 原有逐步计数，以及每步实测的 `runtime_mode=FULL`、稳定 `graph_key`、正整数 `tokens` 与 `op_rows`、`unknown=0`、`layout` 中的 `shape`、`stride` 和 `dtype` |
| `boundaries` | 相邻有效行的范围外实测步骤。记录上述图、输入和布局字段。要求 `expected_layers>0`、`hits=0`、`fallback=expected_layers`、`B1_vs_B0=0`，两卡一致，不能和目标共图 |
| Hub 独立评审 | 评审者核对实际源码守卫、图选择、原始证据与未覆盖输入回退。使用原 `review add` 记录低风险 `approve`、`--guard-check pass`，以 `--finding guard_sha256=<归因文件的完整 SHA256>` 绑定复核对象。单项取 `attribution.json`，组合逐项取本轮归因文件。不得自审，风险等级不为低、请求修改或守卫未通过的评审都会阻断 |

## 批准、诊断和恢复

确认用户明确批准目标版本、开关、证据和预算后，原样重复预览参数，追加 `--approve <approval_sha256>`。摘要用于防止误用过期计划，授权另行取得。不要将审批参数写入无人值守任务。

- 执行时对工作区根目录加互斥锁，重新核对计划。审批绑定解析后的工作区、锁、原件、引擎、宿主、Hub 和登记表目录，私有目录拒绝符号链接。尚未登记的单项在临时隔离副本调用原晋升入口，保留新工作区的登记和启用结果。共享 Hub、父工作区和原登记表不变。已有登记直接复用。
- 原 `advance-baseline` 生成工作区与 `baseline-source.json`，核对提交、父版本、完整补丁、开关、归因和环境。最后原子替换 `workspaces_dir/.current.json`。所有负载使用同一个版本。用 `python lab.py current inventory` 查看启用项，用 `python lab.py local v1 inventory` 查看历史版本。原始版本仍执行原命令。
- 若审批范围还包括一次后续采集，**预览时**就追加 `--profile <新编号> --max-starts 1 --max-card-minutes <正整数>`。启动和卡分钟预算默认为零。按双卡折算采集时限，保留清理时间。只在新版本隔离 Hub 上以同一工况执行一次 `profile --csv --msagent --discover`。采集、逐卡校验和诊断依次完成，发布到私有机会池后停止。发现结果不触发任务认领或下一轮开发。
- 采集在切换指针前完成。采集准备和快照在双卡锁外执行，工作区内 `.baseline-profile.json` 先预约唯一一次启动。双卡锁与启动受预算约束，`capture-cost.json` 记录双卡占用卡分钟上界和含准备的启动用时。启动失败或采集不全保留原版本，不能用同一批准重启。原始采集已完整落盘、摘要一致且尚未开始对齐时，原样重试可继续生成 `inputs.json`。部分对齐的输出需单独复核。诊断或发现中断时原样重试，重新核对 `inputs.json` 和原始 TP2 采集，跳过已完成步骤。版本已切换时，诊断中断保留该版本。
- 建版中断后，同一批准可复用已完整落盘且核对一致的工作区。异常、过期审批、残缺工作区或证据漂移均停止。用 `python lab.py baseline rollback` 预览退回最近通过复核的祖先，`skipped` 解释跳过的版本和原因，获批后用 `python lab.py baseline rollback --approve <回滚摘要>`。操作保留所有历史工作区。每次使用当前版本、后续推进或中断重试均从各层原始 Hub 复核独立票、否决、绑定和逐卡原件。继承依据失效时停止，获批后回滚，显式复现仍可使用原版本。
