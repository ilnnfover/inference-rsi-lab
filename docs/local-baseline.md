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
- `originals` 和 `scope_gaps` 帮助排查已经受阻的单项。能绑定独立票时，复算正式清单、请求、差异数和双卡计数。逐卡文件损坏或计数不符时不展示通过的摘要。运行环境变化仍会阻断审批，原始记录不会被修改。
- `originals.source=rank_receipts` 表示已核对两卡 JSON 的身份、计数和数值。`dispatch_index` 表示按已绑定的 D1 索引核对两臂每卡每步每层派发各一次。`attribution_rechecked` 只表示当前检出的归因入口是否通过。不同版本的原始采集复核要求可能不同。三者都不能证明未测输入的回退。

## 预览怎样决定是否生成审批摘要

```mermaid
flowchart TD
    A["只读预览候选和当前父版本"] --> B{"晋升条件、独立票和正式结果有效？"}
    B -- 否 --> X["保留当前版本，列出阻塞原因"]
    B -- 是 --> C{"环境、逐臂图、双卡归因及数值一致？"}
    C -- 否 --> D["复核可绑定的历史原件，列出适用范围缺口"]
    C -- 是 --> E{"实测图键、布局、源码守卫、相邻回退和独立评审通过？"}
    E -- 否 --> D
    D --> X
    E -- 是 --> F{"单项可复用或同轮组合证据齐全？"}
    F -- 否 --> X
    F -- 是 --> G{"目标工作区和预算有效？"}
    G -- 否 --> X
    G -- 是 --> H["输出审批摘要，等待明确授权"]
```

遇到环境漂移，先查看 `differences` 并回到原可信检出。即使历史计数完整，也要逐项查看 `scope_gaps`。例如实测图档从 24 跳到 32 时，25 到 32 个有效 token 都可能使用 32 行。此时不能把 32 行的归因摘要当成 32 个有效 token 的实测图键。图档推断仅用于说明缺口。

## 核对同一版本的算子适用范围

有两份已经封存的本机诊断时，可以只读复算。它按每张卡的重放步统计，保留输出差异，不能生成审批摘要。此入口不导入引擎、不持卡、不启动测量，也不接受 `--approve`。读档成功时需查看 `mismatches`、`missing_decode_tokens` 和未归属的步骤。

```bash
python -B lab.py baseline coverage sweep-off sweep-both
```

- **图与分支**　对照和实验共用一个工作区和同一份单行 MoE 补丁，固定 Qwen3.5-35B-A3B、TP2、BF16、非 EP、默认图档位和所有环境别名。每张卡只用本进程的图实例序号关联捕获和重放。两卡、两臂核对调度、FULL 图描述符、实际输入布局与层数。不同进程会为请求编号附加随机后缀，先在两卡内逐步核对，再按各进程的首次出现顺序对齐请求组和分块，保留组复用关系、KV 进度、原始提示长度和输入摘要。
- **作用范围**　`decode_buckets` 以物理图行数为键，`missing` 给出该档位内未实测的有效行数。另列 `missing_decode_tokens` 覆盖 1 至 128 及首个越界值 129，连整个漏测的图档也可见。25 至 32 个有效 token 可以落到同一个 32 行图。融合上限的相邻回退要看 129 对应的图。单行 MoE 则应在物理两行时回退。一次命中只说明执行路径，不能推出时延收益。
- **阶段**　`replays` 按图列出 Prefill、Decode、混批以及 GDN、MoE 分支。用 KV 进度和提示长度复核阶段，包括混批中每个已进入 Decode 的位置。分块后只剩一个提示 token 的请求可能重放单行图。只看捕获时的 `num_prefills` 不能证明重放时没有 Prefill。相同物理形状的不同阶段分开计数。`excluded_modes` 中的 NONE 和 PIECEWISE 不会计入 FULL 命中或回退。普通单 token 提示不能由尾块结果代证。
- **证据界限**　此命令只读取下述开发探针的两份诊断，复核计划、清单摘要、设备映射、图、两卡事件及逐请求输出。它不能鉴别被整体替换的归档，也不代替逐卡 L4、性能对照或独立评审。历史获胜的 D1、D4 和 GDN Prefill 是不同证据。不得把诊断结果补入旧归因文件。跨阶段路径无法解释或有数值反例时保留原版本。

### 另行采集诊断

仅在已批准新采集和卡分钟预算后运行[开发探针](../tools/baseline_probe/collect.py)。需要独立的实验输出目录及全机共用的锁目录。指定已有的实验工作区，引擎基于登记的开发提交，仅装入 [#148 的候选补丁](../hub/submissions/opt02-d1-moe-sparse-gmm/candidate.patch)。`--graph-source` 指向可信的 [#152 检出](https://github.com/ilnnfover/inference-rsi-lab/tree/a578207d551c75c5052f022ccea10a5dde1f124f)。启动前核对其图探针、采集器和调度锚点源码。只读复算不依赖这份检出。

```bash
python -B -m tools.baseline_probe.collect sweep --workspace "$PROBE_WORKSPACE" \
    --graph-source "$GRAPH_SOURCE" --devices "$TP2_DEVICES" \
    --variant both --max-card-minutes "$APPROVED_CARD_MINUTES"
```

一次调用依次启动关闭侧和指定开启侧，共用双卡锁和总时限。可选 `gdn`、`moe`、`both`，每次使用新前缀。启动、编译、采集及清理均占用预算，超时终止进程组。设备不空闲或首臂失败时不会启动下一臂。归档保留在配置的 `runs_dir` 中，失败目录不覆盖。命令不改当前版本，不提交共享记录，不产生正式票。

153 个诊断场景含短提示的 1 至 129 请求、长提示、分块尾部、混批和边界。所有请求暂停后一起入队，每例只有一轮贪心输出。实际调度步可能小于名义并发。实验开关只在固定版本的算子守卫内生效。计时要另起无探针进程。参见[共图和跨阶段反例](../tests/test_baseline_coverage.py)、[原件复核](../tests/test_baseline_range_cli.py)与[预算和失败恢复](../tests/test_baseline_probe.py)。

## 自动推进的范围

沿用 `promotion_evidence`、逐臂实测检查和 [逐卡 L4](../AGENTS.md#4-逐卡归因格式l4)。自动路径只接收可复算的独立复验。自复验、Quick、人工 CSV、文字 guard、缺少逐臂图和仍有反例的候选不能推进。旧的手动命令保留原契约。

首版仅支持固定 Decode 输入，FULL 图档位必须只覆盖一种有效行数。两卡、两臂每步须对应相同预期层数、图键和布局。图内可能共用多种填充输入、未知路径、不可区分的混合路径和缺少边界的开关保持关闭。该检查不推断其他负载的收益，也不创建分发策略。

### 可核验的源码守卫

保留独立复验工作区。静态检查只读源文件、Git 差异和登记表，不导入候选。以下两种守卫仍需同轮原件、相邻回退和独立评审。

- **整数行选择器**仅用于一维单位步长布局。单函数模块接收布尔开关和整数 `rows`，当且仅当开关打开且行数等于实测值时返回新路径名。其他行数返回原路径名。
- **单输入张量算子**支持在原函数的回退前插入一个带条件的直接返回。模块只有 `torch`、`CUDAGraphMode`、`get_forward_context`、`get_ascend_config` 的标准导入和一个双参数函数。依次核对开关、FULL、非空且统一的批描述、非空的 `attn_metadata`、无 Prefill、无推测掩码、有效 token 数、NPU、BF16 或 FP16、完整形状和 stride。命中时直接调用 `torch.ops._C_ascend` 的单输入算子。移除该分支后，模块语法树须与原版本一致。见[离线正例和反例](../tests/test_baseline_scope.py)。

新增守卫只能同时增加一个默认关闭的同名布尔配置字段。已登记的空补丁仅支持上述张量守卫，要求唯一目标、无别名、开关引用只在配置和目标内，两个文件均与原提交逐字节一致，关闭时直接回退到原 `torch.nn.functional` 单输入函数。宽范围分发、多文件融合和复杂回退继续阻断。

组合逐项匹配单项已验范围。预览拒绝覆盖已启用项的目标文件。切换、读取当前版本和回滚时逐项比对所有已批准守卫源码摘要。

自动复核复用归因中已绑定的两个逐卡 JSON 原件，身份、实测清单、模型、首轮请求、数值与逐步命中按 `evidence.activation_receipts` 检查。自动路径还读取以下实测信息，缺项即阻断。现有采集若不能生成这些信息，需先补充相应采集能力和新证据。不得根据计划、请求并发或手写判断填补旧原件。

| 逐卡原件位置 | 复核内容 |
| --- | --- |
| `B0.steps`、`B1.steps` | 原有逐步计数，以及每步实测的 `runtime_mode=FULL`、稳定 `graph_key`、正整数 `tokens` 与 `op_rows`、`unknown=0`、`layout` 中的 `shape`、`stride` 和 `dtype` |
| `boundaries` | 相邻有效行的范围外实测步骤。记录上述图、输入和布局字段。要求 `expected_layers>0`、`hits=0`、`fallback=expected_layers`、`B1_vs_B0=0`，两卡一致，非行维度和 stride 必须与启用样本一致，图键和档位一一对应，不能和目标共图 |
| Hub 独立评审 | 评审者核对实际源码守卫、图选择、原始证据与未覆盖输入回退。使用原 `review add` 记录低风险 `approve`、`--guard-check pass`，以 `--finding guard_sha256=<归因文件的完整 SHA256>` 绑定复核对象。单项取 `attribution.json`，组合逐项取本轮归因文件。不得自审，风险等级不为低、请求修改或守卫未通过的评审都会阻断 |

## 批准、诊断和恢复

确认用户明确批准目标版本、开关、证据和预算后，原样重复预览参数，追加 `--approve <approval_sha256>`。摘要用于防止误用过期计划，授权另行取得。不要将审批参数写入无人值守任务。

- 执行时对工作区根目录加互斥锁，重新核对计划。审批绑定解析后的工作区、锁、原件、引擎、宿主、Hub 和登记表目录，私有目录拒绝符号链接。尚未登记的单项在临时隔离副本调用原晋升入口，保留新工作区的登记和启用结果。共享 Hub、父工作区和原登记表不变。已有登记直接复用。
- 原 `advance-baseline` 生成工作区与 `baseline-source.json`，核对提交、父版本、完整补丁、开关、归因和环境。最后原子替换 `workspaces_dir/.current.json`。所有负载使用同一个版本。用 `python lab.py current inventory` 查看启用项，用 `python lab.py local v1 inventory` 查看历史版本。原始版本仍执行原命令。
- 若审批范围还包括一次后续采集，**预览时**就追加 `--profile <新编号> --max-starts 1 --max-card-minutes <正整数>`。启动和卡分钟预算默认为零。按双卡折算采集时限，保留清理时间。只在新版本隔离 Hub 上以同一工况执行一次 `profile --csv --msagent --discover`。采集、逐卡校验和诊断依次完成，发布到私有机会池后停止。发现结果不触发任务认领或下一轮开发。
- 采集在切换指针前完成。采集准备和快照在双卡锁外执行，工作区内 `.baseline-profile.json` 先预约唯一一次启动。双卡锁与启动受预算约束，`capture-cost.json` 记录双卡占用卡分钟上界和含准备的启动用时。启动失败或采集不全保留原版本，不能用同一批准重启。原始采集已完整落盘、摘要一致且尚未开始对齐时，原样重试可继续生成 `inputs.json`。部分对齐的输出需单独复核。诊断或发现中断时原样重试，重新核对 `inputs.json` 和原始 TP2 采集，跳过已完成步骤。版本已切换时，诊断中断保留该版本。
- 建版中断后，同一批准可复用已完整落盘且核对一致的工作区。异常、过期审批、残缺工作区或证据漂移均停止。用 `python lab.py baseline rollback` 预览退回最近通过复核的祖先，`skipped` 解释跳过的版本和原因，获批后用 `python lab.py baseline rollback --approve <回滚摘要>`。操作保留所有历史工作区。每次使用当前版本、后续推进或中断重试均从各层原始 Hub 复核独立票、否决、绑定和逐卡原件。继承依据失效时停止，获批后回滚，显式复现仍可使用原版本。
