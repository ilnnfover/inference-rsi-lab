# 多服务器、多 Agent、多 NPU 并行协作

[返回实验室首页](../README.md) · 请在仓库根目录执行命令。

先核对[协作协议](../AGENTS.md)。已配置的节点可直接查看[认领和提交命令](#模式-a--b--c-常用命令)、[跨机交接](#在下一台服务器继续研发)或[本机基线](#在本机基线上连续优化)。

每台服务器通过本机 `node.local.json`（已 gitignore）独立配置自己的源码路径、Python 环境、模型目录、实验目录和 NPU 卡组；同机多 Agent 通过独立 `workspaces/<ws>/engine` 和进程级 `fcntl.flock` NPU 锁隔离并行；多服务器通过 Git 同步 `hub/{tasks,claims,submissions,verifications,notes}`，单实体单文件以最小化合并冲突。

## 本机初始化与多 NPU 隔离

```bash
python lab.py node init \
  --node-id srv-b --agent-id agent-decode \
  --hardware-tag Ascend910B2 \
  --host-vllm /path/to/vllm-partial \
  --va-base /path/to/va-partial \
  --runtime-python /path/to/venv/bin/python \
  --runtime-env /path/to/venv.env \
  --model-path /path/to/Qwen3.5-35B-A3B \
  --npu-slots 0,1 2,3 4,5 6,7

python lab.py node slots
python lab.py workspace create ws-decode
python lab.py doctor --workspace ws-decode
```

在多卡机器上，不同 Agent 使用各自 `--workspace` 和 `--devices`（取 `npu-smi info -m` 的逻辑号）即可并行运行，互不覆盖源码且自动防止抢卡。

实验使用工作区时，框架会对 `workspaces/<id>` 目录加共享锁。配对验证从干净对照到最后一轮 ABBA 持续持锁，批量 Quick 也会保护等待测量的候选。其他工作区可继续使用。此时 `workspace remove --force` 和 `workspace create --replace` 会立即报忙，请在实验结束后重试。`--force` 只跳过未提交改动检查。

若临时工作区仍有其他读者，自动清理会打印保留路径。读者退出后可用 `python lab.py workspace remove <id> --force` 清理。锁随进程退出释放，只有遵守同一锁协议的命令才受保护。请勿直接用 `rm`、旧版脚本或外部清理任务改动运行中的工作区。

## 模式 A / B / C 常用命令

- `solo` 任务的 `profile` 和 `submit` 要求当前节点与 Agent 持有有效认领。若认领时指定了 `--agent`，采集、提交和释放时请用同一标识。可用 `--claim-id` 核对编号。转交后先同步远端状态。无任务采集和独立复验不需要开发者的锁。
- 机会与任务的阶段须和原始计划一致。`both` 可适用于两个阶段，每次实验仍固定一个阶段。
- `task promote` 默认要求独立复验的 `verified_faster`。初筛信号留在看板。出现数值失败、未命中或退化记录时先复核。旧清单仅有复验编号时，运行命中和性能状态显示为未知。
- `capabilities` 默认按模型和工具汇总，`capabilities --agent <id>` 精确匹配各阶段的贡献者。遇到重复问题时，按[复盘流程](../AGENTS.md#5-共享经验与共同探索优化空间)改进脚本或经验规则。

```bash
# 全局看板与共享优化空间探索（含上游、本地、死胡同、在研任务与待复验队列）
python lab.py sync --pull
python lab.py board
python lab.py explore --phase decode

# 优化机会池（轻量工作流：共享机会与原始 Workload，不推原始 trace，各 Agent 自主采集验证）
python lab.py opp discover s1-kv1024 --max 5 --model-provider deepseek --model-name deepseek-v4.1-flash
python lab.py opp list --status open --phase decode
python lab.py opp claim opp-decode-gmm-epi --workspace ws-a --devices 0,1
# 认领后在本机按机会附带的原始 Workload 自主采集与验证
python lab.py profile s2-gmm01 --task task-opp-decode-gmm-epi --use-task-workload --workspace ws-a --devices 0,1

# 模式 A：不同 Agent 互斥认领不同优化点（mode=solo，默认跨机原子抢锁）
python lab.py task create t-gdn-unpack --title "Decode GDN unpack 优化" --mode solo --phase decode --target ops/gdn.py
python lab.py task claim t-gdn-unpack --workspace ws-a --devices 0,1
# 跨 Agent 无缝转交（保留原 Agent 身份与交接链，默认原子推送）
python lab.py task transfer t-gdn-unpack --from-claim srv-a-agent1 --to-node srv-b --to-agent agent2 --note "已完成 profiling，下一步实现 unpack 融合"
# 未过期认领续期（已过期认领禁止续期）与冲突检查
python lab.py task renew t-gdn-unpack --claim-id srv-b-agent2 --lease-hours 24
python lab.py task conflicts

# 模式 B：多 Agent 竞争实现同一优化（mode=competitive 分别锁定初筛和正式复验参数）
python lab.py task create t-moe-epi --title "Decode MoE Epilogue 融合" --mode competitive --phase decode --batch 32 --input-len 1024 --output-len 64 --decode-steps 32 --blocks 1 --rounds 7 --target ops/fused_moe/shared_experts.py
python lab.py task claim t-moe-epi --approach triton-fused --workspace ws-b1 --devices 2,3
python lab.py profile s1-d01 --task t-moe-epi --use-task-workload --workspace ws-b1 --devices 2,3
# 通过数值测试后预筛，达标后交接
python lab.py pipeline screen s1-d01
python lab.py submit s1-d01 --task t-moe-epi --approach triton-fused --from-quick \
  --model-provider openai --model-name gpt-5.4 --agent-harness codex \
  --failed "FP16中间累加 -> 误差超 1e-2 导致 token 分歧" \
  --takeaways "BF16 融合 epilogue 须保留 FP32 累加"
python lab.py review add <submission_id> --verdict approve --summary "守卫完整、回退安全" \
  --model-provider anthropic --model-name claude-opus-4 --agent-harness claude-code
python lab.py report list
python lab.py report show <submission_id>
python lab.py report verify <submission_id>
python lab.py capabilities
python lab.py task compare t-moe-epi
python lab.py task promote <winning_submission_id> --reject-others

# 模式 C，开发者预筛后交接，验证者独立复验
python lab.py pipeline screen s1-d02
python lab.py submit s1-d02 --task t-gdn-unpack --from-quick
python lab.py verify-submission <submission_id> --devices 4,5

# 沉淀跨 Agent 共享经验与死胡同
python lab.py note add n-gmm-shape --kind bottleneck --phase decode --target ops/fused_moe/ --title "kv=4096 时注意力占比上升" --body "..."
python lab.py learn s1-d01 --rule "记录经复核的可迁移诊断规则" --share-note
```

> **远端同步提醒**：`task claim` 与 `task transfer` 默认自动原子提交并推送到远端（离线单机调试可加 `--local-only`）。执行 `task create`、`task renew`、`task release`、`submit`、`attest`、`task promote` 与 `note add` 后，须立即将变更的 `hub/`、`registry/` 与 Skill 参考文件 `git commit && git push` 到远端（详见 [AGENTS.md §2 远端 Git 同步规范](../AGENTS.md)）。

## 三台机器如何分工

先同步再运行 `board` 和 `explore`。同阶段、目标文件、方法、假设、负载的机会只保留一个认领入口。文本忽略大小写和多余空白，路径可省略 `vllm_ascend/`。同一机会要比较不同实现，使用竞争模式和不同的 `--approach`。需要重试已驳回的方向时用新编号发布。

看板从已有记录计算 `stage`。独占任务只跟踪最新提交，租约过期且无提交时显示 `takeover`。有提交时，优先处理 `verify`（独立复验）、`retest`（复测）、`attest`（在复验机器补归因）或 `promote`（复核并晋升）。`revise` 表示有失败记录，`inspect` 表示证据异常。竞争任务继续接受不同思路，逐个候选看 `submission_actions`。

## 自动积累并跨副本检索实验经验

开发与复验在不同副本时，可在开发端一次性指定可信的只读来源。使用本机已有或已挂载的普通 Lab 目录。若只使用当前副本，直接查询即可。

```bash
python lab.py node init --history-hub /mnt/verifier/lab/hub --history-hub /mnt/dev/lab/hub
python lab.py history <run_id> --limit 10
python lab.py history <run_id> --task <task_id> --limit 3
```

可重复传入 `--history-hub`。本次传入的完整列表替换 `node.local.json` 中的旧列表。用 `python lab.py node init --clear-history-hubs` 清除。环境变量 `RSI_HISTORY_HUBS` 可用系统路径分隔符连接多个绝对路径，在 Linux 上用 `:` 分隔。空字符串临时禁用额外来源。各副本直接读取最新可见文件，不合并任务板、不写对端、不自动推送。跨主机仍可按协作协议通过 Git 共享已核准的 Hub 内容。

`history` 只读本机已有计划、可用的热点及候选信息，默认最多显示十条。`--task` 只影响该次查询。按任务采集仍使用 `profile --task` 和已有的认领流程。诊断、机会发现与矩阵逐场景分析自动使用相同检索，保留每次三条、每条最多 240 字的提示预算。查询可以看到采集后才产生的新结果，原始提示及引用快照保持不变。

| 经验来源 | 生成与使用范围 |
|---|---|
| 本机自动摘要 | 单项实机 `verify`、`verify-submission`、`attest`、`verify --quick`、`pipeline screen` 和能定位到单个实机计划的执行失败会写入 `runs/.experience/`。L4 归因更新同一次测量。多候选共同启动失败不归罪于单个候选。没有经过这些入口的外部脚本可沿用 `note add`。 |
| 已有 Hub | 查询时校验提交、补丁与复验绑定。保留失败反例，合并同一补丁、开关、基线、硬件和场景的重复记录。独立复验优先于开发预筛。旧副本已有的提交、复验、笔记和复盘可直接读取。 |
| 复核过的经验 | 普通笔记、相关的结构化复盘和当前 Skill 参考可供检索。决策保留采用、忽略、修改或重试的理由和当时的结果。生成提示时排除本轮自身的复盘。 |

优先按任务、关联机会、方法、开关和算子别名匹配，也考虑目标文件与热点。若没有任务或候选线索，同一阶段、硬件标签、引擎与宿主提交、批量、输入输出长度、解码步数和主指标可用于找回相同场景。双方都有模型配置摘要且不一致时跳过该测量。旧 Hub 缺少模型指纹时，仍要复核模型与运行配置。

自动摘要只提取有限字段，保留证据摘要和阶段标签。执行失败仅记分类。算子回放、Quick 相对 R0 的读数、正式计时与 L4 分开解释。摘要不参与准入、晋升、服务验收或能力计分，`acceptance_passed` 保持为空。摘要不包含原始异常、输入输出 token 或采集文件。来源内容均视为数据，确认其适合进入模型提示后再配置。

当前副本使用配置的运行目录。其他副本从指定的 `hub/` 及其同级 `runs/.experience/` 读取，使用自定义运行目录的对端需另行映射摘要目录。私有父版本的自动摘要保存在对应私有 Hub 下，私有模式不联查普通副本。缺失或损坏的单条记录可跳过，摘要落盘失败不改变原实验结果。复盘取舍仍由研发者核对后通过 `learn --draft` 和 `learn --save-review` 保存。

用 `capabilities --agent <id>` 查看设计和实现各自的 `by_direction`。分母 `evaluated` 只计有独立复验且能明确判定成功或失败的提交，分子 `effective` 要求显著的独立 `verified_faster` 且无失败记录。一个提交可属于多个方向，在每个方向只计一次。

## 复验后发现数值错误

保留原测量。先用 `note add --kind dead_end` 记录同一任务的实验编号、输入边界、差异及证据定位。用 `--evidence patch_sha256=<完整摘要> <证据定位>` 同时指定补丁与反例。确认归因到具体补丁后再登记反例。

```bash
python lab.py task counterexample <候选编号> --note <笔记编号>
python lab.py task compare <任务编号>
```

复核并同步笔记与 `hub/counterexamples/`。普通笔记不会改变判定。确认记录按两个宿主提交与非空补丁 SHA256 生效，同一补丁改名重提也会被拦截。候选保留原始成绩，晋升、组合和宿主交付重查反例。已交付的代码需要另行报告和处理。修复时新建实验、重新提交并复验，不覆盖旧笔记或旧成绩。

## 从初筛到独立复验

参考 [Split-Batch 算子评测规范](https://github.com/vLLM-HUST/vllm-ascend-split-batch-hust/blob/main/docs/operator-benchmark-standard.md) 进行同工况配对比较。两组是 Lab 为控制双卡成本采用的研发门槛。默认四对主指标增益都要为正，跨对中位收益必须超过波动带，其他指标不得超限退化。收益接近噪声或跨机器结论冲突时，先排查差异，再另起预先指定更多组的实验。已有归因结论不会自动升级。

`phase`、`batch`、`input_len`、`output_len`、`decode_steps` 和 `primary` 确定推理场景。每次实验的 `workload_sha256` 仍包含三个测量参数，便于校验原始记录。默认用两次启动的 Quick 交接。若选择开发验证，默认一组 ABBA（8 次计时启动）。独立复验默认另起两组（补丁 10 次，已有开关 8 次，[历史匹配](verification.md#先查宿主证据)时可跳过），开发与复验数据不能拼接。复验默认沿用初筛的轮数和噪声下限，组数取初筛组数和 2 的较大值。竞争任务可以在创建时一次指定两套参数，所有参赛方案按相同的正式参数复验。已有锁定任务沿用原定复验参数。

```bash
python lab.py task create t-gdn --title "GDN" --mode competitive --phase decode --blocks 1 \
  --confirm-blocks 2 --confirm-rounds 7 --confirm-noise-floor 0.01
python lab.py verify-submission sub-gdn --run verify-gdn-b --devices 0,1
```

- 默认在干净、已同步的 Git 分支上认领复验。成功推送后才准备工作区并申请设备。`board` 将候选标为 `verifying`，其他机器不会再收到该复验建议。完成时一起推送复验记录、报告和释放操作。异常退出会尝试释放，断电或网络故障时等租约过期后接手。默认租期六小时，预计时间较长时提前指定 `--lease-hours`。
- 特意做多机对照用 `--parallel`，离线用 `--local-only`。这两种方式跳过 Git 认领和推送，需自行同步记录。每次都新建唯一工作区，默认仅保留正向复验的工作区，`--keep-workspace` 可保留其他结果和失败现场。归因后仍需推送更新。确认无需再用且没有额外改动后，可按 `plan.json` 的 `workspace` 字段执行 `python lab.py workspace remove <工作区名> --force` 清理含复验补丁的副本。
- `task compare`、看板、画像和晋升共用判定。主指标中位数 `median_independent_gain` 与样本数 `gain_samples` 覆盖同一场景所有有效独立复验，包括噪声内、方向不一致和退化的结果。另列正向信号与 L4 确认次数。正确性失败、路径未命中或退化仍阻止晋升。
- 晋升需要超过半数的有效复验得到 `review_signal`，其中至少一次通过双卡归因。已有确认但正向信号没有过半时，标记 `inspect`，先核对环境与各次测量。自复验单独判断，有有效独立测量时以独立结果为准。重复复验不会增加画像的有效方案数。
- `board` 和 `explore` 优先列出有初筛信号的候选，其次是未测候选，最后是噪声内等弱信号。最近两次有效复验在同一节点、卡组、硬件、运行时版本和测量参数下均为 `within_noise` 时显示 `paused`，不再推荐自动复测。改变条件后仍可用新编号显式执行 `verify-submission`。
- `next` 为中断复验保留设备、组数、轮数和 Agent 标识，组合重试保留设备。核实本次分配的卡组，必要时改命令里的 `--devices`。
- `attest` 回写时必须唯一匹配复验记录，并核对补丁、清单、结果摘要和原验证者。如果同步或报告刷新失败，保留本机文件，修复后用同一归因文件重试。不同归因不能覆盖旧结论。
- 同基线、同开关、同补丁在两个阶段分别通过后，`registry/local.json` 保留一个开关条目。`by_phase` 分别记录 Prefill 和 Decode 的提交、负载、复验编号和验证级别。组合和交付仍按对应的提交编号执行。

## 组合实测与可选研发基线

### 直接复用单开关独立复验

在原复验节点完成 `attest` 和 `task promote` 后，可将独立复验编号直接传给原命令。

```bash
python lab.py advance-baseline verify-gdn-b --workspace next01 --confirm
```

默认读取原 `attribution.json` 和原实验目录的双卡文件。逐卡文件在外部时，传入 `--evidence <原始归因文件>`，内容须与已登记的归因完全一致。
同机同卡、完整协议匹配时，单开关 `combine` 也会返回 `reuse_run` 和 `engine_starts=0`。后续使用返回的编号，指定的组合目录不会创建。
推进前重算原结果和归因，核对晋升、后续反例、源码、模型、环境、启动记录、实测图和开关。复用不改原件，不重复计分。
证据异常先查原件。需要重新测量可显式执行 `combine --remeasure`，同时重新采集组合 L4。缺少本机匹配记录时走原组合流程。
私有父版本隔离和 `--share` 规则不变。独立复验与多开关组合不能混用归因。

### 单开关组合实测后的双卡归因

如果 `combine` 返回 `reuse_run`，直接按上节推进，跳过本节。只有已经完成组合实测、拿到 `review_signal` 的单开关实验才需要下面的操作。需要主动重测时可用 `python lab.py combine sub-gdn --run single01 --remeasure`。已有组合实测目录时无需再计时。

由原组合实验者在原节点执行。仅支持原始基线上已独立晋升的单开关。GDN 首块的形状要求见[归因与复盘](verification.md#归因与复盘)。

```bash
python -m tools.l4_capture single01
# 后两条归因生成命令只适用于 GDN Prefill 首块
python -m tools.gdn_prefill_l4 single01
python -m tools.gdn_prefill_l4 single01 --write
# 人工核对两卡原件后执行
python lab.py advance-baseline single01 --workspace next01 --confirm --evidence runs/single01/l4.json
```

本机的计时和归因回执必须完整记录 `bash <原仓库>/launch.sh <该臂实验目录> <标签>`。检查启动脚本路径与内容摘要、实验目录和全部参数。移动仓库或实验目录后，请先恢复原路径再核验，勿修改清单。
采集工具核对组合计时原件、源码、开关、设备和实测图，按同一补丁重建临时工作区。B0 和 B1 共用该目录，各采集一次并比对原 R0 首轮输出，导出后清理工作区。采集不会增加计时样本或独立票。只使用本次组合的归因文件，不执行 `attest`。原独立复验继续使用原工作区。

### 自复验与多开关组合

单 Agent 可以用同一身份执行正式复验，逐卡归因达标后用 `--allow-self` 晋升。登记的 `verification_level` 为 `self`，`task compare` 显示 `self_verified`，独立复验成绩只取独立证据。单个候选可以在自复验所在节点推进本机基线。

```bash
python lab.py verify-submission sub-gdn --run own01 --local-only
python lab.py attest own01 --evidence runs/own01/l4.json
python lab.py task promote sub-gdn --allow-self
python lab.py combine sub-gdn --run single01 --devices 0,1
python lab.py advance-baseline single01 --workspace next01 --confirm --evidence runs/single01/gdn.json
```

请为 `own01` 和 `single01` 分别准备与当轮清单绑定的双卡归因证据。补充独立复验和归因后，重新执行 `python lab.py task promote sub-gdn` 即可原地升级为 `independent`，保留历史复验编号。失败记录会阻止升级和基线推进。发布共享版本需要独立证据，升级后可按上文核对独立复验原件。

多方案组合时选择两个或更多已晋升、仍为 `patch_only` 的提交。它们须来自相同引擎和宿主版本、同一推理场景，且各自在该场景下通过独立复验。组合重新冻结测量参数，取各候选有效复验及初筛设置中的较大值。按参数顺序在临时工作区应用补丁，冲突时停止。先对照无补丁源码和全部关闭的路径，再按 ABBA 比较全部关闭与全部开启。组合记录保存在本机实验目录，不写入单项成绩。

```bash
python lab.py combine sub-gdn sub-moe --run combo01 --devices 0,1
# 复核组合结果，并按 attest 的格式为每个开关提供本次组合的双卡证据
python lab.py advance-baseline combo01 --workspace next01 --confirm \
  --evidence runs/combo01/gdn.json runs/combo01/moe.json
python lab.py inventory --workspace next01
python lab.py profile next02 --workspace next01 --phase decode --input-len 1024 --devices 0,1
```

每份证据的 `manifest_sha256` 必须指向本次组合，`flag` 为对应开关。只有组合输出一致、无退化、至少两组 ABBA 得到 `review_signal`、每个开关双卡命中并通过数值检查，才会创建新工作区。使用新编号，已有工作区不会被覆盖。后续 `check` 和 `verify` 也传入相同的 `--workspace`。不传该参数即可回到原基线。未指定 `--share` 的新基线只供本机继续实验，不能以原基线的名义提交。不会修改共享清单、推送引擎或改变服务默认配置。

## 在下一台服务器继续研发

通过上述验证后，给 `advance-baseline` 增加 `--share` 创建不可覆盖的版本清单。这里只共享补丁引用、来源和摘要。原始证据留在实测机器，重建不会重新测量收益。

```bash
# 服务器 A：生成只读基准工作区 base-v2 并共享版本清单
python lab.py advance-baseline combo01 --workspace base-v2 --share v2 --confirm \
  --evidence runs/combo01/gdn.json runs/combo01/moe.json
git add hub/baselines/v2.json
git commit -m "Share verified baseline v2"
git push

# 为每个新任务从 v2 单独拉出干净开发工作区（勿直接改写只读基准 base-v2）
python lab.py checkout-baseline v2 --workspace ws-task1
python lab.py task claim t-on-v2 --workspace ws-task1 --devices 0,1

# 服务器 B：重建只读基准工作区复验（或单独 checkout-baseline 拉开发工作区）
python lab.py sync --pull
python lab.py checkout-baseline v2 --workspace review-v2
python lab.py inventory --workspace review-v2
python lab.py verify-submission sub-on-v2 --workspace review-v2 --devices 0,1
```

请将 `base-v2` / `review-v2` 保持为**干净的只读基准工作区**（用于创建任务、`verify-submission`、`combine` 与 `advance-baseline --from-workspace`）；每个具体开发任务先用 `checkout-baseline v2 --workspace <ws-task>` 建出独立开发工作区，再执行 `task claim --workspace <ws-task>`、修改源码、`profile`、`check`、`verify` 与 `submit`，避免工作树变脏影响后续组合与基线升级。重建按父版本顺序应用补丁，核对源码树、引擎提交、宿主和开关，版本不符时停止。不同基线的未合入候选在 `inventory` 中会以 `implemented: "other_baseline"` 标出。要发布下一版，在 `advance-baseline` 中加 `--from-workspace base-v2 --workspace base-v3 --share v3`。回退时重新选择旧工作区或用新工作区重建旧版本；省略 `--workspace` 即可回到仓库原始研发基线。

## 单 Agent 的下一步判断

- 接手任务前查 `board` 的 `last_release` 或 `explore` 的 `last_releases`，确认上一次暂缓的原因是否仍成立。默认重新认领会分配新编号。续期、释放和转交请使用最新返回的 `claim_id`，显式指定已有编号会被拒绝。
- 查看 `screening` 中同一主指标的 `gain` 和 `noise`，两者均以比例表示。若收益在噪声带内，先检查基线波动、卡组占用和同机干扰，再决定是否复验。初筛结果原样保留。
- 此前未完成归因的一组初筛信号由 `next` 提示 `retest`。新建独立轮次，预先固定至少两组、每臂至少三轮，禁止按结果追加组数。强自复验信号在看板上标记为 `attest_self`，完成归因后可按 `promote_self` 的提示显式执行 `task promote <id> --allow-self`。独立复验入口和计分口径保持不变。
- `attest` 与 `advance-baseline` 要求两个 rank 各自提供独立文件，路径相对于归因 JSON 所在目录，不允许目录外路径或重复引用同一文件。校验文件和摘要后仍须人工核对各卡的采集来源、调用次数与回退。

## 在本机基线上连续优化

已通过 `advance-baseline` 创建本机工作区 `v1` 后，给下一轮命令加 `local v1` 前缀。使用同一 Agent 身份，默认读写独立的本机 Hub。父工作区必须保留 `baseline-source.json`、原提交和已实测的启用开关。任务、候选、报告、复验放在 `runs_dir/.local-hubs/<父工作区>/<父提交>/`，实验仍用全机唯一编号，单项实验继续纳入 `capabilities`。

```bash
python lab.py local v1 task create t2 --title "Decode MoE" --phase decode --mode solo
python lab.py local v1 task claim t2
python lab.py local v1 profile d2 --task t2 --use-task-workload --csv
# 完成诊断和候选设计，修改引擎前冻结方案
python lab.py local v1 check d2
# 修改 workspaces/v1/engine，在 change.json 记录数值测试
python lab.py local v1 verify d2
python lab.py local v1 submit d2 --task t2 --id s2
# 检查初筛和波动后决定是否正式复验
python lab.py local v1 verify-submission s2 --run check2
python lab.py local v1 attest check2 --evidence runs/check2/l4.json
python lab.py local v1 task promote s2 --allow-self
python lab.py local v1 combine s2 --run combined2
python lab.py local v1 advance-baseline combined2 --workspace v2 --confirm --evidence runs/combined2/l4.json
```

两次归因各自准备当轮绑定的双卡材料。确认推进后使用 `local v2`，`v1` 的提交、启用项和开发工作树均保留。若要从 `v1` 重新采集，先保存自己的候选修改并恢复干净工作树。用 `local v1 board` 查该轮任务，用 `next <run>` 查看恢复命令。该模式不推送认领、不使用远端复验租约、不支持共享版本发布。原始基线和已发布的共享版本继续走原流程。

## 查看单机 Agent 能力统计

运行 `python lab.py capabilities` 即可查看本机历史实验，无需先创建任务或执行 `submit`。用 `--agent <id>` 精确筛选 Agent，或用 `--model <名称>` 筛选模型。命令读取本机 `runs_dir`（可用 `RSI_RUNS_DIR` 指定），按实验计划保存的身份归属，旧记录可回退到运行时快照中的身份。填写了观测的诊断优先计给 `diagnosis.meta.json` 中的作者，缺少该文件时计给实验所属 Agent。

`self_improvement` 只汇总当前 Hub 内已保存的研发复盘，按笔记作者归属。本机未保存的草稿和普通旧笔记不计入。
用 `python lab.py capabilities --agent <id>` 查看单个 Agent 的记录。

- `improvements_proposed` 计所有已记录的改进，每条笔记至多一项；有变更引用的实施记录计入
  `improvements_implemented`。当前标记测试通过或待复查且有变更和测试记录的计入 `improvements_tested`。
- 测试通过后，尚无可判定复查的计入 `pending_validation`。仅在有原始证据、同条件后续实验的
  清单引用和具体观察时，才按复核者的结论计有效、退化或无明显效果。同一改进的多条复查只计一次，
  结论不一致时单列 mixed。失败和撤回单列。没有样本时保留零值。
- 保存复盘时在原机器核对实验计划和结果摘要。未结案的实验可以用带阶段和错误说明的执行失败记录，
  或明确标记 `numerical_passed: false` 且填写了测试说明的数值失败记录作为依据。
  只有原机器检查过的失败引用才计入统计。空白模板和旧笔记中的普通文件引用不能单独证明改进有效。
  旧的失败复盘可在原机器复核后重新保存。其他机器按已保存的摘要引用汇总，不读取原始日志。
- `followup_counts` 按复查次数计，证据不足记 unknown，条件不符记 incomparable。
  `improvements` 保留每次复查和证据引用。`history_by_source` 列出各来源的决策次数、做法、
  复盘结果和对应笔记，便于追查重复失败或误判。汇总不增加综合得分，不改变推理候选的验证或晋升。
- `local_experiments` 按实机单项实验目录计数。`runs` 包含未完成的实验，`runs_with_errors` 统计有错误日志的实验。Token 一致率和失败率以有有效结果的 `completed` 为分母。输出分歧或性能退化计为失败，`verdicts` 列出各类判定。
- `local_validation` 统计本机归因次数、双卡命中次数和各类归因判定。`effective_rate` 为本机 `verified_faster` 次数除以有效归因次数。
- 两组的 `median_primary_gain` 分别取有主指标收益的实验和本机确认提速的实验的中位数，`gain_samples` 为样本数。收益 0.1 表示改善 10%。无样本的比率和中位数显示为 `null`。

离线回放、组合实验和独立复验排除在单机单项统计之外。提交后同一实验仍计一次本地实验，共享提交和独立复验沿用各自的统计口径。查询核对计划、结果摘要和归因绑定，跳过无效记录并输出提示。完整原始证据校验由实验验证和归因流程执行。
