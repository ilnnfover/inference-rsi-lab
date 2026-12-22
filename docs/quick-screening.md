# 算子回放与 Quick 预筛

[返回实验室首页](../README.md) · 请在仓库根目录执行命令。

从[研发补丁到独立复验](verification.md#从研发补丁到独立复验)了解预筛和提交顺序。这里的 `$submission_id` 是待复验的提交编号。按需选择[单步算子回放](#单步算子回放)、[多负载预筛](#同一补丁的多负载预筛)或[成本分析](#核算-quick-的成本和漏检风险)。

## 按算子证据选择固定场景

`pipeline plan` 只读预览，不启动模型或申请设备锁。默认从本机运行目录下的
`.operator-lab/*` 和 `.pipeline/trial-*/candidate-*/replay` 查找已用
[Operator Lab](operator_lab/README.md) 的 `fit` 冻结发现集的实验。
`pipeline screen` 在登记前用相同参数重新规划。可以把预览的 `selection_sha256` 传给它，
在来源、场景顺序、图选项或规划代码变化时停止。

```bash
# 默认自动查找
python lab.py pipeline plan d01 --limit 3
# 锁定已核验的来源，先预览，再用这次预览的摘要执行
root=runs/.operator-lab/gdn01-explore
python lab.py pipeline plan d01 --evidence-root "$root" --limit 3
python lab.py pipeline screen d01 --evidence-root "$root" --limit 3 \
    --expect-selection-sha256 "${selection_sha256:?填入上一步的 selection_sha256}"
```

`--evidence-root` 可以重复。目录适用于全部候选，`--evidence-root d01="$root"` 只指定 d01，
其他候选继续自动查找。指定来源须可复算，损坏、身份冲突或原件缺失会报错，显式选场景也一样。
自动查找先核对批次冻结的计划摘要，冲突时报错。再跳过其他算子、其他环境或缺少双卡环境绑定的归档，
在 `skipped_evidence` 列出原因。当前 MM-AllReduce 回放未记录双卡环境绑定，不参与覆盖计权。
同一身份的原件、发现集、留出集或补测父链损坏时，预览与执行均在登记前报错。
不同算子基线、推导布局设置或回放图模式不能混合计权。
没有可用映射时使用 `selection_source=keyword_fallback`。用 `--cases D3 D7` 可固定对照及顺序，
这时标为 `explicit`。自动模式的 `--limit` 包含原实验，不能与 `--cases` 同时用。

- 根据原始负载的阶段、批量、输入输出长度和 Decode 步数匹配 P1–P3、D1–D7。
  复核采集清单、执行环境、提交、基线、设备映射和实测图档位，再从双卡原件重新提取 occurrence，
  对照批次清单和发现集复算路由。实测 GDN 同时核对原始构建回执，已有留出策略也要通过审计。
  补测子批次只参与父链核验，不增加生产调用次数。M1/M2 仅用于动态诊断。
- 自动选点标为 `evidence`。先比较能新增覆盖的反例、实测共图冲突与守卫边界数量，
  再比较新增覆盖的基线微秒数。真实行数取自算子窗口，推导布局和未知图键不能证明共图。
  同一 case 只算一次，按去重原件的业务调用次数乘发现集逐轮较慢卡的每次调用耗时中位数，
  多次可比发现取各次中位数的中位数。无可比计时的 case 保留空的 `median_ref_us`，不增加时间权重。
- 查看 `candidates` 各项的 `workloads[].new_cases`、`priority_tags`、`new_baseline_us` 和
  `selection_reason`。候选的 `covered_cases`、`uncovered_cases`、`skipped` 对应本次所选场景。
  `evidence_summary` 给出来源摘要、场景映射和路由缺口。`budget` 单列引擎启动费用。
  本轮预筛新产生的发现集只参与后续计划。历史 `pipeline report` 从 trial 内的冻结记录复算。

[离线 D4 回归样例](../tests/test_dev_pipeline_coverage.py)固定原实验和两个对照，共用 R0、B1 两次启动。
在同一份双卡夹具上按原关键词顺序和新规则核算覆盖量。

| 选点方式 | 原场景与对照 | 覆盖的实际行数 | 覆盖基线时间 |
| --- | --- | --- | ---: |
| 原关键词顺序 | D4、D1、D2 | 32、1、16 | 1,120 μs |
| 归档证据 | D4、D5、D3 | 32、128、24 | 2,400 μs |

D2 的 8 个请求对应 16 个实测行。新顺序补到 128 行守卫上界与 24 行退化点，移出 1 行和 16 行。
表中时间是夹具中覆盖的算子基线量。预筛、整机提速和同预算 RSI-L3 效果需分别实测。

## 在认领前检查复验状态和启动预算

`pipeline confirm` 在申请租约、创建复验目录或占卡前检查当前提交、验证者身份及 Hub 记录。
先同步最新状态，再用 `--preview` 查看建议。预览只读本机快照，不保留租约或修改原工作区。
执行时重新检查，远端并发认领仍由 `--claim` 的 Git 推送仲裁。

```bash
python lab.py sync --pull
python lab.py pipeline confirm "$submission_id" --devices 0,1 --run v01 --preview
# 如果验证节点已有 tools.quick_submissions 生成的批次，再加 --quick-batch 复算
# batch 为提交预筛打印的完整批次目录，共享批次也传顶层目录
python lab.py pipeline confirm "$submission_id" --devices 0,1 --run v01 --quick-batch "$batch" --preview
# 执行时会重新核对证据。若建议暂缓，可显式加 --audit 抽检
python lab.py pipeline confirm "$submission_id" --devices 0,1 --quick-batch "$batch" --claim --run v01
```

`stage` 显示任务当前阶段，`independent` 表示当前验证者能否提供独立结果。是否安排本轮看 `recommendation` 和 `planned_starts`。
已有自验正向信号时，其他验证者仍可独立复验。被替代的独占任务提交、已关闭任务、正在复验、
等待独立结果归因、等待晋升、已独立晋升或需排查的提交会列出 `blocked_by` 并将本次预算置零。
多方案竞争任务分别判断每个提交。看板、`next`、预览和直接复验使用同一份提交状态。认领时在申请租约前、
实际创建实验目录前各核对一次。离线与显式并行模式无需认领，只在创建前核对一次。已经进入归因或晋升的独立结果不再重复计时，自验可由其他验证者补足独立证据。
`paused` 或有效复验票数冲突的 `inspect` 经排查后，可用 `verify-submission` 配合新 `--run` 和
`--recheck-reason '条件变化及依据'` 做人工复测，原因写入正式计划。该选项不能覆盖数值异常、损坏的证据、
失败记录、已关闭或被替代的提交。显式 `--parallel` 只允许不同验证者并行，仍检查提交状态。

所有复验入口都会检查本地目录以及同一提交在 Hub 中的验证编号和实验编号。即使本机没有原始实验目录，
也不能覆盖远端同步来的记录或让 L4 归因对应多个结果。编号冲突时请先核对已有结果。

指定批次时按提交编号复算逐请求记录，同一补丁的不同场景分别决策。可重复传入 `--quick-batch` 指定多次观测，
每批都须包含该提交。只使用明确指定的批次，请一并提供有冲突的观测。脚本、运行环境、设备顺序、
提交补丁、负载和基线必须匹配。按本次复验选定的 Hub 核对每个提交的补丁。缺少原始记录、复制同一次启动或摘要与复算不符时停止。
Quick 批次还须提供匹配的插件配置与继承开关摘要。缺少这些信息的旧批次仍可离线核算历史成本，不能用于放行复验。

- `confirm` 表示当前阶段允许复验。若指定预筛批次，还需至少一次可比收益超过预筛与正式噪声下限中的较小值。
- `defer` 表示指定批次的可比观测均未超过阈值。未指定批次时，开发结果为 `within_noise` 或 `needs_retest` 的首次复验、最近一次有效独立复验在相同正式负载下为 `within_noise` 的复测也会暂缓。参考 `defer_reason`、`screening` 和 `latest_independent` 排查。补充可比的正向 `--quick-batch` 或显式加 `--audit` 抽检，可恢复完整复验。
- `blocked` 表示当前阶段不适合复验，或存在输出分歧、图配置或顺序不可比、共享基线漂移或已知失败。`--audit` 只用于抽检 `defer`，不会绕过这些检查。

`latest_independent` 只取与本次正式负载完全匹配的最近一次有效独立结果。不同 ABBA 组数、轮数或噪声下限的复验不会覆盖彼此的暂缓依据。原有失败否决和晋升投票仍检查全部相关记录。
`formal_starts` 是原任务完整复验的启动数，`planned_starts` 是按本次建议和抽检选项安排的启动数。
两个执行入口都支持 `--quick-batch` 和 `--audit`。复验计划的 `confirmation_decision` 保存调度依据。人工复测另记 `recheck_reason`。
`board` 的 `mode_c_verification_queue` 只列可直接安排的独立验证。暂缓项仍见 `submission_actions`，首次复验与复测预算分列。
纯代码交接提示 `quick_suggested`，可按预算直接复验。已有有效 Quick 交接无需再跑 Quick。
`observed_batch_starts` 和 `observed_batch_card_minutes` 只汇总传入的整批历史成本，不计入本轮新增预算。

例如同一补丁两个场景共用 2 次 Quick 启动，若一项进入两组 ABBA 复验、一项暂缓，共计划 14 次启动。
两个场景直接完整复验共需 24 次。若两项都复验，连同预筛则需 26 次。同一批次的 `batch_card_minutes`
按 `batch_id` 只计一次。预筛信号可能漏检，需结合抽检检查，不能作为正式结论或修改晋升票数。

## 单步算子回放

`tools.subgraph_replay` 从固定 BF16 TP2 采集提取一个双卡对齐步，默认只读。用 `--step` 指定从 1 开始的步序号，省略 `--op` 时要求五项均有完整证据。缺少逐请求分块的旧 Prefill 采集、推测解码、无法核对的形状或缺失的算子调用都会停止回放。

```bash
python -m tools.subgraph_replay runs/fixed01-D3 --op gdn attention --step 1
python -m tools.subgraph_replay runs/fixed01-P1 --op gdn moe_router rmsnorm rope attention --execute
python -m tools.subgraph_replay runs/fixed01-D3 --op rmsnorm --candidate ./candidate.py --execute
```

| 选项 | 回放内容和限制 |
|---|---|
| `gdn` | Prefill 的 ChunkGatedDeltaRule 或 Decode 的 RecurrentGatedDeltaRule。按请求重新构造长度和索引，校验输出及完整状态。每次调用前还原 Decode 状态，拒绝填充行。 |
| `moe_router` | FP32、256 专家、Top-8，返回权重和整数专家编号。 |
| `rmsnorm` | BF16 AddRmsNormBias，返回归一化输出、逆均方根及残差和。 |
| `rope` | 仅回放查询的 64 维旋转部分。从同一步 Attention 提取 8 个 256 维查询头，按固定模型的 0.25 比例取旋转宽度。未覆盖完整融合内核和真实位置。 |
| `attention` | TND FusedInferAttentionScore，按实际上下文构造连续 K/V 或紧凑的分页 KV 表，拒绝填充行。 |

双卡执行需要采集时的干净引擎和宿主提交、相同模型配置及可用设备锁。两个 rank 分别用固定种子生成连续合成张量，无需加载模型权重。原始形状、类型、格式和可用的 stride 保存在 `replay.json`，缺失的 stride 记为 `null`。未重建实际权重、张量值、缓存布局、通信和整图调度。

只执行基线时检查输出有限且可重复。可选的 `--candidate` 会在本机执行 Python 代码，仅使用可信文件。按 [参考实现](../tools/subgraph_replay_worker.py) 的参数和返回元组实现 `run(case, inputs)`。例如下列同实现对照可验证 RMSNorm 接口。

```python
import torch_npu

def run(case, inputs):
    return torch_npu.npu_add_rms_norm(inputs["x"], inputs["residual"], inputs["gamma"], epsilon=1e-6)
```

预热后交替顺序计时 8 轮，比较完整输出，整数要求精确一致。计时包含 Python 调用和设备同步，数值检查在计时外。结果在 `runs/.operator-replay/subgraph-*/`，按每个实现两卡中较慢的中位时间报告微秒数。仅用于定位和筛选，`acceptance_passed` 始终为空。提交、Quick 交接与独立复验仍走原流程。

## 在预筛前回放 MM-AllReduce 子图

用同一补丁的历史提交和本机双卡采集做影子评估。每个 `--case` 指定一个提交编号和一份对应的 live 采集目录，允许单独测一个阶段。下例中的采集只保存在采集机器上，换机时需提供与提交基线和负载哈希一致的本机数据。

Prefill 回放按逻辑步核对两卡的调度内容，允许本地步号和时间戳不同。缺少 `profile_rounds` 或逐请求 `prefill_chunks` 的旧采集无法证明完整覆盖，需新建编号重新采集。请保留旧证据原件。

```bash
prefix=coder-user-hust-lss-auto-88767b8df-nljjg-r
python -m tools.operator_replay --devices 0,1 \
  --case "$prefix-prefill-comm-01" runs/p02 \
  --case "$prefix-decode-mmar-01" runs/s01-kv1024
```

- 加 `--extract-only` 仅校验提交、采集摘要和双卡逻辑步，写出 `runs/.operator-replay/trial-*/replay.json`，不占卡。当前仅支持固定 Qwen3.5-35B-A3B BF16 TP2 的 `qwen35_mm_allreduce_fused`。每步每卡要有 40 对相邻、同模型的 MatMulV2/V3 和 AllReduce，记录调度 token 数和实际执行行数。采集未提供原始 stride，使用固定种子的连续 ND 合成输入。依赖真实 stride、权重、路由、跨层状态或缺失上下文时直接跑整机。
- 双卡模式在临时工作区应用提交补丁，直接设置通信域和布局标志，调用候选层的 forward。检查融合调用、强制关闭布局标志后的回退和 BF16 数值，再改变输入验证 NPUGraph 重放。基线用普通线性层计算加 HCCL AllReduce。该测试不覆盖模型初始化、开关传递、整图编译、通信重叠或逐请求 token 一致性。
- `rank-*.json` 保留原始计时，每轮取双卡较慢值。`summary.json` 按形状报告配对中位增益，并按实际调用次数加权两侧耗时中位数来估算子图增益。只与历史开发信号比较方向，噪声、token 分歧和缺少结论的样本归为 `unknown`。所有样本仍需整机验证。超时或失败时检查 `failures.jsonl` 和 `rank-*.log`。双卡运行的 `cost.json` 记录持锁卡分钟，计入失败和复测。没有避免整机启动时，这些都是额外开销。

## 可选的双臂预筛

完成 check 和数值测试后，可先执行 `python lab.py verify d01 --quick`，需要工作区时沿用
`--workspace`。每次在同一组卡上独立启动干净的 R0 和开启补丁的首个 B1，沿用原负载、
轮数（默认 7）、输入和设备锁。每次输出到新的 `runs/.quick/d01/trial-*/`，失败日志也留在这里。

`quick.json` 中 `gain_vs_R0` 是主指标的配对中位增益（0.02 表示快 2%），包含补丁本身的影响。
token 不一致会提前停止，此时增益为空。单对结果只能帮助排错和排序，不能据此永久淘汰候选。
需要结论时用同一编号重新执行普通 `verify`，完整重测所有臂。预筛不生成正式清单、能力记录或验收证据。

评估预筛是否省卡时，统计整批候选的预筛、失败早停和完整复验，包括对低收益候选的抽查。
`pair_card_minutes` 只覆盖两臂及臂间检查。若所有候选都进入完整复验，预筛会额外消耗两次启动。

有完整的本机开发实验和对应提交时，可以离线复算同一批候选。以下命令不启动引擎，目录须包含绑定到提交的原始证据。

```bash
prefix=coder-user-hust-lss-auto-88767b8df-nljjg-r
python -m tools.quick_history \
  --case "$prefix-gdn-prefill-01" runs/r-gdn-prefill-01 \
  --case "$prefix-prefill-comm-01" runs/r-prefill-comm-01 \
  --case "$prefix-decode-mmar-01" runs/r-decode-mmar-01 \
  --case "$prefix-bf16-nz-01" runs/r-bf16-nz-01
```

工具校验提交摘要、清单和全轮结果，取每个实验的 R0 与首个 B1 作回顾性对照。两次启动之间隔着其他臂，无法复现一次独立 Quick 的缓存和调度状态。
按两次进程耗时估算新增双卡分钟，分别列出暂缓后全部抽查和完全不抽查的成本，不含臂间空档。暂缓条件分别按增益不超过负噪声下限、增益不超过正噪声下限模拟。
`review_signal` 只表示开发信号，噪声内的结果保持未定。不能从这些估算推断正式漏检率、实际净节省或改变验证顺序。

## 同一补丁的多负载预筛

已提交的同一补丁如果需要在多个负载上预筛，可以让每个进程顺序完成整组负载。以两个阶段为例，分别预筛要启动四次，合并后只启动两次。先查看本地看板的待复验分组，再按希望的执行顺序指定同一组里的提交编号。

```bash
python -m tools.quick_submissions --list
python -m tools.quick_submissions --devices 0,1 \
  coder-user-hust-lss-auto-88767b8df-nljjg-r-hccl-aiv-pre-01 \
  coder-user-hust-lss-auto-88767b8df-nljjg-r-hccl-aiv-dec-02
```

- 工具复核提交绑定、基线、开关、补丁 SHA256 和数值测试声明。新提交同时绑定内嵌的诊断、变更和评审内容。旧提交按原有写入格式及常见的紧凑、单行和缩进 JSON 格式尝试还原文件字节，仍须精确匹配原始 SHA256。缺少绑定或无法还原摘要时拒绝预筛，需从原始实验文件重新提交。只接受同一基线、相同开关和完全相同的补丁。使用隔离工作区，全程持有本机 TP2 锁。不会认领共享复验任务或写入 Hub。
- 干净 R0 和开启补丁的 B1 各自只创建一次引擎，两者的进程和编译缓存独立。进程内复用权重、编译结果和图，不在运行中切换开关。每个负载保留原批量、长度和轮次，单独预热、记录请求和计时。关闭前缀缓存，转换负载前要求 KV 块可释放，失败即停止。
- 输出目录为 `runs/.quick/submissions/trial-*/`。按参数顺序从 `0/` 开始分存逐轮 JSONL，`quick.json` 按负载分别报告主指标和逐请求 token 分歧。有分歧的负载提前结束且增益为空。重复使用引擎可能引入顺序效应，单对结果仅供排错与排序。正式独立复验仍需对每份提交分别执行完整 `verify-submission`。
- 对输出目录运行 `python -m tools.startup <目录>`。完整两臂的 `estimated_avoided_init_s` 按两次实测引擎初始化耗时之和乘以负载数减一估算，假定分开启动的初始化成本相同。该估算不含导入、退出和额外的默认配置对照。使用 `--check-text-only` 时，启动报告会将默认对照计入进程数和进程卡分钟一次。含对照和臂间检查的实际双卡占用见 `quick.json` 的 `total_card_minutes`。任一进程中断、计划或实测轮数缺失、轮数不符时均不估算。

## 按固定场景复测已有优化

确定下一轮研发基线值得在哪些负载复验时，可给同一组已提交补丁或上游开关安排相同顺序的 Prefill 和 Decode。先预览启动次数与完整形状，核对后在同一条命令末尾加 `--execute`。同一补丁和开关只选一个提交编号。上游优化用 `--switch gdn-output-norm` 等登记编号，取第一个开关。无开关的原生分派和诊断项不参与。

```bash
python -m tools.region_screen --devices 0,1 --cases P2 P1 P3 D1 D4 \
  --submission gdn-prefill-v2-srv-a \
  --submission coder-user-hust-lss-auto-88767b8df-nljjg-r-prefill-comm-01
python -m tools.region_report runs/.regions/trial-实际编号
```

- 每个候选只开启自己的开关，在独立工作区启动一次，首尾各启动一次干净基线。两个候选五个场景共四次启动。全程持有 TP2 锁，默认保留完整图配置，各进程的编译缓存隔离。每个场景单独预热，再测七轮。各场景之间重置 KV 缓存，保留进程顺序影响。
- 同机重复测固定文本，且权重已驻留系统页缓存时，可以添加 `--compact-text`。预览会列出按全部场景推算的图档位，包括分块预填充与解码交错时的尾步和 512 上限。首尾基线与每个候选均启用纯文本、按需读取权重，保留 AOT 编译，关闭 vLLM 编译缓存。上游开关可能改变进程环境，每次启动独立检查模型描述。各进程逐步检查实际调度，遇到缺失的图档位或实测图配置不符即停止。此时应去掉该参数，用完整配置重新筛查。报告中的 `compact_text` 标明本批配置，禁止把两种配置拼成对照。
- 使用 `profile_matrix` 中的固定形状。P 类比较 TTFT，D 类比较生成 128 个 token 时的 TPOT。D 类的 `decode_steps` 只描述采集窗口，Quick 计时覆盖首 token 之后的全部输出。跨阶段对照用于检查回退与副作用，不证明命中。动态流量和表外形状需另测。
- 报告离线核对清单、环境、开关、实测图、顺序、输入和输出，逐场景重算。基线主指标漂移超过 1% 时不计收益。相对 R0 和 R1 的逐轮比值中位数都改善超过 1% 且其他指标未退化超过 1% 时，标为 `retest`。其他指标出现退化标为 `tradeoff`，主指标对双方均退化超过 1% 标为 `regression`，其余可比结果标为 `inconclusive`。任一场景出现 token 分歧，报告中整个候选的收益和复测优先列表留空。用 `candidate_difference` 与 `reference_difference` 区分候选和基线分歧。首个不同 token 的轮次、请求和输出位置都从零开始。

本机 `runs/.regions/trial-*/` 的已完成批次会在规划时自动检查。候选与 R0 有首差且同一场景 R0、R1 输出一致时，
`token_alerts` 列出复算后的清单摘要、场景、请求、轮次和 token 位置。相同引擎提交、宿主提交和非空补丁的其他负载
也会进入 `inspect_tokens`，暂缓复验、归因采集和晋升。空补丁按开关分别判断。参考自身异常只使对应预筛失效。
区域预筛不能投票晋升，不会自动发布为共享反例。若批次或基线计划损坏，先用清单校验其余摘要和候选计划，
将仍能关联的提交标为 `inspect`，等待复核原件。若所有候选身份均无法恢复，工具会发出警告。

先查同输入的参考重复性、B0 关闭路径与 B1 开启路径。若证实补丁错误，按原有 `task counterexample` 流程登记。
若排除候选原因，才执行下列命令，填写实际复核证据。复核记录位于批次外的本机 `.regions/.reviews/`，
仅解除对应批次、清单和开关的待核状态，其他批次及 Hub 已确认反例继续生效。

```bash
python -m tools.region_report "$trial"
python -m tools.region_report "$trial" --resolve "$flag" --reason "$review_evidence"
python lab.py pipeline confirm "$submission_id" --devices 0,1 --preview
```
- 这些标记仅用于安排下一次实验，不插值、不自动启用。结果只保存在本机，不能用来提交、晋升或推进基线。进入滚动研发基线仍须通过原场景正式复验、晋升、组合验证与逐卡归因。服务验收另行执行。

## 为多个补丁安排可比的 Quick 批次

当不同补丁覆盖的负载不同时，先用 `tools.quick_batches` 预览。预览不启动引擎。`--pending` 只读取待复验队列，执行时用 `--run`、`--devices` 和明确选定的提交编号。

```bash
python -m tools.quick_batches --pending

prefix=coder-user-hust-lss-auto-88767b8df-nljjg-r
ids=("$prefix-prefill-comm-01" "$prefix-hccl-aiv-dec-02" opt01-d4-gdn-preprocess \
     "$prefix-bf16-nz-01" "$prefix-decode-mmar-01")
python -m tools.quick_batches --fast-start --compact-graphs "${ids[@]}"
python -m tools.quick_batches --run --devices 0,1 --fast-start --compact-graphs "${ids[@]}"
```

预览中 `as_given_shared.order_conflicts` 列出按原顺序直接共享基线会失去可比性的提交。上例逐份预筛需启动 10 次，按补丁合并需 8 次，直接全共享需 6 次但有 3 份顺序不符。排批后共 7 次。第一批先测输出 64 个 token 的 Decode，再测 Prefill，三个补丁共享首尾基线。输出 128 个 token 的 Decode 在第二批独立测量。基线合计仍为 35 轮。

工具按完整负载摘要排列顺序，每个候选都从共享基线的第一项开始，且无需增加候选负载。同一补丁组不拆分。含重复负载的组独立执行，保留原顺序。工具优先最小化启动次数，次数相同时最小化基线测量轮数。长短负载每轮耗时不同，预览里的启动数和轮数不能直接换算为节省的卡分钟。需要固定顺序时继续使用 `tools.quick_submissions`。

每批复用原有预筛、设备锁和证据复算流程。图差异、输出分歧及首尾基线漂移仍可能导致结果不可比。执行结束时，`time_to_first_batch_s` 和 `time_to_result_s` 分别为首批与整组反馈耗时。`card_minutes_per_comparable` 用全部批次实测卡分钟除以可比提交数，没有可比结果时为空。预筛不自动启动正式复验，也不改变晋升条件。

### 重试中断或丢失回执的预筛

第一次执行时给这组实验指定本机唯一的 `--request-id`。重试时原样执行同一条命令。要获取新的独立观测，请换编号或省略该参数。

```bash
python -m tools.quick_batches --run --request-id decode-round-01 \
  --devices 0,1 --fast-start --compact-graphs "${ids[@]}"
```

同编号的调用在申请设备前排队。每批完整结束并复算通过后，工具会原子更新 `runs/.quick/requests/<编号>/state.json`。重试会校验原始文件并重新计算已记录的批次，只启动剩余批次。在一批中途退出或记录尚未写入时，该批从头执行，保留同一批内的基线和测量顺序。提交及其顺序、设备、启动选项、相关代码或环境发生变化时要用新编号。已记录的证据缺失或被改写时会报错。

顶层 `engine_starts` 和 `card_minutes` 汇总这组完整批次，每批只计一次。`this_invocation` 给出此次复用的批次数和新增的启动数、卡分钟，全部复用时新增成本为零。两处都不含此前失败的半批开销。复算结果保留原 `batch_id`，不能当作另一次测量。

## 多补丁共享首尾基线与纯文本预筛

`--shared-baseline` 按补丁、开关和基线把指定的提交分组，每组有独立工作区、进程和编译缓存。所有组在同一对卡上依次执行。干净基线在开头和末尾各启动一次，用完整的负载 SHA256 去重并配对。每份候选只测自己的负载。G 组共启动 G+2 次，分组单独预筛要 2G 次。三组以上才会减少启动次数。

先运行 `python -m tools.quick_submissions --list`，审阅代码后显式列出要运行的提交。下面的例子选了四组共六份提交，按首次出现的顺序执行各组和基线负载。相同补丁的多个负载建议沿用同一阶段顺序。

```bash
prefix=coder-user-hust-lss-auto-88767b8df-nljjg-r
python -m tools.quick_submissions --devices 0,1 --shared-baseline --check-text-only \
  "$prefix-hccl-aiv-pre-01" "$prefix-hccl-aiv-dec-02" \
  "$prefix-prefill-comm-01" "$prefix-decode-mmar-01" \
  "$prefix-gdn-prefill-01" "$prefix-bf16-nz-01"
```

- 默认保持原引擎配置。`--text-only` 仅对 Quick 的 token ID 输入启用 `language_model_only=True`，两侧使用相同设置。禁用多模态输入会改变引擎配置和内存布局，结果仅适用于本次文本预筛。不要用于含图片或视频的请求。
- 新环境或新模型可先用 `--check-text-only`。它先额外启动一次默认配置的干净引擎，再启动纯文本 R0。两者使用相同负载和提示，逐请求比对 token，发现分歧即停止，不启动候选。结果见 `text_check.json`。这是一次按固定顺序执行的启动对照，可能受文件缓存和系统负载影响。后续同环境可单用 `--text-only` 省去这次对照。
- 共享批次写到 `runs/.quick/shared/trial-*/`。在 `batch.json` 查看组顺序，在 `candidate-*/plan.json` 查看提交和负载。每组按 SHA256 取得对应的 R0 副本。首尾基线的输入必须一致。逐请求 token 不同，或主指标的逐轮 R1/R0 比值中位数与 1 的差值绝对值超过该负载的 `noise_floor` 时，该负载标为 `unstable_reference`，增益留空。候选的 token 分歧也单独保留。其余结果仍只作初筛，正式复验必须重新独立运行。
- 共享预筛和 `tools.quick_value` 复算逐组比对基线 R0、R1 与候选 B1 实际解析的图模式、档位和上限。图配置不同或旧记录缺少配置时，`graph_matched=false`，保留 token 比对，增益留空。没有基线漂移或 token 分歧时标为 `incomparable_graph`。新批次在 `quick.json` 保存 `graph_sha256`，复算时拒绝已改写的图配置。
- 比较耗时要求当前负载和所有前置负载顺序一致，且前置负载均跑满计划轮数。否则 `order_matched=false`，保留 token 比对并将增益留空。如果没有基线漂移或 token 分歧，`next` 标为 `incomparable_order`。例如上例的 BF16 NZ 只测 Decode，而基线先测 Prefill 再测 Decode。要查看该项增益，可将它与其他只测 Decode 的补丁分批运行，或单独预筛。
- 把批次目录传给 `python -m tools.startup <目录>` 可按启动顺序查看成本。共享模式下 `quick.json` 的 `pair_wall_s` 覆盖首个预筛基线 R0 到末尾 R1 的测量与校验，`total_wall_s` 和 `total_card_minutes` 还计入可选的默认配置对照。启动数 `engine_starts` 包含额外对照。默认情况下，`estimated_avoided_init_s` 用两次干净基线的平均初始化耗时乘以 G−2，仅在全部进程完整时估算。它不包含纯文本设置带来的变化，也不代表实测墙钟差。

## 缩短一轮文本 Quick 的等待时间

在相同设备上反复测试同一个已驻留页缓存的模型时，可选 `--fast-start`。该参数等价于 `--text-only --reuse-model-info --lazy-weights --no-compile-cache`，可与 `--shared-baseline` 配合。仍在独立进程内执行 AOT 编译和图捕获。只在补丁允许时复用本批 R0 的模型描述，既不复用编译图，也不跨补丁复用权重。模型有多模态输入或权重尚未驻留时，使用默认配置。单项排查请单独执行 `--check-text-only` 或 `--check-compile-cache`。

下面两项提交的补丁、开关和基线相同，合并测试只需启动一次 R0、一次候选。首次评估在同机用相同的提交和顺序分别执行普通和加速配置。后续迭代只需运行选定配置。

```bash
prefix=coder-user-hust-lss-auto-88767b8df-nljjg-r
targets=("$prefix-prefill-comm-01" "$prefix-decode-mmar-01")
python -m tools.quick_submissions --devices 0,1 "${targets[@]}"
python -m tools.quick_submissions --devices 0,1 --fast-start "${targets[@]}"
# 替换为以上两条命令各自输出的目录
python -m tools.quick_value --compare runs/.quick/submissions/trial-BEFORE runs/.quick/submissions/trial-AFTER
```

`quick.json` 中 `time_to_result_s` 从进入预筛函数到汇总结束，包含准备工作区、等待卡、实际运行、比对和清理。它不含 Python 启动和最终汇总文件写入。`total_wall_s` 只计设备锁内的时间，`total_card_minutes` 为双卡实际占用。两次时间差只代表当次观察。更换配置后，要检查同一臂的主指标变化和补丁相对基线的方向。若波动超过噪声阈值，先用原配置复核。

`--compare` 只接受两个完整的、未共享基线的双臂批次。它从原始记录重新验证两轮的环境、提交、负载、请求和 token，按 R0 对 R0、候选对候选核对各自的主指标，任何输入或输出分歧都会终止比较。预筛不产生正式验收结论。

已有可信的本机 `tp2-native` 校准时，上述同补丁双负载还可显式加 `--tp2-reference <校准目录>`。只对完成布局审查的补丁版本复用一次只读 CPU 权重分片，最后一个进程两卡加载结束后立即回收。需要额外主机内存。详见 [TP2 权重复用条件与回退](../tools/startup_handoff.md#同一补丁的两次-quick-启动)。

### 为固定负载精简 Quick 图捕获

开发预筛和已提交补丁的预筛均支持 `--fast-start --compact-graphs`。所有候选和首尾基线使用同一份档位。
`tools.quick_submissions` 可配合 `--shared-baseline`，不能同时指定 `--tp2-reference`。
跨场景预筛可用 `tools.region_screen --compact-text`，沿用相同的档位推算和调度检查。
常规采集、正式验证和 L4 均保持引擎默认档位。

```bash
# 首次评估可先在干净基线上对照默认和精简档位，共两次独立启动
python -m tools.startup_probe --devices 0,1 --diagnostic compact-graphs \
  --tasks task-opp-prefill-comm-overlap task-decode-mm-allreduce-fused

# 单独比较旧版精简档位与当前版本。两次启动均在干净基线上完成
python -m tools.startup_probe --devices 0,1 --diagnostic compact-graphs --dense-control \
  --tasks task-opp-prefill-comm-overlap task-decode-mm-allreduce-fused

# 用同一补丁的两个提交进行预筛
prefix=coder-user-hust-lss-auto-88767b8df-nljjg-r
python -m tools.quick_submissions --devices 0,1 --fast-start --compact-graphs \
  "$prefix-prefill-comm-01" "$prefix-decode-mmar-01"
```

适用于当前 TP2、`FULL_AND_PIECEWISE`、关闭前缀缓存、输入长度为 512 的正整数倍的固定请求。
假设同一批请求在恢复调度前全部入队，每步有 8192 个 token 预算。先扣除仍在 Decode 的请求，
剩余预算按顺序处理输入。每个请求在输入结束时已产生第一个输出，随后最多再占用 `output_len - 1` 步。
用完预算的整步超过捕获上限。对最后一个仍在处理输入的步骤，保留预测 token 数向上取整到的原始档位。
再合并所有负载的纯 Decode 档位（覆盖到最大批量）和上限 512。若没有可省的档位，启动前终止。

例如 B32、输入 1024、输出 64 时，前四步预计累计完成 8、15、23、31 个请求的输入。
最后一步还需处理 46 个输入 token 和 31 个 Decode token，合计 77，保留原档位 80。
最终捕获 `1, 2, 4, 8, 16, 24, 32, 80, 512` 共 9 档，旧版为 20 档。

各 Worker 在每个调度步按原始 51 档检查补齐目标，包括中间跳过的档位。如果需要已省略的档位，
整批终止，去掉 `--compact-graphs` 后重新预筛。每个进程的实测图配置都须符合计划。
`quick.json` 的 `compact_graphs` 列出档位，`graph_sha256` 绑定各臂记录。
`tools.quick_value` 根据计划内的脚本摘要复算旧版档位，`--compare` 仍要求两次实测图配置相同。

跨档位的启动成本看探测目录 `summary.json` 的 `arms`。两次均按需读权重、保留 AOT、关闭编译缓存，逐请求核对输入和输出。比较 `engine_init_s`、`capture_s` 和 `process_s`，同时检查各负载的主指标 `ratio` 距 1 的偏差。单次固定顺序对照只供诊断，主指标偏移超出负载噪声下限时应回到默认档位复核。

### 并行检查 R0 的模型描述

在已提交补丁的 `--fast-start` 预筛中加 `--overlap-model-info`，让干净基线 R0 在导入前端的同时启动独立解释器，检查本轮 Qwen3.5 模型类。适合 CPU 有空余的节点。支持单补丁和 `--shared-baseline`，可单独启用或配合 `--compact-graphs`，不能与 `--tp2-reference` 同用。候选和 R1 沿用原有的模型描述复用条件。

```bash
# 对照两次干净 R0，两组都使用精简图档位，分别串行和并行检查
python -m tools.startup_probe --devices 0,1 --diagnostic overlap-model-info \
  --tasks task-opp-prefill-comm-overlap task-decode-mm-allreduce-fused

prefix=coder-user-hust-lss-auto-88767b8df-nljjg-r
python -m tools.quick_submissions --devices 0,1 --fast-start --compact-graphs --overlap-model-info \
  "$prefix-prefill-comm-01" "$prefix-decode-mmar-01"
```

每次 R0 重新生成模型描述。子进程使用固定宿主的注册表接口，退出后仅将校验过的 JSON 复制到本轮空缓存，vLLM 再按模块摘要检查。子进程失败、输出无效或未命中时在启动候选前中止。去掉 `--overlap-model-info` 恢复串行检查。更新宿主或插件后先重跑对照。

升级时注意 `worker.py` 属于环境指纹。继续已开始的计时实验时请使用原脚本版本。若要在新版使用独立的 `--tp2-reference` 路径，需重新做 [本机原生校准](../tools/startup_handoff.md#直接从原始权重生成-cpu-分片)。

探测会核对两组模型描述的 SHA256、图配置、输入和输出。在 `summary.json` 比较 `frontend_to_ready_s`，它包含前端导入、等待子进程结束和引擎初始化。单看 `engine_init_s` 会漏掉前两项。`model_info_wait_s` 是前端导入后剩余的等待时间，已计入 `before_engine_s`。整进程开销看 `process_s`。用 `tools.quick_value --compare` 比较两次单补丁预筛时，涉及该选项的两组 R0 均须保存与日志一致的相同模型描述，并使用相同图配置。

需检查顺序影响时，把上面的诊断参数改为 `--diagnostic overlap-model-info-reverse`，先并行再串行。每组的 `ratio` 都以该组首次启动为分母。跨组比较时请按相同方向重新配对原始请求。若主指标变化超过负载的噪声下限，保留串行检查进行复核。

## 核算 Quick 的成本和漏检风险

新实验在本机 `plan.json` 的 `environment.registry_files` 保存 registry 原文。离线复算先校验摘要。旧记录只有摘要且与当前清单不同时，工具从本地 Git 历史寻找完全匹配的版本。找不到时停止，尤其是未提交的私有工作区清单。正式执行和提交仍按当前工作区校验。

在完成预筛的机器上，可用 `tools.quick_value` 只读复算一批或多批结果。参数是 `tools.quick_submissions` 生成的批次目录。对单负载 `lab.py verify --quick` 的结果，用 `--pair 目录 后续提交编号` 绑定同一补丁、开关和负载。命令只读取本地文件和仓库证据。

```bash
python -m tools.quick_value runs/.quick/shared/trial-o5r9u6j7
python -m tools.quick_value runs/.quick/shared/trial-o5r9u6j7 --audit-count 1
```

- `screen_card_minutes` 按整个批次持锁时间计费，包含额外配置对照。多批重复实测分别收费，同一份提交最多计一次潜在节省。旧版双臂记录只有 `pair_card_minutes` 时使用该值。不要重复传入同一份记录的副本。只统计提供的完整批次，失败重跑、额外采集等开销需另计。
- 从原始 JSONL 重算顺序、首尾漂移和逐请求 token。只有每次观测都满足条件的提交才计入假设暂缓名单。分别模拟收益不高于负噪声阈值和不高于正噪声阈值，保留不可比、基线不稳和 token 分歧的候选。工具不改变实际复验安排。
- `--audit-count N` 表示暂缓名单中仍做完整复验的数量。每个情景的 `break_even_card_minutes_per_avoided` 是回本所需的每次复验平均成本。可用 `--verify-minutes` 输入一次复验的假设卡分钟估算净收益。没有直接对照时，实测净节省留空。
- 仅将与正式负载一致、通过仓库独立复验和归因判定的 `verified_faster` 作为已知有效样本。`miss_rate_before_audit` 表示其中会在抽查前被暂缓的比例。无有效样本时留空，不能据此判定漏检率为零。`without_formal_count` 单列未取得对应独立复验的提交。有已知失败或数值反例的 `invalidated`、票数冲突的 `disputed` 均列入 `excluded_from_savings`，不计成功或潜在节省，历史预筛费用照计。

## 在同一批 Quick 预筛中复用模型描述

给 `tools.quick_submissions` 添加 `--reuse-model-info`，可以省去后续进程为检查模型类而启动的 Python 子进程。可单独使用，也可与 `--shared-baseline`、`--text-only` 或 `--check-text-only` 组合。下面两份提交共用同一补丁。

```bash
prefix=coder-user-hust-lss-auto-88767b8df-nljjg-r
python -m tools.quick_submissions --devices 0,1 --text-only --reuse-model-info \
  "$prefix-prefill-comm-01" "$prefix-decode-mmar-01"
```

- 仅从本次干净 R0 取出宿主 `Qwen3_5MoeForConditionalGeneration` 的一份 JSON，保存为 `R0.modelinfo.json` 并校验 SHA256。额外的默认配置对照始终独立启动。候选和 R1 各用新的缓存目录，互不回写。编译图、权重、KV 和 Triton 缓存均不随这份文件传递。
- 候选的环境开关必须与基线完全一致，变更范围限于 `tests/`、`vllm_ascend/ascend_config.py` 和 `vllm_ascend/ops/` 下除 `__init__.py` 外的 Python 文件。超出范围的候选保留冷启动。缺少目标记录时按原流程检查模型类。vLLM 自行校验源码哈希和结构，过期时重新检查。请只对确认不改变模型类属性的补丁使用此选项。
- `quick.json` 中的 `model_info_eligible` 只列出允许复用的组。运行 `python -m tools.startup <目录>` 查看每个进程的 `model_info_hit` 与 `registry_inspect_s`。命中以宿主日志为准，缺日志为 `null`。该耗时已计入引擎初始化。若共享模式的 R0 未命中、R1 命中，按每组单独运行时各付一次冷启动估算，`estimated_avoided_init_s` 为 (G−1) × R0 初始化时间 − R1 初始化时间。负值表示多启动一次末尾基线的额外成本。正式复验保持原有隔离方式。

## 单独测量跨进程导入的并行空间

运行 `python -m tools.import_probe --devices 0,1`。工具在双卡锁内使用固定的无补丁源码，每臂使用独立的 vLLM 缓存和 4 个全新 spawn 进程。顺序为串行、并行、并行、串行。串行模式按 Frontend、EngineCore、两个 TP Worker 的依赖逐级启动，两个 Worker 同时运行。并行模式同时启动 4 个进程，提前导入各自入口模块。Ascend 平台插件可能随模块导入激活。两种模式都等待上一层就绪后才显式注册通用插件，TP 进程再导入 Ascend Worker。每个进程就绪时检查源码路径、NPU 和分布式初始化状态。

结果写到 `runs/.import-probe/trial-*/`。逐臂 JSON 的时间戳相对本臂起点，`imported` 表示完成入口导入，`released` 表示父级已就绪且本进程收到放行消息，`plugins` 表示显式插件调用结束。`summary.json` 的 `ready_s` 从开始创建进程计到全部就绪，`wall_s` 还包括读取内存和等待退出。CPU 秒为四个子进程到就绪时的合计，PSS 为全部就绪时读取的内存占用。`cost.json` 单列整轮占锁成本，包括失败耗时。

这里用消息模拟父子依赖，不传递真实引擎配置，不加载权重或运行请求。导入阶段的差值不能直接推算整机加速。该工具独立于 Quick 和正式验证。

## 在真实 TP2 引擎中验证提前导入

在 Linux CPython 3.12、同一组空闲双卡上运行以下独立实验。换机时可直接使用仓库中已登记的 Prefill 和 Decode 任务。工具校验任务基线和负载哈希，只读取负载，不认领任务或加载候选补丁。

```bash
python -m tools.spawn_probe --devices 0,1 \
  --tasks task-opp-prefill-comm-overlap task-decode-mm-allreduce-fused
```

也可以用本机两份 live 采集计划提供负载，顺序为 Prefill、Decode。两种方式都用同一份干净基线按纯文本 Quick 配置启动四次完整引擎。选择一种方式运行即可。

```bash
python -m tools.spawn_probe --devices 0,1 runs/p02 runs/s01-kv1024
```

| 顺序 | 启动方式 | 模型描述 |
|---|---|---|
| 0 | 常规 spawn，记录各级创建子进程时的环境变化 | 冷启动 |
| 1 | 提前导入 | 冷启动 |
| 2 | 提前导入 | 复用第 0 轮模型描述 |
| 3 | 常规 spawn | 复用第 0 轮模型描述 |

每轮使用独立的 vLLM 缓存。第 0 轮记录 EngineCore 和两个 Worker 的实际入口以及白名单内的环境差异。固定版本的 Ascend 插件即使未开启 DyntraLB 也会包装 EngineCore，工具按第 0 轮记录预导入对应模块。仅接受上游入口、该 Ascend 包装入口和指定的 Worker 入口。记录中出现未知入口时终止实验。含本机路径的 `*.env.json` 只留在本机。

提前导入使用全新的解释器，在父级实际调用 `start()` 时交接配置、管道和资源跟踪器。交接前进程退出、超时、入口、环境或 CPU 亲和性变化时，回到正常 spawn。开始交接后发生异常则终止本轮，避免同一个任务执行两次。此路径依赖 CPython 的内部接口，限定在该工具的子进程内，不修改正式验证或默认 Quick。

查看 `runs/.spawn-probe/trial-*/summary.json` 的 `process_saved_s`，分别比较两次模型描述未命中和两次命中的整进程时间。如果有回退、缺少交接、缓存命中情况不符或首尾主指标漂移超出负载噪声阈值，节省时间留空。逐请求 token 不一致立即终止，保留失败日志和 `cost.json`。每种缓存状态只有一对观测，不能据此决定默认启用。

## 验证双卡权重常驻的故障恢复

[权重与回收检查](../tools/hbm_probe.md)提供独立的双卡实验。在 Ascend 环境用 `python -m tools.hbm_recovery --devices 0,1 --fault-rank 0` 检查异常退出后的重建。
加 `--projection` 可对一个真实 BF16 投影做独立加载、共享绑定和输出一致性检查。正常时两轮读取复用同一份权重。若任一读取进程崩溃，整组旧权重作废，设备回收后才允许重建。
此路径仅用于诊断，不接管 Quick、正式验证或在线引擎。
