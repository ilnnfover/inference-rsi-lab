# 无插桩验证、归因与复盘

[返回实验室首页](../README.md) · 多负载筛选见 [Quick 预筛](quick-screening.md) · 正式验收边界见 [质量门禁 §7](quality-gates.md#7-正式服务验收边界)。

> 所有新增/扩展优化开关均须在 `vllm_ascend/envs.py` 中注册为默认关闭的 `VLLM_HUST_*` 大写环境变量（仅 `"1"` 开启）。`VLLM_HUST_GDN_QKV_NORM` 启动时会清除高优先级同名 Ascend 开关，且与非零 `USE_DEFAULT_FLA_NORM` 冲突报错。

## 晋级报告

每次新增研发或共享基线，包括本机试用，均须交付[独立决策报告和演进表](baselines/README.md)。按[模板](baselines/TEMPLATE.md)记录支持证据、未通过项及实际回退检查。仅完成切换仍缺少文档交付。

## 固定调度与动态调度分别评价

后续报告分别给出以下两项结论，标明每项未测或缺失的对照。

- **固定调度**用于判断优化自身的收益和计算正确性。对齐输入、分组和顺序，核对每步实际请求及 token 数、分支命中和输出。分别报告算子耗时、整机耗时和对照波动。仅固定输入或批量时注明限制。排法不同的输出分歧可用相同排法交叉重放定位。
- **动态调度**用于判断服务收益和用户代价。保留真实补位，报告吞吐、TPOT、客户端 TTFT 均值与 P95、输出分歧、排空情况和对照漂移。缺 R1 时只报告单次观察。重放一致不能消除线上差异或代替服务验收，内部首字耗时与客户端 TTFT 不直接相减。

## 先查宿主证据

已配置本机 Split-Batch 证据仓时，复用已有开关前先查只读 `origin/main` 归档，避免重复烧卡：

```bash
python lab.py evidence sync
python lab.py evidence lookup gdn-decode-preprocess --case D4
python lab.py pipeline confirm <submission_id> --preview
```

- `reuse_implementation`：已有宿主实现与数值证据，直接沿用实现，按需补测未覆盖负载。
- `reuse`：已有同配置零分歧、双卡全命中、收益过噪声的独立归档，首次空补丁复验可免测（不新增复验投票，显式实测加 `--audit`）。
- `inspect`：需先核实宿主记录；未配置证据仓时走常规复验流程。

## 从研发补丁到独立复验

完成 `check`、实现与数值测试（`numerical_passed: true`）后，保留候选工作区的未提交补丁：

```bash
python lab.py pipeline plan d01
python lab.py pipeline screen d01 [--min-e2e-gain 0.03] [--fast-start] [--compact-graphs] [--overlap-model-info]
python lab.py pipeline report d01
# recommendation 为 verify 且达标时直接轻量交接（无需开发 ABBA）
python lab.py submit d01 --task "$task_id" --from-quick
# 验证节点独立复验（完成后同步状态仓）
python lab.py pipeline confirm "$submission_id" --devices 0,1 --run v01 --execute --keep-workspace
```

| 阶段 | 核心作用 | 启动开销 |
|---|---|---|
| `pipeline plan` | 预览自动对照矩阵（P1–P3 / D1–D7）与启动预算（`break_even_fraction_of_formal_starts`） | 0 |
| `pipeline screen` | 可选算子回放 + 多负载 Quick（单补丁 R0+B1，N 补丁共享 R0/R1 为 N+2） | 2 或 N+2 |
| `submit --from-quick` | 复算最新一次预筛并绑定摘要，生成 `pre_verify_patch` 提交包 | 0 |
| `pipeline verify`（可选） | 显式开发 ABBA 验证或抽检 `defer` / `review_tradeoff`（加 `--audit`） | 8（1 组 ABBA） |
| `pipeline confirm` | 独立复验（`verify-submission`），至少 2 组 ABBA | 补丁 10 / 空补丁 8 |

- **加速选项（仅限 Quick）**：`--fast-start`（纯文本 + 懒加载 + 关编译缓存 + 复用模型描述）、`--compact-graphs`（按批内固定负载精简图捕获档位，调度需要省略档位时自动中止回退）、`--overlap-model-info`（R0 并行检查模型类）。正式复验始终使用默认引擎与图配置。
- **筛选结论**：`verify`（过噪声且对照无超限退化）可交接；`defer` / `review_tradeoff` 暂停或 `--audit` 抽检；`blocked`（token 分歧、图配置/顺序不一致或基线漂移）须先排错重筛。
- 预筛归档在 `runs/.pipeline/trial-*/`，`submit --from-quick` 仅接受最新一次完整通过的预筛，不允许回退到历史批次或覆盖已开始开发计时的实验。

## 在本机恢复实验和复盘

```bash
python lab.py next [d01]        # 只读查看当前阶段、锁状态与下一步建议命令
python lab.py learn d01 --draft # 提取实测/失败/归因摘要到 runs/.drafts/d01.json
```

- 进程耗时以 `<arm>.timing.json` 与 `<arm>.command.json`（`process_s`）为准；中断的正式计时必须新建编号重测，禁止拼接。

本机经验和新草稿用 `applies_when` 保存[工况](experiment-scope.md)，用 `workload` 列出实际负载。Quick 每个场景单记。物理卡、父版本、启用组合或负载变化时，旧收益只供复查。新草稿还保留以下信息，重复生成时保留人工编辑，原有草稿无需迁移。

- `fact_vs_hypothesis` 分列正式判定、数值测试声明、B1 配置、双卡归因和待证实的机制。未知项为 `null`。例如合成的 #142 迁移样例从 32 × 1024 → 128 改为 8 × 4115 → 64，旧实验的 `enabled=true`、`hit=null` 与 `within_noise` 只说明配置开启、缺少命中证据且该次收益在噪声内。另采热点仍需核对本轮是否出现。
- `invalidated_when` 提醒缺证和重查条件。选题理由只取与变更绑定、开关相同的回执，仍需人工核对。`source_sha256` 保留本机来源摘要。新字段不自动发布，不影响晋升。

运行 `python -m unittest tests.test_experience_scope` 离线复查[合成样例](../tests/test_experience_scope.py)，无需模型和设备。

### 给 Astra 的选题和编码提示注入经验

```bash
python lab.py agent d01 design --prompt /tmp/design.md [--preview]
python lab.py agent d01 code1 --prompt /tmp/code.md [--choice backup] [--study /path/to/trusted/files.py] [--preview]
python lab.py agent d01 report
```

- 自动检索最多 3 条相关历史经验附加在提示末尾，模型须逐条给出 `adopted` / `modified` / `ignored` / `retried` 决策与理由（`retried` 必须写明 `changed`）。
- 选题阶段若已明确阶段、目标文件、开关族、引擎及宿主基线和硬件，会为匹配的数值反例与另一补丁的独立 `verified_faster` 复验各保留一条引用。缺少任一侧时沿用原排序。反例仅约束绑定的补丁，复验只说明对应工况下的结果。编码阶段沿用原检索方式。
- 仅调用本机登录的 Codex CLI（无 shell、无联网），可选 `--study` 仅接受操作者审阅过的可信本地 MCP 脚本；编码阶段的自动迭代与 Operator Lab 微基准反馈见 [Quick 预筛 §Coding 阶段有界自动修复](quick-screening.md#coding-阶段有界自动修复与-operator-lab-微基准反馈)。
- 本地回执保存在 `runs/.coding/<run>/<stage>/`（不提交），`agent <run> report` 按时间先后关联后续实测与复验，经人工复核脱敏后用 `learn <run> --save-review` 写入 Hub 决策笔记。

## 编码前先估算收益

```bash
python lab.py agent d01 assess [--baseline runs/confirmed] [--choice backup] [--case /tmp/evidence.json]
```

- 只读不启模型：自动匹配同源实机 R0 基线，按 `output_len - 1` 间隔估算目标降幅预算（默认覆盖 H 个间隔需净省超过 `R0_ms × 0.05 × (output_len - 1) / H`），结合 `priors/failures.json` 与 `priors/hardware.json` 输出 `implement` / `probe` / `reject` 建议。
- [工况比较](experiment-scope.md)按 TP rank 核对节点和实际用卡。自动匹配先排除异组或缺证的 R0，再选最近原件。指定 `--baseline` 时会列出不匹配项。没有匹配时返回 `missing_matched_r0`，不估算阈值。历史预测和新试验绑定沿用同一工况范围。
- `probe` 时编码仅做最小验证，实测配对样本（≥15 对）达标后再进入完整实现；人工复核给出严格上界 `proof` 确认无空间时 `reject` 跳过编码。`agent report` 会持续记录预测误差供后续校准参考。

### 可选的历史决策和研发改进

- `learn d01 --draft` 汇总 `history_refs` 与 `agent_decisions`；人工补充每条决策的 `outcome`（`supported` / `neutral` / `misleading` / `inconclusive`）以及至多一项 `improvement`（`tool` / `workflow` / `rule`），复核脱敏后运行 `python lab.py learn d01 --save-review` 写入 Hub `decision` 笔记（不修改原实验结论，共享诊断规则仍用 `learn --rule`）。

复查和重复失败提案按 [R0 实测工况](experiment-scope.md) 分组，另核对轮数、区组数、噪声下限及计划中的测量协议。换节点、换物理卡或调换 rank 都会分组。任一方缺少必要字段时只保留观察。复查还要求双方的计划和结果通过清单校验，复查条件一致且后续实验启动时间更晚，才标记 `comparable=true`。工况冲突或原件摘要不符会阻止保存。

### 从重复失败生成本地草稿

`agent d01 report` 的每个阶段新增 `failure_analysis`。对每条来源分别报告 `omitted`（合法候选未进入提示）、`ignored`（明确忽略）、`adopted_failed`（采纳后该尝试仍失败）或 `insufficient`（证据不足）。这些是观察，不能据此判定失败原因。回执的可选字段 `candidate_sources` 保存当时检索去重后的来源编号列表，`policy_sha256` 标识模型、推理强度、工具脚本和策略代码，`skills` 另行记录 `.agents/skills/` 下各相对路径的 SHA256 与清单摘要 `manifest_sha256`（不存全文、不泄露绝对路径）。旧回执仍可核对已送达的取舍，缺少候选或 Skill 记录时不从当前工作树倒推或回填。

如已人工确认某个编码阶段对应本轮实际补丁，**在计时前**可把该阶段的 `record_sha256` 写入本轮 `change.json` 的可选字段 `agent_record_sha256`。例如下列命令输出可粘贴进对象的字段。无法确认时省略，严禁修改已冻结的记录。

```bash
python lab.py agent d01 report | python -c 'import json, sys
stage = next(s for s in json.load(sys.stdin)["stages"] if s["stage"] == "code1")
print(json.dumps({"agent_record_sha256": stage["record_sha256"]}))'
```

首版仅对最后一轮编码回执、计划、变更、非空补丁和 token 分歧结果均有清单绑定的开发任务生成建议。同一父工作区、策略、工况和来源下，两个任务编号及补丁摘要均不同且重复同类失败，`learn d01 --draft` 才会填入一项 `improvement`。条件改变的重试不计。草稿的 `proposal_evidence` 和 `proposal_key` 仅供本地复核与去重，请保留原稿及已否决或撤回的记录。重跑保留人工编辑。复核后可填 `change_ref`、`test` 与 `followups`，仍需显式执行 `--save-review` 才会共享已核对的复盘字段。

## 配对协议、判定与证据完整性

| 协议 | 顺序（n ≥ 2 组） | 启动次数 | 关闭路径检查 |
|---|---|---:|---|
| 补丁独立复验 `patch` | `R0 · ABBA × n · R1` | `4n + 2` | 首 A 对 R0、末 A 对 R1 |
| 空补丁开关复验 `switch` | `ABBA × n`（首 A 记 R0） | `4n` | 仅 OFF/OFF 噪声带 |
| 开发验证 / 组合重测 | `R0 · AA0 · AA1 · R1 · ABBA × n` | `4n + 4` | `AA0/R0`、`AA1/R1` 双对核验 |

- **输出一致性**：逐轮与 R0 比对输入摘要和逐请求 token，任何分歧立即中止（`reject_tokens` / `patch_tokens` / `unstable_reference` / `unstable_baseline`）。其中可核对 `stopped_at` 与测量协议的 `unstable_reference` / `unstable_baseline` 归入隔离阻断态（`inspect`，禁止投票、晋升和自动/手动复测，不将基线失稳归咎为候选代码 `revise`）；候选硬失败始终优先，旧记录缺少 `stopped_at` 时保持保守失败。
- **收益判定**：波动带取各 OFF/OFF 及 R0/R1 逐轮倍率偏离 1 的 P95 与 `--noise-floor`（默认 1%）的较大值。任一指标超带退化记 `regression`；主指标在带内记 `within_noise`；跨对方向不一致记 `needs_retest`；全对正向过带且无超限退化记 `review_signal`（`sign_test_p` 仅作诊断参考，严禁按结果追加组数）。
- **证据完整性**：`inputs.json` 固定原始采集与分析，`manifest.json` 递归记录全目录 SHA256，复核拒绝缺失、篡改或符号链接。

### 只读解释 Decode 噪声

在本机运行以下命令，传入已完成的 Decode 实验目录。第二条命令仅用合成数据回放正反例。

```bash
python -m rsi_lab.pipeline.decode_noise runs/<复验编号>
python -m unittest tests.test_decode_noise
```

首行按冻结计划展示父提交、宿主和验证身份。核对卡组、负载和启动配置后，再读正式判定和每组校准的 P95。轮次从 1 开始，正负号表示右侧耗时相对左侧的变化，P95 取绝对偏差。空补丁的首个 OFF 为 R0，旧协议的 OFF 对照为 AA0/AA1。并列来源分别解释，下限主导或并列时不分摊。

工具只对已核对的 worker 版本且每次启动都有预热及各轮暂停、恢复日志的多请求记录估算阶段。首 token 错开、全员活跃和收尾的带符号贡献之和等于该来源的 P95（舍入前），仅解释本次门槛。中段收益和噪声单独重算，参考一致性警告保留原判定。命中、步数和算子归因仍需另有证据。末行提示按来源给出排查方向。

命令不占卡、不写入。共用起点或重叠区间缺证时只解释整体指标。输出分歧、原件校验失败或正式配对不完整时非零退出，不报告收益。

## 归因与复盘

`verify-submission` 获得 `review_signal` 后自动保留工作区，由同一复验者在原机器完成双卡 L4 归因（如原命令覆盖了身份，需通过 `RSI_AGENT_ID` / `RSI_MODEL_*` / `RSI_AGENT_HARNESS` 保持一致）：

```bash
python -m tools.matrix.l4_capture <复验编号>
# GDN Prefill 首块专用解析（默认预览，核对后加 --write）
python -m tools.matrix.gdn_prefill_l4 <复验编号> --write
# 绑定 L4 归因并同步更新复验记录与 REPORT.md
python lab.py attest <复验编号> --evidence runs/<复验编号>/l4.json
python lab.py learn <复验编号> --rule '经复核的可迁移诊断规则'
```

- `l4_capture` 在实验锁内以开启 Profiler 的 B0/B1 复用原补丁、开关与工作区，校验图配置与 R0 首轮输出一致，落盘至 `runs/.l4/<复验编号>/`（不追加计时样本）。
- `attest` 仅在 ≥2 组 ABBA、`review_signal`、双卡命中且数值通过时标记 `verified_faster`；未命中记 `not_activated`，数值失败记 `correctness_failed`。单开关组合重测的 L4 见 [协作手册](collaboration.md#单开关组合实测后的双卡归因)。

## 启用前核对单行 MoE 的范围

`VLLM_HUST_MOE_DECODE_DISPATCH` 可能在 Decode 和单行 Prefill 尾块重放同一张 FULL 图。
按[单行 MoE 路由核对](moe-scope.md)在独立进程采集 B0、B1 和重启关闭后的路由。
诊断结果只供人工复核，预筛、正式计时和冒烟均保持原 worker。

## 晋升前混合负载与确定性 QA 冒烟（Serving Smoke）

在 `verify-submission` 通过与 `task promote` 之间，执行轻量双臂混合负载冒烟（12 条 128–4096 混长交错请求 + 4 条确定性文本 QA，共 2 次引擎启动）提前拦截混批 TTFT/TPOT 回退或确定性 token 分歧：

```bash
# 预览与实机执行（绑定到复验记录）
python lab.py pipeline smoke --submission <submission_id> --verify-id <verify_id> --devices 0,1
python lab.py pipeline smoke --submission <submission_id> --verify-id <verify_id> --devices 0,1 --execute
# 直接对工作区单开关冒烟
python lab.py pipeline smoke --flag <VLLM_HUST_FLAG> --workspace <ws> --devices 0,1 --execute
# 晋升时强制要求通过 Serving Smoke
python lab.py task promote <submission_id> --require-smoke [--push]
```

- 任一请求（混合或 QA）出现 token 不一致，或 `ttft_p95` / `tpot_p95` / 长输入（`>= 2048`）`ttft_p95` 相对 `B0` 回退超过 `--max-regression`（默认 `2%`），即判 `fail`。
- 绑定 `status: "fail"` 自动作为硬否决阻止晋升；`--require-smoke` 进一步要求至少存在一条 `status: "pass"` 记录。证据保存在本机 `runs/.smoke/smoke-*/`。

### 重新分配节点后复用独立 ABBA

仅对已晋升的单项独立复验，`combine` 与 `advance-baseline` 可复用原件。换容器后按当前映射传入 `--devices`，推进时将 `ASCEND_RT_VISIBLE_DEVICES` 设为同一逻辑卡序列，默认 0,1。节点名、逻辑编号和未选卡允许变化，按 TP rank 排列的物理卡号、硬件标签、父版本、模型、引擎与图配置、负载、运行库、扩展和采集代码必须一致。跨节点缺必要工况时拒绝复用。原记录保留原节点及设备，不能作为新的独立票数。

物理编号只在机器内有意义。跨主机使用前须另核实驱动、CANN、设备型号和互联拓扑，无法确认时使用 `--remeasure`。该规则不扩展到原始 Profiling、服务对照、组合或重复失败分组。

GDN Prefill 的独立 L4 归因也支持当前研发基线已包含实现的空补丁复验。仅接受已绑定基线的 `switch` 协议、`action=reuse` 和 `VLLM_HUST_GDN_PREFILL_FUSED`。核对 CSV 时按复验计划将 TP rank 映射为逻辑设备号，保留独立的 rank、物理卡和调度步校验。此路径要求 CSV 提供完整的 Z 输入、输出形状和 dtype。旧补丁复验继续使用原有判据。

### 本机单开关试用

`advance-baseline --trial-service <目录> --confirm` 只在明确批准本机试用时使用，不能与 `--share` 同用。继续检查独立复验、数值、逐卡归因、开关和环境，限已有实现的 `switch` 协议。已审计的三臂服务计划必须绑定该复验、同一配置和当前物理卡对。这样可以沿用另一卡对的 ABBA 作为历史证据。当前服务对照的卡序、贪心结果、短测和[性能范围](#连续服务复核)也要通过。不增加独立复验票数，不改变普通推进、共享和原始采集的复用要求。

命令仅创建私有工作区，本机默认选择见 #225，未安装时显式指定工作区。原始 ABBA 目录、运行环境变量和已登记提交应就绪。逐卡文件在归因目录中时，使用 `--evidence` 指向原归因文件。

```bash
python lab.py advance-baseline "$VERIFY_ID" --from-workspace ctl224-c0 --workspace ctl224-c1 --evidence "$ATTRIBUTION" --trial-service "$SERVICE_DIR" --confirm
```

### 连续服务复核

对 #224 后续同类实验，先按原计划审计请求、数值和命中，再用下面的命令读取完整的 R0、候选、R1 结果。适用于并发 8、预热 60 秒、正式 300 秒、排空、输出预算 256 的 4K 主窗和 16K 保护窗。目录内需有同一次实验的 `plan.json` 和 `report.json`。

```bash
python -m tools.matrix.service_review "$SERVICE_DIR"
```

每窗保留原 `signal`，分别报告参考组绝对漂移 `|R1/R0−1|` 和候选相对两个参考组的收益。倍率均用小数，吞吐增加、延迟减少记正。按计划汇总后的三项均值指标分别检查，任一参考漂移或任一侧退化超过 1% 即转入归因复核，超过 3% 暂停推进。参考漂移超限先查对照。主指标相对两侧都要改善超过 1%，否则保留收益不足的标记。逐轮、尾延迟、正确性与分派另查。

- `clear` 只表示上述性能条件满足。`inconclusive` 表示主指标证据不足。
- `review` 保留候选并核查同序轮次、补位调度、整组延迟与尾延迟。未排除实际损失前保持原基线。
- `stop` 暂停推进，检查异常或回退。3% 仅为本轮复核的优先级分界，不是统计置信界或正式容差。

三组完整关闭对照中，4K 吞吐、平均 TTFT、平均 TPOT 的绝对漂移范围依次为 0.34%–1.24%、0.56%–2.59%、0.60%–1.81%，16K 为 0.02%–0.13%、0.53%–2.05%、0.03%–0.73%。两组各一轮，另一组按冻结计划合并三轮，仅作观测范围。最新 A1 的 4K 对照漂移及 16K 候选 TTFT 均保留复核标记。命令不覆盖旧试验结论、不写入晋升状态。ABBA 和正式服务验收规则保持原样。

本机试用单独看 `trial_performance`。主指标对两侧的改善须超过 1% 和该指标实测漂移上限，其余均值损失与对照漂移逐项不得超过对应上限。[试用上限](../rsi_lab/core/service_review.py)仅基于上述三组关闭对照。尾部风险人工复核，不折入均值。此字段不能单独授权切换，另需[独立复验、逐卡归因与服务检查](#本机单开关试用)。

### 在本机父版本上换卡补采 L4

独立复验已完成计时，设备分配却在归因前变化时，原验证者可沿用原工作区和逻辑卡号，重新采集新卡上的关闭组和开启组。只允许节点名、设备列表和逻辑到物理卡的映射变化。硬件型号、验证者、引擎、模型、软件栈、父版本和采集条件须一致。旧的 Profiling 不能代替新卡采集。

1. 运行 `python -m tools.matrix.l4_capture check2`。工具从原计划读取本机父工作区，进入其私有状态目录。已有采集目录会阻止覆盖。
2. 按算子对应的归因方法复核双卡的命中、回退和输出，生成逐卡文件与 `l4.json`。再执行 `python lab.py local v1 attest check2 --evidence runs/check2/l4.json`。这里的 `v1` 和 `check2` 分别代表原本机父版本和复验编号。
3. 归因通过后按[本机流程](collaboration.md#在本机基线上连续优化)晋级。保留 `runs/.l4/check2/`。归因记录会绑定采集清单摘要，晋级时复核两组文件、原始测量、开关、图配置和当前物理卡顺序。

换卡归因只供本机试用，不能用于共享晋级或叠加服务试用豁免。它不增加 ABBA 计时样本。缺少原件、身份不符或环境不兼容时停止，无法恢复原件时应重新复验。
