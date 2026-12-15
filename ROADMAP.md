# Roadmap · 双卡推理优化与 Agent 自我改进

**下一次拿到两张 910B，先复验 GDN Prefill。** 这轮要回答两个问题。Qwen3.5-35B-A3B 的首 token 延迟能否稳定下降？Agent 能否利用这轮研发中遇到的问题，让下一次实验少走一次弯路？

**主攻推理系统方向的 RSI。** 让 Coding Agent 在真实引擎里定位瓶颈、修改代码、验证收益，再从失败中改进自己的研发工具。学校交付和实习案例共用同一轮实验。建议用四周完成，卡紧张时按里程碑顺延。

## 先验证哪个候选

[2026-12-15 主分支快照](https://github.com/ilnnfover/inference-rsi-lab/tree/57770ee49e2125e600f51bdb02a435aaecc0fa8f) 有 6 份提交，5 份待独立复验。[已有的 HCCL-AIV 复验](hub/verifications/coder-user-hust-lss-auto-88767b8df-nljjg-r-hccl-aiv-pre-01__v-hccl-aiv-pre-01.json) 中，TTFT 降幅 2.58%，噪声 2.98%，结论为 `within_noise`。开跑前同步仓库，再用 `python lab.py board` 查最新状态。

以下两项均为 Prefill，batch 32，输入 1024 个 token，输出 1 个 token。

| 顺序 | 候选 | 初筛 TTFT 降幅 | A/A 噪声 | 待验证的假设 |
| --- | --- | ---: | ---: | --- |
| 1 | [GDN Prefill](hub/submissions/coder-user-hust-lss-auto-88767b8df-nljjg-r-gdn-prefill-01/REPORT.md) | 3.26% | 1.57% | 首块无历史状态时跳过无效读取，配合算子融合，能否缩短首 token 关键路径？ |
| 2 | [MM-AllReduce](hub/submissions/coder-user-hust-lss-auto-88767b8df-nljjg-r-prefill-comm-01/REPORT.md) | 2.19% | 1.98% | 矩阵乘与通信融合后，暴露在关键路径上的通信时间是否下降？ |

两项都是初筛信号。先选收益与噪声差距更大的 GDN。首轮每个候选最多安排一次完整复验，不为凑正结果追加轮次。它包含多处改动，若要把收益归给其中一处，需另做单因素对照。

## 四周里程碑

- [ ] **第 1 周 · 让实验可复现。** 按[协作协议](AGENTS.md)同步并查重，核对[研发基线](registry/baseline.json)、补丁摘要、BF16、TP2 和原负载。用已有报告画出 GDN 首块与续块的读写路径，补查无历史状态、有历史状态、混合批次的正确性和回退测试。写一页实验计划，预先定好主指标 TTFT、复验预算和停止条件。另留一个未参与工具改进的任务。
- [ ] **第 2 周 · 做一次完整复验。** 用 `verify-submission` 在干净工作区按任务冻结参数执行。保存逐组 ABBA 结果、噪声、token 对比和卡分钟（双卡占用分钟数乘二，排队另记）。计时与插桩分开，逐卡核对关闭时零命中、开启时预期命中及回退，用 `attest` 绑定两份归因。产出可重算的通过、失败或证据不足结论。
- [ ] **第 3 周 · 准备学校交付。** 通过复验与归因后按规则晋升，检查默认关闭、无额外副作用及 Decode 回归。用 `host export`、`host check` 预览[引擎代码与测试](https://github.com/vLLM-HUST/vllm-ascend-hust/tree/based/split-batch-baseline)，用 `evidence export`、`evidence check` 核对单项证据。若未通过，归档原因和重试条件，转向备选。获准后再向项目组提交。
- [ ] **第 4 周 · 交给另一个人复现。** 请同学或另一位 Agent 只看脱敏报告和命令重建结论。记录复现差异、个人负责的判断与代码、Agent 生成和人工修正的部分。用留出的任务检验新工具，整理一页性能案例和一份新旧工具对照。

**停止条件**　token 分歧、基线异常、目标未命中或性能回退，先定位原因。计划内复验落在噪声内就记录“未证实”，有新的可检验原因再重开。保留全部可比结果。Quick 只做筛选，ABBA 组数遵循实际版本与任务记录，[流程简化提案](https://github.com/ilnnfover/inference-rsi-lab/pull/65)不追溯改变旧实验。

### 按实际卡数分工

| 当前资源 | 立即可做 |
| --- | --- |
| 排队中 | 查重、审补丁、做回退测试，按 [README](README.md#离线回放) 跑离线样例。预期 `reject_tokens`，6 个请求中有 1 个出现分歧。 |
| 一个容器有双卡 | 单机顺序完成首选。优先由独立 Agent 复验。只有原作者时明确标记 `self`，保留后续独立复验。 |
| 两到三个容器各有双卡 | 每台独立跑 TP2。第一台复验 GDN，第二台认领 MM-AllReduce，第三台按需做不同负载的回归。通过 Git 同步认领和结论，各机分别测基线，不跨机拼接 A/B。 |

## 学校项目如何验收

1. **单项贡献**按 [split_batch 算子规范](https://github.com/vLLM-HUST/vllm-ascend-split-batch-hust/blob/main/docs/operator-benchmark-standard.md)准备同形状微基准（L0）、数值检查（L3）和图内逐卡归因（L4）。服务验证时，Prefill 主测 `long-prefix`，用 `sharegpt` 检查动态形状和尾延迟。组合方案须重新实测，不能相加单项百分比。
2. **整套 MOD**按[验收规范](https://github.com/vLLM-HUST/vllm-ascend-split-batch-hust/blob/main/docs/mod-acceptance-standard.md)和[目标清单](https://github.com/vLLM-HUST/vllm-ascend-split-batch-hust/blob/main/docs/mod-acceptance/evidence.json)单独判定。质量不降，输出速率提升至少 10%，平均 TTFT 和 TPOT 各下降至少 5%，每百万输出 token 成本下降至少 10% 且设备利用率提高。另核对独立标定的有效算力达成率（阶段至少 50%，最终至少 90%）、五项数据集覆盖及 4K/16K 连续窗口内正式请求失败数为零。

当前 [Lab 配置](qwen35.json) 的上下文上限为 8192。16K 必须用项目组冻结的服务配置另测。Lab 的双卡初筛和复验只能支持对应负载的结论，未覆盖的验收项写明“未测”。

## RSI 小实验 · Agent 能否更早发现算子没有生效

从[旧版 GDN 输出归一化的回退记录](hub/notes/deadend-gdn-output-norm-f32-fallback.json)出发。旧实现要求权重为 BF16，文件中却是 FP32。加载后若仍是 FP32，即使开关已打开也会走原路径。这个判断只适用于具体实现和运行条件，不能据此排除支持 FP32 的新候选。

1. **把一次失败变成一项改进。** 给 Agent 看当时的代码、调用记录和实验结果。让它找出本可提前发现问题的检查点，改一处现有工具或技能并补回归测试。例如，先查运行时 dtype、形状与分支条件，证据不足就请求逐卡采集。改动单独提交，保留回滚点。
2. **在新任务上比较。** 留出另一条算子路径，准备实际命中、确认回退和证据不足三种情况。人工先按逐卡记录标注，隔离答案、历史结论和其他会泄露结果的文件。固定模型、提示、任务输入和预算，在干净工作区分别用新旧版本回放。保存 Agent 的工具调用、判断和下一步动作。
3. **看决策和成本。** 逐例列出判断正确数、漏掉回退数、误排可用方案数和各自分母。真实双卡实验另记获得一个有效结论消耗的卡分钟，包含失败重跑。离线估算单列。若没有已验证有效的样本，漏检率写“未知”。
4. **带回下一轮。** 在留出样例上判断更准且没有新增漏报或误排，再交给下一次真实任务复查。用 `python lab.py learn <run> --draft` 记录决策，同条件复查写入 `followups`，人工复核后用 `--save-review` 保存。退化就回滚，证据不足就保留待定。小样本只报告个案。

排队时可做离线回放。拿到卡后按“单测 → 支持的算子回放 → Quick → 正式复验”选择必要步骤。目前[算子回放](README.md#在预筛前回放-mm-allreduce-子图)只支持 MM-AllReduce，GDN 跳过这一项。工具只给建议，不自动淘汰候选。若缺少可核对的逐卡记录，可改用 [TP Worker 退出告警 #61](https://github.com/ilnnfover/inference-rsi-lab/issues/61)做诊断练习，两项选一。

## 实习方向与可展示成果

2026-12-15 对照企业官网和[职先机 RSI 实习检索](https://jobs.ultraai.site/discover?job_type=internship&status=active&q=RSI)整理。按项目匹配度排序，投递前再核对招聘状态、毕业时间和到岗要求。

| 方向与岗位 | 岗位关注点 | 用项目回答的面试问题 |
| --- | --- | --- |
| 首选 · [阿里推理系统 RSI](https://campus-talent.alibaba.com/campus/position/199910900003) | Coding Agent 改引擎、分级验证、经验迁移。杭州，至少 6 个月 | 哪一步最早发现无效优化？展示从补丁到双卡复验的记录，以及新任务上的误排和卡分钟。 |
| 重点 · [阿里 Harness RSI / RL 环境](https://campus-talent.alibaba.com/campus/position/199911180002) | 可重置任务、自动评分、轨迹分析。北京或杭州，博士优先 | 如何区分 Agent 判断错误、环境故障和评分错误？展示同一任务的两份轨迹与独立判据。 |
| 重点 · [小红书国产算力与 Infra RSI](https://job.xiaohongshu.com/campus/position/23407) | 昇腾适配、自动调优、分布式训练。北京或上海 | 双卡上怎样验证数值一致性和通信收益？另补 PyTorch 分布式训练基础，明确推理实验的适用范围。 |
| 主投 · [百度 AI Infra](https://talent.baidu.com/jobs/detail/INTERN/6ba68d4d-889c-48a1-bed7-d4112c43014b) | 推理引擎、TTFT、Decode 吞吐与成本 | 为什么算子变快，首 token 仍可能没变？展示双卡时间线、对照数据和噪声。 |
| 主投 · [华为云昇腾算子](https://www.huaweicloud.com/lab/algorithm/intern_recruitment.html) | 访存、融合、多核流水、C/C++ | GDN 少搬了哪些数据，何时必须回退？展示实现、输入形状和边界测试。 |
| 兼投 · [百度代码智能体架构](https://talent.baidu.com/jobs/detail/INTERN/397771ff-709c-42f5-9fd7-2e4112e0768d) | 隔离执行、轨迹质量、可复现评测 | 换一台机器如何复现实验？展示工作区、失败轨迹和重放命令。 |
| 探索 · [百度 Agent 算法](https://talent.baidu.com/jobs/detail/INTERN/cd423c1c-7a35-4672-b0a7-2857308efe43) · [上海人工智能实验室 RSI](https://www.shlab.org.cn/joinus/detail/7698616396016699675?mode=campus) | 自我修正、评测反馈，部分岗位涉及训练 | 工具修改能否帮助下一次决策？展示未参与改动的测试样例、反例和回滚记录。 |

**投递节奏**　有一份可复核的性能案例就开始投递，即使结论是未证实。可先用[一次 Quick 对照](hub/notes/handoff-pr63-quick-iteration.json)讲实验效率，明确 670.37 秒到 532.57 秒指整轮预筛墙钟时间，单次固定顺序仍受缓存影响。

**能力边界**　只陈述本人实际贡献。投阿里推理系统岗，除 Python 外还需能读改 C++、CUDA 或 Go 中的一种。投训练型 RSI 岗另补训练和泛化实验。本轮只验证 Agent 工具与流程层面的改进。
