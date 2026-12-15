# Roadmap · 双卡推理优化与 Agent 自我改进

**下一次拿到两张 910B，先复验 GDN Prefill。** 这轮要回答两个问题。Qwen3.5-35B-A3B 的首 token 延迟能否稳定下降？Agent 能否利用这轮研发中遇到的问题，让下一次实验少走一次弯路？

建议用四周完成，卡紧张时按里程碑顺延。优先完成学校项目的一项可复核贡献，同时积累 AI Infra 实习案例。RSI 只做一个可验证的工具改进，随实验推进。

## 先验证哪个候选

[2026-12-15 主分支快照](https://github.com/ilnnfover/inference-rsi-lab/tree/57770ee49e2125e600f51bdb02a435aaecc0fa8f) 有 6 份提交，5 份待独立复验。[已有的 HCCL-AIV 复验](hub/verifications/coder-user-hust-lss-auto-88767b8df-nljjg-r-hccl-aiv-pre-01__v-hccl-aiv-pre-01.json) 中，TTFT 降幅 2.58%，噪声 2.98%，结论为 `within_noise`。开跑前同步仓库，再用 `python lab.py board` 查最新状态。

以下两项均为 Prefill，batch 32，输入 1024 个 token，输出 1 个 token。

| 顺序 | 候选 | 初筛 TTFT 降幅 | A/A 噪声 | 待验证的假设 |
| --- | --- | ---: | ---: | --- |
| 1 | [GDN Prefill](hub/submissions/coder-user-hust-lss-auto-88767b8df-nljjg-r-gdn-prefill-01/REPORT.md) | 3.26% | 1.57% | 首块无历史状态时跳过无效读取，配合算子融合，能否缩短首 token 关键路径？ |
| 2 | [MM-AllReduce](hub/submissions/coder-user-hust-lss-auto-88767b8df-nljjg-r-prefill-comm-01/REPORT.md) | 2.19% | 1.98% | 矩阵乘与通信融合后，暴露在关键路径上的通信时间是否下降？ |

两项都是初筛信号。先选收益与噪声差距更大的 GDN。首轮每个候选最多安排一次完整复验，不为凑正结果追加轮次。它包含多处改动，若要把收益归给其中一处，需另做单因素对照。

## 四周里程碑

- [ ] **第 1 周 · 让实验可复现。** 按[协作协议](AGENTS.md)同步并查重，核对[研发基线](registry/baseline.json)、补丁摘要、BF16、TP2 和原负载。用已有报告画出 GDN 首块与续块的读写路径，补查无历史状态、有历史状态、混合批次的正确性和回退测试。产出一页实验计划，预先写下主指标 TTFT、复验预算和停止条件。
- [ ] **第 2 周 · 做一次完整复验。** 用 `verify-submission` 在干净工作区按任务冻结参数执行。保存逐组 ABBA 结果、噪声、token 对比和卡分钟（双卡占用分钟数乘二，排队另记）。计时与插桩分开，逐卡核对关闭时零命中、开启时预期命中及回退，用 `attest` 绑定两份归因。产出可重算的通过、失败或证据不足结论。
- [ ] **第 3 周 · 准备学校交付。** 通过复验与归因后按规则晋升，检查默认关闭、无额外副作用及 Decode 回归。用 `host export`、`host check` 预览[引擎代码与测试](https://github.com/vLLM-HUST/vllm-ascend-hust/tree/based/split-batch-baseline)，用 `evidence export`、`evidence check` 核对单项证据。若未通过，归档原因和重试条件，转向备选。获准后再向项目组提交。
- [ ] **第 4 周 · 交给另一个人复现。** 请同学或另一位 Agent 只看脱敏报告和命令重建结论。记录复现差异、个人负责的判断与代码、Agent 生成和人工修正的部分。整理一页性能案例和一份工具改进前后对照。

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

## RSI 小实验 · Agent 能否改进自己的诊断工具

从 [TP Worker 退出告警 #61](https://github.com/ilnnfover/inference-rsi-lab/issues/61) 入手。已有 30 次外层命令成功退出但出现宽限期告警。仅凭这条日志无法判定资源泄漏。

1. **发现问题。** 让 Agent 根据一次真实记录提出诊断改动，例如在报告中并列展示残留进程、显存恢复和下次建组结果。用 `python lab.py learn <run> --draft` 记录原因。只改一处工具并补测试，人工复核后单独提交，保留回滚点。
2. **对照回放。** 另留未参与改动的正常退出、异常残留、信息不足样例，人工先标注。固定模型、提示、输入记录和预算，用新旧工具各跑一次。逐例记录正确判断数、漏报残留数、误拦正常任务数及各自的样本总数。合成样例单列。
3. **在下一轮复查。** 只有正确判断增加且漏报、误拦均未增加才建议保留，出现新增误判则回滚。用下一次同条件真实运行核对，写入 `followups` 并用 `python lab.py learn <run> --save-review` 保存复盘。缺实机证据时结论待定。工具不自动放行设备或修改性能门槛。

## 实习方向与可展示成果

以下是 2026-12-15 查阅的公开岗位样本。投递前重新核对招聘状态、学历和到岗时间。

| 方向与岗位 | 岗位关注点 | 用项目回答的面试问题 |
| --- | --- | --- |
| 主投 · [百度 AI Infra](https://talent.baidu.com/jobs/detail/INTERN/6ba68d4d-889c-48a1-bed7-d4112c43014b) | 推理引擎、TTFT、Decode 吞吐与成本 | 为什么算子变快，首 token 仍可能没变？展示双卡时间线、对照数据和噪声。 |
| 主投 · [华为云昇腾算子](https://www.huaweicloud.com/lab/algorithm/intern_recruitment.html) | 访存、融合、多核流水、C/C++ | GDN 少搬了哪些数据，何时必须回退？展示实现、输入形状和边界测试。 |
| 兼投 · [百度代码智能体架构](https://talent.baidu.com/jobs/detail/INTERN/397771ff-709c-42f5-9fd7-2e4112e0768d) | 隔离执行、轨迹质量、可复现评测 | 换一台机器如何复现实验？展示工作区、失败轨迹和重放命令。 |
| 探索 · [百度 Agent 算法](https://talent.baidu.com/jobs/detail/INTERN/cd423c1c-7a35-4672-b0a7-2857308efe43) · [上海人工智能实验室 RSI](https://www.shlab.org.cn/joinus/detail/7698616396016699675?mode=campus) | 自我修正、评测反馈，部分岗位涉及训练 | 工具修改能否帮助下一次决策？展示未参与改动的测试样例、反例和回滚记录。 |

**投递节奏**　有一份可复核的性能案例就开始投递，即使结论是未证实。可先用[一次 Quick 对照](hub/notes/handoff-pr63-quick-iteration.json)讲实验效率，明确 670.37 秒到 532.57 秒指整轮预筛墙钟时间，单次固定顺序仍受缓存影响。

**能力边界**　只陈述本人实际贡献。投算子岗时另备 C/C++ 代码，投训练型 RSI 岗时另补训练和泛化实验。本轮只验证 Agent 工具与流程层面的改进。
