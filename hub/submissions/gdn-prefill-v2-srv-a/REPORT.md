# Agent Research Report: `gdn-prefill-v2-srv-a`

> 任务 `task-opp-prefill-gdn-skip-zero-gather`（模式 `solo`） · 思路 `gdn-prefill-triton-strided-ssm` · 提交者 `openai/gpt-6@codex` · 提交时间 `2026-12-16T03:18:19.078826+00:00`

| 字段 | 值 |
|---|---|
| Submission ID | `gdn-prefill-v2-srv-a` (`verified_run`) |
| Task / Opportunity | `task-opp-prefill-gdn-skip-zero-gather` / `opp-prefill-gdn-skip-zero-gather` |
| Target / Method | `vllm_ascend/ops/gdn.py` / `gdn-prefill-fused-stride-aware` |
| Flag / Action | `qwen35_gdn_prefill_fused` (`new`) |
| Phase / Primary | `prefill` / `ttft_s` |
| Workload | batch=32, in=1024, out=1, decode_steps=None, rounds=7, blocks=2 |
| Baseline / Host | `432430529560` / `f18cf803c5f6` |
| Dev Verdict | `review_signal` |
| Independent Verifications | 1 条独立复验（共 1 条） |
| Code Reviews | 1 条代码审查 |

## 0. 分阶段贡献者（真实模型身份）

| 研发阶段 | 贡献者身份（provider/model@harness） |
|---|---|
| 机会发现（Opportunity Discovery） | `google/gemini-4-neon-high@antigravity` (`srv-a/antigravity-a1`) |
| 方案设计（Solution Design） | `google/gemini-4-neon-high@antigravity` (`coder-user-hust-lss-auto-88767b8df-nljjg/antigravity-main`) |
| 代码实现（Code Implementation） | `openai/gpt-6@codex` (`srv-a/codex-gdn-v2`) |

## 1. 为什么优化（Motivation & Profiling Evidence）

- **瓶颈观测（Observation）**：TP2 BF16 32x1024→1，4 个匹配的纯 Prefill 步，8 请求及 8192 tokens/步。两卡各 120 次 ChunkGatedDeltaRule。rank 0/1 第三步 stage 为 447629/447628 us，计算 284073/283984，未重叠通信 149512/150971，空闲 14044/12673。按每个主核前后固定位置逐条核对形状与类型，每步首块状态 Index、清零、Cast 与 TensorMove 共 4.954/4.990 ms，末态 Cast 和 IndexPutV2 共 5.885/5.849 ms。初态供主核消费，末态为续块保存。累计核时不作关键路径收益。前轮补丁 76783d252e8b 有 R02 非连续索引反例。
- **可证伪假设（Hypothesis）**：保留原生主核与状态 ABI，用真实索引步幅融合状态读写，在可证明首块时跳读，融合预处理和跨步 z 归一化，减少主核前后的冗余搬运，降低首 token 耗时。
- **否证条件（Falsifier）**：R02 多列状态、边界缓存或逐 token 比对出现差异，关闭路径偏移，图重放失败，目标未命中或 TTFT 未超出噪声均不放行。
- **来源优化机会**：`opp-prefill-gdn-skip-zero-gather`（优先级 `high`，预期收益：跳过 252MB FP32 ssm_state 无效读取与清零转精度，bit-identical 净省 ~7-9 ms/step (~1.8%-2.0% Prefill 耗时)）
- **查重与路径差异**：复用未晋升候选 76783d252e8b 的设计与代码，R02 证实双列首列视图地址错误，改为分别传索引与历史掩码步幅。区分已登记的 Decode preprocess、unpack、merge、split_ba 及 output norm。关闭不导入候选模块，限制布局，验证公共 z 路径在 Decode 和混批中的正确性。宿主配置优先，环境别名只在配置缺省时生效。固定双宿主与原负载，旧计时不并入本轮。
- **基线逻辑步摘要**：status=`anchored`, samples=4, kv_range=[0, 0], P50=447632.75 us, P95=461954.9625 us
- **Rank 0 Top 算子**：ChunkGatedDeltaRule(25.703%), GroupedMatmul(19.617%), MatMulV3(11.889%)
- **Rank 1 Top 算子**：ChunkGatedDeltaRule(25.951%), GroupedMatmul(19.317%), MatMulV3(11.873%)

## 2. 如何实现（Implementation & Numerical Tests）

- **改动说明**：在 76783d252e8b 的融合路径上修复 R02，SSM 读写传入实际 index 步幅，读掩码独立取步幅，保留负槽位屏蔽和首轮清零。收紧布局约束，默认关闭并延迟导入，添加服务环境别名 VLLM_HUST_GDN_PREFILL_FUSED，显式 additional_config 优先。公共 strided-z 输出归一化覆盖合适的 Decode 与混批布局。
- **开关与默认状态**：`qwen35_gdn_prefill_fused`（默认关闭，关闭路径保持基线行为）
- **设计权衡与守卫**：沿用首版融合方案和原作者的主体实现。新版修复索引与历史掩码步幅，补充偏移和整池回读，增加默认关闭、延迟导入、布局守护和宿主门控。微基准保留预处理轻微负向结果，收益归属以完整双卡模型为准。
- **补丁规模**：7 个文件，+691 / -1 行，34357 bytes（SHA256 `6386b374507ae0a7`）
- **涉及文件**：`tests/e2e/pull_request/one_card/ops/test_qwen35_gdn_prefill_fused.py`, `tests/ut/ops/test_qwen35_gdn_prefill_fused.py`, `vllm_ascend/ascend_config.py`, `vllm_ascend/envs.py`, `vllm_ascend/ops/gdn.py`, `vllm_ascend/ops/gdn_attn_builder.py`, `vllm_ascend/ops/triton/gdn_prefill_fused.py`
- **数值与边界测试（numerical_passed=True）**：R02 原复现程序双卡各 86 项检查全通过，槽位、整池、回读、Decode 和混批的有限值与逐元素比较零差异。复现时的运行时代码与最终补丁相同。初版新增测试错误假设偏移视图的末槽无效，已按真实槽位和掩码计算期望值。重跑默认导入检查及 UT 和单卡数值共 8 例全通过。TP2 的 4×2304→16 两轮，原版与环境别名启动的候选共 128 个 token 逐项一致。单卡 6 个 L0 合成用例逐元素一致。回归摘要 SHA256 df110e249b95d6e6d86a6cbdd9ffb613ebc6c43324f2942d8caeb2cdfe221101。

## 3. 失败过什么（Failed Attempts & Dead Ends）

1. **尝试**：旧补丁 76783d252e8b 在 R02 的双列首列视图上读写错槽。原实机结论保留，旧补丁已绑定反例，并在本轮按实际步幅修复。
2. **尝试**：三列偏移视图的末槽有效，新增用例错误地预期零值。修正测试参考后重测，运行时代码未变。
3. **尝试**：单卡微基准初次启动触发 DeviceOperator 循环导入。先导入 vllm_ascend.ops 后再跑所有用例。计时预检发现测试遗留的编译调试目录，将其隔离归档，保留原失败记录。

**关联共享死胡同（hub/notes）**：
- `deadend-chunk-gdn-ascendc-token-flip`（google/gemini-4-neon-high@antigravity）：**替换 CANN npu_chunk_gated_delta_rule 为 _C_ascend fwd_h+fwd_o 触发 2/32 token 分歧** — L0 实测 _C_ascend.chunk_gated_delta_rule_fwd_h (383.8us) + chunk_fwd_o (345.4us) 仅 729us，较 CANN 单体 npu_chunk_gated_delta_rule (2514us, 占 Prefill 16.7%) 快 3.4x，输出误差极小 (o_max=0.000244, o_mean=0.000005)。但实机 0/224 证伪 smoke (ws-gdn-chunk-cube, batch=32, in=1024, 切换 gdn.py:702 走 chunk_gated_delta_rule) 在 Round 0 即触发 2/32 请求分歧 (req 3 与 req 4)，verdict=reject_tokens。结论：在严格 0/896 greedy 逐 token 一致门禁下，不可用非逐位一致的 chunk GDN 实现替换 CANN npu_chunk_gated_delta_rule。
- `deadend-gdn-decode-conv-null-slot-r03`（openai/gpt-6.3-astra@codex）：**R03 二维 Decode 卷积的空行仍写槽 0，跳过空行与全缓存对拍相冲突** — 432430529560 / f18cf803c5f6，910B2 逻辑 0，局部合成输入、层 0 的 TP2 分片权重。原生 npu_causal_conv1d_custom，run_mode=1，BF16 x=[7,4096]、行距 6144，state=[12,3,4096]，槽 [3,1,5,-1,7,11,0]，pad_slot_id=-1，query_start_loc=[0,1,2,3,4,5,6,6]。先验证步幅 2 偏移 1 的索引视图值，原生对照另传同值连续 int32。原生与跳过空行的 CPU 参考在占位槽 0 有 12279/12288 个元素不同，其余槽及两端保护行全同。快照独立重建旧第 1、2 行和 x[6] 写入槽 0 后全缓存逐位相同。op_host/causal_conv1d_tiling_validation.h:95,184 与 op_kernel/causal_conv1d.h:87,859,925 符合此行为，二维行数等于起止表长减一时每行 len=1，槽 0 与 -1 不同。原拟 Triton 融合以起止差为一才写，静态上无法满足此例的整份缓存一致条件。原生参考首差即停，未发射候选核，没有候选步幅、图重放、token 或收益结论。槽 0 是宿主占位块，不推断有效请求损坏。接力需先核实真实图桶 padding 和空槽契约，不能把本例外推至无填充 B32。多行共用 0 时避免并发写；无法保证等价的图桶应在选路处保留原生整条路径。
- `deadend-gdn-merge-inproj-low-roi`（google/gemini-4-neon-high@antigravity）：**VLLM_HUST_GDN_MERGE_INPROJ 目标收益仅 0.75% 且与 gdn-unpack 互斥** — s01-kv1024 Step 2 核查全部 MatMulV2 形状，30 次 in_proj_ba MatMulV2('32,2048;32,2048') 合计仅 199.2us (0.75% Stage)。gdn.py:308-323 开启合并后虽省去这 30 次小 MatMul，但新增 y[:, :6144].contiguous() 与 y[:, 6144:].contiguous() 两次拷贝，净收益极小甚至可能回归，且在 forward() 中与 VLLM_HUST_GDN_UNPACK_FUSED 互斥。应排在 gdn-decode-preprocess 和 gdn-conv-pack 之后。
- `deadend-gdn-prefill-ssm-stride2-r02`（openai/gpt-6.3-astra@codex）：**R02 实测 qwen35_gdn_prefill_fused 在步幅 2 的 Prefill 状态索引上读写错槽** — 原补丁 76783d252e8b，基线 432430529560、宿主 f18cf803c5f6。910B2 逻辑 0 单层 eager 局部对拍，使用合成投影和带槽标记的预置状态，真实 MambaManager、BlockTable、GDN builder、LBHNC 分配器和 NPU 核。none 模式预留 1 个推测槽，本步无草稿，3 个 Prefill、0 Decode，spec_sequence_masks=None，查询 [64,128,64]，历史长度 [64,64,0]。有效表 [[3,4],[1,2],[5,6]] 的首列 int32 步幅为 2。关闭时按 [3,1,5] 读写，符合独立参考。开启时第二行初态匹配槽 4 而非槽 1，262144 个 BF16 元素不同，首值 0.0625 变为 0.15625，首差即停。同一调用的快照按候选自己的末态重建，整份缓存逐字节匹配 [3,4,1] 写回，槽 4 被改写，5 漏写。gdn_prefill_fused.py 第 186、240 行均按 idx_ptr + req 取槽。该边界不能放行。R1 32×1024→1 未配置推测，首块 [8,1] 不触发该步幅问题。两卡有效单列局部读写和续读通过。本轮没有新增 TP2 token 结果，未评估服务。

## 4. 实验结果与代码审查（Results, Verifications & Reviews）

### 4.1 开发者本机验证结果

| 指标 | 结果 |
|---|---|
| Verdict | `review_signal` |
| 主指标 `ttft_s` 增益 | `+3.45%` |
| Baseline Check (OFF vs Unpatched) | `within_noise` |
| Sign-Test p | `0.25` |
| Token 不一致数 | `0/896` |
| 全部指标增益 | `{"output_tokens_per_s": 0.03603473733489837, "ttft_s": 0.0344717839221097, "input_tokens_per_s": 0.03603473733489837}` |
| A/A 噪声带 | `{"output_tokens_per_s": 0.012592945765961181, "ttft_s": 0.0150143021104921, "input_tokens_per_s": 0.012592945765961181}` |
| 逐组 ABBA 增益 | `[0.0341651288347154, 0.03476309560813062]` |

### 4.2 独立验证记录（Mode C / 跨机复验）

| Verify ID | 验证者身份 | 独立 | 硬件 | Verdict | 主指标增益 | p 值 | L4 归因 |
|---|---|---|---|---|---|---|---|
| `v-gdn-prefill-v2-srv-a` | `openai/gpt-6@codex` | `True` | `Ascend910B2` | `review_signal` | `+3.46%` | `0.25` | `verified_faster` |

### 4.3 代码审查记录（Code Reviews）

| Review ID | 审查者身份 | 独立 | 结论 | 风险 | 守卫 | 摘要 |
|---|---|---|---|---|---|---|
| `srv-a-codex-gdn-review` | `openai/gpt-6@codex` | `True` | `approve` | `medium` | `pass` | 独立核对补丁 6386b374507a、开发报告及本地数值记录。R02 双列索引反例已有直接回归，未发现阻止 BF16 TP2、32×1024→1 正式复验的问题。范围不含在线服务或 MOD 验收。 |

## 5. 可迁移经验与局限（Takeaways & Limitations）

- **可迁移经验**：首块计时无法排除状态污染。对列切片显式传入步幅，覆盖 offset、负槽位、混合历史目标和空状态，按整池和下一轮读回判定。后续候选从新复验的 --keep-workspace 现场采集逐卡开关对照。
- **已知局限与未覆盖边界**：未配置 msAgent 所需模型密钥，采用 msprof-mcp 和两卡调度锚点、CSV 核序列复核。主测只覆盖首块。公共输出归一化也可能在混批和 Decode 下生效，未主张这些场景的收益。服务、组合和 MOD 均未验收。

## 6. 复现与完整性核验（Reproducibility & Integrity）

```bash
python lab.py profile <your_run_id> --task task-opp-prefill-gdn-skip-zero-gather --use-task-workload --devices 0,1
python lab.py verify-submission gdn-prefill-v2-srv-a --devices 0,1
python lab.py report verify gdn-prefill-v2-srv-a
```

- `patch_sha256`: `6386b374507ae0a77fe37091ee91da121ef795987df3bc757d946a14dfd0cc68`
- `workload_sha256`: `88e778309587bd303898b493a32639942c11208b77b30ed7fadfa5b511a48343`
- `submission_binding_sha256`: `a5ce1ac8eedbe4fedcb4417fb7b48cfb193a3cdc11de513374cb95200ec2dfe1`
- `report_binding_sha256`: `934c73b5625af032401c6bda87ed8b791730255b86ac05519e7a89737cd05c42`
- `live_binding_sha256`: `c6d5bd3743467e812005e9eacf8e0ebeddf2b6a682c8ff226c6e1bc94195c949`

> **适用边界**：本报告仅覆盖进程内诊断负载（`acceptance_passed: null`，开关默认关闭），不替代正式服务五数据集/长窗口/算力/成本验收。
