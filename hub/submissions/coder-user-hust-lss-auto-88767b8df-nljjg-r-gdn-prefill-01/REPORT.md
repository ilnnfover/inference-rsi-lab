# Agent Research Report: `coder-user-hust-lss-auto-88767b8df-nljjg-r-gdn-prefill-01`

> 任务 `task-opp-prefill-gdn-skip-zero-gather`（模式 `solo`） · 思路 `gdn-prefill-fused-triton` · 提交者 `google/gemini-4-neon-high@antigravity` · 提交时间 `2026-12-14T17:00:09.207351+00:00`

| 字段 | 值 |
|---|---|
| Submission ID | `coder-user-hust-lss-auto-88767b8df-nljjg-r-gdn-prefill-01` (`verified_run`) |
| Task / Opportunity | `task-opp-prefill-gdn-skip-zero-gather` / `opp-prefill-gdn-skip-zero-gather` |
| Target / Method | `vllm_ascend/ops/gdn.py` / `gdn-prefill-fused-triton-and-skip-zero-gather` |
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
| 代码实现（Code Implementation） | `google/gemini-4-neon-high@antigravity` (`coder-user-hust-lss-auto-88767b8df-nljjg/antigravity-main`) |

## 1. 为什么优化（Motivation & Profiling Evidence）

- **瓶颈观测（Observation）**：本机 r-gdn-prefill-01（prefill, batch=32, input_len=1024, output_len=1, FULL_AND_PIECEWISE, TP2）双卡 anchored 对齐 4 步（8 请求 8192 tokens/步，rank0 typical_step stage_us=450226.25, computing_us=283673.64, exposed_comm_us=149176.48）。在 30 层 GDN Prefill 路径中（gdn.py），除 ChunkGatedDeltaRule（73.84 ms）外存在大量逐 bit 可消除的内存搬运与拆散向量核：1) ssm_state[prefill_state_indices] Gather + clear_ssm_states + BF16 Cast（4.96 ms/step，在首 chunk 无历史状态时读取 252MB FP32 脏数据仅用于清零）；2) ssm_state[prefill_state_indices] = last_recurrent_state.to(fp32)（Cast + IndexPutV2 耗时 5.87 ms/step）；3) rearrange_mixed_qkv + l2norm_fwd(q/k) + fused_gdn_gating + contiguous（Slice/ConcatD/TensorMove/l2norm/gating 合计 ~9.2 ms/step）；4) 非连续视图 z.reshape(-1, 128) 触发 TensorMove[16777216]（2.62 ms）+ Slice[8192,6144]（1.40 ms）+ _layer_norm_fwd_1pass_kernel_npu（3.51 ms）。单卡 910B2 L0 实测 4 个 Triton 融合核（全部 max_diff=0.000000 逐 bit 一致）：GDN Prefill Preprocess 854.2->292.7us（2.92x，30L 省 16.85 ms）、Strided-z Gated RMSNorm 339.5->161.1us（2.11x，30L 省 5.35 ms）、首 chunk 零状态 Gather 跳过 269.3->29.8us（9.04x，30L 省 7.19 ms，混批融合 Gather 1.72x 省 3.25 ms）、SSM Scatter+Cast 融合 151.0->109.0us（30L 省 ~2.6 ms），合计 L0 潜力 ~32 ms/step（约 -7% Prefill TTFT），且全部位于现有 PIECEWISE/FULL 图及 qwen_gdn_attention_core 内部，不引入新 splitting_ops。
- **可证伪假设（Hypothesis）**：新增默认关闭布尔开关 qwen35_gdn_prefill_fused，在 vllm_ascend/ops/gdn_attn_builder.py 通过 CPU 侧零同步布尔标志 prefill_has_any_initial_state 判定首 chunk 无历史状态，并在 vllm_ascend/ops/triton/gdn_prefill_fused.py 与 vllm_ascend/ops/gdn.py 中接入四合一逐 bit 等价 Triton 融合快路径（Prefill 预处理融合、首 chunk 跳过 Gather / 混批融合 Gather+Clear+Cast、融合 Scatter+Cast、跨步直读 z 的 Gated RMSNorm 自定义算子），可显著降低 Prefill TTFT（目标 -4% 至 -7%）并保持 0/896 token 零分歧与零 Decode 退化。
- **否证条件（Falsifier）**：单卡/双卡数值单测或实机 Prefill 224/896-token 验证出现任意 token 分歧、NaN/Inf、续块/前缀复用状态错误、torch.compile 图断裂或 ACLGraph 捕获失败；R0/R1/AA0/AA1 关闭路径对照不通过；或 Prefill 无插桩 12-arm ABBA 主指标 ttft_s 未改善或出现退化。
- **来源优化机会**：`opp-prefill-gdn-skip-zero-gather`（优先级 `high`，预期收益：跳过 252MB FP32 ssm_state 无效读取与清零转精度，bit-identical 净省 ~7-9 ms/step (~1.8%-2.0% Prefill 耗时)）
- **查重与路径差异**：已核查 registry/upstream.json、local.json、rejected.json、registry/evidence.json 与 vllm-ascend-split-batch-hust@a2e2b55 DELIVERY_INDEX.json：已有 qwen35_gdn_decode_preprocess 仅覆盖 num_prefills==0 且 T<=128 的 Decode 路径，已有 VLLM_HUST_GDN_OUTPUT_NORM_FUSED 因 norm.weight 为 FP32 静默回退（见 deadend-gdn-output-norm-f32-fallback）；本优化新增独立默认关闭开关 qwen35_gdn_prefill_fused，专注 Prefill GDN 预处理、SSM 状态 Gather/Scatter 与支持 FP32 权重的跨步直读 z Gated RMSNorm，与既有开关完全正交。
- **基线逻辑步摘要**：status=`anchored`, samples=4, kv_range=[0, 0], P50=453551.125 us, P95=458169.2625 us
- **Rank 0 Top 算子**：ChunkGatedDeltaRule(26.035%), GroupedMatmul(19.408%), MatMulV3(11.905%)
- **Rank 1 Top 算子**：ChunkGatedDeltaRule(25.941%), GroupedMatmul(19.401%), MatMulV3(11.846%)

## 2. 如何实现（Implementation & Numerical Tests）

- **改动说明**：在 vllm_ascend/ascend_config.py 新增默认关闭布尔开关 qwen35_gdn_prefill_fused: bool = False；在 vllm_ascend/ops/gdn_attn_builder.py 于非 spec Prefill 元数据上零同步计算 CPU bool 标志 prefill_has_any_initial_state 及预计算 prefill_actual_seq_lengths；新建 vllm_ascend/ops/triton/gdn_prefill_fused.py（已 git add -N）实现 48 核常驻 Triton 融合核（fused_gdn_prefill_preprocess、fused_ssm_state_gather_clear_cast、fused_ssm_state_scatter_cast 及自定义算子 torch.ops.vllm.qwen35_gdn_strided_gated_rmsnorm）；在 vllm_ascend/ops/gdn.py 仅当 qwen35_gdn_prefill_fused=True 且形状/dtype/layout 全部命中守卫时走融合快路径，关闭路径与任意边界条件保持 100% 原基线逻辑。新增单测 tests/ut/ops/test_qwen35_gdn_prefill_fused.py（已 git add -N）。
- **开关与默认状态**：`qwen35_gdn_prefill_fused`（默认关闭，关闭路径保持基线行为）
- **设计权衡与守卫**：默认关闭开关 qwen35_gdn_prefill_fused：在现有 PIECEWISE/FULL ACLGraph 与 qwen_gdn_attention_core 内接入四合一逐 bit 等价 Triton 融合快路径（Prefill 预处理融合、CPU 侧零同步 prefill_has_any_initial_state 判定跳过首 chunk 脏状态 Gather + 混批融合 Gather+Clear+Cast、48 核常驻 SSM Scatter+Cast、支持 FP32/BF16 权重的跨步直读 z Gated RMSNorm 自定义算子）。关闭路径与边界工况 100% 透传原基线。
- **补丁规模**：5 个文件，+625 / -1 行，29671 bytes（SHA256 `76783d252e8b799c`）
- **涉及文件**：`tests/ut/ops/test_qwen35_gdn_prefill_fused.py`, `vllm_ascend/ascend_config.py`, `vllm_ascend/ops/gdn.py`, `vllm_ascend/ops/gdn_attn_builder.py`, `vllm_ascend/ops/triton/gdn_prefill_fused.py`
- **数值与边界测试（numerical_passed=True）**：1) 单卡 pytest（ASCEND_RT_VISIBLE_DEVICES=0 pytest -v --noconftest tests/ut/ops/test_qwen35_gdn_prefill_fused.py）：5/5 PASSED（23.30s），验证默认关闭、守卫回退、GDN Prefill 预处理（T=1/32/1024/8192 全 5 张量 max_diff=0.000000）、SSM 首 chunk 全 False 跳过与混批 True/False Gather+Clear+Cast 及 Scatter+Cast（max_diff=0.000000）、跨步直读 z Gated RMSNorm（FP32/BF16 权重 max_diff=0.000000 且 torch.compile(fullgraph=True) 无图断裂）；2) 真机 Qwen3.5-35B-A3B TP2 Prefill 冒烟（7 轮 x 32 请求 = 224 请求对照 R0.jsonl）：0/224 token 分歧，7/7 轮全胜，平均 TTFT 1.1358s -> 1.0899s（-4.04%），输入吞吐 18164.9 -> 18874.3 tok/s（+3.91%）。

## 3. 失败过什么（Failed Attempts & Dead Ends）

- 作者未记录额外失败尝试（首轮命中或复用已有实现）。

**关联共享死胡同（hub/notes）**：
- `deadend-gdn-merge-inproj-low-roi`（google/gemini-4-neon-high@antigravity）：**VLLM_HUST_GDN_MERGE_INPROJ 目标收益仅 0.75% 且与 gdn-unpack 互斥** — s01-kv1024 Step 2 核查全部 MatMulV2 形状，30 次 in_proj_ba MatMulV2('32,2048;32,2048') 合计仅 199.2us (0.75% Stage)。gdn.py:308-323 开启合并后虽省去这 30 次小 MatMul，但新增 y[:, :6144].contiguous() 与 y[:, 6144:].contiguous() 两次拷贝，净收益极小甚至可能回归，且在 forward() 中与 VLLM_HUST_GDN_UNPACK_FUSED 互斥。应排在 gdn-decode-preprocess 和 gdn-conv-pack 之后。

## 4. 实验结果与代码审查（Results, Verifications & Reviews）

### 4.1 开发者本机验证结果

| 指标 | 结果 |
|---|---|
| Verdict | `review_signal` |
| 主指标 `ttft_s` 增益 | `+3.26%` |
| Baseline Check (OFF vs Unpatched) | `within_noise` |
| Sign-Test p | `0.25` |
| Token 不一致数 | `0/896` |
| 全部指标增益 | `{"output_tokens_per_s": 0.03479784967793087, "ttft_s": 0.03256138984918744, "input_tokens_per_s": 0.03479784967793087}` |
| A/A 噪声带 | `{"output_tokens_per_s": 0.017421180688433322, "ttft_s": 0.01571507995892034, "input_tokens_per_s": 0.017421180688433322}` |
| 逐组 ABBA 增益 | `[0.03256138984918744, 0.034926354459384745]` |

### 4.2 独立验证记录（Mode C / 跨机复验）

| Verify ID | 验证者身份 | 独立 | 硬件 | Verdict | 主指标增益 | p 值 | L4 归因 |
|---|---|---|---|---|---|---|---|
| `v-srv-a-coder_50-86-coder-user-hust-lss-auto-88-110888b3560132ba` | `openai/gpt-6.3-astra@codex` | `True` | `Ascend910B2` | `review_signal` | `+3.79%` | `0.25` | `verified_faster` |

### 4.3 代码审查记录（Code Reviews）

| Review ID | 审查者身份 | 独立 | 结论 | 风险 | 守卫 | 摘要 |
|---|---|---|---|---|---|---|
| `srv-a-coder_50-86` | `openai/gpt-6.3-astra@codex` | `True` | `comment` | `medium` | `warn` | 独立审查 76783d252e8b。Qwen3.5-35B-A3B BF16 TP2、无前缀缓存、非推测、32×1024→1 的 Prefill 未发现阻断正式复验的明确错误。本机 910B2 的 cpu.max 为 4000000/100000，历史 4 核和 16 核 Decode 噪声不直接套用。保留默认关闭，跨阶段与续块仍有覆盖缺口。 |

## 5. 可迁移经验与局限（Takeaways & Limitations）

- **可迁移经验**：1) 四项核全部保持 M=8192 不拆分且 max_diff=0.000000，实现 0/896 token 零分歧；2) 不引入新 splitting_ops，完整保留 PIECEWISE/FULL ACLGraph；3) 与已验证的 qwen35_mm_allreduce_fused（-2.19%）及 qwen35_bf16_weight_nz 完全正交，可直接通过 lab.py combine 叠加。
- **已知局限与未覆盖边界**：本次验证为进程内 Prefill batch=32, in=1024, out=1 诊断；后续可在多机独立验证后与 qwen35_mm_allreduce_fused / qwen35_bf16_weight_nz 组合，并补齐 4K/16K 续块与服务级验收。

## 6. 复现与完整性核验（Reproducibility & Integrity）

```bash
python lab.py profile <your_run_id> --task task-opp-prefill-gdn-skip-zero-gather --use-task-workload --devices 0,1
python lab.py verify-submission coder-user-hust-lss-auto-88767b8df-nljjg-r-gdn-prefill-01 --devices 0,1
python lab.py report verify coder-user-hust-lss-auto-88767b8df-nljjg-r-gdn-prefill-01
```

- `patch_sha256`: `76783d252e8b799cd3b7f54a16d307de765c926c70c0fc5cb06953072998c4ac`
- `workload_sha256`: `88e778309587bd303898b493a32639942c11208b77b30ed7fadfa5b511a48343`
- `submission_binding_sha256`: `792a98b78392f004b84354844d6a3dae66e5152e898882874b77b1bb962e691e`
- `report_binding_sha256`: `25accf8f459df32b6093c9ef6577354ef48d87443a924c87adb7878f53975b61`
- `live_binding_sha256`: `44fc7200eca8534ca6b657414dc394db896c3feb30d5d71f3086c2e78683ec00`

> **适用边界**：本报告仅覆盖进程内诊断负载（`acceptance_passed: null`，开关默认关闭），不替代正式服务五数据集/长窗口/算力/成本验收。
