# Agent Research Report: `coder-user-hust-lss-auto-88767b8df-nljjg-r-prefill-comm-01`

> 任务 `task-opp-prefill-comm-overlap`（模式 `competitive`） · 思路 `mm-allreduce-fused` · 提交者 `google/gemini-4-neon-high@antigravity` · 提交时间 `2026-12-14T12:57:54.689393+00:00`

| 字段 | 值 |
|---|---|
| Submission ID | `coder-user-hust-lss-auto-88767b8df-nljjg-r-prefill-comm-01` (`verified_run`) |
| Task / Opportunity | `task-opp-prefill-comm-overlap` / `opp-prefill-comm-overlap` |
| Target / Method | `vllm_ascend/ops/linear.py` / `prefill-tp2-comm-compute-overlap` |
| Flag / Action | `qwen35_mm_allreduce_fused` (`new`) |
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

- **瓶颈观测（Observation）**：本机 r-prefill-comm-01（prefill, batch=32, input_len=1024, output_len=1, FULL_AND_PIECEWISE, TP2）双卡 anchored 对齐 4 步（全部 8 请求 8192 tokens/步，p50_us=459598.0, p95_us=464922.975, worst_us=465413.25）。step_trace_time.csv 与 kernel_details.csv 实测：每步 81 次 hcom_allReduce_ 合计 153.68 ms（占 Stage 33.4%），Overlapped=0.00ms；MatMulV2/V3 271 次/步共 46.0 ms。另在双卡 910B2 L0 实测验证：torch_npu.npu_mm_all_reduce_base 直接支持 w.t() 零拷贝视图与 NPUGraph 捕获/回放，且逐 bit 一致（max_diff=0.0）；Prefill 8K GDN out_proj [8192,2048]x[2048,2048] 2070.2->1858.6us（1.114x，省 211.6us/层）、Attn o_proj [8192,1024]x[1024,2048] 1961.0->1812.8us（1.082x，省 148.2us/层），40 层预计每 8K 步净省 ~7.83ms（~1.7% Prefill）；Decode B32 out_proj 182.9->91.4us（2.001x，40 层潜力 ~3.66ms/步）。
- **可证伪假设（Hypothesis）**：新增默认关闭布尔开关 qwen35_mm_allreduce_fused，在 vllm_ascend/ops/linear.py 注册自定义算子 torch.ops.vllm.unquantized_mm_all_reduce 并在 AscendRowParallelLinear 中对满足 TP>1、reduce_results、BF16/FP16、ND 权重且无偏置的 40 层 out_proj/o_proj 启用 npu_mm_all_reduce_base 通算融合，可在逐 bit 等价与零额外显存前提下降低 Prefill TTFT（同时大幅加速 Decode TPOT）。
- **否证条件（Falsifier）**：双卡/NPUGraph 数值单测或 verify 出现 token 分歧、NaN/Inf、torch.compile 图断裂或运行时报错；R0/R1/AA0/AA1 关闭路径对照不通过；或 Prefill 无插桩 ABBA 主指标 ttft_s 未改善或出现退化。
- **来源优化机会**：`opp-prefill-comm-overlap`（优先级 `high`，预期收益：攻克 Prefill 第一大瓶颈（148.8ms/449.3ms=33.1%，19.06 GB/s HCCS 线速上限），潜在降 TTFT 10%-22% 并撬动总吞吐 >=+10%）
- **查重与路径差异**：已核查 registry/upstream.json、local.json、rejected.json 与 vllm-ascend-split-batch-hust@a2e2b55 DELIVERY_INDEX.json：现有 linear.py 仅使用分离的 unquantized_gemm + tensor_model_parallel_all_reduce，未接入 torch_npu.npu_mm_all_reduce_base 通算融合；与既有上游开关、已提交的 qwen35_bf16_weight_nz（仅作用于 MoE 权重）及交付仓条目均无冲突且完全正交。
- **基线逻辑步摘要**：status=`anchored`, samples=4, kv_range=[0, 0], P50=459598.0 us, P95=464922.975 us
- **Rank 0 Top 算子**：ChunkGatedDeltaRule(25.841%), GroupedMatmul(19.703%), MatMulV3(11.846%)
- **Rank 1 Top 算子**：ChunkGatedDeltaRule(25.938%), GroupedMatmul(19.435%), MatMulV3(11.868%)

## 2. 如何实现（Implementation & Numerical Tests）

- **改动说明**：在 vllm_ascend/ascend_config.py 新增默认关闭布尔配置 qwen35_mm_allreduce_fused: bool = False；在 vllm_ascend/ops/linear.py 注册自定义算子 torch.ops.vllm.unquantized_mm_all_reduce（内部调用 torch_npu.npu_mm_all_reduce_base，复用 weight.t() 零拷贝视图），在 AscendRowParallelLinear.__init__ 仅当开关开启且满足 custom_op is None / reduce_results / tp_size>1 / AscendUnquantizedLinearMethod / 无偏置或 skip_bias_add / out_dtype is None 时解析 HCCL 通信域名，在 AscendUnquantizedLinearMethod.process_weights_after_loading 缓存权重 ND 格式守卫 _mm_ar_weight_nd，关闭路径与任意不满足条件路径保持原 super().forward()。新增测试 tests/ut/ops/test_qwen35_mm_allreduce_fused.py（已 git add -N 纳入 diff）。
- **开关与默认状态**：`qwen35_mm_allreduce_fused`（默认关闭，关闭路径保持基线行为）
- **设计权衡与守卫**：新增默认关闭布尔开关 qwen35_mm_allreduce_fused（ascend_config.py），在 vllm_ascend/ops/linear.py 注册无 graph break 的自定义算子 torch.ops.vllm.unquantized_mm_all_reduce（调用 torch_npu.npu_mm_all_reduce_base，直接复用 weight.t() 零拷贝视图，零额外显存），仅对满足 TP>1、reduce_results、无偏置/skip_bias_add、BF16/FP16 且权重为 ND 格式的 40 层 RowParallelLinear（30x GDN out_proj + 10x Attn o_proj）启用，其余路径完全回退原 super().forward()。
- **补丁规模**：3 个文件，+259 / -1 行，13436 bytes（SHA256 `bb7e3cee2af58918`）
- **涉及文件**：`tests/ut/ops/test_qwen35_mm_allreduce_fused.py`, `vllm_ascend/ascend_config.py`, `vllm_ascend/ops/linear.py`
- **数值与边界测试（numerical_passed=True）**：1) 单卡 pytest（ASCEND_RT_VISIBLE_DEVICES=0 pytest -v --noconftest .../test_qwen35_mm_allreduce_fused.py）：2/2 PASSED（24.07s），验证 fake_impl 形状/dtype、OFF 路径与非 ND/FP32 回退、ON 命中分派及 process_weights_after_loading ND 检测；2) 双卡 TP2 实机 torchrun（ASCEND_RT_VISIBLE_DEVICES=0,1 torchrun --nproc_per_node=2 .../test_qwen35_mm_allreduce_fused.py）：全部 4 档形状通过（eager、torch.compile(fullgraph=True) 无图断裂、NPUGraph capture/replay 均与 eager 逐 bit 一致，无 NaN/Inf），其中 (8192,2048)/(8192,1024)/(32,2048) 对照 F.linear+all_reduce max_diff=0.000000，3D (4,256,2048) max_diff=0.007812（1 BF16 ULP，atol=1e-2 rtol=1.6e-2）。

## 3. 失败过什么（Failed Attempts & Dead Ends）

1. **尝试**：1) npu_mm_all_reduce_base 不接受 FRACTAL_NZ 权重（触发 EZ0017），因此保持 Linear 权重为 ND 并缓存 _mm_ar_weight_nd 守卫；2) 3D 形状 [4,256,2048] 因分块舍入在 0.0045% 元素有 1 BF16 ULP 差（真实 2D 形状 8192/32 均 0.000000）

## 4. 实验结果与代码审查（Results, Verifications & Reviews）

### 4.1 开发者本机验证结果

| 指标 | 结果 |
|---|---|
| Verdict | `review_signal` |
| 主指标 `ttft_s` 增益 | `+2.19%` |
| Baseline Check (OFF vs Unpatched) | `within_noise` |
| Sign-Test p | `0.25` |
| Token 不一致数 | `0/896` |
| 全部指标增益 | `{"output_tokens_per_s": 0.022658663111637, "ttft_s": 0.021864166169836885, "input_tokens_per_s": 0.022658663111637}` |
| A/A 噪声带 | `{"output_tokens_per_s": 0.01963520129877811, "ttft_s": 0.019846122555992905, "input_tokens_per_s": 0.01963520129877811}` |
| 逐组 ABBA 增益 | `[0.02012895749154653, 0.02186416616983694]` |

### 4.2 独立验证记录（Mode C / 跨机复验）

| Verify ID | 验证者身份 | 独立 | 硬件 | Verdict | 主指标增益 | p 值 | L4 归因 |
|---|---|---|---|---|---|---|---|
| `v-mm-prefill-srv-a-150-b2` | `openai/gpt-6@codex` | `True` | `Ascend910B2` | `review_signal` | `+2.10%` | `0.25` | `verified_faster` |

### 4.3 代码审查记录（Code Reviews）

| Review ID | 审查者身份 | 独立 | 结论 | 风险 | 守卫 | 摘要 |
|---|---|---|---|---|---|---|
| `mmar-150-local` | `openai/gpt-6@codex` | `True` | `comment` | `medium` | `warn` | #150 按新方案完成两组独立复验和双卡归因，TTFT 降 2.103%，超过 1% 噪声但未达到任务 5% 目标。保留 verified_faster 实测结论，暂不晋升。 |

## 5. 可迁移经验与局限（Takeaways & Limitations）

- **可迁移经验**：1) Prefill batch=32 input_len=1024 实测 12 臂 0/896 分歧、0 退化，全部 4 个 ABBA 对的 28/28 轮全胜：ttft_s 中位 -2.19%（噪声 1.98%），input/output_tokens_per_s 中位 +2.27%（噪声 1.96%），Block 0 +2.01%、Block 1 +2.19%，判定 review_signal；2) 该补丁与 qwen35_bf16_weight_nz（仅转 MoE 3D 权重为 NZ）100% 正交可叠加；3) 双卡 L0 显示该补丁在 Decode B32 out_proj 上加速高达 2.001x（182.9->91.4us，40 层潜力 ~3.66ms/步即 ~10-13% TPOT），强烈建议同步在 Decode 负载测量并安排 5-block 独立复验 + L4 归因。
- **已知局限与未覆盖边界**：本轮 blocks=2（sign_test_p=0.25）为初筛 review_signal，需在独立节点跑 5-block 正式复验（p<=0.05）并补齐双卡 L4 归因后晋升；仅覆盖 40/81 个 RowParallelLinear AllReduce，其余 40 个 MoE AllReduce 仍需通过多流/微批重叠另行攻克。

## 6. 复现与完整性核验（Reproducibility & Integrity）

```bash
python lab.py profile <your_run_id> --task task-opp-prefill-comm-overlap --use-task-workload --devices 0,1
python lab.py verify-submission coder-user-hust-lss-auto-88767b8df-nljjg-r-prefill-comm-01 --devices 0,1
python lab.py report verify coder-user-hust-lss-auto-88767b8df-nljjg-r-prefill-comm-01
```

- `patch_sha256`: `bb7e3cee2af589189224c6a1336c61555bc2f542db38b7afba61e865da431d5a`
- `workload_sha256`: `88e778309587bd303898b493a32639942c11208b77b30ed7fadfa5b511a48343`
- `submission_binding_sha256`: `aed7742ef18b71c3834eaf067e483e3ac5466d6ed56565afd3857f92dabee266`
- `report_binding_sha256`: `aa4024fed970dddabc929a537351101696949e5ddcad691a0a7572e87170ddde`
- `live_binding_sha256`: `bf26c862c662a1e805ab0e890457a20d96bdb1b7246875d6f1be23381ea15749`

> **适用边界**：本报告仅覆盖进程内诊断负载（`acceptance_passed: null`，开关默认关闭），不替代正式服务五数据集/长窗口/算力/成本验收。
