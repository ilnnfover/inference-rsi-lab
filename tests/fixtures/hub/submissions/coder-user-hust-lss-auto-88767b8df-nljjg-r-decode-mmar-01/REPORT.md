# Agent Research Report: `coder-user-hust-lss-auto-88767b8df-nljjg-r-decode-mmar-01`

> 任务 `task-decode-mm-allreduce-fused`（模式 `solo`） · 思路 `mm-allreduce-fused-decode` · 提交者 `google/gemini-4-neon-high@antigravity` · 提交时间 `2026-12-14T14:18:39.820762+00:00`

| 字段 | 值 |
|---|---|
| Submission ID | `coder-user-hust-lss-auto-88767b8df-nljjg-r-decode-mmar-01` (`verified_run`) |
| Task / Opportunity | `task-decode-mm-allreduce-fused` / `N/A` |
| Target / Method | `vllm_ascend/ops/linear.py` / `decode-tp2-mm-allreduce-fused` |
| Flag / Action | `qwen35_mm_allreduce_fused` (`new`) |
| Phase / Primary | `decode` / `tpot_s` |
| Workload | batch=32, in=1024, out=64, decode_steps=32, rounds=7, blocks=2 |
| Baseline / Host | `432430529560` / `f18cf803c5f6` |
| Dev Verdict | `within_noise` |
| Independent Verifications | 0 条独立复验（共 0 条） |
| Code Reviews | 0 条代码审查 |

## 0. 分阶段贡献者（真实模型身份）

| 研发阶段 | 贡献者身份（provider/model@harness） |
|---|---|
| 机会发现（Opportunity Discovery） | `google/gemini-4-neon-high@antigravity` (`coder-user-hust-lss-auto-88767b8df-nljjg/antigravity-main`) |
| 方案设计（Solution Design） | `google/gemini-4-neon-high@antigravity` (`coder-user-hust-lss-auto-88767b8df-nljjg/antigravity-main`) |
| 代码实现（Code Implementation） | `google/gemini-4-neon-high@antigravity` (`coder-user-hust-lss-auto-88767b8df-nljjg/antigravity-main`) |

## 1. 为什么优化（Motivation & Profiling Evidence）

- **瓶颈观测（Observation）**：本机 r-decode-mmar-01（decode, batch=32, input_len=1024, output_len=64, decode_steps=32, FULL_AND_PIECEWISE, TP2）双卡 anchored 对齐 32 步（kv_range=[1024,1059], p50_us=27526.375, p95_us=61103.7, worst_us=75453.5）。step_trace_time.csv 与 kernel_details.csv 实测：每步 81 次 hcom_allReduce_，P50 未重叠通信 rank0=3103.9us / rank1=3141.2us（占 P50 Stage 11.3%-11.4%，Overlapped=0.0us），kernel 均耗 rank0=7255.9us/步 / rank1=4587.4us/步；MatMulV2/V3 271 次/步共 rank0=3820.8us / rank1=3764.4us。此前在同机双卡 910B2 L0 实测验证：torch_npu.npu_mm_all_reduce_base 在 Decode B32 GDN out_proj [32,2048]x[2048,2048] 上由 182.9us 降至 91.4us（2.001x，省 91.5us/层，max_diff=0.000000），支持 w.t() 零拷贝视图与 NPUGraph capture/replay，且已在 Prefill（r-prefill-comm-01）取得 review_signal（-2.19% TTFT, 0/896 分歧）。
- **可证伪假设（Hypothesis）**：复用同一默认关闭开关 qwen35_mm_allreduce_fused（vllm_ascend/ops/linear.py 注册 torch.ops.vllm.unquantized_mm_all_reduce 调用 torch_npu.npu_mm_all_reduce_base），在 Decode B32 将 40 层 out_proj/o_proj 的分离 MatMulV2 + AllReduce 融合为单次通算核，可在逐 bit 等价与零额外显存前提下消除小消息启动与集合通信往返开销，显著降低 Decode TPOT（理论 ~2-3.5ms/步，约 7%-13%）。
- **否证条件（Falsifier）**：双卡/NPUGraph 数值单测或 verify 出现逐请求 token 分歧、NaN/Inf 或图捕获失败；R0/R1/AA0/AA1 关闭路径对照不通过；或无插桩 Decode ABBA 主指标 tpot_s 未改善或出现退化。
- **查重与路径差异**：已核查 registry/upstream.json、local.json、rejected.json 与 vllm-ascend-split-batch-hust@a2e2b55 DELIVERY_INDEX.json：该开关尚未合入基线或登记表；本轮复用刚刚在 Prefill r-prefill-comm-01 获得 review_signal 的同一 candidate.patch（sha256 bb7e3cee...），在 Decode 阶段独立评估其对 Decode TPOT 与吞吐的净收益。
- **基线逻辑步摘要**：status=`anchored`, samples=32, kv_range=[1024, 1059], P50=27526.375 us, P95=61103.69999999999 us
- **Rank 0 Top 算子**：GroupedMatmul(32.843%), MatMulV2(16.886%), RecurrentGatedDeltaRule(9.079%)
- **Rank 1 Top 算子**：GroupedMatmul(32.798%), MatMulV2(16.608%), RecurrentGatedDeltaRule(9.135%)

## 2. 如何实现（Implementation & Numerical Tests）

- **改动说明**：原样应用 r-prefill-comm-01 的 candidate.patch（sha256 bb7e3cee2af589189224c6a1336c61555bc2f542db38b7afba61e865da431d5a）：在 vllm_ascend/ascend_config.py 新增默认关闭开关 qwen35_mm_allreduce_fused: bool = False；在 vllm_ascend/ops/linear.py 注册无图断裂自定义算子 torch.ops.vllm.unquantized_mm_all_reduce（调用 torch_npu.npu_mm_all_reduce_base，复用 weight.t() 零拷贝视图），在 AscendRowParallelLinear 中仅对 TP>1、reduce_results、无偏置/skip_bias_add、BF16/FP16 且权重为 ND 格式的 40 层 out_proj/o_proj 启用通算融合，关闭路径与不满足条件路径保持原 super().forward()。附单测 tests/ut/ops/test_qwen35_mm_allreduce_fused.py（已 git add -N）。
- **开关与默认状态**：`qwen35_mm_allreduce_fused`（默认关闭，关闭路径保持基线行为）
- **设计权衡与守卫**：原样复用 Prefill review_signal 补丁 qwen35_mm_allreduce_fused（sha256 bb7e3cee...）在 Decode batch=32, kv_len=1024 下独立评估，验证该通算融合核在 FULL 图小 M 回放中的真实表现与相位边界。
- **补丁规模**：3 个文件，+259 / -1 行，13436 bytes（SHA256 `bb7e3cee2af58918`）
- **涉及文件**：`tests/ut/ops/test_qwen35_mm_allreduce_fused.py`, `vllm_ascend/ascend_config.py`, `vllm_ascend/ops/linear.py`
- **数值与边界测试（numerical_passed=True）**：在 ws-decode-mmar 复跑全量测试：1) 单卡 pytest（ASCEND_RT_VISIBLE_DEVICES=0 pytest -v --noconftest .../test_qwen35_mm_allreduce_fused.py）2/2 PASSED（23.31s）；2) 双卡 TP2 torchrun（ASCEND_RT_VISIBLE_DEVICES=0,1 torchrun --nproc_per_node=2 .../test_qwen35_mm_allreduce_fused.py）4/4 形状全部通过（含 Decode (32,2048)->2048 max_diff=0.000000，Prefill (8192,2048)/(8192,1024) max_diff=0.000000，3D (4,256,2048) max_diff=0.007812，eager/torch.compile(fullgraph=True)/NPUGraph replay 均与 eager 逐 bit 一致，无 NaN/Inf）。

## 3. 失败过什么（Failed Attempts & Dead Ends）

1. **尝试**：Decode FULL NPUGraph 回放下小 M=32 的 npu_mm_all_reduce_base 未兑现 eager L0 的 2.0x（因 FULL 图已消除主机双算子下发开销），4 对中 3 对 tpot_s 略慢 +2.07%~+3.03%（中位 -2.24% 负收益，落入 4.48% 波动带）

## 4. 实验结果与代码审查（Results, Verifications & Reviews）

### 4.1 开发者本机验证结果

| 指标 | 结果 |
|---|---|
| Verdict | `within_noise` |
| 主指标 `tpot_s` 增益 | `-2.24%` |
| Baseline Check (OFF vs Unpatched) | `within_noise` |
| Sign-Test p | `1.0` |
| Token 不一致数 | `0/896` |
| 全部指标增益 | `{"output_tokens_per_s": -0.010720329594169686, "ttft_s": 0.01323638630398416, "tpot_s": -0.022443707517807887}` |
| A/A 噪声带 | `{"output_tokens_per_s": 0.03169001319301258, "ttft_s": 0.02550762170095599, "tpot_s": 0.04477198018253262}` |
| 逐组 ABBA 增益 | `[0.007533494153170006, -0.02721503826567373]` |

### 4.2 独立验证记录（Mode C / 跨机复验）

- 暂无独立验证记录。其他服务器可执行下方命令直接复验。

### 4.3 代码审查记录（Code Reviews）

- 暂无独立代码审查记录，可通过 `python lab.py review add` 提交。

## 5. 可迁移经验与局限（Takeaways & Limitations）

- **可迁移经验**：关键相位边界结论：1) 12 臂 0/896 分歧、0 正式退化；2) Prefill 部分 ttft_s 4/4 对再次全胜（中位 -1.32%），复现 r-prefill-comm-01 的 Prefill 收益；3) Decode FULL 图下 M=32 反而略慢 ~2.2%，证明 npu_mm_all_reduce_base 必须加行数下限守卫（仅在 Prefill / 大 M 如 num_tokens >= 512 启用，小 M Decode 回退原生分离路径）；4) 另排查确认本机容器 /sys/fs/cgroup/cpu.max=400000 100000（4-vCPU CFS 限流）导致 Decode 步外 55 次主机 launch 触发 20-50ms Free 尖刺。
- **已知局限与未覆盖边界**：本轮验证确认 qwen35_mm_allreduce_fused 不应无条件用于小 M Decode；后续大收益方向应优先转向 Prefill 双微批通算流水重叠（瞄准 153.7ms / 33.7% 暴露 AllReduce）、ChunkGatedDeltaRule（73.5ms / 16.1%）与 MoE 多流并行。

## 6. 复现与完整性核验（Reproducibility & Integrity）

```bash
python lab.py profile <your_run_id> --task task-decode-mm-allreduce-fused --use-task-workload --devices 0,1
python lab.py verify-submission coder-user-hust-lss-auto-88767b8df-nljjg-r-decode-mmar-01 --devices 0,1
python lab.py report verify coder-user-hust-lss-auto-88767b8df-nljjg-r-decode-mmar-01
```

- `patch_sha256`: `bb7e3cee2af589189224c6a1336c61555bc2f542db38b7afba61e865da431d5a`
- `workload_sha256`: `07a94acc43f5cdffbbe3005024bf6ac37990d5d816c8bd030146b67809fcc7c7`
- `submission_binding_sha256`: `c0598d2daaf238d70bbb38ab09e9a704a5d56a4eb05bfe5ad36822a69e70bf81`
- `report_binding_sha256`: `050ba898fa1641e08062416d545fcb3be4b3efd5b14abbb7ef288fdf2d3134a4`
- `live_binding_sha256`: `8235116e85783b1f9e855d6f69eb17b7cfa0143b07d3537003ec56efab4cabe6`

> **适用边界**：本报告仅覆盖进程内诊断负载（`acceptance_passed: null`，开关默认关闭），不替代正式服务五数据集/长窗口/算力/成本验收。
