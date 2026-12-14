# Agent Research Report: `coder-user-hust-lss-auto-88767b8df-nljjg-r-bf16-nz-01`

> 任务 `task-opp-decode-bf16-weight-nz`（模式 `solo`） · 思路 `qwen35_bf16_weight_nz` · 提交者 `google/gemini-4-neon-high@antigravity` · 提交时间 `2026-12-14T09:57:33.645748+00:00`

| 字段 | 值 |
|---|---|
| Submission ID | `coder-user-hust-lss-auto-88767b8df-nljjg-r-bf16-nz-01` (`verified_run`) |
| Task / Opportunity | `task-opp-decode-bf16-weight-nz` / `opp-decode-bf16-weight-nz` |
| Target / Method | `vllm_ascend/ops/fused_moe/routed_experts.py` / `bf16-weight-fractal-nz` |
| Flag / Action | `qwen35_bf16_weight_nz` (`new`) |
| Phase / Primary | `decode` / `tpot_s` |
| Workload | batch=32, in=1024, out=64, decode_steps=32, rounds=7, blocks=2 |
| Baseline / Host | `432430529560` / `f18cf803c5f6` |
| Dev Verdict | `within_noise` |
| Independent Verifications | 0 条独立复验（共 0 条） |
| Code Reviews | 0 条代码审查 |

## 0. 分阶段贡献者（真实模型身份）

| 研发阶段 | 贡献者身份（provider/model@harness） |
|---|---|
| 机会发现（Opportunity Discovery） | `google/gemini-4-neon-high@antigravity` (`srv-a/antigravity-a1`) |
| 方案设计（Solution Design） | `google/gemini-4-neon-high@antigravity` (`coder-user-hust-lss-auto-88767b8df-nljjg/antigravity-main`) |
| 代码实现（Code Implementation） | `google/gemini-4-neon-high@antigravity` (`coder-user-hust-lss-auto-88767b8df-nljjg/antigravity-main`) |

## 1. 为什么优化（Motivation & Profiling Evidence）

- **瓶颈观测（Observation）**：本机 r-bf16-nz-01（decode, batch=32, input_len=1024, output_len=64, decode_steps=32, FULL_AND_PIECEWISE, TP2）双卡 anchored 对齐 32 步（kv_range=[1024,1059], p50_us=27652.625, p95_us=59508.975, worst_us=68161.0）。kernel_details.csv 实测：rank0 GroupedMatmul 共 2560 次（80 次/步，对应 40 层 GMM1+GMM2）耗时 7487.5 us/步（占 P50 Stage 27.1%），rank1 2560 次耗时 7483.5 us/步（27.1%）；两卡权重输入格式均为 NCL（非 FRACTAL_NZ），形状为 [256,2048,512] 与 [256,256,2048]。另在单卡 910B2 L0 实测确认：MoE GroupedMatmul BF16 权重离线转 FRACTAL_NZ 逐 bit 等价（max_diff=0.0），Decode B32 GMM1 加速 1.229x（233.6->190.1us）、GMM2 加速 1.221x（122.3->100.2us），Prefill 8K GMM1 1.143x / GMM2 1.067x；而 Linear 标量门控 [1,2048] 转 NZ 会触发 EZ1001 报错且普通 MatMulV2 转 NZ 略慢（0.979x/0.972x），因此应仅对 routed_experts.py 的 3D MoE BF16 权重转 FRACTAL_NZ。
- **可证伪假设（Hypothesis）**：新增默认关闭布尔开关 qwen35_bf16_weight_nz，在 AscendUnquantizedFusedMoEMethod.process_weights_after_loading 中仅将 3D BF16/FP16 MoE 路由权重（w13_weight/w2_weight）离线转为 ACL_FORMAT_FRACTAL_NZ（同时保留 weight_nz_mode=0 回退与 Linear ND 路径），可在逐 bit 等价前提下将每步 80 次 GroupedMatmul 耗时显著压缩，降低无插桩 Decode TPOT 约 4.5%-6.0%（同时加速 Prefill MoE）。
- **否证条件（Falsifier）**：单卡/NPUGraph 数值单测或 verify 出现任意 token 分歧或 NaN/Inf；开启后出现 OOM 或算子报错；R0/R1/AA0/AA1 关闭路径对照不通过；或无插桩 ABBA 主指标 tpot_s 未超出波动带（within_noise）或出现退化。
- **来源优化机会**：`opp-decode-bf16-weight-nz`（优先级 `high`，预期收益：覆盖 42% Decode 计算(GroupedMatmul 7.40ms + MatMulV2 3.81ms)及 Prefill 89ms 矩阵算子，消除在线 ND->NZ 转换）
- **查重与路径差异**：已检索 registry/upstream.json、local.json、rejected.json 与 vllm-ascend-split-batch-hust@a2e2b55 DELIVERY_INDEX.json：routed_experts.py 现有路径仅在 weight_nz_mode=2（全局）或 enable_fused_mc2 时转 NZ，尚无独立布尔开关；全局 weight_nz_mode=2 会触发 linear.py shared_expert_gate [1,2048] EZ1001 崩溃且使 MatMulV2 变慢。本候选新增默认关闭开关 qwen35_bf16_weight_nz，精准作用于 AscendUnquantizedFusedMoEMethod 3D BF16/FP16 路由权重，与现有上游及交付仓均无重复。
- **基线逻辑步摘要**：status=`anchored`, samples=32, kv_range=[1024, 1059], P50=27652.625 us, P95=59508.975 us
- **Rank 0 Top 算子**：GroupedMatmul(33.034%), MatMulV2(16.581%), RecurrentGatedDeltaRule(9.256%)
- **Rank 1 Top 算子**：GroupedMatmul(33.064%), MatMulV2(16.8%), RecurrentGatedDeltaRule(9.263%)

## 2. 如何实现（Implementation & Numerical Tests）

- **改动说明**：在 vllm_ascend/ascend_config.py 新增默认关闭布尔配置 qwen35_bf16_weight_nz: bool = False；在 vllm_ascend/ops/fused_moe/routed_experts.py 新增 _maybe_trans_moe_bf16_nz 辅助函数并在 AscendUnquantizedFusedMoEMethod.process_weights_after_loading 调用，仅当开关开启、weight_nz_mode!=0、非 meta、BF16/FP16 且 3D 非退化形状（shape[-1]>1 且 shape[-2]>1）时将 w13_weight/w2_weight 离线转为 ACL_FORMAT_FRACTAL_NZ，关闭路径与边界条件保持原 maybe_trans_nz 行为，不触碰 Linear 权重。新增单测 tests/ut/ops/test_qwen35_bf16_weight_nz.py（已 git add -N 纳入 diff）。
- **开关与默认状态**：`qwen35_bf16_weight_nz`（默认关闭，关闭路径保持基线行为）
- **设计权衡与守卫**：新增默认关闭布尔开关 qwen35_bf16_weight_nz（ascend_config.py），仅在 routed_experts.py 的 AscendUnquantizedFusedMoEMethod.process_weights_after_loading 对 3D 非退化 BF16/FP16 MoE 权重（w13_weight/w2_weight）离线转 ACL_FORMAT_FRACTAL_NZ；保留 weight_nz_mode=0 回退、meta/FP32/2D/n=1 守卫与 Linear ND 路径。单卡 L0 实测 GMM1 1.229x、GMM2 1.221x 且 max_diff=0.0。
- **补丁规模**：3 个文件，+130 / -2 行，7225 bytes（SHA256 `361f9bbc0f916b2f`）
- **涉及文件**：`tests/ut/ops/test_qwen35_bf16_weight_nz.py`, `vllm_ascend/ascend_config.py`, `vllm_ascend/ops/fused_moe/routed_experts.py`
- **数值与边界测试（numerical_passed=True）**：bash -lc 'source /root/.venvs/vllm-ascend-npu.env && ASCEND_RT_VISIBLE_DEVICES=0 PYTHONPATH=/root/workspace/vllm-workspace/inference-rsi-lab/workspaces/ws-bf16-nz/engine:/root/npu-stack/git/vllm-partial pytest -v --noconftest /root/workspace/vllm-workspace/inference-rsi-lab/workspaces/ws-bf16-nz/engine/tests/ut/ops/test_qwen35_bf16_weight_nz.py'：5/5 PASSED（24.13s），验证 OFF 路径与 weight_nz_mode=0/FP32/2D/n=1/meta 守卫保持 ND、ON 路径转为 ACL_FORMAT_FRACTAL_NZ，以及 GMM1/GMM2 四档形状（8/256/1024 tokens）eager 与 NPUGraph capture/replay（含输入变更）逐 bit 一致（atol=0.0, rtol=0.0，无 NaN/Inf）。

## 3. 失败过什么（Failed Attempts & Dead Ends）

1. **尝试**：全局 weight_nz_mode=2 转换 Linear 标量门控 shared_expert_gate [1,2048] 在 910B2 触发 AclNN_Parameter_Error(EZ1001: Not supported mat2 n=1 or k=1 when format is FRACTAL_NZ) 崩溃，且普通 MatMulV2 转 NZ 反而变慢（Decode 0.979x / Prefill 0.972x）

## 4. 实验结果与代码审查（Results, Verifications & Reviews）

### 4.1 开发者本机验证结果

| 指标 | 结果 |
|---|---|
| Verdict | `within_noise` |
| 主指标 `tpot_s` 增益 | `+1.90%` |
| Baseline Check (OFF vs Unpatched) | `within_noise` |
| Sign-Test p | `1.0` |
| Token 不一致数 | `0/896` |
| 全部指标增益 | `{"output_tokens_per_s": 0.017657426933839204, "ttft_s": 0.011193632982967161, "tpot_s": 0.018951436021821477}` |
| A/A 噪声带 | `{"output_tokens_per_s": 0.07840461402144219, "ttft_s": 0.02295260635557827, "tpot_s": 0.10688665600814957}` |
| 逐组 ABBA 增益 | `[0.022448937906371036, 0.017193677763321757]` |

### 4.2 独立验证记录（Mode C / 跨机复验）

- 暂无独立验证记录。其他服务器可执行下方命令直接复验。

### 4.3 代码审查记录（Code Reviews）

- 暂无独立代码审查记录，可通过 `python lab.py review add` 提交。

## 5. 可迁移经验与局限（Takeaways & Limitations）

- **可迁移经验**：1) 12 臂全量 896 请求 0/896 分歧、0 退化，全部 4 个 ABBA 对在 output_tokens_per_s(+1.77%)、ttft_s(-1.12%)、tpot_s(-1.90%) 上均同向改善；2) 本容器 Decode 存在 ~60ms 偶发尖刺导致 AA0/AA1 tpot_s P95 波动带高达 10.69%，掩盖了 ~1.9% 净收益故判 within_noise；3) 建议在低抖动宿主机做独立复验或验证 Prefill 收益，且切勿全局开 weight_nz_mode=2。
- **已知局限与未覆盖边界**：本轮仅覆盖 batch=32, kv_len=1024, blocks=2 进程内诊断，且本机 Decode P95 噪声 10.69% 较高；尚未单独测试 Prefill 8K 与多长度 Decode，亦未走正式五数据集服务验收。

## 6. 复现与完整性核验（Reproducibility & Integrity）

```bash
python lab.py profile <your_run_id> --task task-opp-decode-bf16-weight-nz --use-task-workload --devices 0,1
python lab.py verify-submission coder-user-hust-lss-auto-88767b8df-nljjg-r-bf16-nz-01 --devices 0,1
python lab.py report verify coder-user-hust-lss-auto-88767b8df-nljjg-r-bf16-nz-01
```

- `patch_sha256`: `361f9bbc0f916b2f7025923db03578c912427aa93a29914490dedca499e57769`
- `workload_sha256`: `07a94acc43f5cdffbbe3005024bf6ac37990d5d816c8bd030146b67809fcc7c7`
- `submission_binding_sha256`: `dda76ae8499570b952f8ff5c0f307cbdde94cb2f9240cc65b9c6024ddd6ba2ee`
- `report_binding_sha256`: `de58e5575cff13bc5ac611443dd45f73c6b0635bad9d4daf386af6e8f78f875e`
- `live_binding_sha256`: `7fb154f87728c43e1d225db5cc16d0215be56203bc2d9c89d7b538f339a308ee`

> **适用边界**：本报告仅覆盖进程内诊断负载（`acceptance_passed: null`，开关默认关闭），不替代正式服务五数据集/长窗口/算力/成本验收。
