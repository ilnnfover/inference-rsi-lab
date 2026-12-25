# Agent Research Report: `coder-user-hust-lss-auto-88767b8df-nljjg-r-hccl-aiv-dec-02`

> 任务 `task-opp-decode-hccl-aiv-expansion`（模式 `solo`） · 思路 `qwen35-hccl-aiv-expansion` · 提交者 `google/gemini-4-neon-high@antigravity` · 提交时间 `2026-12-15T02:21:01.103710+00:00`

| 字段 | 值 |
|---|---|
| Submission ID | `coder-user-hust-lss-auto-88767b8df-nljjg-r-hccl-aiv-dec-02` (`pre_verify_patch`) |
| Task / Opportunity | `task-opp-decode-hccl-aiv-expansion` / `opp-decode-hccl-aiv-expansion` |
| Target / Method | `vllm_ascend/platform.py` / `hccl-op-expansion-aiv` |
| Flag / Action | `qwen35_hccl_aiv_expansion` (`new`) |
| Phase / Primary | `decode` / `tpot_s` |
| Workload | batch=32, in=1024, out=64, decode_steps=32, rounds=7, blocks=2 |
| Baseline / Host | `432430529560` / `f18cf803c5f6` |
| Dev Verdict | `pre_verify (未本地计时)` |
| Independent Verifications | 1 条独立复验（共 1 条） |
| Code Reviews | 1 条代码审查 |

## 0. 分阶段贡献者（真实模型身份）

| 研发阶段 | 贡献者身份（provider/model@harness） |
|---|---|
| 机会发现（Opportunity Discovery） | `google/gemini-4-neon-high@antigravity` (`coder-user-hust-lss-auto-88767b8df-nljjg/antigravity-main`) |
| 方案设计（Solution Design） | `google/gemini-4-neon-high@antigravity` (`coder-user-hust-lss-auto-88767b8df-nljjg/antigravity-main`) |
| 代码实现（Code Implementation） | `google/gemini-4-neon-high@antigravity` (`coder-user-hust-lss-auto-88767b8df-nljjg/antigravity-main`) |

## 1. 为什么优化（Motivation & Profiling Evidence）

- **瓶颈观测（Observation）**：r-hccl-aiv-dec-02 anchored Decode profile (batch=32, tokens=32, FULL_AND_PIECEWISE, spec_tokens=0, prompt_len=1024, kv_range=[1024, 1059], 32 paired steps, small_sample=False): P50 step proxy=27.42 ms, P95=64.14 ms, worst=68.10 ms. Typical step 25 Rank 0: stage=27.42 ms (computing=23.12 ms, exposed_comm=3.12 ms / 11.4%, free=1.18 ms); Rank 1: stage=27.42 ms (computing=23.24 ms, exposed_comm=3.06 ms / 11.1%, free=1.13 ms). Every Decode step executes 80x 128KB TP2 hcom_allReduce_ inside FULL ACLGraph under container default AI_CPU expansion mode (HCCL_OP_EXPANSION_MODE unset), causing both high baseline latency (~3.1 ms clean, 7.26 ms average under AI_CPU jitter) and severe P95 tail spikes (64.1-68.1 ms).
- **可证伪假设（Hypothesis）**：Enabling default-off qwen35_hccl_aiv_expansion sets HCCL_OP_EXPANSION_MODE=AIV in vllm_ascend/platform.py (before EngineCore/worker spawn) and vllm_ascend/worker/worker.py (before HCCL init), moving the 80x/step TP2 Decode AllReduce calls from AI_CPU expansion to AI Vector Core (AIV) expansion. L0 2x910B2 FULL NPUGraph benchmark measured 80x128KB AllReduce dropping 2.52x from 2.800 ms to 1.110 ms (max_diff=0.000000); live Qwen3.5-35B-A3B Decode smoke measured tpot_s -5.16% (mean -5.42%), output_tokens_per_s +4.58% (7/7 rounds won), ttft_s -2.63%, with 0/224 token mismatches.
- **否证条件（Falsifier）**：12-arm Decode ABBA shows any token mismatch (>0/896), or tpot_s gain stays within the A/A noise band, or any metric regresses beyond noise, or OFF path deviates from unpatched baseline.
- **来源优化机会**：`opp-decode-hccl-aiv-expansion`（优先级 `high`，预期收益：Decode TPOT -4.5% ~ -5.5%，output_tokens_per_s +4.5%，同负载 TTFT -2.6%，0 token 分歧，与全部计算/算子优化完全正交）
- **查重与路径差异**：New opt-in boolean flag qwen35_hccl_aiv_expansion (default False) targeting vllm_ascend/platform.py (with worker startup fallback in vllm_ascend/worker/worker.py) using method hccl-op-expansion-aiv. Distinct from qwen35_mm_allreduce_fused (ops/linear.py) and upstream MiniMax-M2-only patch_minimax_m2_config.py; no existing registry/evidence entry covers HCCL_OP_EXPANSION_MODE=AIV for Qwen3.5. Strictly no-op when False.
- **基线逻辑步摘要**：status=`anchored`, samples=32, kv_range=[1024, 1059], P50=27424.375 us, P95=64138.37499999999 us
- **Rank 0 Top 算子**：GroupedMatmul(33.117%), MatMulV2(16.863%), RecurrentGatedDeltaRule(9.281%)
- **Rank 1 Top 算子**：GroupedMatmul(32.95%), MatMulV2(16.507%), RecurrentGatedDeltaRule(9.373%)

## 2. 如何实现（Implementation & Numerical Tests）

- **改动说明**：Added default-off boolean field qwen35_hccl_aiv_expansion: bool = False to AscendConfig (vllm_ascend/ascend_config.py). Added _set_hccl_op_expansion_mode_env(ascend_config) in vllm_ascend/platform.py called from NPUPlatform.check_and_update_config (step 11, before EngineCore/worker spawn) and a matching worker-side guard in NPUWorker.__init__ (vllm_ascend/worker/worker.py, before torch.npu.set_device and init_distributed_environment) that sets HCCL_OP_EXPANSION_MODE=AIV only when qwen35_hccl_aiv_expansion=True and HCCL_OP_EXPANSION_MODE is unset. Added 4 unit tests in tests/ut/test_qwen35_hccl_aiv_expansion.py (patch SHA256 d6ba602429bc4ecc4166c30ad66424ccbb26b37076e158845c55a4a4d19ee5ab).
- **开关与默认状态**：`qwen35_hccl_aiv_expansion`（默认关闭，关闭路径保持基线行为）
- **设计权衡与守卫**：Exact same byte-identical patch (SHA256 d6ba602429bc4ecc4166c30ad66424ccbb26b37076e158845c55a4a4d19ee5ab) as Prefill submission, targeting Decode FULL NPUGraph 80x/step TP2 hcom_allReduce_.
- **补丁规模**：4 个文件，+72 / -0 行，5042 bytes（SHA256 `d6ba602429bc4ecc`）
- **涉及文件**：`tests/ut/test_qwen35_hccl_aiv_expansion.py`, `vllm_ascend/ascend_config.py`, `vllm_ascend/platform.py`, `vllm_ascend/worker/worker.py`
- **数值与边界测试（numerical_passed=True）**：1) pytest --noconftest -q tests/ut/test_qwen35_hccl_aiv_expansion.py: 4/4 PASSED (default False, no-op when False, sets AIV when True, preserves explicit env override). 2) 2x910B2 TP2 spawn parity+graph test: OFF env=None 80xDecAR=2.800ms vs ON env=AIV 80xDecAR=1.110ms (2.52x); prefill (8192,2048) BF16 max_diff=0.000000, decode NPUGraph (32,2048) BF16 max_diff=0.000000. 3) Live Qwen3.5-35B-A3B Decode smoke (batch=32, kv=1024): tpot_s -5.16% (mean -5.42%), output_tokens_per_s +4.58% (7/7 rounds), ttft_s -2.63%, 0/224 mismatches.

## 3. 失败过什么（Failed Attempts & Dead Ends）

- 作者未记录额外失败尝试（首轮命中或复用已有实现）。

## 4. 实验结果与代码审查（Results, Verifications & Reviews）

- 本提交为 `--pre-verify` 模式 C 代码交接，尚未运行本机计时，等待独立验证。

### 4.2 独立验证记录（Mode C / 跨机复验）

| Verify ID | 验证者身份 | 独立 | 硬件 | Verdict | 主指标增益 | p 值 | L4 归因 |
|---|---|---|---|---|---|---|---|
| `v-1217-aiv` | `openai/gpt-6@codex` | `True` | `Ascend910B2` | `review_signal` | `+3.70%` | `0.25` | `verified_faster` |

### 4.3 代码审查记录（Code Reviews）

| Review ID | 审查者身份 | 独立 | 结论 | 风险 | 守卫 | 摘要 |
|---|---|---|---|---|---|---|
| `aiv-151-originals` | `openai/gpt-6@codex` | `True` | `comment` | `low` | `pass` | #151 已从留档恢复 87 原验证者的 v-1217-aiv，独立复验 TPOT 降 3.700%，通信归因通过。建议按启动配置交接，限定本次 Decode 工况，默认关闭。 |

## 5. 可迁移经验与局限（Takeaways & Limitations）

- **可迁移经验**：L0 2x910B2 FULL NPUGraph 80x128KB AllReduce speeds up 2.52x (2.800ms -> 1.110ms, max_diff=0.000000); live Qwen3.5-35B-A3B Decode smoke (batch=32, kv=1024, 224 reqs) measured tpot_s -5.16% (mean -5.42%), output_tokens_per_s +4.58% (7/7 rounds won), ttft_s -2.63%, 0/224 mismatches.
- **已知局限与未覆盖边界**：Submitted as pre_verify_patch for independent Mode-C 12-arm/24-arm verification.

## 6. 复现与完整性核验（Reproducibility & Integrity）

```bash
python lab.py profile <your_run_id> --task task-opp-decode-hccl-aiv-expansion --use-task-workload --devices 0,1
python lab.py verify-submission coder-user-hust-lss-auto-88767b8df-nljjg-r-hccl-aiv-dec-02 --devices 0,1
python lab.py report verify coder-user-hust-lss-auto-88767b8df-nljjg-r-hccl-aiv-dec-02
```

- `patch_sha256`: `d6ba602429bc4ecc4166c30ad66424ccbb26b37076e158845c55a4a4d19ee5ab`
- `workload_sha256`: `07a94acc43f5cdffbbe3005024bf6ac37990d5d816c8bd030146b67809fcc7c7`
- `submission_binding_sha256`: `d9a972a0bd31992740029c6c65f182c0249482d8637c8314dea05dffee2ba9ce`
- `report_binding_sha256`: `28e5935d8186fcef8b6f8e938f7d1c7bcad3e20611f54f6f07b50e6aecd6449f`
- `live_binding_sha256`: `33c9c07096a75f0eff62a9570c328838a8bb7dccfcd774a969fc6fd76c53ef1d`

> **适用边界**：本报告仅覆盖进程内诊断负载（`acceptance_passed: null`，开关默认关闭），不替代正式服务五数据集/长窗口/算力/成本验收。
