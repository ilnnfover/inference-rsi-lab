# Agent Research Report: `coder-user-hust-lss-auto-88767b8df-nljjg-r-hccl-aiv-pre-01`

> 任务 `task-prefill-hccl-aiv-expansion`（模式 `solo`） · 思路 `qwen35-hccl-aiv-expansion` · 提交者 `google/gemini-4-neon-high@antigravity` · 提交时间 `2026-12-15T02:21:00.834346+00:00`

| 字段 | 值 |
|---|---|
| Submission ID | `coder-user-hust-lss-auto-88767b8df-nljjg-r-hccl-aiv-pre-01` (`pre_verify_patch`) |
| Task / Opportunity | `task-prefill-hccl-aiv-expansion` / `N/A` |
| Target / Method | `vllm_ascend/platform.py` / `hccl-op-expansion-aiv` |
| Flag / Action | `qwen35_hccl_aiv_expansion` (`new`) |
| Phase / Primary | `prefill` / `ttft_s` |
| Workload | batch=32, in=1024, out=1, decode_steps=None, rounds=7, blocks=2 |
| Baseline / Host | `432430529560` / `f18cf803c5f6` |
| Dev Verdict | `pre_verify (未本地计时)` |
| Independent Verifications | 1 条独立复验（共 1 条） |
| Code Reviews | 0 条代码审查 |

## 0. 分阶段贡献者（真实模型身份）

| 研发阶段 | 贡献者身份（provider/model@harness） |
|---|---|
| 机会发现（Opportunity Discovery） | `google/gemini-4-neon-high@antigravity` (`coder-user-hust-lss-auto-88767b8df-nljjg/antigravity-main`) |
| 方案设计（Solution Design） | `google/gemini-4-neon-high@antigravity` (`coder-user-hust-lss-auto-88767b8df-nljjg/antigravity-main`) |
| 代码实现（Code Implementation） | `google/gemini-4-neon-high@antigravity` (`coder-user-hust-lss-auto-88767b8df-nljjg/antigravity-main`) |

## 1. 为什么优化（Motivation & Profiling Evidence）

- **瓶颈观测（Observation）**：r-hccl-aiv-pre-01 anchored Prefill profile (batch=8 chunk, tokens=8192, FULL_AND_PIECEWISE, 4 paired steps): P50 step proxy=455.78 ms (P95=462.96 ms). Rank 0 typical step stage=453.01 ms: computing=283.93 ms (62.7%), exposed_comm=149.05 ms (32.9%), free=20.04 ms (4.4%); Rank 1 typical step stage=453.95 ms: computing=282.92 ms (62.3%), exposed_comm=150.93 ms (33.2%), free=20.11 ms (4.4%). Exposed TP2 HCCL AllReduce (80 calls/step x 32 MiB) is the single largest unoverlapped bottleneck (~33% of Prefill step time). In baseline vllm_ascend, HCCL_OP_EXPANSION_MODE is unset (defaults to AI_CPU expansion) except for MiniMax-M2 (patch_minimax_m2_config.py:120).
- **可证伪假设（Hypothesis）**：Adding a default-off AscendConfig boolean switch qwen35_hccl_aiv_expansion that sets HCCL_OP_EXPANSION_MODE=AIV in vllm_ascend/platform.py (before EngineCore/worker spawn) and vllm_ascend/worker/worker.py (before init_distributed_environment) switches TP2 HCCL AllReduce from AI_CPU expansion to AI Vector Core (AIV) expansion. L0 2x910B2 benchmarks showed 80x32MiB AllReduce dropping from 148.7 ms to 136.2 ms (-12.5 ms/chunk = -2.8% Prefill) and FULL NPUGraph 80x128KB Decode AllReduce dropping 2.50x from 2.80 ms to 1.12 ms; live Qwen3.5-35B-A3B smoke tests showed Prefill TTFT -3.15% / +3.07% throughput and Decode TPOT -5.16% / +4.58% throughput with 0/224 token mismatches.
- **否证条件（Falsifier）**：12-arm ABBA verification shows any token mismatch (>0/896), or Prefill TTFT improvement stays within the A/A noise band, or any metric regresses beyond noise, or the OFF path deviates from unpatched baseline.
- **查重与路径差异**：New opt-in boolean flag qwen35_hccl_aiv_expansion (default False) targeting vllm_ascend/platform.py (and worker startup fallback in vllm_ascend/worker/worker.py) with method hccl-op-expansion-aiv. Distinct from qwen35_mm_allreduce_fused (which fuses RowParallelLinear matmul+AllReduce via npu_mm_all_reduce_base in ops/linear.py) and distinct from upstream MiniMax-M2-only patch_minimax_m2_config.py; no existing registry/evidence entry covers HCCL_OP_EXPANSION_MODE=AIV for Qwen3.5. Orthogonal to all compute/GDN/NZ optimizations and strictly no-op when False.
- **基线逻辑步摘要**：status=`anchored`, samples=4, kv_range=[0, 0], P50=455776.125 us, P95=462959.3 us
- **Rank 0 Top 算子**：ChunkGatedDeltaRule(25.671%), GroupedMatmul(19.624%), MatMulV3(11.857%)
- **Rank 1 Top 算子**：ChunkGatedDeltaRule(25.969%), GroupedMatmul(19.375%), MatMulV3(11.913%)

## 2. 如何实现（Implementation & Numerical Tests）

- **改动说明**：Added default-off boolean field qwen35_hccl_aiv_expansion: bool = False to AscendConfig (vllm_ascend/ascend_config.py). Added _set_hccl_op_expansion_mode_env(ascend_config) in vllm_ascend/platform.py called from NPUPlatform.check_and_update_config (step 11, before EngineCore/worker spawn) and a matching worker-side guard in NPUWorker.__init__ (vllm_ascend/worker/worker.py, before torch.npu.set_device and init_distributed_environment) that sets HCCL_OP_EXPANSION_MODE=AIV only when qwen35_hccl_aiv_expansion=True and HCCL_OP_EXPANSION_MODE is unset. Added 4 unit tests in tests/ut/test_qwen35_hccl_aiv_expansion.py.
- **开关与默认状态**：`qwen35_hccl_aiv_expansion`（默认关闭，关闭路径保持基线行为）
- **设计权衡与守卫**：Opt-in default-off AscendConfig.qwen35_hccl_aiv_expansion sets HCCL_OP_EXPANSION_MODE=AIV in NPUPlatform.check_and_update_config (before EngineCore/worker spawn) and NPUWorker.__init__ (before torch.npu.set_device / HCCL init), preserving explicit user env overrides and remaining a strict no-op when False.
- **补丁规模**：4 个文件，+72 / -0 行，5042 bytes（SHA256 `d6ba602429bc4ecc`）
- **涉及文件**：`tests/ut/test_qwen35_hccl_aiv_expansion.py`, `vllm_ascend/ascend_config.py`, `vllm_ascend/platform.py`, `vllm_ascend/worker/worker.py`
- **数值与边界测试（numerical_passed=True）**：1) pytest --noconftest -q tests/ut/test_qwen35_hccl_aiv_expansion.py: 4/4 PASSED (default False, no-op when False, sets AIV when True, preserves explicit env override). 2) 2x910B2 TP2 spawn parity+graph test: OFF env=None 80xDecAR=2.800ms vs ON env=AIV 80xDecAR=1.110ms (2.52x); prefill (8192,2048) BF16 max_diff=0.000000, decode NPUGraph (32,2048) BF16 max_diff=0.000000. 3) Live Qwen3.5-35B-A3B smoke: Prefill TTFT -3.15% / +3.07% tps (0/224 mismatches); Decode TPOT -5.16% / +4.58% tps (0/224 mismatches).

## 3. 失败过什么（Failed Attempts & Dead Ends）

- 作者未记录额外失败尝试（首轮命中或复用已有实现）。

## 4. 实验结果与代码审查（Results, Verifications & Reviews）

- 本提交为 `--pre-verify` 模式 C 代码交接，尚未运行本机计时，等待独立验证。

### 4.2 独立验证记录（Mode C / 跨机复验）

| Verify ID | 验证者身份 | 独立 | 硬件 | Verdict | 主指标增益 | p 值 | L4 归因 |
|---|---|---|---|---|---|---|---|
| `v-hccl-aiv-pre-01` | `deepseek/deepseek-v4.1-flash@codebuddy` | `True` | `Ascend910B2` | `within_noise` | `+2.58%` | `0.96875` | `unverified` |

### 4.3 代码审查记录（Code Reviews）

- 暂无独立代码审查记录，可通过 `python lab.py review add` 提交。

## 5. 可迁移经验与局限（Takeaways & Limitations）

- **可迁移经验**：On 2x910B2, default container HCCL expansion falls back to AI_CPU for Qwen3.5 (upstream only sets AIV for MiniMax-M2). Switching to AIV cuts 80x32MiB Prefill AllReduce by 12.5ms (-3.15% TTFT smoke, -2.80% Block-0 ABBA with 0/448 mismatches) and 80x128KB Decode FULL-graph AllReduce by 2.52x (2.80->1.11ms, max_diff=0.0).
- **已知局限与未覆盖边界**：Submitted as pre_verify_patch for independent Mode-C verification; prior local Block-0 ABBA completed 8/12 arms (-2.80% TTFT, +3.48% tps, 0/448 mismatches) before server restart.

## 6. 复现与完整性核验（Reproducibility & Integrity）

```bash
python lab.py profile <your_run_id> --task task-prefill-hccl-aiv-expansion --use-task-workload --devices 0,1
python lab.py verify-submission coder-user-hust-lss-auto-88767b8df-nljjg-r-hccl-aiv-pre-01 --devices 0,1
python lab.py report verify coder-user-hust-lss-auto-88767b8df-nljjg-r-hccl-aiv-pre-01
```

- `patch_sha256`: `d6ba602429bc4ecc4166c30ad66424ccbb26b37076e158845c55a4a4d19ee5ab`
- `workload_sha256`: `88e778309587bd303898b493a32639942c11208b77b30ed7fadfa5b511a48343`
- `submission_binding_sha256`: `329a01dae62dbea4ecfb4953dead490ebdfffa813131c0b0e64f1aeae6b59757`
- `report_binding_sha256`: `87c4d2a0f1f8d84ec1e730dc80910d25f3096788444f0628d6282bde7526a0b7`
- `live_binding_sha256`: `1f392ebb6b11aea2c77b3b8cb04813c8afbb2fa45b2a25ef50a7f028104b29d9`

> **适用边界**：本报告仅覆盖进程内诊断负载（`acceptance_passed: null`，开关默认关闭），不替代正式服务五数据集/长窗口/算力/成本验收。
