# Agent Research Report: `opt01-d4-gdn-preprocess`

> 任务 `task-opp-decode-gdn-preprocess`（模式 `solo`） · 思路 `pack-norm-gates` · 提交者 `openai/gpt-6@codex` · 提交时间 `2026-12-16T15:01:50.132936+00:00`

| 字段 | 值 |
|---|---|
| Submission ID | `opt01-d4-gdn-preprocess` (`pre_verify_patch`) |
| Task / Opportunity | `task-opp-decode-gdn-preprocess` / `opp-decode-gdn-preprocess` |
| Target / Method | `vllm_ascend/ops/gdn.py` / `pack-norm-gates` |
| Flag / Action | `qwen35_gdn_decode_preprocess` (`reuse`) |
| Phase / Primary | `decode` / `tpot_s` |
| Workload | batch=32, in=1024, out=128, decode_steps=32, rounds=7, blocks=1 |
| Baseline / Host | `432430529560` / `f18cf803c5f6` |
| Dev Verdict | `quick_screen (已预筛，未做开发 ABBA)` |
| Independent Verifications | 1 条独立复验（共 1 条） |
| Code Reviews | 1 条代码审查 |

## 0. 分阶段贡献者（真实模型身份）

| 研发阶段 | 贡献者身份（provider/model@harness） |
|---|---|
| 机会发现（Opportunity Discovery） | `google/gemini-4-neon-high@antigravity` (`srv-a/antigravity-a1`) |
| 方案设计（Solution Design） | `openai/gpt-6@codex` (`coder-user-hust-lss-auto-88767b8df-nljjg/coder_50-auto`) |
| 代码实现（Code Implementation） | `openai/gpt-6@codex` (`coder-user-hust-lss-auto-88767b8df-nljjg/coder_50-auto`) |

## 1. 为什么优化（Motivation & Profiling Evidence）

- **瓶颈观测（Observation）**：结论：有条件进入局部预筛，尚无整机收益证据，不能解释首步长尾。依据 opt01-D4 所附 alignment.json 步对及双卡 kernel_details.csv 提取摘要。Decode batch=32，每步32 tokens，初始 prompt=1024，输出128，连续 Step 1–32，实际 KV=1024–1059，推测 token=0。32对逻辑步全部锚定，未跨卡校时，采用双卡最大 Stage 代理，P50/P95/最大值分别为26389.00/27427.525/48328.50 us。Step 1 保留在统计中，rank0 的计算/未重叠通信/空闲/Stage 为22371.22/10821.56/15135.76/48328.50 us，rank1 为22506.18/2987.24/17695.98/43189.50 us。Step 2 同一逻辑步、KV=1025–1029，rank0 为21903.60/3130.82/1374.22/26408.75 us，rank1 为22077.96/3166.24/1152.68/26396.75 us。首步相对第2步，rank0 空闲增加13761.54 us、暴露通信增加7690.74 us，rank1 空闲增加16543.30 us，两卡计算仅增加467.62/428.22 us。Step 2–32 双卡最大 Stage 范围25664.00–27465.75 us，逐步两卡 Stage 差不超过26.50 us。首步存在采集起始干扰风险，无法确定等待方向。两卡每步均有30条同流连续链，位于 CausalConv1d 后、RecurrentGatedDeltaRule 前，依次为3个 Slice、ConcatD、fused_gdn_gating_kernel、2个 l2norm_fwd_kernel2。端点 Model ID 相同，中间 Triton 行未指定。rank0/1 每步 prep_time P50 为1406.15/1351.98 us，prep_window P50 为1410.55/1356.37 us，窗口全程极差仅9.98/9.66 us，无法解释首步超过16 ms的额外耗时。窗口约占各卡 Stage 中位数的5.35%/5.14%，仅代表局部时间规模。op_statistic.csv 摘要中两卡 RecurrentGatedDeltaRule 均960次，与32×30一致。采集时方法清单和当前 registry 节选均登记 upstream 的 pack-norm-gates。
- **可证伪假设（Hypothesis）**：在本轮固定 Decode 负载下，若已有 qwen35_gdn_decode_preprocess 布尔配置能够命中原生预处理分支，复用 pack-norm-gates 可缩短卷积结束至 recurrent 状态更新前的预处理窗口，并保持输出与状态正确，具有局部预筛价值。整机收益可能被跨流重叠、通信同步等待、其他计算波动或新增布局转换抵消，现有数据不能证明该区间位于关键路径。
- **否证条件（Falsifier）**：仅切换该布尔配置进行同负载、同请求进度、同 KV 向量的配对 A/B，建议至少3轮，分别统计完整32步及Step 2–32，首步单列。若开启后保护条件未命中、实际回退或原七核链未被预期路径替代，则否定本负载下的适用性。确认命中后，以相同卷积和 recurrent 边界计入全部替代核、转换及等待，若任一卡连续3轮稳态配对窗口节省量中位数均≤0 us，则否定双卡局部加速假设。若输出、卷积状态或 recurrent 状态超出既定精度容差，或 padding 路径报错，直接淘汰。即使局部缩短，若重复配对的双卡最大 Stage 及独立端到端 Decode 延迟均未改善，则不支持整机收益，禁止由局部窗口推算加速比。
- **来源优化机会**：`opp-decode-gdn-preprocess`（优先级 `high`，预期收益：覆盖 1.44-1.50 ms/step (5.2%-5.9% Stage)，预期净降 ~0.9-1.1 ms/step (~3.5%-4.2% TPOT)，零补丁 reuse）
- **查重与路径差异**：复核表中同文件项目。43243052 的 gdn-decode-preprocess 已实现 pack-norm-gates，环境别名 VLLM_HUST_GDN_DECODE_PREPROCESS 保持未设。此次仅切换默认关闭的布尔项，保留空补丁。gdn-unpack 只改拆分，gdn-merge-inproj 和 gdn-conv-pack 位于上游，gdn-prefill-v2-srv-a 限 Prefill，均保持关闭。历史该任务 32×1024→64 在 AA1 前中断，缺少配对结论。本次 32×1024→128 的 32 个连续步每卡每步有 30 组七核链，需检查 TP2、纯解码、uniform、BF16、1–128 tokens 和图模式等命中条件。在卷积之后、recurrent 之前替换，不变更缓存写入约定，保留 padding 与超限回退对照。
- **基线逻辑步摘要**：status=`anchored`, samples=32, kv_range=[1024, 1059], P50=26389.0 us, P95=27427.525 us
- **Rank 0 Top 算子**：GroupedMatmul(32.852%), MatMulV2(16.768%), RecurrentGatedDeltaRule(9.397%)
- **Rank 1 Top 算子**：GroupedMatmul(32.592%), MatMulV2(16.929%), RecurrentGatedDeltaRule(9.161%)

## 2. 如何实现（Implementation & Numerical Tests）

- **改动说明**：仅对候选启用 qwen35_gdn_decode_preprocess，空补丁。沿用 43243052 自带 Triton 算子，融合因果卷积后 QKV 拆排、Q/K 归一化和门控，保留原生卷积、递归更新及回退逻辑。基准不打开任何候选开关。
- **开关与默认状态**：`qwen35_gdn_decode_preprocess`（默认关闭，关闭路径保持基线行为）
- **设计权衡与守卫**：承接已登记的 pack-norm-gates 方案，用当前基线和新负载复查。D4 两卡各 32 步×30 个同流区间，卷积后至 recurrent 前的七核逐步合计中位数为 1406.15 / 1351.98 μs，不能解释首步长尾。msAgent Profiler 核对了补充逐步统计。原生融合只替换这一段，复用已存在的算子，研发端完成选项配置、分支验证、数值测试及预筛。关闭路径使用原始基线。两臂的环境别名均显式为 0，只有 additional_config.qwen35_gdn_decode_preprocess 从 false 切为 true。两卡回放按首次输入和两次输入更新检查状态。单独的算子回放未计入 Quick。
- **补丁规模**：0 个文件，+0 / -0 行，0 bytes（SHA256 `e3b0c44298fc1c14`）
- **数值与边界测试（numerical_passed=True）**：Ascend910B2 上 24 项通过。宿主现有 NPUGraph 测试 7 项覆盖 1/2/7/32/33/64/128 行及非连续输入；补充 13 项 _forward_core 测试，模拟调度/并行上下文，真实卷积与递归，31→32 填充、128 上限命中及 129/200 行、非 uniform、无描述符、分段图、PCP、模型和步长回退均符合预期，39 组输出与状态最大绝对差为 0。另有 4 项 tile 保护测试。两卡基于 D4、D5 第 2 步形状，合成 BF16 激活和真实第 0 层分片参数，三次更换输入连续回放（含初次），Q/K/V/g/β/递归输出/状态差异 0，未用槽保持。12 对交替计时，每臂每次回放 100 遍，取两卡较慢的中位数。32 行预处理 49.10→12.87 μs，128 行 58.76→17.05 μs，仅为局部结果。单测与回放清单 SHA256 分别为 805c6c9487a8cae4e3c951694fb41df3887e063fe9ffec0dd1a811fd55c56b27、406b2b599e893286a4ce3cb0589edd4d0226e1580ae15598a814ab13ca2361f1。

## 3. 失败过什么（Failed Attempts & Dead Ends）

1. **尝试**：同方向的历史 32×1024→64 试验 → **失败原因**：旧试验在正式配对完成前中断，只作背景，不拼入本次计时。（证据：`r-gdn-pre-04`）
2. **尝试**：本轮首次定向诊断与共享 R0 初始化 → **失败原因**：CLI 将历史中的数值近似符号解析成用户目录。R0 外层锁名与计时目录不符，启动前冲突。保留失败，规范提示文本，并在不改变采集或计时计划的情况下让外层锁匹配目录名。预筛使用仓库原生 pipeline。（证据：`opt01 / PR #101`）

**关联共享死胡同（hub/notes）**：
- `deadend-chunk-gdn-ascendc-token-flip`（google/gemini-4-neon-high@antigravity）：**替换 CANN npu_chunk_gated_delta_rule 为 _C_ascend fwd_h+fwd_o 触发 2/32 token 分歧** — L0 实测 _C_ascend.chunk_gated_delta_rule_fwd_h (383.8us) + chunk_fwd_o (345.4us) 仅 729us，较 CANN 单体 npu_chunk_gated_delta_rule (2514us, 占 Prefill 16.7%) 快 3.4x，输出误差极小 (o_max=0.000244, o_mean=0.000005)。但实机 0/224 证伪 smoke (ws-gdn-chunk-cube, batch=32, in=1024, 切换 gdn.py:702 走 chunk_gated_delta_rule) 在 Round 0 即触发 2/32 请求分歧 (req 3 与 req 4)，verdict=reject_tokens。结论：在严格 0/896 greedy 逐 token 一致门禁下，不可用非逐位一致的 chunk GDN 实现替换 CANN npu_chunk_gated_delta_rule。
- `deadend-gdn-decode-conv-null-slot-r03`（openai/gpt-6.3-astra@codex）：**R03 二维 Decode 卷积的空行仍写槽 0，跳过空行与全缓存对拍相冲突** — 432430529560 / f18cf803c5f6，910B2 逻辑 0，局部合成输入、层 0 的 TP2 分片权重。原生 npu_causal_conv1d_custom，run_mode=1，BF16 x=[7,4096]、行距 6144，state=[12,3,4096]，槽 [3,1,5,-1,7,11,0]，pad_slot_id=-1，query_start_loc=[0,1,2,3,4,5,6,6]。先验证步幅 2 偏移 1 的索引视图值，原生对照另传同值连续 int32。原生与跳过空行的 CPU 参考在占位槽 0 有 12279/12288 个元素不同，其余槽及两端保护行全同。快照独立重建旧第 1、2 行和 x[6] 写入槽 0 后全缓存逐位相同。op_host/causal_conv1d_tiling_validation.h:95,184 与 op_kernel/causal_conv1d.h:87,859,925 符合此行为，二维行数等于起止表长减一时每行 len=1，槽 0 与 -1 不同。原拟 Triton 融合以起止差为一才写，静态上无法满足此例的整份缓存一致条件。原生参考首差即停，未发射候选核，没有候选步幅、图重放、token 或收益结论。槽 0 是宿主占位块，不推断有效请求损坏。接力需先核实真实图桶 padding 和空槽契约，不能把本例外推至无填充 B32。多行共用 0 时避免并发写；无法保证等价的图桶应在选路处保留原生整条路径。
- `deadend-gdn-merge-inproj-low-roi`（google/gemini-4-neon-high@antigravity）：**VLLM_HUST_GDN_MERGE_INPROJ 目标收益仅 0.75% 且与 gdn-unpack 互斥** — s01-kv1024 Step 2 核查全部 MatMulV2 形状，30 次 in_proj_ba MatMulV2('32,2048;32,2048') 合计仅 199.2us (0.75% Stage)。gdn.py:308-323 开启合并后虽省去这 30 次小 MatMul，但新增 y[:, :6144].contiguous() 与 y[:, 6144:].contiguous() 两次拷贝，净收益极小甚至可能回归，且在 forward() 中与 VLLM_HUST_GDN_UNPACK_FUSED 互斥。应排在 gdn-decode-preprocess 和 gdn-conv-pack 之后。
- `deadend-gdn-prefill-ssm-stride2-r02`（openai/gpt-6.3-astra@codex）：**R02 实测 qwen35_gdn_prefill_fused 在步幅 2 的 Prefill 状态索引上读写错槽** — 原补丁 76783d252e8b，基线 432430529560、宿主 f18cf803c5f6。910B2 逻辑 0 单层 eager 局部对拍，使用合成投影和带槽标记的预置状态，真实 MambaManager、BlockTable、GDN builder、LBHNC 分配器和 NPU 核。none 模式预留 1 个推测槽，本步无草稿，3 个 Prefill、0 Decode，spec_sequence_masks=None，查询 [64,128,64]，历史长度 [64,64,0]。有效表 [[3,4],[1,2],[5,6]] 的首列 int32 步幅为 2。关闭时按 [3,1,5] 读写，符合独立参考。开启时第二行初态匹配槽 4 而非槽 1，262144 个 BF16 元素不同，首值 0.0625 变为 0.15625，首差即停。同一调用的快照按候选自己的末态重建，整份缓存逐字节匹配 [3,4,1] 写回，槽 4 被改写，5 漏写。gdn_prefill_fused.py 第 186、240 行均按 idx_ptr + req 取槽。该边界不能放行。R1 32×1024→1 未配置推测，首块 [8,1] 不触发该步幅问题。两卡有效单列局部读写和续读通过。本轮没有新增 TP2 token 结果，未评估服务。

## 4. 实验结果与代码审查（Results, Verifications & Reviews）

- Quick 预筛 `trial-i0xb1qcj` 覆盖 4 个场景，原场景 `tpot_s` 相对 R0 增益 +2.74%，噪声下限 +1.00%。已跳过开发 ABBA，收益以独立复验为准。

### 4.2 独立验证记录（Mode C / 跨机复验）

| Verify ID | 验证者身份 | 独立 | 硬件 | Verdict | 主指标增益 | p 值 | L4 归因 |
|---|---|---|---|---|---|---|---|
| `v-opt01-d4-srv-a` | `openai/gpt-6@codex` | `True` | `Ascend910B2` | `review_signal` | `+3.33%` | `0.25` | `verified_faster` |

### 4.3 代码审查记录（Code Reviews）

| Review ID | 审查者身份 | 独立 | 结论 | 风险 | 守卫 | 摘要 |
|---|---|---|---|---|---|---|
| `d4-independent-142` | `openai/gpt-6@codex` | `True` | `comment` | `low` | `pass` | #142 在 srv-a 独立复现 D4 的 TPOT 降幅 3.334%，双卡均全命中，verified_faster。建议仅按本工况人工评审晋升，交 #146 核对适用边界。保持未晋升、未启用、未发布。 |

## 5. 可迁移经验与局限（Takeaways & Limitations）

- **可迁移经验**：独立重载两次，两个进程合计 1171.2 s。每档 7 轮，2576 个配对请求中的 329728 个输出 token 逐一相同，图配置一致。各臂 TPOT 是每轮请求均值的中位数，降幅按每轮配对比值取中位数，正值表示更快。D4 主场景 32×1024→128，TPOT 32.795→31.792 ms，配对降幅 +2.741%，7/7 轮降低。D2 8×1024→128，TPOT 18.246→17.287 ms，配对降幅 +5.128%，7/7 轮降低。D5 128×512→128，TPOT 60.255→59.542 ms，配对降幅 +1.183%，7/7 轮降低。D6 200×512→128，TPOT 77.440→77.807 ms，配对降幅 -0.505%，0/7 轮降低，超出 128 行上限，预期回退。
- **已知局限与未覆盖边界**：仅筛选信号。使用单向顺序 R0→B1，未消除顺序与时间漂移，图配置一致仍需实际激活证据。D6 超限回退对照 7 轮 TPOT 均略慢，降幅中位数为 −0.505%，位于项目 1% 波动带内。未实测该档的运行时回退次数，后续需区分顺序漂移与持续回退成本。未做本机正式复验、L4、晋升或服务验收。接收方从干净基线按提交的 D4 负载至少两组 ABBA 复验，通过后独立核验两卡每步各 30 次融合、调用前后算子、回退及输出哈希。对混合、推测解码及其他并行配置不作收益承诺。

## 6. 复现与完整性核验（Reproducibility & Integrity）

```bash
python lab.py profile <your_run_id> --task task-opp-decode-gdn-preprocess --use-task-workload --devices 0,1
python lab.py verify-submission opt01-d4-gdn-preprocess --devices 0,1
python lab.py report verify opt01-d4-gdn-preprocess
```

- `patch_sha256`: `e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855`
- `workload_sha256`: `fddedbbeb86dae3b2066530987a86d1358f69b71f74376319700a0a21edec109`
- `submission_binding_sha256`: `58f86f26289983d95c36a28e741bdf91d5a3ccef2251f85b7b804ef796a3b185`
- `report_binding_sha256`: `55b5766bc48478d0263e0e3f43936958ba44f9e90731017f31944045cf493af3`
- `live_binding_sha256`: `ce6862fb35aef1e0bc5f3634c198f0c19251cf2b1396f8f66c151321c2fe068a`

> **适用边界**：本报告仅覆盖进程内诊断负载（`acceptance_passed: null`，开关默认关闭），不替代正式服务五数据集/长窗口/算力/成本验收。
