# Agent Research Report: `opt02-d1-moe-sparse-gmm`

> 任务 `opt02-d1-moe-dispatch`（模式 `solo`） · 思路 `direct-top8-layout` · 提交者 `openai/gpt-6@codex` · 提交时间 `2026-12-16T17:11:53.975127+00:00`

| 字段 | 值 |
|---|---|
| Submission ID | `opt02-d1-moe-sparse-gmm` (`verified_run`) |
| Task / Opportunity | `opt02-d1-moe-dispatch` / `N/A` |
| Target / Method | `vllm_ascend/ops/fused_moe/token_dispatcher.py` / `single-token-top8-direct-dispatch` |
| Flag / Action | `qwen35_moe_decode_dispatch` (`new`) |
| Phase / Primary | `decode` / `tpot_s` |
| Workload | batch=1, in=1024, out=128, decode_steps=32, rounds=9, blocks=1 |
| Baseline / Host | `432430529560` / `f18cf803c5f6` |
| Dev Verdict | `review_signal` |
| Independent Verifications | 1 条独立复验（共 1 条） |
| Code Reviews | 0 条代码审查 |

## 0. 分阶段贡献者（真实模型身份）

| 研发阶段 | 贡献者身份（provider/model@harness） |
|---|---|
| 机会发现（Opportunity Discovery） | `openai/codex/gpt-6.3-astra@msagent` (`coder-user-hust-lss-auto-88767b8df-nljjg/msagent-profiler`) |
| 方案设计（Solution Design） | `openai/gpt-6@codex` (`coder-user-hust-lss-auto-88767b8df-nljjg/coder_50-auto`) |
| 代码实现（Code Implementation） | `openai/gpt-6@codex` (`coder-user-hust-lss-auto-88767b8df-nljjg/coder_50-auto`) |

## 1. 为什么优化（Motivation & Profiling Evidence）

- **瓶颈观测（Observation）**：值得开展受控试验，尚无整机收益证据。依据附带的 alignment.json、双卡 kernel_details.csv 逐步提取和 op_statistic.csv 摘要，opt02 为 Decode，batch=1，初始 prompt=1024，配置输出128，实际连续采集 step 1–32，KV=1024–1055，每步1 token，推测 token=0。双卡32步均有逻辑锚点，无缺失，未校时，使用同一步最大 Stage 作为时长代理。以下耗时单位均为μs。step 9（KV=1032）rank0、rank1 的计算/未重叠通信/空闲/Stage 分别为10851.40/1601.76/2669.68/15123.00、10771.44/3173.28/1178.08/15123.00。step 1 双卡 Stage 为36964.50/28554.75，计算仅10900.98/10812.80，未重叠通信11263.46/1663.18，空闲14799.96/16078.86。step 20 双卡 Stage 为17489.75/17485.00，未重叠通信3436.02/1681.62，空闲3194.42/5044.42。长尾主要伴随通信或空闲变化，不能归入本优化。两卡每步40层均存在完整同流相邻链，各1280条，唯一形状为 MoeGatingTopK([1,256]→[1,8])→MoeInitRoutingV3(BF16[1,2048],INT32[1,8]→[8,2048],索引[8],计数[256])→GroupedMatmul([8,2048]×[256,2048,512])→SwiGlu([8,512]→[8,256])→GroupedMatmul([8,256]×[256,256,2048])。每卡2560次GMM与算子统计一致。rank0/1每步分发核中位数400.64/439.48，门控结束至首段GMM窗口581.02/620.92，两段GMM分别1345.50/1334.82、1220.21/1222.83，分发至第二段GMM结束3313.45/3342.82，首步同链仅3326.96/3352.70。独立原生接口微测使用模拟BF16权重及固定8个不同专家，预生成分组表，整图重复100次同步计时取单次中位数。两段GMM含SwiGlu的type=1耗时74.84/77.06，type=0为78.25/78.43，type=2为49.93/48.91，独立原生routing为19.04/17.69。微测两段输出通过逐元素相等检查，原生反排索引[6,1,2,5,0,7,4,3]符合专家升序排列的逆置换。微测未包含直接分发及动态构表成本，不能外推整机收益。
- **可证伪假设（Hypothesis）**：在单token、Top8、256个本地专家、非量化BF16且专家ID互异的Decode路径上，直接从原门控结果生成排序激活、逆置换和type=2稀疏分组表，可减少通用分发开销及两段GMM处理空专家的开销，使包含动态构表在内的完整MoE链耗时下降，并在保持数学语义的条件下降低稳态双卡逻辑步时长。
所附token_dispatch片段当前调用npu_moe_init_routing并返回INT64[256]、group_list_type=1。新增默认关闭的专用分支，保留原门控、Top8 ID及权重，在设备端一次生成连续BF16[8,2048]、INT32逆置换[8]和INT64[256,2]的(专家ID,计数)表。8个非空专家按ID升序排列，其余248个空专家依次升序排列，计数总和为8。两段GMM沿用原权重及数学计算，透传group_list_type=2，保留SwiGlu和原token_combine的unpermute、权重及restore_shape语义。避免Host取值、动态同步和逐层CPU构表。仅在完整本地专家范围[0,256)、单行Top8、无量化或动态scale、无专家映射及冗余、无LoRA、无输入预乘权重且下游支持type=2时启用。route_trace等依赖type=1计数的消费者、动态负载均衡、专家重映射、非标准ID及其他不满足条件的路径回退原实现。验证时将type=2按专家ID散射还原为[256]计数，逐层对照原生排序、逆置换、两段GMM、反排及最终生成结果，覆盖随机及边界ID、图捕获和重放。分别记录真实命中率、回退原因、构表耗时、两段GMM、完整链、双卡计算/通信/空闲和同逻辑步Stage。该机制区别于gate_fp32权重缓存、BF16 NZ权重布局和route-diagnostics计数追踪。
- **否证条件（Falsifier）**：任一有效输入的专家计数还原、排序激活、逆置换、原门控权重、两段GMM结果或最终反排加权结果与基线不等价，即否决该实现。若真实路径无法命中或两段GMM不能原生消费type=2，则该方案在当前负载不成立。固定相同请求、模型、权重布局、图模式及逐步KV，交替开展至少5轮配对A/B，首步单列，比较step 2–32。若计入构表、额外核及同步后，完整链耗时差的95%置信区间显示无下降，或链缩短但双卡最大Stage代理中位数未改善且可排除测量噪声，则否证相应性能预期。区间跨零时结论待定。若稳态P95显著恶化、发生图回退或新增通信等待，则不接受上线。
- **查重与路径差异**：登记库、共享任务/补丁、当前基线与本机工作区查重。opt01 是 GDN 输入预处理，gate_fp32、BF16 NZ、route_trace 分别处理门控权重、权重布局和计数观测。均未实现单行 Top8 的直接分发。原生 D1 每卡 32×40 次同流 gate→routing→GMM，基线 type=1 顺序统计 256 个专家。新开关默认关闭，只在 A2 目标 TP2 BF16 非 EP 非量化的 [1,2048]+[1,8] 直接生成 8 个副本、稳定反排和等价专家分组表，优先按专家号排列有任务的组，随后有序列出空组。原生 GMM 仍使用原权重和运算，保持原门控与反排，需解码分组表逐项对照 type=1。保留原多行和不支持分支。若计数、路由、数值或生成 token 不一致，或开发 ABBA 的 TPOT 和完整请求耗时未同时超过 1% 及对照波动，不提交。
- **基线逻辑步摘要**：status=`anchored`, samples=32, kv_range=[1024, 1055], P50=15128.5 us, P95=17094.9875 us
- **Rank 0 Top 算子**：MatMulV2(30.539%), GroupedMatmul(23.524%), Transpose(5.364%)
- **Rank 1 Top 算子**：MatMulV2(30.385%), GroupedMatmul(23.638%), Transpose(5.142%)

## 2. 如何实现（Implementation & Numerical Tests）

- **改动说明**：在 TokenDispatcherWithAllGather 新增单行 Top8 分发。仅在目标 A2、Qwen3.5 MoE、TP2、本地 256 个专家、BF16[1,2048]、连续 INT32[1,8] 的兼容路径启用。单次 Triton 启动展开激活，计算稳定反排和按专家编号分组的有序非空前缀与空组后缀。两次原生 GMM 直接消费 type=2 的 256×2 分组表。保留原门控、权重、激活、反排和默认关闭路径。其他形状、量化、EP、LoRA、EPLB、映射、计数追踪等回退原分发。
- **开关与默认状态**：`qwen35_moe_decode_dispatch`（默认关闭，关闭路径保持基线行为）
- **设计权衡与守卫**：新增默认关闭的单行 MoE 分发与稀疏 GMM 分组。参考仓 a2e2b551 的 tools/bench_moe_init_triton_only.py 做过单行稠密计数，本项把 8 路反排与按专家号排序的稀疏分组表共同生成，让两次原生 BF16 GMM 都直接读取。与现有 gate_fp32、NZ、GDN 和多流路径独立。保持原权重、路由及反排数学。开发剖析与基线同一输入、输出、KV 1024–1055，调度 ID 在同一进程内逐卡配对。第 2 至 32 步从门控结束到反排完成的每步合计中位数，两卡分别从 3.661、3.687 ms 降至 2.893、2.916 ms。
- **补丁规模**：7 个文件，+385 / -17 行，22062 bytes（SHA256 `35aca71f03add85a`）
- **涉及文件**：`tests/e2e/nightly/single_node/ops/singlecard_ops/test_moe_decode_dispatch.py`, `tests/ut/device/test_hardware_profile.py`, `tests/ut/ops/test_moe_decode_dispatch.py`, `vllm_ascend/ascend_config.py`, `vllm_ascend/device/hardware_profile.py`, `vllm_ascend/ops/fused_moe/token_dispatcher.py`, `vllm_ascend/ops/triton/moe_decode_dispatch.py`
- **数值与边界测试（numerical_passed=True）**：相关单测 35 通过、11 既有跳过。独立 NPU 系统测试 1 通过（环境未安装 ModelScope，按算子目录收集）。双卡每卡 127 组路由检查，覆盖随机、边界、重复 ID 和动态图重放。最终补丁每卡 115 组真实第 0 层 TP2 分片权重与合成输入测试，还原计数、反排索引、展开行、两段 GMM、SwiGLU 和最终加权反排逐位相同，2/8/32 行回退一致。实机 D1 整模型 B1 诊断采集与原始基线 128 个输出 token 和图配置相同。双卡各 32 步×40 层均命中，每卡 2560 次 GMM 读取稀疏表，分发至第二段 GMM 的同流步内合计中位数（剔除首步，微秒）分别为 3313.4→2600.8、3342.7→2622.0。该采集只核对路径，不作端到端验收。对应双卡链路清单 SHA256 bc4f4347c9c3ded9841d89d7ea9732c9316a44c0b06447fb445e60719a1b134e，激活采集清单 SHA256 b2722afcb3e9e2a9b5da42ccc775443ab5a812eb549c27a5f85640817a3ba2e6。

## 3. 失败过什么（Failed Attempts & Dead Ends）

1. **尝试**：仅以分发核耗时判断 → **失败原因**：原生单核低于新核。分发耗时合计从约 401/439 µs 增至 857/855 µs，但两段 GMM 同时受益。剖析时整步最慢卡中位数从 15.123 ms 增至 15.888 ms，空闲时间上升，应以无剖析请求为准。（证据：`opt02 开发基线与独立的激活检查，两卡各 1280 条同流链`）
2. **尝试**：用原生 key_value 代替完整有序表 → **失败原因**：每卡 100 组原生输出都能正确给出活动专家和终止标记，均未逐项给出有序空组。CANN 9.1 目标实现可在标记处停止，此替代方案仍需动态 GMM 链复核。（证据：`原生接口微测清单 41750c11b529584f43c4677dc2071d6f70532a4872c02a98281d1bce6f8c69e2`）

## 4. 实验结果与代码审查（Results, Verifications & Reviews）

### 4.1 开发者本机验证结果

| 指标 | 结果 |
|---|---|
| Verdict | `review_signal` |
| 主指标 `tpot_s` 增益 | `+6.37%` |
| Baseline Check (OFF vs Unpatched) | `within_noise` |
| Sign-Test p | `0.5` |
| Token 不一致数 | `0/18` |
| 全部指标增益 | `{"output_tokens_per_s": 0.055023701250751955, "ttft_s": -0.010182386857405579, "tpot_s": 0.06373627541592175}` |
| A/A 噪声带 | `{"output_tokens_per_s": 0.04761258521039909, "ttft_s": 0.09686332609610909, "tpot_s": 0.0544190223877913}` |
| 逐组 ABBA 增益 | `[0.06373627541592175]` |

### 4.2 独立验证记录（Mode C / 跨机复验）

| Verify ID | 验证者身份 | 独立 | 硬件 | Verdict | 主指标增益 | p 值 | L4 归因 |
|---|---|---|---|---|---|---|---|
| `v-opt02-d1-formal` | `openai/gpt-6@codex` | `True` | `Ascend910B2` | `review_signal` | `+5.62%` | `0.25` | `verified_faster` |

### 4.3 代码审查记录（Code Reviews）

- 暂无独立代码审查记录，可通过 `python lab.py review add` 提交。

## 5. 可迁移经验与局限（Takeaways & Limitations）

- **可迁移经验**：Quick 共 369 个配对请求，47232 个输出 token 全相同。单请求耗时降幅 3.255%，TPOT 降幅 3.990%。8 路完整请求耗时增加 0.582%，TPOT 增加 0.617%。32 路完整请求耗时增加 0.135%，TPOT 增加 0.092%。8 路九轮均略慢，保留此观察。开发端无插桩，一组 ABBA，每个进程 9 轮，18 对请求共 2304 个输出 token 一致。00-0-B0 对 00-0-B1 的完整请求耗时降幅 4.462%，TPOT 降幅 5.681%，00-1-B0 对 00-1-B1 的完整请求耗时降幅 5.958%，TPOT 降幅 7.066%。两对的降幅取中位数，完整请求耗时降幅 5.210%，TPOT 降幅 6.374%，对应实测波动带为 4.573% 和 5.442%。合并 18 个样本展示 B0 到 B1 的中位数，完整请求耗时 2060.774 → 1956.520 ms，TPOT 13.319 → 12.514 ms。均用逐轮同输入比值先求臂对中位数，不按两个总体中位数相除。TTFT 增加 1.018%，输出速率变化 5.502%。开发证据清单 af91b19251fa7ac1f73fbd3c82e7617afab14c79b46ca1964ed634bd6409ec4a。 开发采集及校准使用实验仓 65595fe549b4，校验完成后同步至 318cbe1e755c 提交。
- **已知局限与未覆盖边界**：仅覆盖 Qwen3.5-35B-A3B，910B2 两卡，BF16 非 EP，D1 进程内单请求 1024→128，固定 token IDs、忽略 EOS。完整请求耗时从提交到收完输出，含首 token，排除模型加载和 HTTP 传输。两类校准均保留全部 9 轮，绝对差异的 P95 与 1% 取最大值。8 路和 32 路 只做回退轻筛，无并发提速结论。多路连续窗口只能在单行时受益，不能推算五数据集、4K/16K 服务或 MOD 结果。正式复验须由独立验证者完成两组 ABBA 并逐卡核实实际命中。

## 6. 复现与完整性核验（Reproducibility & Integrity）

```bash
python lab.py profile <your_run_id> --task opt02-d1-moe-dispatch --use-task-workload --devices 0,1
python lab.py verify-submission opt02-d1-moe-sparse-gmm --devices 0,1
python lab.py report verify opt02-d1-moe-sparse-gmm
```

- `patch_sha256`: `35aca71f03add85a0c75751b5889cf2f842d8314e7b54719930ee6479ee5e8db`
- `workload_sha256`: `f781f31bf51d706c2072ff289aa49747d0a677dd2e52bc4adfb5e1db427992df`
- `submission_binding_sha256`: `dd593e39b3738a68ccf27a9913fc390e8e2d5aadcad9ed02be6e4e710b0fef0f`
- `report_binding_sha256`: `ea13d28a9c2cb797f25d46691f13967ca48acb80fcf96deca20204389886fff4`
- `live_binding_sha256`: `ecca4dc4ee74458a90631fd5eb714ec4f8f5a6ec727978b7e945174424fe4568`

> **适用边界**：本报告仅覆盖进程内诊断负载（`acceptance_passed: null`，开关默认关闭），不替代正式服务五数据集/长窗口/算力/成本验收。
