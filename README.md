# Qwen3.5 推理优化实验室

一个编号跟踪一个阶段、一个负载和一个可证伪假设。msprof-mcp 提取数据，msAgent 解释证据，Coding Agent 查重、写代码和测试，实验脚本判定候选，人工复核后把可迁移经验写入 [Skill](.agents/skills/ascend-inference-loop/SKILL.md)。正式服务验收另见 [优化目标说明书](../优化目标说明书.md)。

## 离线回放

在本目录使用 Python 3.12，每次选一个新编号。以下命令只需标准库。

```bash
python lab.py demo first-replay --csv
cat runs/first-replay/result.json
python -m unittest discover -s tests -v
```

[样例](examples/prefill/) 使用真实双卡汇总 CSV 和合成 A/B 请求。预期第二轮首个请求出现分歧，得到 **reject_tokens，1/6**。demo 不调用模型、不测性能、不写入 Skill。

## 1. 核对研发基线与已有实现

```bash
bash setup-engine.sh
python lab.py doctor
python lab.py inventory
```

[基线清单](registry/baseline.json) 固定 [based/split-batch-baseline 的 432430529](https://github.com/vLLM-HUST/vllm-ascend-hust/commit/432430529560260f942b880c609c590fe2ba7752)，保留原始参考点 `74f0c0a27`。分支后续前移不会改变实验。宿主 vLLM 为 `f18cf803c`，Triton Ascend 为 `3.2.2`。B0 与 B1 使用同一候选构建。

- [setup-engine.sh](setup-engine.sh) 准备独立的 engine/，复用 va-partial 的原生扩展和版本文件。已安装包可能仍显示旧提交。doctor 检查源码 HEAD、登记标识、依赖和扩展哈希。运行时兼容性仍需双卡验证，编译型改动须匹配重建。可用 ASCEND_QWEN_SOURCE 指向另一份同提交源码。
- [upstream.json](registry/upstream.json) 登记 10 项上游路径，其中 8 项可切换，另有内部条件分派和诊断代码。初始 enabled 为空，可选优化均关闭。清单区分源码存在、配置启用、运行命中和性能验证。后两项为空表示尚无验证证据。
- [local.json](registry/local.json) 与 [rejected.json](registry/rejected.json) 由复核者在实验之间维护。沿用上游条目字段，补充拒绝原因、证据位置和重试条件。查重覆盖开关、方法和文件，语义重复仍需复查调用链。修改清单需另开实验编号。

## 2. 采集与解释双卡数据

以下命令只分析旧采集。输入应为同一次 TP2 采集，目录名包含 rank0、rank1，逐卡各有一份 op_statistic.csv。旧采集不能直接用于实机 verify。

```bash
python lab.py analyze offline01 --raw examples/prefill
cat runs/offline01/ask-msagent.md
```

[msprof.py](msprof.py) 默认调用本地 msprof-mcp 提取算子统计。若同目录有 kernel_details.csv、trace_view.json、communication_matrix.json，另尝试分析 kernel、重叠和通信，缺项见 mcp.json。可用 MSPROF_PYTHON 指定解释器，默认优先使用 /root/.venvs/msprof-mcp/bin/python。加 `--csv` 跳过 MCP，仍会进行双卡配对。

**调用模型需显式启用。** 本机已准备 .msagent-venv，新环境可按以下步骤安装和配置。示例需预先设置 OPENAI_API_KEY、LLM_BASE_URL 和 LLM_MODEL。仅使用允许处理相关性能数据和源码的服务，凭证不要写入仓库。

```bash
python -m venv .msagent-venv
.msagent-venv/bin/python -m pip install -r requirements-agent.txt
.msagent-venv/bin/msagent config --llm-provider openai --llm-base-url "$LLM_BASE_URL" --llm-model "$LLM_MODEL" -w "$PWD"
python lab.py diagnose offline01
```

[analyst.py](analyst.py) 按 MSAGENT_BIN、本地虚拟环境、PATH 的顺序查找 msagent，调用 Profiler 角色，使用手动执行审批，保存 msagent-*/session.log、trace.jsonl 和结构化响应。仅接受正常结束且未截断的结果。已填写的 diagnosis.json 不会被覆盖。也可给 analyze 或 profile 加 `--msagent` 直接衔接。未启用时由分析者按 ask-msagent.md 填写 diagnosis.json，注明实际作者。证据不足时留空 target、填写 missing，停止研发。

### 新实验

按 [环境说明](../优化环境说明书.md) 选择空闲设备，从干净的引擎和宿主工作树开始。下例预先选定 Decode 的 TPOT 为主指标，五组 ABBA 共需 22 个独立计时进程，另有一个采集进程。

```bash
npu-smi info
export ASCEND_RT_VISIBLE_DEVICES=0,1
python lab.py profile d01 --phase decode --batch 32 --profile-rounds 5 --rounds 7 --blocks 5 --primary tpot_s --msagent
```

[配置](qwen35.json) 固定 BF16、TP2、图模式、种子和调度上限。Prefill 输入 1024、输出 1，Decode 输入 1、输出 64。每次启动预热一轮。仅采集进程启用 Profiler 和 [StepWorker](step_worker.py)。按实际调度的请求、已计算 token 数与本步 token 数生成逻辑步摘要，写入 raw/step_map.json。

[alignment.py](alignment.py) 将逐卡 step_trace_time.csv 映射到同一逻辑步，核对阶段、实际 batch、token 数、图配置和请求摘要。图配置不能证明实际回放命中。重复、缺失、上下文冲突和未配对的步见 alignment.json。按上下文分组，选两卡共同的 P50、P95、最慢步，少于 20 步标记 small_sample。profile.json 的算子排名覆盖整次采集，不能单凭排名确定关键路径。

无校时证据时使用两卡 Stage 较大值作代理。外部 step_map.json 可按 `ranks[rank][本地Step]` 提供 logical_step、phase、batch、tokens、graph、request_hash，并用 evidence 注明来源。仅当 clock_aligned 为 true 且各步有同一时基的 start_us、end_us 时计算跨卡时间跨度。只有 CSV 步号时标为 step_id_only，仅供初筛。check 要求目标阶段存在 anchored 配对。

## 3. 先查重，再实施

根据 [协作协议](AGENTS.md) 复核 diagnosis.json。先填写 change.json 的 flag、action、review，在**修改代码之前**运行以下命令。

```bash
python lab.py check d01
```

- reuse 复用已有开关，要求阶段、方法和路径匹配，保留空补丁。例如 Decode 的 `vllm_ascend/ops/gdn.py`、`pack-norm-gates` 可选 `qwen35_gdn_decode_preprocess` 或 `VLLM_HUST_GDN_DECODE_PREPROCESS` 之一。这两个入口指向同一实现。
- extend 增强已有路径，说明差异和回退条件。new 新增候选，禁止重复既有开关或同路径同方法。两者均需实际补丁和 ascend_config.py 中独立的 `qwen35_*` 布尔配置，默认 False。新增文件用 `git -C engine add -N 文件路径` 纳入 diff。
- check 冻结 review.json 和诊断摘要。随后完成实现、数值和边界测试，补写 change、test 及 numerical_passed。保留未提交补丁。只有 numerical_passed 为 true 才进入计时。这是研发者对独立数值测试的确认，命令、容差与结果应可复核。

## 4. 无插桩验证

```bash
python lab.py verify d01
cat runs/d01/result.json
cat runs/d01/lesson.md
```

verify 保存 candidate.patch、arms.json、每个进程的 settings、日志和 JSONL。清除继承的 VLLM_HUST_*，显式设置环境变量及 additional_config，B0 和 B1 只差目标开关。检查提交、补丁、清单、运行器、配置及扩展是否漂移。权重分片仅记录大小和修改时间。失败记录见 failures.jsonl。已开始计时的编号不可重跑。

1. 先做两次 B0，记为 AA0、AA1。再按 B0/B1/B1/B0 重复 `--blocks` 组，默认 2 组。每进程测量 `--rounds` 轮，默认 7，至少 3。每轮对照 AA0 的输入摘要和逐请求输出 token。B0 分歧记 unstable_baseline，B1 分歧记 reject_tokens，立即停止性能判定。
2. Prefill 默认主指标 TTFT，可改为 input_tokens_per_s。Decode 默认 TPOT，可改为 output_tokens_per_s。吞吐按整批计算，Decode 包含首 token。时延逐请求等权平均，单 token 输出不计算 TPOT。各指标波动带取 A/A 逐轮倍率偏离 1 的绝对值 P95 与 `--noise-floor` 较大值，下限默认 1%。
3. 每对相邻异臂先算逐轮 B1/B0 倍率中位数，再取跨对中位数。任一指标退化超过自身波动带记 regression。主指标在带内记 within_noise。主指标改善超出波动带但各对方向不一致记 needs_retest。各对方向一致且无超限退化记 review_signal，允许其他指标持平。
4. 每个 ABBA 组取正反两对主指标增益均值，超过该指标波动带记一次胜出。单侧精确符号检验以组为单位，假设各组独立。默认两组只适合筛选，五组全胜可达到 p=0.03125。实验前选定组数，不按结果追加组数或更换主指标。

### 归因与复盘

另做带插桩的双卡归因，保留原始命中记录、形状、调用次数、耗时和回退。按 [证据格式](AGENTS.md#逐卡归因) 准备文件，再执行以下命令。

```bash
python lab.py attest d01 --evidence runs/d01/l4.json
python lab.py learn d01 --rule '在相同请求连续 Decode 时，核对已计算 token 数再对齐两卡，避免错配相邻步。'
```

attest 校验文件摘要与申报值，无法自动判读任意算子的插桩语义。仅在 review_signal、p ≤ 0.05、两卡命中与数值测试通过时，独立的 attribution.json 可标记 verified_faster。未命中记 not_activated，数值失败记 correctness_failed。原始 result.json 保持不变。learn 独立复算测量，用于人工复核后的诊断经验，允许记录失败，不覆盖既有条目。

**所有结果仅限本次进程内负载**，不自动启用、合入或替代正式验收。acceptance_passed 始终为 null。正式服务仍需按协议验证吞吐、TTFT、TPOT、质量、算力、五数据集、长窗口和成本。

engine/ 为独立 Git 仓，runs/、本机虚拟环境与配置均被忽略。分享实验时另存清单和必要证据，先检查日志中的敏感数据。
