# Qwen3.5 推理优化实验室

用一个实验编号串起一个可证伪的优化假设。msAgent 解释性能证据，Coding Agent 在独立的 vllm-ascend checkout 中研发，Python 负责可重复的采集、比较和证据校验。Skill 记录跨实验仍有用的排查方法。

## 先跑一次

在本目录使用 Python 3.12。下面的命令只需标准库，无需 NPU、模型服务或父目录历史数据。每次使用新编号。

```bash
python lab.py demo first --csv
cat runs/first/result.json
python -m unittest discover -s tests -v
```

去掉 `--csv` 就会通过本地 stdio 启动 msprof-mcp，并对每卡调用 analyze_op_statistic。默认解释器为 `/root/.venvs/msprof-mcp/bin/python`，可用 `MSPROF_PYTHON` 指定装有 msprof-mcp 的 Python。工具不可用时显式选择 `--csv`。两种模式都会输出 profile.json 供分析，MCP 另外保留 mcp.json。

[examples/prefill](examples/prefill/) 保留双卡 Prefill 的两份算子表与两份 step 表。A/B 使用独立的合成测试数据，三轮各两个请求，故意让第二轮首个请求的输出分歧。预期为 **reject_tokens，1/6**。仅用于校验流程，不代表模型质量或性能。demo 不启动模型或更新 Skill。

正式目标、数据集、连续窗口和证据口径见 [优化目标说明书](../优化目标说明书.md)。

## 一轮如何运转

| 阶段 | 执行者与决策 | runs/<id>/ 交接物 |
|---|---|---|
| 立题 | 先查相关 Skill。选定 Prefill 或 Decode、batch 和重复次数 | plan.json |
| Profiling | worker 预热后仅采一次，MCP 提取逐卡热点 | raw/、profile.json、ask-msagent.md |
| 瓶颈定位 | msAgent 核对时间线、依赖与回退，提出一个假设及否证条件 | diagnosis.json |
| 代码优化 | Coding Agent 定位代码，新增或复用单个默认关闭的开关，执行数值和回退测试 | change.json、candidate.patch |
| 验证 | runner 用同一份补丁分别运行 B0 和 B1，逐请求检查输入与输出 | arms.json、B0/B1 日志与 JSONL、result.json |
| 经验复用 | Agent 复核结果，提炼适用条件和排查动作，用 learn 写入 Skill | manifest.json、lesson.md、Skill references/ |

[AGENTS.md](AGENTS.md) 定义角色和字段。[Skill](.agents/skills/ascend-inference-loop/SKILL.md) 是下一轮入口。交接使用文件，便于跨会话继续。msprof-mcp 执行数据分析工具调用。msAgent 和 Coding Agent 由当前会话或各自客户端承担，脚本不托管大模型，也不会自行把数据发给外部服务。

### 只分析已有采集

```bash
python lab.py analyze example --raw examples/prefill
cat runs/example/ask-msagent.md
```

传入单次 TP2 采集目录，需同时有 rank0 和 rank1 的 op_statistic.csv。若有 step_trace_time.csv，取各卡 Stage 最接近中位数的步。以 ask-msagent.md 为分析请求，把实际分析者的结果填进 diagnosis.json。若缺 step 锚点，回查 trace_view.json 等时间线。analyze 不会把旧采集绑定到新源码。

### 在双卡上做一次新实验

依赖本机 [优化环境](../优化环境说明书.md) 的 CANN、虚拟环境、模型和两个源码仓。首次准备可执行 `bash setup-engine.sh`，本工作区已准备。脚本从本机 va-partial 浅克隆到 engine/，校验基线提交 74f0c0a27 并复用已编译扩展，适合 Python 改动。宿主 vLLM 使用 /root/npu-stack/git/vllm-partial。编译型改动需要另行匹配构建产物。可通过 ASCEND_QWEN_SOURCE 指定其他兼容 checkout。

```bash
npu-smi info
export ASCEND_RT_VISIBLE_DEVICES=0,1
python lab.py profile trial01 --phase prefill --batch 32 --rounds 7
cat runs/trial01/ask-msagent.md
```

先选两张空闲卡。采集成功后按 [协作协议](AGENTS.md) 完成两个角色的工作。可参考 [诊断样例](examples/prefill/diagnosis.json) 和 [研发样例](examples/prefill/change.json)。为新假设定义单个以 `qwen35_` 开头、默认关闭的布尔开关。演示的占位开关仅用于离线回放。若开发新路径，保留引擎改动未提交直至 verify 完成。实机采集要求起始工作树干净。

```bash
python lab.py verify trial01
cat runs/trial01/lesson.md
```

复核实验后再回写。以下命令展示回放案例的用法，已收录同类经验时直接复用。

```bash
python lab.py learn first --rule '发现输出分歧时先复测 B0 并核对输入哈希，再检查目标路径是否命中。'
```

learn 校验清单并复算原始结果，只新增同名 references 文档，不覆盖既有条目。建议记录触发条件、动作和失效边界。新一轮在同等负载下重采，检查上轮预测是否成立。运行错误保留在 failures.jsonl 和日志中，不直接升级为经验。

## 判定与边界

- [qwen35.json](qwen35.json) 固定 Qwen3.5-35B-A3B、BF16、TP2、图模式、显存比例 0.95 和批处理上限。AsyncLLM 进程内诊断使用固定种子。Prefill 输入 1024、输出 1，Decode 输入 1、输出 64。Decode 的整批速率包含首 token 阶段。每臂预热一次，正式轮数至少三次。仅 profile 进程开启 Profiler。
- B0 关闭开关，B1 打开。校验提交、补丁、输入哈希和逐请求 token。实机首轮出现分歧即中止后续轮次，输出 reject_tokens 并记录从零开始的轮次和请求位置。汇总前检查缺轮、长度和无效测量值。失败不覆盖旧数据。
- 按轮计算输出速率、请求等权平均 TTFT 和适用时的 TPOT，分别取 B1/B0 配对倍率中位数。速率至少提高 10%，可用时延指标分别至少降低 5%，仅标为 review_signal，其他为 no_signal。Prefill 不计算 TPOT。这是诊断筛选，未测噪声区间，不自动启用或合入。
- 权重记录文件大小与修改时间，未对全部分片做内容哈希。命中、回退、逐卡算子归因和数值单测由 Agent 复核。未覆盖 HTTP 服务、五套冻结数据集、连续窗口、有效算力与成本验收，acceptance_passed 始终为空。

## 仓库边界

实验仓库跟踪 lab.py（命令入口）、evidence.py（证据和比较）、msprof.py（MCP 客户端）、worker.py 与 launch.sh（引擎）、配置、回放样本、测试和自有 Skill。engine/ 是独立 Git 仓，runs/ 保存本机实验，均已忽略。复制或发布经验时应另存相关清单和证据，避免仅保留本机路径。本地运行无需旧采集目录。
