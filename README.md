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

### msAgent 非交互分析

`diagnose` 和 `opp discover` 默认把算子摘要、最多 64 对逐步数据、已登记方法和源码文件名附在提示中，请 Profiler 直接返回 JSON。采集文件中的指令不可信。模型看到的文件名不能证明源码路径命中，未核对的时间线或依赖须在 `missing` 里说明。诊断或发布前仍要复查原始证据。

```bash
# 用已有、尚未生成 opportunities.json 的采集试跑，不写共享机会池
python lab.py opp discover <run_id> --max 5 --no-publish
```

如需沿用原任务提示读取文件，可为单次调用设置 `MSAGENT_EVIDENCE_MODE=files`。两种模式均保留手动执行审批，标准输入关闭。需要审批的请求无法在批处理中交互处置。查看对应 `runs/<run_id>/msagent-*/` 下的 `prompt.txt`、`session.log` 和 `trace.jsonl`，取消 `files` 后重试，或在交互会话中人工复查。会话报错、缺少完整最终答复或 JSON 无效时，Lab 不接受结果。即使 CLI 返回 0 也按失败处理。已保存的诊断与机会文件不会被重试覆盖。

### msAgent 依赖检查

在运行 Lab 的同一终端和项目目录设置好 `MSAGENT_BIN`（如需）、`MSAGENT_HOME` 和 PATH。以下检查独立于 `lab.py doctor` 的引擎检查，无需 NPU 和模型密钥。

```bash
python tools/check_msagent.py
# 确认允许启动 MCP、访问文档服务及可能的 npm 下载后执行
.msagent-venv/bin/python tools/check_msagent.py --probe
```

第一条只检查 msAgent CLI、msprof-mcp 与 ascend-doc-mcp 的本地配置和依赖，不启动服务、不联网、不安装软件。`installed` 只表示找到 CLI，`unverified` 表示尚未验证连接。第二条对已启用的标准 stdio 服务执行初始化和工具枚举，检查 `analyze_op_statistic`，并通过 `search_docs` 查询公开算子 `aclnnGroupedMatmul`，命中对应文档才将文档服务标为 `available`。检查失败返回非零退出码。自定义服务标为 `unsupported`，需要按自己的配置验证。此处检查的是 Profiler 的工具，独立运行的 [msprof.py](msprof.py) 仍可指定其他解释器。

**准备文档工具。** 在 Linux 上为 msAgent 26.2.1 准备 Node.js 22 或更新版本，并满足所选 npm 包的版本要求。本次验证使用 Node.js 24 和 `@opencxd/ascend-doc-mcp@0.0.2-alpha-2`。从可信安装源安装与 CPU 架构匹配的 Node.js，确保 `node --version` 可用。以下两种方式任选其一。

- **按需下载**。确保 `npx --version` 也可用。启动器可能联网选择 npm 源并下载包。内网优先选择下方本地安装方式。
- **本地安装**。可用 npm 从获准的软件源安装到启动器默认目录，或从同平台环境迁移已核验的完整安装目录和依赖。确认 `package.json` 的 bin 入口存在。启动器优先用 Node 执行该入口，无需 npx。文档检索本身仍需访问文档服务。

```bash
npm install --prefix "$HOME/.msagent/ascend-doc-mcp" --ignore-scripts --no-audit --no-fund @opencxd/ascend-doc-mcp@0.0.2-alpha-2
```

**非默认目录或代理。** 编辑 `${MSAGENT_HOME:-$HOME/.msagent}/config/config.mcp.json`，保留其他服务。该版本按服务名整项覆盖默认配置。stdio 子进程默认继承 PATH、HOME 等少数变量。只在父 shell 导出自定义路径或代理可能无效。以下示例将两个绝对路径传给文档服务，分别指向包含 `bin/node` 和 `node_modules` 的目录。按需在此服务的 `env` 中设置 `HTTPS_PROXY` 或 `MSAGENT_NPM_REGISTRY`，不要填模型密钥，也不要提交本机配置。

```json
{
  "mcpServers": {
    "ascend-doc-mcp": {
      "command": "msagent-ascend-doc-mcp",
      "transport": "stdio",
      "enabled": true,
      "stateful": true,
      "env": {
        "MSAGENT_NODE_HOME": "/opt/node",
        "MSAGENT_ASCEND_DOC_MCP_PREFIX": "/opt/ascend-doc-mcp"
      }
    }
  }
}
```

离线或暂不查文档时，将上例中的 `enabled` 改为 `false`，重启会话。此时检查显示 `disabled` 并跳过该服务。文档工具不可用不影响本地 msprof-mcp 或 `analyze --csv`。若某次会话载入工具失败，先检查对应的 `session.log`，再用相同环境重跑显式检查。

### 新实验

按 [环境说明](../优化环境说明书.md) 选择空闲设备，使用 `npu-smi info -m` 的 Chip Logic ID 设置 ASCEND_RT_VISIBLE_DEVICES。doctor 和 plan.json 中的 logical_to_physical 保存逻辑号与物理设备的映射。从干净的引擎和宿主工作树开始。下例预先选定 Decode 的 TPOT 为主指标，每个长度默认一组 ABBA 初筛，共 8 个计时进程（含四次对照），另有一个采集进程。

```bash
npu-smi info
npu-smi info -m
export ASCEND_RT_VISIBLE_DEVICES=0,1
python lab.py profile d01 --phase decode --batch 32 --kv-lens 1024 --decode-steps 32 --rounds 7 --blocks 1 --primary tpot_s --msagent
```

[配置](qwen35.json) 固定 BF16、TP2、图模式、种子和调度上限。Prefill 输入 1024、输出 1，采集批次由 `--profile-rounds` 指定，默认 5。Decode 输出 64，`--kv-lens` 指定不同的初始 prompt 长度。每个进程先预热一轮。

固定 Prefill 允许批次间出现空调度步，逐请求核对两卡的输入分块从位置 0 连续覆盖到提示末尾。分块有重叠、缺口或请求数不符时停止分析，保留原始采集和失败记录。成功时在 `prefill_coverage.json` 和 P 系列矩阵摘要的 `coverage` 中查看批次、请求与输入 token 数。指定 `--output-len` 大于 1 时，首批后会进入 Decode，纯 Prefill 只采集一批，计时轮数仍由 `--rounds` 控制。

实验室使用 `FULL_AND_PIECEWISE`，对符合条件的纯 Decode 批次捕获整图，对 Prefill 和混合批次捕获分段图。采集和正式计时均使用引擎默认图档位，不指定 `cudagraph_capture_sizes` 或 `max_cudagraph_capture_size`。设备、软件版本和调度上限会影响最终档位。切换模式或档位后新建编号重新采集和计时，避免与旧基线混用。

启动后查看 `profile.graph.json` 和各计时进程的 `<arm>.graph.json`，其中记录引擎解析出的图模式、档位及上限。同一实验目录内，图配置与已有采集或 R0 不一致时停止。实际回放与填充量仍需核对调度和逐卡执行形状。

**多长度 Decode 实验**默认分别采集 128、1024、4096 三档。下例生成 d02-kv128、d02-kv1024、d02-kv4096 三个独立实验，各自有 plan、原始数据和判定。若只指定一个长度，保留原编号，如上例的 d01。当前最大长度为 8128，需为输出保留 64 个 token。

```bash
python lab.py profile d02 --phase decode --batch 32 --kv-lens 128 1024 4096 --decode-steps 32
```

Decode 在所有档位采集结束后统一释放本机设备锁，再逐档导出、分析、诊断和发现机会。逐档执行 diagnose、check 和 verify。若多个长度验证同一补丁，在改动前先完成各档 check，随后保持相同补丁逐档验证。各档结果分别报告，不混算收益。

**Decode 采集窗口**使用单批持续生成。仅采集进程启用 [StepWorker](step_worker.py)。先根据原始 prompt 长度、已计算位置和本步调度区间判断每个请求的阶段。区间完整落在 prompt 内属于 Prefill，完整落在 prompt 后属于 Decode，跨界或多阶段同批记 mixed，缺失元数据记 unknown。单独记录推测 token 数。预热结束后只准备采集，等全批都进入 Decode 再同步设备并启动 Profiler，连续采集固定请求集合的 `--decode-steps` 步（默认 32，范围 1 到 63）。遇到其他阶段或请求变化即停止，步数不足或双卡不一致时拒绝分析。

本机 torch_npu 的 TP Worker 为守护进程，仅负责采集。为避免停止采集时的 Python 模块跟踪异常，默认关闭 torch_profiler_with_stack。launch.sh 在 Worker 退出后用独立进程同步调用 `torch_npu.profiler.profiler.analyse`，再读取两份 op_statistic.csv 和 step_trace_time.csv。如果已有完整原始采集、缺少导出表，可在 NPU 环境单独运行以下命令。保留失败记录，重新分析用新编号。

```bash
run="$PWD/runs/d01"
(source /root/.venvs/vllm-ascend-npu.env && python -c 'from torch_npu.profiler.profiler import analyse; import sys; analyse(sys.argv[1])' "$run/raw")
python lab.py analyze d01-recovered --raw "$run/raw"
```

raw/step_map.json 保存逻辑步、每请求实际已计算的 KV 长度和推测 token 数。固定 Decode 窗口逐请求检查相邻步，正常每步 KV 增加 1，使用推测生成时最多再增加该请求上一步的推测 token 数。停滞、回退或跳步会阻止分析。分块调度时不同请求可能先后进入 Decode，因此采集窗口内的实际 KV 范围以 alignment.json 的 kv_range 为准。raw/skipped-*.json 记录窗口前跳过的步。测量进程不启用 Profiler，整批输出吞吐仍包含首 token 阶段，诊断 Decode 优先看 TPOT。

[alignment.py](alignment.py) 将逐卡 step_trace_time.csv 映射到同一逻辑步，核对阶段、实际 batch、token 数、图配置和请求摘要。图配置不能证明实际回放命中。重复、缺失、上下文冲突和未配对的步见 alignment.json。按上下文分组，选两卡共同的 P50、P95、最慢步，少于 20 步标记 small_sample。profile.json 的算子排名覆盖整次采集，不能单凭排名确定关键路径。

无校时证据时使用两卡 Stage 较大值作代理。外部 step_map.json 可按 `ranks[rank][本地Step]` 提供 logical_step、phase、batch、tokens、graph、request_hash，并用 evidence 注明来源。仅当 clock_aligned 为 true 且各步有同一时基的 start_us、end_us 时计算跨卡时间跨度。只有 CSV 步号时标为 step_id_only，仅供初筛。check 要求目标阶段存在 anchored 配对。

### 复用本机已有的双卡采集

同一基线和输入上换一个优化假设时，可以先预览。普通 `profile` 仍会重新采集，适合独立重复实验。

```bash
# 查看可用原件、跳过原因和本次需要的采集启动次数
python lab.py profile d03 --phase decode --kv-lens 1024 --reuse-profile auto --preview
# 只接受指定的 d01 原件，不符合条件就停止
python lab.py profile d03 --phase decode --kv-lens 1024 --reuse-profile d01
# 每个 KV 长度分别匹配，仅启动缺失的档位
python lab.py profile d04 --phase decode --kv-lens 128 1024 4096 --reuse-profile auto
```

- `--preview` 读取本机环境快照和证据，不创建轮次、不锁卡、不调用模型。每行计划包含 `profile_source`、`skipped` 和 `planned_engine_starts`。实际执行会重新检查。需要保证零启动时，用预览给出的原始编号替代 `auto`，每次指定一个长度。
- `auto` 只查本机 `runs/` 下有完整 `inputs.json` 的原始开发采集。引擎和宿主版本、父基线、开关、模型、运行环境、采集代码、设备及映射、批量、输入输出长度、Prefill 批次或 Decode 窗口必须匹配。还会复核实测图、输入摘要、逐请求输出长度、双卡锚点和原始文件清单。缺少图、没有记录运行环境脚本摘要与插件配置或采集程序变化的旧证据不适用。无匹配时会申请设备重新采集。
- 复用时还会比较进程继承的编译、通信和设备开关摘要，包括 `VLLM_USE_AOT_COMPILE`、`HCCL_OP_EXPANSION_MODE` 等。启动器覆盖的源码路径与缓存目录不参与这项比较。缺少该摘要的旧采集需要重采。
- 可以跨任务、Agent 和同版本干净工作区复用。仍须通过当前任务的认领和负载检查。计时轮数、ABBA 组数、主指标及噪声门槛由新计划决定。只复用诊断证据，不能作为新的独立观测、Quick、正式计时或 L4 归因。
- 新轮次在 `plan.json` 记录原编号、采集时间和原始清单摘要。`profile.json` 的 `raw` 指向原始目录。保留来源目录，不要移动、删除或改写。新轮次独立生成对齐分析、诊断提示和候选文件。查重、验证和结果复算会检查原件。需要直接读取原始核时间线的工具使用原始采集目录。开发计时中断后，`next` 会建议先在干净工作区复用可用的原始采集，正式计时须重新完整执行。

### 按场景采集双卡性能

用 [profile_matrix](tools/profile_matrix.py) 比较同一引擎在不同批量、上下文和到达方式下的行为。只给前缀时打印全部计划，不创建目录、不占卡。正式运行沿用上文的环境、设备映射和干净基线要求。新建矩阵时使用新前缀，恢复时沿用原前缀。

```bash
python -m tools.profile_matrix preview
python -m tools.profile_matrix fixed01 --cases P1 D3 D6 --devices 0,1 --execute
python -m tools.profile_matrix dynamic01 --cases M1 M2 --devices 0,1 --csv --execute
```

| 编号 | 目标批量或并发上限 | 每请求输入 token | 每请求输出 token | 采集方式 |
|---|---|---|---|---|
| P1、P2、P3 | 1、32、8 | 1024、1024、4096 | 1 | 各发 5 批，按实际 Prefill 步对齐 |
| D1、D2、D3、D4 | 1、8、16、32 | 1024 | 128 | 固定请求集合，连续 32 个 Decode 步 |
| D5、D6 | 128、200 | 512 | 128 | 同上，核对实际活跃批量和 KV 长度 |
| D7 | 16 | 4096 | 128 | 同上，检查长上下文 |
| M1 | 16 | 128 至 4096 | 上限 8 至 128 | 先提交 8 个请求，收到首个 token 后再提交 8 个 |
| M2 | 32 | 128 至 2048 | 上限 8 至 128 | 共 96 个请求，每完成一个就补入下一个，直至排空 |

矩阵加 `--reuse-profile` 时，P、D 场景自动匹配本机原件，M1、M2 仍重新采集。预览显示每个场景的来源和整个矩阵的预计启动次数。可以与 `--reuse-r0` 叠加。即使固定场景全部命中，也要用新的无插桩 R0 计时。报告列出复用来源，恢复时沿用已绑定的采集。

用 `--resume` 预览剩余启动次数，确认后加 `--execute` 才会归档未完成的目录并继续。未共享 R0 时，M1、M2 在采集阶段一起保存独立 R0，已完成的场景无需再启动。若运行环境脚本、插件配置或继承的开关变化，请先恢复原环境，或用新前缀重新规划。

```bash
python -m tools.profile_matrix next01 --cases P1 P2 D1 --reuse-profile --reuse-r0 --devices 0,1 --csv
```

默认每项独立启动采集和无插桩 R0 计时，全部 12 项需要 24 次引擎启动。加 `--reuse-r0` 后，先独立采集各项，再用一个新的干净 R0 进程按原顺序计时，完整矩阵共 13 次启动。每项使用独立的请求编号和预热，切换时检查 KV 是否释放。要求关闭前缀缓存，各项的设备、基线、环境和实际图配置必须一致。跨场景仍可能受缓存和执行顺序影响。此选项仅用于诊断，正式验证保持独立进程。

```bash
python -m tools.profile_matrix shared01 --reuse-r0 --devices 0,1 --csv --execute
# 中断后先核对原计划，再恢复
python -m tools.profile_matrix shared01 --resume
python -m tools.profile_matrix shared01 --resume --execute
python -m tools.matrix_report shared01
```

- 可选 `--workspace <id>` 选择独立工作区，`--csv` 跳过 MCP。先检查高并发场景的显存与 KV 容量。请求无法进入目标 Decode 窗口时不缩批或减少步数。
- 新矩阵在 `progress/` 保存采集、分析和 R0 的完成记录。恢复时按原计划检查设备、工作区、代码和文件摘要，跳过已完成的采集。导出或分析失败后从保留的原始采集重新分析。共享 R0 在 `baseline/shared/<序号>/` 按场景写数据，完整进程成功后才提交结果。中途失败的计时移到 `interrupted-*/`，整次重测。旧矩阵仍可生成离线报告。
- 在 `runs/.matrix/<前缀>/failures.jsonl` 查看失败场景、操作和初步分类。单实验的 `lab.py next` 区分环境失败、数值分歧和性能结论。分类只用于排查。正式 ABBA 计时中断后仍用新编号重测，禁止拼接。

在 `runs/.matrix/<前缀>/` 查看 `matrix.json` 和逐项摘要（如 `D6.json`）。`scheduled_batches` 和 `scheduled_tokens` 来自两卡对齐后的实际调度，可能与提交量不同。P、D 复用 `lab.py profile`，完整数据在 `runs/<前缀>-<编号>/`，如 `runs/fixed01-D3/`。可按下文单独执行诊断、查重和验证。D 系列矩阵输出 128 个 token，普通 `lab.py profile` 仍默认输出 64 个。

M 系列在矩阵目录下单独归档，使用固定种子的合成输入、不同输出预算并保留 EOS。先采集至多 48 个调度步，按 `phase_counts`、`coverage.mixed_observed` 和 `coverage.target_batch_observed` 核对实际阶段和批量。只有观测到 mixed 步才能据此分析混合调度。再用独立的无插桩 R0 进程按相同请求规格计时，预热不计入结果。两次调度可能不同。

在 M 系列摘要的 `baseline` 查看实际峰值在途请求数、输出吞吐和 TTFT、TPOT、请求总时延的均值及 P95、P99。吞吐按首个提交至最后一个完成的墙钟时间计算，单 token 输出不计入 TPOT。分位数须结合样本数解读。逐请求数据见 `R0.requests.json`。

`output_comparison` 列出采集与 R0 各自生成的 token 总数，以及输出哈希、长度或结束原因有差异的请求编号。存在差异时，不能将采集轨迹直接归因到 R0 的逐请求耗时。M 系列仅用于进程内诊断，不进入单开关晋升或 HTTP 服务验收。各场景分别报告，不汇总为一个加速比。

### 统一基线、跨场景报告和机会发现

先用小矩阵验证流程。以下命令中的 `sweep01` 是同一次采集的前缀。首次执行采集后，后续命令可单独运行，无需重复占卡。

```bash
python -m tools.profile_matrix sweep01 --cases D3 D7 M1 --devices 0,1 --csv --execute
python -m tools.matrix_report sweep01
python -m tools.matrix_discover sweep01
# 确认所选模型服务可处理本机采集摘要、代码索引及历史记录后再执行
python -m tools.matrix_discover sweep01 --per-case 3 --max 5 --execute
```

**计时口径。** 每个场景都独立启动 profiler 和干净源码的无插桩 R0，跳过预热。配置、设备、引擎提交和实际图档位须一致。P、D 的 R0 在 `runs/.matrix/<前缀>/baseline/<实验编号>/`，独立于原实验的 `check`、`verify`。固定请求默认测 7 轮，按请求等权汇总 TTFT、TPOT、E2E，吞吐用总 token 数除以各批计时窗口之和。多请求固定批次从恢复调度开始计时，排除预先入队时间。仅比对采集与计时共有的输入轮次，差异编号为从 0 开始的 [轮次, 批内序号]。M 系列仍按一轮动态到达计时，差异编号为请求 ID。时延及吞吐均取自 R0。

固定场景在生成摘要和离线报告时都逐轮校验 R0 的 `elapsed_s`。按批量和输入、输出 token 数复算吞吐，并检查每个请求的首 token 时延、总时延和整批耗时依次不减。仅当全部 R0 轮次都没有 `elapsed_s` 时，才从输出吞吐反推耗时。新旧格式混用、吞吐不符或请求时延超出计时窗口时停止生成结果。

**离线报告。** `matrix_report` 在矩阵目录新建 `report-*/REPORT.md` 和 `report.json`。它校验所用证据的清单和摘要，从原始计时记录复算指标。旧采集可以没有 `inventory.json` 或 `prefill_coverage.json`。一旦清单记录了这些文件，缺失或内容变化都会中止报告生成。缺失场景单列，未记录独立基线的旧固定场景仅展示采集信息。Prefill 轨迹输入总量与计划不符时保留计时、标出缺口，并跳过该场景的机会发现。未完成任何场景、证据变化或跨场景基线不一致会停止。

- 对比 P1→P2、P2→P3、D1→D2→D3→D4、D5→D6、D3→D7、D3→M1 和 D4→M2。只比较同一矩阵内实际完成的组合。报告列出右侧与左侧的指标比值，JSON 还包含相同阶段逐卡中位耗时差（右减左，μs）。动态对照涉及多项变量，不能据此宣称加速。
- 逐阶段查看双卡计算、未重叠通信、空闲与 Stage 差，核对 KV 范围、推测 token、各卡累计耗时前五的算子及实际调度量。无校时时步耗时用两卡 Stage 较大值。只有两卡每步都检出 40 次形状一致的目标 BF16 投影时才计算投影填充占比，证据不足时 `projection` 为空。此处不推断实际图回放命中。
- 报告保留均值、P95、P99 和样本数。少量请求的分位数只供排查，跨批量、跨输入长度的比值不代表候选开关的 A/B 收益。

**本地机会发现。** `matrix_discover` 默认预览可分析的场景、缺口和最大调用次数，不写文件、不调用模型。加 `--execute` 会生成独立报告，先让 msAgent 逐场景检查证据，再归并根因和排序。完整矩阵最多调用 13 次，全部缺证据时跳过归并。沿用手动执行审批。分析期间请保持引擎工作区干净，并停留在采集时的提交。工具在逐场景调用前后和保存最终排序前复核工作区，并检查候选源码路径是否属于采集提交。每次最多申请 1–5 条单场景候选，`--max` 控制最终优先展示的条数。

在新报告目录的 `opportunities.json` 查看优先候选、排序理由、对应工况、源码、正确性风险、否证条件和关联 Hub 记录。`deferred` 保留其余根因，`missing` 记录证据缺口。按源码、方法和假设合并相同项，模型归并必须完整覆盖候选且不得重复或虚构引用。关联 Hub 项仅按路径和方法提示复查。中断或返回无效时检查 `failures.jsonl` 和会话子目录，重试会另建目录。不会改写原实验、发布共享机会或触发验收。复核后再按下文执行单项查重与验证。

## 3. 先查重，再实施

根据 [协作协议](AGENTS.md) 复核 diagnosis.json。先填写 change.json 的 flag、action、review，在**修改代码之前**运行以下命令。

```bash
python lab.py check d01
```

- reuse 复用已有开关，要求阶段、方法和路径匹配，保留空补丁。例如 Decode 的 `vllm_ascend/ops/gdn.py`、`pack-norm-gates` 可选 `qwen35_gdn_decode_preprocess` 或 `VLLM_HUST_GDN_DECODE_PREPROCESS` 之一。这两个入口指向同一实现。
- extend 增强已有路径，说明差异和回退条件。new 新增候选，禁止重复既有开关或同路径同方法。两者均需实际补丁和 ascend_config.py 中独立的 `qwen35_*` 布尔配置，默认 False。新增文件用 `git -C engine add -N 文件路径` 纳入 diff。
- check 冻结 review.json 和诊断摘要。随后完成实现、数值和边界测试，补写 change、test 及 numerical_passed。保留未提交补丁。只有 numerical_passed 为 true 才进入计时。这是研发者对独立数值测试的确认，命令、容差与结果应可复核。

## 4. 无插桩验证

默认先做 Quick，达到任务条件后直接交接给独立验证者。新任务只在确需额外开发对照时要求开发 ABBA。
已有任务遵守冻结的约定。单候选从首次采集算起，弱信号可在 3 次启动后停止，默认独立复验完成共
15 次，正向结果再做两次 L4 采集，共 17 次。单独的服务实验、重试和额外复验组另计。

### 从研发补丁到独立复验

在原实验完成 `check`、实现和数值测试后，保留引擎工作区的未提交补丁。以下命令直接读取
`runs/d01` 里的诊断和计划，自动选择原工作区及设备。可以在实现前用 `plan` 预览。

```bash
python lab.py pipeline plan d01
python lab.py pipeline screen d01
python lab.py pipeline report d01
# recommendation 为 verify 且任务约定的收益条件通过时，直接提交
python lab.py submit d01 --task "$task_id" --from-quick
```

| 阶段 | 运行内容 | 如何使用结果 |
|---|---|---|
| `plan` | 只读预览形状、选择原因、容量限制、Quick 和独立复验启动预算 | 默认保留原实验，再选最多两个同阶段对照 |
| `screen` | 复用 `verify` 的候选检查，按覆盖情况回放算子，再运行多负载 Quick | 比较各场景的主指标、逐请求 token 和基线稳定性 |
| `report` | 从双卡回放记录、启动计时和逐臂 JSONL 复算，整批卡分钟只计一次 | 有正式结果时，按清单摘要关联该实验的提交、独立复验和 L4 归因 |
| `submit --from-quick` | 复算最近一次预筛，核对原实验、补丁、开关和环境后打包 | 无额外启动。只接收 `verify` 建议，不要求开发 ABBA |
| `pipeline verify`（可选） | 需要开发验证或抽检时，按原实验计划重新启动全部对照 | 一组 ABBA 共 8 次引擎启动。完成后用普通 `submit` 绑定实测结果 |
| `confirm` | 调用 `verify-submission`，使用已提交的补丁和任务复验配置 | 默认两组 ABBA 共 12 次引擎启动，归因仍需逐卡证据 |

若要筛选原场景进程内平均整请求耗时降幅严格超过 3% 的候选，给上述 `plan` 和 `screen` 加
`--min-e2e-gain 0.03`。在测量前选定门槛，无需再跑一次。原始请求逐条等权，取
`1 - mean(B1.e2e_s) / mean(R0.e2e_s)`，结果见 `mean_e2e`。等于或低于门槛时暂缓，
原有主指标、输入、输出、对照和漂移检查仍须通过。省略选项时仅报告整请求结果，不加新门槛。
任务若以服务或其他场景验收，仍须独立核对具体场景。Quick 不能证明服务达标。

预筛建议 `verify` 表示可以交给独立验证者。查看 `next_step` 和 `python lab.py next d01`，
`submit --from-quick` 无需启动引擎。`optional_development_starts` 只计可选的开发验证。
已归档的旧预筛保留 `formal_starts`，该字段当时统计的是开发验证，独立复验以任务参数为准。

先用 `python lab.py pipeline plan d01 d02` 查看 `budget`。同批 Quick 只计一套对照。
`formal_starts_by_run` 按各实验关联任务的正式 ABBA 组数分别计算，尚未绑定任务时用默认设置。
`total_starts_if_all_advance` 假设全部交接并完成独立复验，不含可选开发验证、算子回放和后续归因。
暂缓的正式启动占比超过 `break_even_fraction_of_formal_starts` 时，整批的总启动次数才会下降。
例如两个候选共享 4 次 Quick，正式计划分别需要 12 和 24 次。若暂缓前者，总启动数从 36 次降至 28 次。
实际卡分钟还取决于各臂时长，预览不推算节省时间。

明确要求开发验证时可单独运行 `python lab.py verify d01`。该命令保存 candidate.patch、arms.json、
每个进程的 settings、日志和 JSONL。清除继承的 VLLM_HUST_*，显式设置环境变量及 additional_config，
B0 和 B1 只差目标开关。检查提交、补丁、清单、运行器、配置及扩展是否漂移。权重分片仅记录大小和修改时间。
失败记录见 failures.jsonl。已开始开发计时的编号不可重跑。

自动矩阵使用 P1–P3、D1–D7 的固定形状。注意力优先对比相同批量下的初始 KV，
MoE 和集合通信优先看高并发，GDN 和归一化会结合阶段选择小批量或 Prefill 分块对照。
原实验保留输出长度、轮数、主指标和噪声阈值。新增对照沿用该实验的指标和轮数。
自动跳过已覆盖或超出容量的形状。显式指定不兼容的场景会报错。M1/M2 仍由动态采集单独检查。

```bash
# 只预筛原实验
python lab.py pipeline screen d01 --limit 1
# 在原实验外指定对照，快速启动只影响本次 Quick
python lab.py pipeline screen d01 --cases D3 D7 --fast-start
# 有空闲 CPU 时，先预览再在干净 R0 上并行检查模型描述
python lab.py pipeline plan d01 --limit 1 --fast-start --overlap-model-info
python lab.py pipeline screen d01 --limit 1 --fast-start --overlap-model-info
python lab.py pipeline report d01
# 两个工作区内的不同补丁共享首尾基线
python lab.py pipeline plan d01 d02
python lab.py pipeline screen d01 d02
```

单补丁用 R0 和 B1 两次启动覆盖全部场景。N 个不同候选共享 R0 和 R1，共 N+2 次启动。
批内要求阶段、基线、引擎配置、设备和采集环境一致。各臂按相同顺序执行所有场景的去重并集，
`selected_as` 标出每个候选的原实验和所选对照。额外场景同样检查退化。
`--fast-start` 启用纯文本、按需读取权重、关闭编译缓存，并在满足条件时复用本轮模型描述。
图捕获默认沿用引擎档位，核对采集时保存的 `profile.graph.json`。缺少该证据或执行代码已变化时需重新采集。

固定纯文本预筛可另加 `--compact-graphs`，只捕获整批负载所需的图档位。先查看 `plan` 的
`compact_graphs`。例如输入均为 1024，批量为 32、1、8，输出分别为 64、128、128 的三个
Decode 场景合用 9 档。档位取决于所有候选及对照的负载，可与 `--overlap-model-info` 同时使用。

```bash
python lab.py pipeline plan d01 --fast-start --compact-graphs
python lab.py pipeline screen d01 --fast-start --compact-graphs
python lab.py pipeline report d01
```

预筛先验证原采集使用完整的默认图档位，在批次内保留其副本 `source-profile.json`。
原实验目录保持不变。R0、每个 B1 和共享批次的 R1 须命中同一份精简计划。
如实际调度需要已省略的档位，预筛会停止。移除 `--compact-graphs` 后重新运行即可。
靠近噪声下限或对图配置敏感的候选建议用默认档位复查。`submit --from-quick` 保留档位列表，
`pipeline verify` 和独立复验仍从原配置启动，预筛计时不进入正式结论。

开发预筛可在 `--fast-start` 上加 `--overlap-model-info`，让干净 R0 在导入前端时并行检查模型类。
R0 必须命中本轮生成的模型描述，未命中时会在候选启动前停止。共享批次的 R1 可使用同一份描述，
每个候选仍按补丁路径和进程环境单独判断能否复用。复算会核对 R0 日志、描述文件及候选副本。
`submit --from-quick` 记录该选项，开发验证和独立复验均使用原配置。

查看 `pipeline report` 的 `r0_startup.frontend_to_ready_s`，比较从前端导入到引擎就绪的时间。
其中 `before_engine_s` 已包含导入结束后等待模型检查的时间，`engine_init_s` 已包含模型注册表查询时间。
旧记录缺少完整计时时不显示该项。可用下面的独立诊断对照两次干净启动，保留默认图档位。
将诊断名换为 `pipeline-model-info-reverse` 可先并行再串行。对照只测启动成本，不能替代候选复验。

```bash
python -m tools.startup_probe --devices 0,1 --diagnostic pipeline-model-info \
  --tasks task-opp-prefill-comm-overlap task-decode-mm-allreduce-fused
```

算子回放当前覆盖 BF16 TP2 的 `qwen35_mm_allreduce_fused`。缺少匹配的双卡轨迹时记录原因并进入
Quick，也可用 `--skip-replay` 跳过。已启动的回放若遇到执行、数值、命中或回退检查失败会停止本批。
回放耗时只供诊断，Quick 逐场景给出相对 R0 的收益，均保留 `acceptance_passed: null`。

- `verify` 表示原场景收益超过噪声下限，各对照未出现超阈值退化。
- `defer` 表示原场景信号偏弱，`review_tradeoff` 表示其他场景有退化。两者均可用
  `python lab.py pipeline verify d01 --audit` 抽检，防止漏掉有效候选。
- `blocked` 表示 token 分歧、顺序不一致或共享基线漂移。请排查并重筛。图配置不一致或证据缺失也会停止流程。

预筛单独保存在 `runs/.pipeline/trial-*/`，可重复执行。每批启动前在 `runs/.pipeline/attempts.json`
登记所有候选。默认按登记顺序查找该实验最近一次尝试，复制文件或修改时间戳不会改变顺序。
最新批次尚未完成、失败或证据损坏时，不能回退到旧结果交接。提交前会再次核对最新批次。
`report` 和 `verify` 可用 `--trial trial-xxxx` 指定历史批次。升级前未登记的批次也可这样查看，
要用 `--from-quick` 交接需重新预筛。正式验证只计原实验，其他形状的收益需另建实验验证。

**轻量交接。** `submit --from-quick` 自动选择原实验工作区，只接受最近一次 `pipeline screen`。
最近一次失败时请排查并重筛。该入口不接受历史批次、`verify --quick` 的单对记录或已开始开发计时的实验。
提交为 `pre_verify_patch`，`dev_result` 为空。提交元数据绑定预筛清单摘要、原场景信号和候选摘要，
原始记录留在本机。看板和报告用 `quick_screen` 标记完成预筛且未做开发 ABBA 的候选，
纯代码交接仍标记为 `pre_verify`。看板展示收益前会核对提交绑定和摘要字段。
证据异常的候选转入 `inspect`，隐藏收益并移出待复验队列。共享批次中的每个候选单独提交。

单候选按默认参数从预筛到完成独立复验共启动 14 次（2 + 12）。与先预筛再做开发验证和独立复验
的 22 次相比，省去 8 次开发启动。以上不含前期采集、失败重试及正向复验后另做的两次 L4 采集。
独立复验仍按任务参数重新测量 R0、AA0、AA1、R1 和至少两组 ABBA，Quick 不参与晋升投票或服务验收。

预筛不会自动提交候选、认领复验或修改默认开关。提交后按协作协议同步候选包，由独立验证者运行复验。

```bash
# 在验证节点上显式认领。离线调试时用 --local-only 取代 --claim
python lab.py pipeline confirm "$submission_id" --devices 0,1 --run v01 --claim --keep-workspace
# 对符合条件的复验准备逐卡 L4 证据后执行
python lab.py attest v01 --evidence runs/v01/l4.json
```

### 在认领前检查复验状态和启动预算

`pipeline confirm` 在申请租约、创建复验目录或占卡前检查当前提交、验证者身份及 Hub 记录。
先同步最新状态，再用 `--preview` 查看建议。预览只读本机快照，不保留租约或修改原工作区。
执行时重新检查，远端并发认领仍由 `--claim` 的 Git 推送仲裁。

```bash
python lab.py sync --pull
python lab.py pipeline confirm "$submission_id" --devices 0,1 --run v01 --preview
# 如果验证节点已有 tools.quick_submissions 生成的批次，再加 --quick-batch 复算
# batch 为提交预筛打印的完整批次目录，共享批次也传顶层目录
python lab.py pipeline confirm "$submission_id" --devices 0,1 --run v01 --quick-batch "$batch" --preview
# 执行时会重新核对证据。若建议暂缓，可显式加 --audit 抽检
python lab.py pipeline confirm "$submission_id" --devices 0,1 --quick-batch "$batch" --claim --run v01
```

`stage` 显示任务当前阶段，`independent` 表示当前验证者能否提供独立结果。是否安排本轮看 `recommendation` 和 `planned_starts`。
已有自验正向信号时，其他验证者仍可独立复验。被替代的独占任务提交、已关闭任务、正在复验、
等待独立结果归因、等待晋升、已独立晋升或需排查的提交会列出 `blocked_by` 并将本次预算置零。
多方案竞争任务分别判断每个提交。看板、`next`、预览和直接复验使用同一份提交状态。认领时在申请租约前、
实际创建实验目录前各核对一次。离线与显式并行模式无需认领，只在创建前核对一次。已经进入归因或晋升的独立结果不再重复计时，自验可由其他验证者补足独立证据。
`paused` 或有效复验票数冲突的 `inspect` 经排查后，可用 `verify-submission` 配合新 `--run` 和
`--recheck-reason '条件变化及依据'` 做人工复测，原因写入正式计划。该选项不能覆盖数值异常、损坏的证据、
失败记录、已关闭或被替代的提交。显式 `--parallel` 只允许不同验证者并行，仍检查提交状态。

所有复验入口都会检查本地目录以及同一提交在 Hub 中的验证编号和实验编号。即使本机没有原始实验目录，
也不能覆盖远端同步来的记录或让 L4 归因对应多个结果。编号冲突时请先核对已有结果。

指定批次时按提交编号复算逐请求记录，同一补丁的不同场景分别决策。可重复传入 `--quick-batch` 指定多次观测，
每批都须包含该提交。只使用明确指定的批次，请一并提供有冲突的观测。脚本、运行环境、设备顺序、
提交补丁、负载和基线必须匹配。按本次复验选定的 Hub 核对每个提交的补丁。缺少原始记录、复制同一次启动或摘要与复算不符时停止。
Quick 批次还须提供匹配的插件配置与继承开关摘要。缺少这些信息的旧批次仍可离线核算历史成本，不能用于放行复验。

- `confirm` 表示当前阶段允许复验。若指定预筛批次，还需至少一次可比收益超过预筛与正式噪声下限中的较小值。
- `defer` 表示指定批次的可比观测均未超过阈值。未指定批次时，开发结果为 `within_noise` 或 `needs_retest` 的首次复验、最近一次有效独立复验在相同正式负载下为 `within_noise` 的复测也会暂缓。参考 `defer_reason`、`screening` 和 `latest_independent` 排查。补充可比的正向 `--quick-batch` 或显式加 `--audit` 抽检，可恢复完整复验。
- `blocked` 表示当前阶段不适合复验，或存在输出分歧、图配置或顺序不可比、共享基线漂移或已知失败。`--audit` 只用于抽检 `defer`，不会绕过这些检查。

`latest_independent` 只取与本次正式负载完全匹配的最近一次有效独立结果。不同 ABBA 组数、轮数或噪声下限的复验不会覆盖彼此的暂缓依据。原有失败否决和晋升投票仍检查全部相关记录。
`formal_starts` 是原任务完整复验的启动数，`planned_starts` 是按本次建议和抽检选项安排的启动数。
两个执行入口都支持 `--quick-batch` 和 `--audit`。复验计划的 `confirmation_decision` 保存调度依据。人工复测另记 `recheck_reason`。
`board` 的 `mode_c_verification_queue` 只列可直接安排的独立验证。暂缓项仍见 `submission_actions`，首次复验与复测预算分列。
纯代码交接提示 `quick_suggested`，可按预算直接复验。已有有效 Quick 交接无需再跑 Quick。
`observed_batch_starts` 和 `observed_batch_card_minutes` 只汇总传入的整批历史成本，不计入本轮新增预算。

例如同一补丁两个场景共用 2 次 Quick 启动，若一项进入两组 ABBA 复验、一项暂缓，共计划 14 次启动。
两个场景直接完整复验共需 24 次。若两项都复验，连同预筛则需 26 次。同一批次的 `batch_card_minutes`
按 `batch_id` 只计一次。预筛信号可能漏检，需结合抽检检查，不能作为正式结论或修改晋升票数。

### 单步算子回放

`tools.subgraph_replay` 从固定 BF16 TP2 采集提取一个双卡对齐步，默认只读。用 `--step` 指定从 1 开始的步序号，省略 `--op` 时要求五项均有完整证据。缺少逐请求分块的旧 Prefill 采集、推测解码、无法核对的形状或缺失的算子调用都会停止回放。

```bash
python -m tools.subgraph_replay runs/fixed01-D3 --op gdn attention --step 1
python -m tools.subgraph_replay runs/fixed01-P1 --op gdn moe_router rmsnorm rope attention --execute
python -m tools.subgraph_replay runs/fixed01-D3 --op rmsnorm --candidate ./candidate.py --execute
```

| 选项 | 回放内容和限制 |
|---|---|
| `gdn` | Prefill 的 ChunkGatedDeltaRule 或 Decode 的 RecurrentGatedDeltaRule。按请求重新构造长度和索引，校验输出及完整状态。每次调用前还原 Decode 状态，拒绝填充行。 |
| `moe_router` | FP32、256 专家、Top-8，返回权重和整数专家编号。 |
| `rmsnorm` | BF16 AddRmsNormBias，返回归一化输出、逆均方根及残差和。 |
| `rope` | 仅回放查询的 64 维旋转部分。从同一步 Attention 提取 8 个 256 维查询头，按固定模型的 0.25 比例取旋转宽度。未覆盖完整融合内核和真实位置。 |
| `attention` | TND FusedInferAttentionScore，按实际上下文构造连续 K/V 或紧凑的分页 KV 表，拒绝填充行。 |

双卡执行需要采集时的干净引擎和宿主提交、相同模型配置及可用设备锁。两个 rank 分别用固定种子生成连续合成张量，无需加载模型权重。原始形状、类型、格式和可用的 stride 保存在 `replay.json`，缺失的 stride 记为 `null`。未重建实际权重、张量值、缓存布局、通信和整图调度。

只执行基线时检查输出有限且可重复。可选的 `--candidate` 会在本机执行 Python 代码，仅使用可信文件。按 [参考实现](tools/subgraph_replay_worker.py) 的参数和返回元组实现 `run(case, inputs)`。例如下列同实现对照可验证 RMSNorm 接口。

```python
import torch_npu

def run(case, inputs):
    return torch_npu.npu_add_rms_norm(inputs["x"], inputs["residual"], inputs["gamma"], epsilon=1e-6)
```

预热后交替顺序计时 8 轮，比较完整输出，整数要求精确一致。计时包含 Python 调用和设备同步，数值检查在计时外。结果在 `runs/.operator-replay/subgraph-*/`，按每个实现两卡中较慢的中位时间报告微秒数。仅用于定位和筛选，`acceptance_passed` 始终为空。提交、Quick 交接与独立复验仍走原流程。

### 在预筛前回放 MM-AllReduce 子图

用同一补丁的历史提交和本机双卡采集做影子评估。每个 `--case` 指定一个提交编号和一份对应的 live 采集目录，允许单独测一个阶段。下例中的采集只保存在采集机器上，换机时需提供与提交基线和负载哈希一致的本机数据。

Prefill 回放按逻辑步核对两卡的调度内容，允许本地步号和时间戳不同。缺少 `profile_rounds` 或逐请求 `prefill_chunks` 的旧采集无法证明完整覆盖，需新建编号重新采集。请保留旧证据原件。

```bash
prefix=coder-user-hust-lss-auto-88767b8df-nljjg-r
python -m tools.operator_replay --devices 0,1 \
  --case "$prefix-prefill-comm-01" runs/p02 \
  --case "$prefix-decode-mmar-01" runs/s01-kv1024
```

- 加 `--extract-only` 仅校验提交、采集摘要和双卡逻辑步，写出 `runs/.operator-replay/trial-*/replay.json`，不占卡。当前仅支持固定 Qwen3.5-35B-A3B BF16 TP2 的 `qwen35_mm_allreduce_fused`。每步每卡要有 40 对相邻、同模型的 MatMulV2/V3 和 AllReduce，记录调度 token 数和实际执行行数。采集未提供原始 stride，使用固定种子的连续 ND 合成输入。依赖真实 stride、权重、路由、跨层状态或缺失上下文时直接跑整机。
- 双卡模式在临时工作区应用提交补丁，直接设置通信域和布局标志，调用候选层的 forward。检查融合调用、强制关闭布局标志后的回退和 BF16 数值，再改变输入验证 NPUGraph 重放。基线用普通线性层计算加 HCCL AllReduce。该测试不覆盖模型初始化、开关传递、整图编译、通信重叠或逐请求 token 一致性。
- `rank-*.json` 保留原始计时，每轮取双卡较慢值。`summary.json` 按形状报告配对中位增益，并按实际调用次数加权两侧耗时中位数来估算子图增益。只与历史开发信号比较方向，噪声、token 分歧和缺少结论的样本归为 `unknown`。所有样本仍需整机验证。超时或失败时检查 `failures.jsonl` 和 `rank-*.log`。双卡运行的 `cost.json` 记录持锁卡分钟，计入失败和复测。没有避免整机启动时，这些都是额外开销。

### 可选的双臂预筛

完成 check 和数值测试后，可先执行 `python lab.py verify d01 --quick`，需要工作区时沿用
`--workspace`。每次在同一组卡上独立启动干净的 R0 和开启补丁的首个 B1，沿用原负载、
轮数（默认 7）、输入和设备锁。每次输出到新的 `runs/.quick/d01/trial-*/`，失败日志也留在这里。

`quick.json` 中 `gain_vs_R0` 是主指标的配对中位增益（0.02 表示快 2%），包含补丁本身的影响。
token 不一致会提前停止，此时增益为空。单对结果只能帮助排错和排序，不能据此永久淘汰候选。
需要结论时用同一编号重新执行普通 `verify`，完整重测所有臂。预筛不生成正式清单、能力记录或验收证据。

评估预筛是否省卡时，统计整批候选的预筛、失败早停和完整复验，包括对低收益候选的抽查。
`pair_card_minutes` 只覆盖两臂及臂间检查。若所有候选都进入完整复验，预筛会额外消耗两次启动。

有完整的本机开发实验和对应提交时，可以离线复算同一批候选。以下命令不启动引擎，目录须包含绑定到提交的原始证据。

```bash
prefix=coder-user-hust-lss-auto-88767b8df-nljjg-r
python -m tools.quick_history \
  --case "$prefix-gdn-prefill-01" runs/r-gdn-prefill-01 \
  --case "$prefix-prefill-comm-01" runs/r-prefill-comm-01 \
  --case "$prefix-decode-mmar-01" runs/r-decode-mmar-01 \
  --case "$prefix-bf16-nz-01" runs/r-bf16-nz-01
```

工具校验提交摘要、清单和全轮结果，取每个实验的 R0 与首个 B1 作回顾性对照。两次启动之间隔着其他臂，无法复现一次独立 Quick 的缓存和调度状态。
按两次进程耗时估算新增双卡分钟，分别列出暂缓后全部抽查和完全不抽查的成本，不含臂间空档。暂缓条件分别按增益不超过负噪声下限、增益不超过正噪声下限模拟。
`review_signal` 只表示开发信号，噪声内的结果保持未定。不能从这些估算推断正式漏检率、实际净节省或改变验证顺序。

### 同一补丁的多负载预筛

已提交的同一补丁如果需要在多个负载上预筛，可以让每个进程顺序完成整组负载。以两个阶段为例，分别预筛要启动四次，合并后只启动两次。先查看本地看板的待复验分组，再按希望的执行顺序指定同一组里的提交编号。

```bash
python -m tools.quick_submissions --list
python -m tools.quick_submissions --devices 0,1 \
  coder-user-hust-lss-auto-88767b8df-nljjg-r-hccl-aiv-pre-01 \
  coder-user-hust-lss-auto-88767b8df-nljjg-r-hccl-aiv-dec-02
```

- 工具复核提交绑定、基线、开关、补丁 SHA256 和数值测试声明。新提交同时绑定内嵌的诊断、变更和评审内容。旧提交按原有写入格式及常见的紧凑、单行和缩进 JSON 格式尝试还原文件字节，仍须精确匹配原始 SHA256。缺少绑定或无法还原摘要时拒绝预筛，需从原始实验文件重新提交。只接受同一基线、相同开关和完全相同的补丁。使用隔离工作区，全程持有本机 TP2 锁。不会认领共享复验任务或写入 Hub。
- 干净 R0 和开启补丁的 B1 各自只创建一次引擎，两者的进程和编译缓存独立。进程内复用权重、编译结果和图，不在运行中切换开关。每个负载保留原批量、长度和轮次，单独预热、记录请求和计时。关闭前缀缓存，转换负载前要求 KV 块可释放，失败即停止。
- 输出目录为 `runs/.quick/submissions/trial-*/`。按参数顺序从 `0/` 开始分存逐轮 JSONL，`quick.json` 按负载分别报告主指标和逐请求 token 分歧。有分歧的负载提前结束且增益为空。重复使用引擎可能引入顺序效应，单对结果仅供排错与排序。正式独立复验仍需对每份提交分别执行完整 `verify-submission`。
- 对输出目录运行 `python -m tools.startup <目录>`。完整两臂的 `estimated_avoided_init_s` 按两次实测引擎初始化耗时之和乘以负载数减一估算，假定分开启动的初始化成本相同。该估算不含导入、退出和额外的默认配置对照。使用 `--check-text-only` 时，启动报告会将默认对照计入进程数和进程卡分钟一次。含对照和臂间检查的实际双卡占用见 `quick.json` 的 `total_card_minutes`。任一进程中断、计划或实测轮数缺失、轮数不符时均不估算。

### 按固定场景复测已有优化

确定下一轮研发基线值得在哪些负载复验时，可给同一组已提交补丁或上游开关安排相同顺序的 Prefill 和 Decode。先预览启动次数与完整形状，核对后在同一条命令末尾加 `--execute`。同一补丁和开关只选一个提交编号。上游优化用 `--switch gdn-output-norm` 等登记编号，取第一个开关。无开关的原生分派和诊断项不参与。

```bash
python -m tools.region_screen --devices 0,1 --cases P2 P1 P3 D1 D4 \
  --submission gdn-prefill-v2-srv-a \
  --submission coder-user-hust-lss-auto-88767b8df-nljjg-r-prefill-comm-01
python -m tools.region_report runs/.regions/trial-实际编号
```

- 每个候选只开启自己的开关，在独立工作区启动一次，首尾各启动一次干净基线。两个候选五个场景共四次启动。全程持有 TP2 锁，默认保留完整图配置，各进程的编译缓存隔离。每个场景单独预热，再测七轮。各场景之间重置 KV 缓存，保留进程顺序影响。
- 同机重复测固定文本，且权重已驻留系统页缓存时，可以添加 `--compact-text`。预览会列出按全部场景推算的图档位，包括分块预填充与解码交错时的尾步和 512 上限。首尾基线与每个候选均启用纯文本、按需读取权重，保留 AOT 编译，关闭 vLLM 编译缓存。上游开关可能改变进程环境，每次启动独立检查模型描述。各进程逐步检查实际调度，遇到缺失的图档位或实测图配置不符即停止。此时应去掉该参数，用完整配置重新筛查。报告中的 `compact_text` 标明本批配置，禁止把两种配置拼成对照。
- 使用 `profile_matrix` 中的固定形状。P 类比较 TTFT，D 类比较生成 128 个 token 时的 TPOT。D 类的 `decode_steps` 只描述采集窗口，Quick 计时覆盖首 token 之后的全部输出。跨阶段对照用于检查回退与副作用，不证明命中。动态流量和表外形状需另测。
- 报告离线核对清单、环境、开关、实测图、顺序、输入和输出，逐场景重算。基线主指标漂移超过 1% 时不计收益。相对 R0 和 R1 的逐轮比值中位数都改善超过 1% 且其他指标未退化超过 1% 时，标为 `retest`。其他指标出现退化标为 `tradeoff`，主指标对双方均退化超过 1% 标为 `regression`，其余可比结果标为 `inconclusive`。任一场景出现 token 分歧，报告中整个候选的收益和复测优先列表留空。用 `candidate_difference` 与 `reference_difference` 区分候选和基线分歧。首个不同 token 的轮次、请求和输出位置都从零开始。

本机 `runs/.regions/trial-*/` 的已完成批次会在规划时自动检查。候选与 R0 有首差且同一场景 R0、R1 输出一致时，
`token_alerts` 列出复算后的清单摘要、场景、请求、轮次和 token 位置。相同引擎提交、宿主提交和非空补丁的其他负载
也会进入 `inspect_tokens`，暂缓复验、归因采集和晋升。空补丁按开关分别判断。参考自身异常只使对应预筛失效。
区域预筛不能投票晋升，不会自动发布为共享反例。若批次或基线计划损坏，先用清单校验其余摘要和候选计划，
将仍能关联的提交标为 `inspect`，等待复核原件。若所有候选身份均无法恢复，工具会发出警告。

先查同输入的参考重复性、B0 关闭路径与 B1 开启路径。若证实补丁错误，按原有 `task counterexample` 流程登记。
若排除候选原因，才执行下列命令，填写实际复核证据。复核记录位于批次外的本机 `.regions/.reviews/`，
仅解除对应批次、清单和开关的待核状态，其他批次及 Hub 已确认反例继续生效。

```bash
python -m tools.region_report "$trial"
python -m tools.region_report "$trial" --resolve "$flag" --reason "$review_evidence"
python lab.py pipeline confirm "$submission_id" --devices 0,1 --preview
```
- 这些标记仅用于安排下一次实验，不插值、不自动启用。结果只保存在本机，不能用来提交、晋升或推进基线。进入滚动研发基线仍须通过原场景正式复验、晋升、组合验证与逐卡归因。服务验收另行执行。

### 为多个补丁安排可比的 Quick 批次

当不同补丁覆盖的负载不同时，先用 `tools.quick_batches` 预览。预览不启动引擎。`--pending` 只读取待复验队列，执行时用 `--run`、`--devices` 和明确选定的提交编号。

```bash
python -m tools.quick_batches --pending

prefix=coder-user-hust-lss-auto-88767b8df-nljjg-r
ids=("$prefix-prefill-comm-01" "$prefix-hccl-aiv-dec-02" opt01-d4-gdn-preprocess \
     "$prefix-bf16-nz-01" "$prefix-decode-mmar-01")
python -m tools.quick_batches --fast-start --compact-graphs "${ids[@]}"
python -m tools.quick_batches --run --devices 0,1 --fast-start --compact-graphs "${ids[@]}"
```

预览中 `as_given_shared.order_conflicts` 列出按原顺序直接共享基线会失去可比性的提交。上例逐份预筛需启动 10 次，按补丁合并需 8 次，直接全共享需 6 次但有 3 份顺序不符。排批后共 7 次。第一批先测输出 64 个 token 的 Decode，再测 Prefill，三个补丁共享首尾基线。输出 128 个 token 的 Decode 在第二批独立测量。基线合计仍为 35 轮。

工具按完整负载摘要排列顺序，每个候选都从共享基线的第一项开始，且无需增加候选负载。同一补丁组不拆分。含重复负载的组独立执行，保留原顺序。工具优先最小化启动次数，次数相同时最小化基线测量轮数。长短负载每轮耗时不同，预览里的启动数和轮数不能直接换算为节省的卡分钟。需要固定顺序时继续使用 `tools.quick_submissions`。

每批复用原有预筛、设备锁和证据复算流程。图差异、输出分歧及首尾基线漂移仍可能导致结果不可比。执行结束时，`time_to_first_batch_s` 和 `time_to_result_s` 分别为首批与整组反馈耗时。`card_minutes_per_comparable` 用全部批次实测卡分钟除以可比提交数，没有可比结果时为空。预筛不自动启动正式复验，也不改变晋升条件。

#### 重试中断或丢失回执的预筛

第一次执行时给这组实验指定本机唯一的 `--request-id`。重试时原样执行同一条命令。要获取新的独立观测，请换编号或省略该参数。

```bash
python -m tools.quick_batches --run --request-id decode-round-01 \
  --devices 0,1 --fast-start --compact-graphs "${ids[@]}"
```

同编号的调用在申请设备前排队。每批完整结束并复算通过后，工具会原子更新 `runs/.quick/requests/<编号>/state.json`。重试会校验原始文件并重新计算已记录的批次，只启动剩余批次。在一批中途退出或记录尚未写入时，该批从头执行，保留同一批内的基线和测量顺序。提交及其顺序、设备、启动选项、相关代码或环境发生变化时要用新编号。已记录的证据缺失或被改写时会报错。

顶层 `engine_starts` 和 `card_minutes` 汇总这组完整批次，每批只计一次。`this_invocation` 给出此次复用的批次数和新增的启动数、卡分钟，全部复用时新增成本为零。两处都不含此前失败的半批开销。复算结果保留原 `batch_id`，不能当作另一次测量。

### 多补丁共享首尾基线与纯文本预筛

`--shared-baseline` 按补丁、开关和基线把指定的提交分组，每组有独立工作区、进程和编译缓存。所有组在同一对卡上依次执行。干净基线在开头和末尾各启动一次，用完整的负载 SHA256 去重并配对。每份候选只测自己的负载。G 组共启动 G+2 次，分组单独预筛要 2G 次。三组以上才会减少启动次数。

先运行 `python -m tools.quick_submissions --list`，审阅代码后显式列出要运行的提交。下面的例子选了四组共六份提交，按首次出现的顺序执行各组和基线负载。相同补丁的多个负载建议沿用同一阶段顺序。

```bash
prefix=coder-user-hust-lss-auto-88767b8df-nljjg-r
python -m tools.quick_submissions --devices 0,1 --shared-baseline --check-text-only \
  "$prefix-hccl-aiv-pre-01" "$prefix-hccl-aiv-dec-02" \
  "$prefix-prefill-comm-01" "$prefix-decode-mmar-01" \
  "$prefix-gdn-prefill-01" "$prefix-bf16-nz-01"
```

- 默认保持原引擎配置。`--text-only` 仅对 Quick 的 token ID 输入启用 `language_model_only=True`，两侧使用相同设置。禁用多模态输入会改变引擎配置和内存布局，结果仅适用于本次文本预筛。不要用于含图片或视频的请求。
- 新环境或新模型可先用 `--check-text-only`。它先额外启动一次默认配置的干净引擎，再启动纯文本 R0。两者使用相同负载和提示，逐请求比对 token，发现分歧即停止，不启动候选。结果见 `text_check.json`。这是一次按固定顺序执行的启动对照，可能受文件缓存和系统负载影响。后续同环境可单用 `--text-only` 省去这次对照。
- 共享批次写到 `runs/.quick/shared/trial-*/`。在 `batch.json` 查看组顺序，在 `candidate-*/plan.json` 查看提交和负载。每组按 SHA256 取得对应的 R0 副本。首尾基线的输入必须一致。逐请求 token 不同，或主指标的逐轮 R1/R0 比值中位数与 1 的差值绝对值超过该负载的 `noise_floor` 时，该负载标为 `unstable_reference`，增益留空。候选的 token 分歧也单独保留。其余结果仍只作初筛，正式复验必须重新独立运行。
- 共享预筛和 `tools.quick_value` 复算逐组比对基线 R0、R1 与候选 B1 实际解析的图模式、档位和上限。图配置不同或旧记录缺少配置时，`graph_matched=false`，保留 token 比对，增益留空。没有基线漂移或 token 分歧时标为 `incomparable_graph`。新批次在 `quick.json` 保存 `graph_sha256`，复算时拒绝已改写的图配置。
- 比较耗时要求当前负载和所有前置负载顺序一致，且前置负载均跑满计划轮数。否则 `order_matched=false`，保留 token 比对并将增益留空。如果没有基线漂移或 token 分歧，`next` 标为 `incomparable_order`。例如上例的 BF16 NZ 只测 Decode，而基线先测 Prefill 再测 Decode。要查看该项增益，可将它与其他只测 Decode 的补丁分批运行，或单独预筛。
- 把批次目录传给 `python -m tools.startup <目录>` 可按启动顺序查看成本。共享模式下 `quick.json` 的 `pair_wall_s` 覆盖首个预筛基线 R0 到末尾 R1 的测量与校验，`total_wall_s` 和 `total_card_minutes` 还计入可选的默认配置对照。启动数 `engine_starts` 包含额外对照。默认情况下，`estimated_avoided_init_s` 用两次干净基线的平均初始化耗时乘以 G−2，仅在全部进程完整时估算。它不包含纯文本设置带来的变化，也不代表实测墙钟差。

### 缩短一轮文本 Quick 的等待时间

在相同设备上反复测试同一个已驻留页缓存的模型时，可选 `--fast-start`。该参数等价于 `--text-only --reuse-model-info --lazy-weights --no-compile-cache`，可与 `--shared-baseline` 配合。仍在独立进程内执行 AOT 编译和图捕获。只在补丁允许时复用本批 R0 的模型描述，既不复用编译图，也不跨补丁复用权重。模型有多模态输入或权重尚未驻留时，使用默认配置。单项排查请单独执行 `--check-text-only` 或 `--check-compile-cache`。

下面两项提交的补丁、开关和基线相同，合并测试只需启动一次 R0、一次候选。首次评估在同机用相同的提交和顺序分别执行普通和加速配置。后续迭代只需运行选定配置。

```bash
prefix=coder-user-hust-lss-auto-88767b8df-nljjg-r
targets=("$prefix-prefill-comm-01" "$prefix-decode-mmar-01")
python -m tools.quick_submissions --devices 0,1 "${targets[@]}"
python -m tools.quick_submissions --devices 0,1 --fast-start "${targets[@]}"
# 替换为以上两条命令各自输出的目录
python -m tools.quick_value --compare runs/.quick/submissions/trial-BEFORE runs/.quick/submissions/trial-AFTER
```

`quick.json` 中 `time_to_result_s` 从进入预筛函数到汇总结束，包含准备工作区、等待卡、实际运行、比对和清理。它不含 Python 启动和最终汇总文件写入。`total_wall_s` 只计设备锁内的时间，`total_card_minutes` 为双卡实际占用。两次时间差只代表当次观察。更换配置后，要检查同一臂的主指标变化和补丁相对基线的方向。若波动超过噪声阈值，先用原配置复核。

`--compare` 只接受两个完整的、未共享基线的双臂批次。它从原始记录重新验证两轮的环境、提交、负载、请求和 token，按 R0 对 R0、候选对候选核对各自的主指标，任何输入或输出分歧都会终止比较。预筛不产生正式验收结论。

已有可信的本机 `tp2-native` 校准时，上述同补丁双负载还可显式加 `--tp2-reference <校准目录>`。只对完成布局审查的补丁版本复用一次只读 CPU 权重分片，最后一个进程两卡加载结束后立即回收。需要额外主机内存。详见 [TP2 权重复用条件与回退](tools/startup_handoff.md#同一补丁的两次-quick-启动)。

#### 为固定负载精简 Quick 图捕获

开发预筛和已提交补丁的预筛均支持 `--fast-start --compact-graphs`。所有候选和首尾基线使用同一份档位。
`tools.quick_submissions` 可配合 `--shared-baseline`，不能同时指定 `--tp2-reference`。
跨场景预筛可用 `tools.region_screen --compact-text`，沿用相同的档位推算和调度检查。
常规采集、正式验证和 L4 均保持引擎默认档位。

```bash
# 首次评估可先在干净基线上对照默认和精简档位，共两次独立启动
python -m tools.startup_probe --devices 0,1 --diagnostic compact-graphs \
  --tasks task-opp-prefill-comm-overlap task-decode-mm-allreduce-fused

# 单独比较旧版精简档位与当前版本。两次启动均在干净基线上完成
python -m tools.startup_probe --devices 0,1 --diagnostic compact-graphs --dense-control \
  --tasks task-opp-prefill-comm-overlap task-decode-mm-allreduce-fused

# 用同一补丁的两个提交进行预筛
prefix=coder-user-hust-lss-auto-88767b8df-nljjg-r
python -m tools.quick_submissions --devices 0,1 --fast-start --compact-graphs \
  "$prefix-prefill-comm-01" "$prefix-decode-mmar-01"
```

适用于当前 TP2、`FULL_AND_PIECEWISE`、关闭前缀缓存、输入长度为 512 的正整数倍的固定请求。
假设同一批请求在恢复调度前全部入队，每步有 8192 个 token 预算。先扣除仍在 Decode 的请求，
剩余预算按顺序处理输入。每个请求在输入结束时已产生第一个输出，随后最多再占用 `output_len - 1` 步。
用完预算的整步超过捕获上限。对最后一个仍在处理输入的步骤，保留预测 token 数向上取整到的原始档位。
再合并所有负载的纯 Decode 档位（覆盖到最大批量）和上限 512。若没有可省的档位，启动前终止。

例如 B32、输入 1024、输出 64 时，前四步预计累计完成 8、15、23、31 个请求的输入。
最后一步还需处理 46 个输入 token 和 31 个 Decode token，合计 77，保留原档位 80。
最终捕获 `1, 2, 4, 8, 16, 24, 32, 80, 512` 共 9 档，旧版为 20 档。

各 Worker 在每个调度步按原始 51 档检查补齐目标，包括中间跳过的档位。如果需要已省略的档位，
整批终止，去掉 `--compact-graphs` 后重新预筛。每个进程的实测图配置都须符合计划。
`quick.json` 的 `compact_graphs` 列出档位，`graph_sha256` 绑定各臂记录。
`tools.quick_value` 根据计划内的脚本摘要复算旧版档位，`--compare` 仍要求两次实测图配置相同。

跨档位的启动成本看探测目录 `summary.json` 的 `arms`。两次均按需读权重、保留 AOT、关闭编译缓存，逐请求核对输入和输出。比较 `engine_init_s`、`capture_s` 和 `process_s`，同时检查各负载的主指标 `ratio` 距 1 的偏差。单次固定顺序对照只供诊断，主指标偏移超出负载噪声下限时应回到默认档位复核。

#### 并行检查 R0 的模型描述

在已提交补丁的 `--fast-start` 预筛中加 `--overlap-model-info`，让干净基线 R0 在导入前端的同时启动独立解释器，检查本轮 Qwen3.5 模型类。适合 CPU 有空余的节点。支持单补丁和 `--shared-baseline`，可单独启用或配合 `--compact-graphs`，不能与 `--tp2-reference` 同用。候选和 R1 沿用原有的模型描述复用条件。

```bash
# 对照两次干净 R0，两组都使用精简图档位，分别串行和并行检查
python -m tools.startup_probe --devices 0,1 --diagnostic overlap-model-info \
  --tasks task-opp-prefill-comm-overlap task-decode-mm-allreduce-fused

prefix=coder-user-hust-lss-auto-88767b8df-nljjg-r
python -m tools.quick_submissions --devices 0,1 --fast-start --compact-graphs --overlap-model-info \
  "$prefix-prefill-comm-01" "$prefix-decode-mmar-01"
```

每次 R0 重新生成模型描述。子进程使用固定宿主的注册表接口，退出后仅将校验过的 JSON 复制到本轮空缓存，vLLM 再按模块摘要检查。子进程失败、输出无效或未命中时在启动候选前中止。去掉 `--overlap-model-info` 恢复串行检查。更新宿主或插件后先重跑对照。

升级时注意 `worker.py` 属于环境指纹。继续已开始的计时实验时请使用原脚本版本。若要在新版使用独立的 `--tp2-reference` 路径，需重新做 [本机原生校准](tools/startup_handoff.md#直接从原始权重生成-cpu-分片)。

探测会核对两组模型描述的 SHA256、图配置、输入和输出。在 `summary.json` 比较 `frontend_to_ready_s`，它包含前端导入、等待子进程结束和引擎初始化。单看 `engine_init_s` 会漏掉前两项。`model_info_wait_s` 是前端导入后剩余的等待时间，已计入 `before_engine_s`。整进程开销看 `process_s`。用 `tools.quick_value --compare` 比较两次单补丁预筛时，涉及该选项的两组 R0 均须保存与日志一致的相同模型描述，并使用相同图配置。

需检查顺序影响时，把上面的诊断参数改为 `--diagnostic overlap-model-info-reverse`，先并行再串行。每组的 `ratio` 都以该组首次启动为分母。跨组比较时请按相同方向重新配对原始请求。若主指标变化超过负载的噪声下限，保留串行检查进行复核。

### 核算 Quick 的成本和漏检风险

新实验在本机 `plan.json` 的 `environment.registry_files` 保存 registry 原文。离线复算先校验摘要。旧记录只有摘要且与当前清单不同时，工具从本地 Git 历史寻找完全匹配的版本。找不到时停止，尤其是未提交的私有工作区清单。正式执行和提交仍按当前工作区校验。

在完成预筛的机器上，可用 `tools.quick_value` 只读复算一批或多批结果。参数是 `tools.quick_submissions` 生成的批次目录。对单负载 `lab.py verify --quick` 的结果，用 `--pair 目录 后续提交编号` 绑定同一补丁、开关和负载。命令只读取本地文件和仓库证据。

```bash
python -m tools.quick_value runs/.quick/shared/trial-o5r9u6j7
python -m tools.quick_value runs/.quick/shared/trial-o5r9u6j7 --audit-count 1
```

- `screen_card_minutes` 按整个批次持锁时间计费，包含额外配置对照。多批重复实测分别收费，同一份提交最多计一次潜在节省。旧版双臂记录只有 `pair_card_minutes` 时使用该值。不要重复传入同一份记录的副本。只统计提供的完整批次，失败重跑、额外采集等开销需另计。
- 从原始 JSONL 重算顺序、首尾漂移和逐请求 token。只有每次观测都满足条件的提交才计入假设暂缓名单。分别模拟收益不高于负噪声阈值和不高于正噪声阈值，保留不可比、基线不稳和 token 分歧的候选。工具不改变实际复验安排。
- `--audit-count N` 表示暂缓名单中仍做完整复验的数量。每个情景的 `break_even_card_minutes_per_avoided` 是回本所需的每次复验平均成本。可用 `--verify-minutes` 输入一次复验的假设卡分钟估算净收益。没有直接对照时，实测净节省留空。
- 仅将与正式负载一致、通过仓库独立复验和归因判定的 `verified_faster` 作为已知有效样本。`miss_rate_before_audit` 表示其中会在抽查前被暂缓的比例。无有效样本时留空，不能据此判定漏检率为零。`without_formal_count` 单列未取得对应独立复验的提交。有已知失败或数值反例的 `invalidated`、票数冲突的 `disputed` 均列入 `excluded_from_savings`，不计成功或潜在节省，历史预筛费用照计。

### 在同一批 Quick 预筛中复用模型描述

给 `tools.quick_submissions` 添加 `--reuse-model-info`，可以省去后续进程为检查模型类而启动的 Python 子进程。可单独使用，也可与 `--shared-baseline`、`--text-only` 或 `--check-text-only` 组合。下面两份提交共用同一补丁。

```bash
prefix=coder-user-hust-lss-auto-88767b8df-nljjg-r
python -m tools.quick_submissions --devices 0,1 --text-only --reuse-model-info \
  "$prefix-prefill-comm-01" "$prefix-decode-mmar-01"
```

- 仅从本次干净 R0 取出宿主 `Qwen3_5MoeForConditionalGeneration` 的一份 JSON，保存为 `R0.modelinfo.json` 并校验 SHA256。额外的默认配置对照始终独立启动。候选和 R1 各用新的缓存目录，互不回写。编译图、权重、KV 和 Triton 缓存均不随这份文件传递。
- 候选的环境开关必须与基线完全一致，变更范围限于 `tests/`、`vllm_ascend/ascend_config.py` 和 `vllm_ascend/ops/` 下除 `__init__.py` 外的 Python 文件。超出范围的候选保留冷启动。缺少目标记录时按原流程检查模型类。vLLM 自行校验源码哈希和结构，过期时重新检查。请只对确认不改变模型类属性的补丁使用此选项。
- `quick.json` 中的 `model_info_eligible` 只列出允许复用的组。运行 `python -m tools.startup <目录>` 查看每个进程的 `model_info_hit` 与 `registry_inspect_s`。命中以宿主日志为准，缺日志为 `null`。该耗时已计入引擎初始化。若共享模式的 R0 未命中、R1 命中，按每组单独运行时各付一次冷启动估算，`estimated_avoided_init_s` 为 (G−1) × R0 初始化时间 − R1 初始化时间。负值表示多启动一次末尾基线的额外成本。正式复验保持原有隔离方式。

### 单独测量跨进程导入的并行空间

运行 `python -m tools.import_probe --devices 0,1`。工具在双卡锁内使用固定的无补丁源码，每臂使用独立的 vLLM 缓存和 4 个全新 spawn 进程。顺序为串行、并行、并行、串行。串行模式按 Frontend、EngineCore、两个 TP Worker 的依赖逐级启动，两个 Worker 同时运行。并行模式同时启动 4 个进程，提前导入各自入口模块。Ascend 平台插件可能随模块导入激活。两种模式都等待上一层就绪后才显式注册通用插件，TP 进程再导入 Ascend Worker。每个进程就绪时检查源码路径、NPU 和分布式初始化状态。

结果写到 `runs/.import-probe/trial-*/`。逐臂 JSON 的时间戳相对本臂起点，`imported` 表示完成入口导入，`released` 表示父级已就绪且本进程收到放行消息，`plugins` 表示显式插件调用结束。`summary.json` 的 `ready_s` 从开始创建进程计到全部就绪，`wall_s` 还包括读取内存和等待退出。CPU 秒为四个子进程到就绪时的合计，PSS 为全部就绪时读取的内存占用。`cost.json` 单列整轮占锁成本，包括失败耗时。

这里用消息模拟父子依赖，不传递真实引擎配置，不加载权重或运行请求。导入阶段的差值不能直接推算整机加速。该工具独立于 Quick 和正式验证。

### 在真实 TP2 引擎中验证提前导入

在 Linux CPython 3.12、同一组空闲双卡上运行以下独立实验。换机时可直接使用仓库中已登记的 Prefill 和 Decode 任务。工具校验任务基线和负载哈希，只读取负载，不认领任务或加载候选补丁。

```bash
python -m tools.spawn_probe --devices 0,1 \
  --tasks task-opp-prefill-comm-overlap task-decode-mm-allreduce-fused
```

也可以用本机两份 live 采集计划提供负载，顺序为 Prefill、Decode。两种方式都用同一份干净基线按纯文本 Quick 配置启动四次完整引擎。选择一种方式运行即可。

```bash
python -m tools.spawn_probe --devices 0,1 runs/p02 runs/s01-kv1024
```

| 顺序 | 启动方式 | 模型描述 |
|---|---|---|
| 0 | 常规 spawn，记录各级创建子进程时的环境变化 | 冷启动 |
| 1 | 提前导入 | 冷启动 |
| 2 | 提前导入 | 复用第 0 轮模型描述 |
| 3 | 常规 spawn | 复用第 0 轮模型描述 |

每轮使用独立的 vLLM 缓存。第 0 轮记录 EngineCore 和两个 Worker 的实际入口以及白名单内的环境差异。固定版本的 Ascend 插件即使未开启 DyntraLB 也会包装 EngineCore，工具按第 0 轮记录预导入对应模块。仅接受上游入口、该 Ascend 包装入口和指定的 Worker 入口。记录中出现未知入口时终止实验。含本机路径的 `*.env.json` 只留在本机。

提前导入使用全新的解释器，在父级实际调用 `start()` 时交接配置、管道和资源跟踪器。交接前进程退出、超时、入口、环境或 CPU 亲和性变化时，回到正常 spawn。开始交接后发生异常则终止本轮，避免同一个任务执行两次。此路径依赖 CPython 的内部接口，限定在该工具的子进程内，不修改正式验证或默认 Quick。

查看 `runs/.spawn-probe/trial-*/summary.json` 的 `process_saved_s`，分别比较两次模型描述未命中和两次命中的整进程时间。如果有回退、缺少交接、缓存命中情况不符或首尾主指标漂移超出负载噪声阈值，节省时间留空。逐请求 token 不一致立即终止，保留失败日志和 `cost.json`。每种缓存状态只有一对观测，不能据此决定默认启用。

### 验证双卡权重常驻的故障恢复

[权重与回收检查](tools/hbm_probe.md)提供独立的双卡实验。在 Ascend 环境用 `python -m tools.hbm_recovery --devices 0,1 --fault-rank 0` 检查异常退出后的重建。
加 `--projection` 可对一个真实 BF16 投影做独立加载、共享绑定和输出一致性检查。正常时两轮读取复用同一份权重。若任一读取进程崩溃，整组旧权重作废，设备回收后才允许重建。
此路径仅用于诊断，不接管 Quick、正式验证或在线引擎。

### 在本机恢复实验和复盘

```bash
python lab.py next
python lab.py next d01
python lab.py learn d01 --draft
```

`next` 只读列出本地轮次、阶段、建议命令、是否需要 NPU 和判断依据。省略编号会列出所有候选。设备状态根据锁文件和本机进程判断，实际执行时重新抢锁。若 `verify` 抢锁失败，可用原编号重试，已有日志保留。计时已开始且中断时保留证据，使用新编号重采。

`learn --draft` 将已有结果、失败日志或归因中的现象整理到 `runs/.drafts/<编号>.json`。重复执行返回同一文件，保留手工编辑。草稿记录证据位置和简短现象，环境错误与候选表现分开。人工补充原因、适用和重试条件。有完整可复算结果时，可按下文的 `learn --rule` 另行确认复盘建议。

每个计时进程的 `<arm>.timing.json` 记录引擎构造、预热和实际请求批次耗时（秒）及完成轮数。`<arm>.command.json` 的 `process_s` 记录启动脚本到进程退出的总时长，包含上述耗时。对同一负载比较双卡成本时可汇总各臂进程秒数乘 2，另计进程之间的锁占用时间。提前停止的实验只统计实际执行的臂和轮次。

#### 给 Astra 的选题和编码提示注入经验

实机开发轮次已有计划后，用 `agent` 启动原本就要做的选题或编码。每次重新检索最多三条相关经验，
把来源与摘要直接附到本次任务末尾。任务文件写明当前证据、交付内容和验收要求。
`design` 负责查重、选题和设计，`code` 负责实现。两次会话独立，编码任务中应写明选定方案的实现要求。
例如，先预览，再按需执行对应阶段。

```bash
python lab.py agent d01 design --prompt /tmp/design.md --preview
python lab.py agent d01 design --prompt /tmp/design.md
# 核对方案，按原流程完成诊断、查重和 check 后交给编码阶段
python lab.py agent d01 code1 --prompt /tmp/code.md --preview
python lab.py agent d01 code1 --prompt /tmp/code.md --study /path/to/trusted/files.py
python lab.py agent d01 report
python lab.py learn d01 --draft
```

- 选题答复的 `proposals` 按顺序保存首选和可选的备选，每项包含目标文件、方法标识和算子。
  编码前会校验当前轮次的最新设计回执，按首选重新检索。若查重后改用备选，请在预览和执行时都用
  `--choice backup`。预览的 `selection` 和编码回执记录选中的设计、摘要和检索条件。
  已有诊断和变更优先。目标文件、方法或已声明的开关冲突时默认改用已有诊断，显式选择冲突方案会报错。
  旧版设计或无可选方案时沿用原查询。检索不改写计划、诊断或验收证据。
- 历史检索优先保留各构建最强的证据，再按开关去重。相同开关及其环境变量别名只占一个常规名额。
  不同补丁的失败和数值反例可并列。经验笔记可以用一个明确的开关标签加入去重。
  同文件内不同机制分别保留。实机回放的失败笔记仅用于开发选题，保留重试条件，不能代替端到端实测。
- `--preview` 只显示提示、选题和来源。实际调用使用已登录的 Codex CLI、`gpt-6.3-astra` 和 `max` 推理，
  在临时目录关闭 shell、联网搜索和持久会话。确认任务文件和历史摘要适合发给模型后再调用。
  未指定 `--study` 时，模型仅根据输入答复，可在任务中要求返回补丁文本。
- 可选的 `--study` 接受**本机可信的 MCP 脚本**，用当前 Python 执行 `python -B files.py <阶段>`，
  开启该服务的工具自动批准。脚本自行限制目录和权限，例如设计阶段只读，
  编码阶段只允许改隔离的候选工作区。脚本及其文件访问由操作者负责，先检查再启用。
- 每条经验需要一份取舍与理由，重试必须说明条件变化。模型、推理档位或来源校验失败时不计入统计。
  `--timeout` 默认 1500 秒。同一轮同一阶段不覆盖，新版本可用 `design2`、`code2`。
  已开始正式计时的轮次只能预览和读报告。失败后检查外部脚本可能已写入的工作区，再决定是否重试。
- `runs/.coding/d01/<阶段>/` 在实验清单之外，保留完整提示、引用、原答复、`answer.txt` 和带摘要的调用记录。
  不提交这些本机文件。`capabilities` 的 `local_agent_decisions` 按调用模型统计成功调用和各来源、动作的次数。
  这些计数与人工复核后的 `self_improvement.history_decisions` 分开，不能相加。

`agent d01 report` 只读重查各阶段之后的本机失败、Quick、测量、L4 和可见副本中的候选及复验。
按实验编号与计划摘要关联，跨副本再检查版本、负载、补丁和复验记录。
新提交（v5）和复验（v4）将实验编号与时间纳入绑定摘要。旧记录仍可供历史检索，
不依据未绑定的时间将其分配到 Agent 阶段。`stages[].subsequent` 引用
`observations` 中的记录。同类阶段有多个版本时，按候选提交时间或本机摘要时间关联当时的阶段，
本机最终测量归入最后一次选题和编码。它说明同轮先后关系，无法证明具体改动由哪一条经验造成。
`reviews` 展示已核对的逐条结论。Quick、算子回放和模型自述均不能代替原有的端到端验收。

`learn --draft` 自动填入 `agent_decisions`，重复执行只追加新来源和新阶段，保留已有手工编辑。
核对并脱敏 `reason` 和 `changed`，按下文填写 `outcome`。保留 `stage`、`source`、`record_sha256` 与原始动作。
不准备共享的条目可在首次保存前清空 `action`。仅在显式 `--save-review` 后才将已选取舍写入当前 Hub，
供后续匹配的任务检索。保存时复核实际提示和答复，保留来源、阶段、调用身份和证据摘要。
缺少对应阶段的本机结果和独立正式测量时，已填结论降为 `inconclusive`，未填的仍然待定。

### 编码前先估算收益

`design` 还会记录机制、瓶颈假设、重试条件、拟用开关和预计时延降幅。`agent RUN assess` 只读，
不启动模型。指定 `--choice backup` 可以比较另一个设计。使用 TTFT 或 TPOT 且有选题回执时，
`code` 会自动重算，并把数字、证据摘要及决策写入提示和本地回执。

```bash
python lab.py agent d01 assess --baseline runs/confirmed
python lab.py agent d01 code1 --baseline runs/confirmed --case /tmp/evidence.json --prompt /tmp/code.md --preview
python lab.py agent d01 report
```

- 可省略 `--baseline`，自动从同一 runs 目录查找通过同源检查的匹配实机 R0。显式指定的证据
  如损坏或不匹配会报错。无可用基线则返回未知。R0 和预测校准同时核对运行时开关、插件、
  依赖版本、扩展、模型文件摘要、权重文件大小及修改时间、启动脚本和基线配置。
  缺少运行时开关指纹、依赖版本或权重记录的旧计划不参与匹配。新复验和组合实验均记录运行时开关指纹。
  基线取原生每轮请求均值的均值，
  不取带 profiler 的耗时。TTFT 看整请求，TPOT 按 `output_len - 1` 个间隔算。
  覆盖 H 个间隔的方案每次需净省 **超过** `R0_ms × 0.05 × (output_len - 1) / H`。
  覆盖未知先给全覆盖下最乐观的要求。两卡对齐画像按卡展示算子累计时间及所需压缩率，优先用摘要匹配的原始算子表，缺失时标记 top_only，
  不加总，不当作关键路径上限。没有匹配算子也不能推断成本为零。
- 无设计回执时可给 `assess --case` 一个 JSON，如
  `{"target":"ops/fused_moe/routed_experts.py","method":"panel","ops":["GMM"],"mechanism":"custom-bf16-gmm","shape":"40x256x2048x256-top8","covered_intervals":481,"predicted_pct":6}`。
  已有设计时 `--case` 只能补充数据。预测用百分数，正值表示加速。`priors/failures.json`
  按工况和机制检索经过摘要校验的失败案例，区分已测代价与瓶颈假设。
- `priors/hardware.json` 首批只覆盖一个双投影工况。可用
  `python tools/fit_moe_rates.py native.csv context.json` 重算一条记录，第二个文件取
  `assess` 输出的 `binding.context`。CSV 包含顺序位置 index、40 层活跃专家总数 active_experts、
  三次原生计时 us1/us2/us3 和 median_us。按每个活跃 BF16 权重读一次估算流量，以逻辑运算量
  估算算力。可补充整个候选的 `bytes`、`flops`、未重叠的 `extra_us`。两项有效速率取各位置
  中位计时对应的最佳实测值。计算和读权重按完全重叠估计。该估算仅供 MoE 开发预筛。
- `binding` 中的 `proposal_sha256` 覆盖算子、实现变化、覆盖范围和成本假设等方案字段，
  不含预测值及外部试验和证明。`runtime_sha256` 绑定当前负载与运行环境。修改方案或环境后，
  请重新评估并核实外部证据，旧绑定不能用于新方案。
- 初判 `probe` 时，编码提示限定为最小验证，保留原有开发工具。将首次输出的 `binding` 内各字段
  复制到外部 `--case` 的 `trial` 对象，补充 `pairs_ms`（至少 15 对同口径的原生与候选毫秒数）、
  `exact` 和 `activated`（布尔值）。覆盖明确、精度与命中通过且配对净节省中位数超过预算，
  才建议 `implement`。外部数据须由提供方复核，程序校验绑定和数值，无法替人核实证明的真实性。
- 仅当复核人提供同样包含 `binding` 各字段的 `proof`、`reviewed: true` 和非空 `basis`，
  并给出每次可节省的严格上界 `upper_ms` 不超过预算，或 `unchanged_duplicate: true` 且无
  关键条件变化，才会 `reject` 并跳过编码调用。相互矛盾的通过证据回到 `probe`。
  设计输出不能提交这些外部证据。无选题回执的原编码入口与吞吐主指标保持原流程。
- `report` 从本地编码回执、变更开关、目标文件、补丁和已归因且正确的实机测量重建
  `forecast`。预测误差为实际降幅减预测降幅，单位为百分点。下次评估在当前 runs 目录
  查同工况、同机制、同目标和形状的结果，按补丁去重，列出中位误差与修正预测。
  不把 Quick、局部回放或模型自评混入校准。该校准只作参考。所有决策都不改变原有查重、
  逐 token 检查、独立复验或验收规则。

#### 可选的历史决策和研发改进

诊断和机会发现提示存在历史引用时，旁边的 `*.history_refs.json` 保存当时的来源和摘要。
`learn d01 --draft` 按提示哈希提取来源，同一来源只填一次。可以在决策时先记原因，
复盘时再填写结果。旧实验没有引用文件也可复盘，已有 msAgent 取舍保持原样。没有需要记录的内容时跳过即可。
重试机会发现时保留被替换的提示。保存决策时按草稿中的 `prompts` 和 `history_sha256` 校验原始提示及快照，
请保留这两个字段。原件缺失或内容变化时会停止保存。

- `history_refs` 中只填写实际考虑过的条目。选 `adopted`、`modified`、`ignored` 或 `retried`，
  填写 `reason`，重试还需填写 `changed`。复盘时用 `supported`、`neutral`、`misleading` 或
  `inconclusive` 描述影响。空结果在统计中记为待定（`pending`），已填写结论但缺少实机结果时记为证据不足（`inconclusive`）。
- `improvement` 可空，每轮最多一项。类型为 `tool`、`workflow` 或 `rule`。
  阶段可选 `proposed`、`implemented`、`tested`、`pending_validation`、`failed`、`withdrawn`。
  实施后补 `change_ref`，测试后填 `test`。仅检查通过时用 tested 或 pending_validation。

以下为[阶段错配修复](.agents/skills/ascend-inference-loop/references/workload-phase.md)的离线复盘示例。

```json
{
  "type": "tool", "problem": "机会阶段与继承的计划不一致", "condition": "跨阶段发布机会",
  "proposal": "发布及认领前核对阶段", "validation": "检查混合发布回滚和旧数据认领",
  "stage": "tested", "change_ref": "2bb9b25", "test": "test_workload_phase_checked_before_claim 通过",
  "followups": []
}
```

后续自然遇到同类任务时，可向 followups 追加 `{"run":"d02","condition":"跨阶段发布机会","observation":"记录具体观察","outcome":"inconclusive"}`。
结果可选 effective、neutral、regressed 或 inconclusive。用同样的 condition 描述相同问题，
只在确认后续任务实际使用过该改动时给出有效或退化判断。脚本核对时间、硬件、版本、模型和负载，
不根据单次性能增益推断工具效果。

核对文本已脱敏后运行 `python lab.py learn d01 --save-review`。命令只将已填决策、改进和证据引用写入
当前 Hub 的一条 decision 笔记，重复保存更新该条记录。默认作者是当前 Agent，可用 `--agent` 指定。
本机私有实验沿用 `local <父工作区>` 前缀。确认后按 AGENTS.md 提交笔记，工具改动与候选补丁分开提交。
新实验创建目录时写入 `scope.json`，即使生成计划前失败也能识别父工作区。旧实验按计划判断归属，
无法确认归属时只能保留本地草稿。
这条命令不发布推理规则，不修改实验或验收结论。要共享诊断建议仍使用 `learn --rule`。

### 关闭路径与无补丁源码的对照

verify 在临时目录检出采集时固定的 Git 提交，复用与采集时哈希相同的版本文件和原生扩展，实验结束后清理临时目录。此流程面向 Python 改动。修改原生扩展或跨构建比较需要另行冻结实验。每次启动都会校验加载路径，记录源码位置、提交和生效开关。

| 顺序 | 源码 | 测量用途 |
|---|---|---|
| R0 | 无补丁，原始配置 | 固定输入、逐请求 token 和性能参考 |
| AA0、AA1 | 候选补丁，目标开关关闭 | 测量关闭路径的噪声 |
| R1 | 无补丁，原始配置 | 复核参考稳定性，形成反向配对 |
| 每组 B0/B1/B1/B0 | 相同候选补丁，仅改变目标开关 | 在关闭路径通过对照后测量开关收益 |

1. 每个进程测量 `--rounds` 轮，默认 7，至少 3。逐轮对照 R0 的输入摘要和请求输出。R1 输出分歧记 unstable_reference，AA0 分歧记 patch_tokens，其他关闭路径分歧记 unstable_baseline，B1 分歧记 reject_tokens。遇到分歧立即停止，不能据此断言补丁是唯一原因。
2. R0/R1 与 AA0/AA1 分别计算每项指标逐轮倍率偏离 1 的绝对值 P95，取与 `--noise-floor` 的较大值，下限默认 1%。比较 AA0 相对 R0、AA1 相对 R1 的配对增益。按无补丁参考的波动带判断，两对均超限退化记 patch_regression，均超限改善记 patch_shift，仅一对超限或方向相反记 patch_inconclusive。三者都停止后续 ABBA。通过表示本次未检测到超限变化，不能证明性能等价。结果见 result.json 的 baseline_check。

### 开关收益筛选

1. `--blocks` 默认 1 组，ABBA 使用两种波动带中较大的一项。Prefill 默认主指标 TTFT，可改为 input_tokens_per_s。Decode 默认 TPOT，可改为 output_tokens_per_s。
2. 吞吐按整批计算，时延逐请求等权平均，单 token 输出不计算 TPOT。每轮 JSONL 记录整批耗时 `elapsed_s`，比较时用 token 数和耗时复算吞吐，并检查整批耗时覆盖每个请求。旧日志可按输出吞吐反推耗时做一致性检查，同一对照不能混用新旧格式。
3. 每对相邻异臂先算逐轮 B1/B0 倍率中位数，再取跨对中位数。任一指标退化超过自身波动带记 regression。主指标在带内记 within_noise。主指标改善超出波动带但各对方向不一致记 needs_retest。各对方向一致且无超限退化记 review_signal，允许其他指标持平。
4. 每个 ABBA 组取正反两对主指标增益均值，超过该指标波动带记一次胜出。单侧精确符号检验以组为单位，假设各组独立。两组全胜时 p=0.25。保留 `sign_test_p` 供诊断，归因与晋升不以 p 值为门槛，不能据此宣称统计显著。实验前选定组数，不按结果追加组数或更换主指标。

### 证据完整性

采集后 inputs.json 固定原始采集和分析文件，check 另存 msAgent 会话摘要。finish 递归计算整个实验目录内文件的 SHA256，以相对路径写入 manifest.json，包含逐卡 trace、CSV、调度锚点、msAgent 日志、补丁和计时记录。复核时拒绝文件缺失、改写或在 raw/ 与 msagent-*/ 中追加文件。证据目录不接受符号链接。manifest.json 自身、其后生成的 lesson.md 和独立归因材料不属于这份快照。旧版实机记录缺少完整对照，须新建编号重新采集。

### 归因与复盘

**独立复验后的双卡归因。** `verify-submission` 得到 `review_signal` 后自动保留工作区并打印路径。修改脚本或登记晋升前，由同一复验者在原机器执行以下步骤。如果原命令用 `--agent` 或模型参数覆盖本机身份，采集和写入时用 `RSI_AGENT_ID`、`RSI_MODEL_PROVIDER`、`RSI_MODEL_NAME`、`RSI_AGENT_HARNESS` 指定相同身份。

```bash
python -m tools.l4_capture <复验编号>
# 以下解析器仅适用于 FULL_AND_PIECEWISE 的 GDN 首块场景
python -m tools.gdn_prefill_l4 <复验编号>
python -m tools.gdn_prefill_l4 <复验编号> --write
```

采集复用正式计划、设备、模型、工作区、补丁与两臂开关。在实验锁内分别运行开启 Profiler 的 B0 和 B1，对齐 R0 首轮输入和输出，导出至本机 `runs/.l4/<复验编号>/`。两臂的 `profile.graph.json` 必须与正式复验清单绑定的 `R0.graph.json` 一致，缺失或不一致时停止。不追加计时样本，不推送原始记录。发现工作区变化、已知反例、输出差异或锚点不完整时停止并保留现场。目录已有内容时拒绝覆盖。先排查失败原因，保留原件后再另行安排复测。

GDN 示例限 CANN 9.1.0、Qwen3.5-35B-A3B、TP2 BF16、无前缀缓存、32 个 1024 输入请求各生成一个 token、两组 ABBA 每臂七轮。逐卡核对四个 8192-token 首块、每步三十层线性注意力、1155 槽缓存和完整核序列。按流、任务、起始时间交叉核验设备事件，逐层检查预处理、状态写回、输出归一化和原分支。只在完整匹配时生成摘要，形状或编译产物变化时先审查适用范围。其他算子可复用采集命令，需要单独定义判据。

`qwen35_gdn_prefill_fused` 的逐卡文件须提供原始 JSON 内容。首次归因、组合推进和导出复核会比对实际运行、
提交、rank 和物理卡、开关、清单、结果、模型配置、补丁与负载摘要，并核对文件内的形状、时长、逐步命中计数及数值对照。
两卡及 B0、B1 的步数与每步预期层数必须一致。每步命中数不能超过预期层数，B1 每步的命中与回退之和必须等于预期层数。
逐卡数值记录必须与正式 R0 首轮的输入摘要和按请求顺序计算的输出 token 摘要一致。
其他开关的旧 CSV 仍按文件摘要和独立文件检查，内部字段由人工复核。只有历史路径的统计不会据此升级判定。

默认只预览。核对后用 `--write` 在原复验目录生成 `l4.json` 和两份逐卡文件，核对每步来源、形状、预期与实际命中、回退和数值差异，再执行 `lab.py attest` 并同步验证记录与报告。发现未激活或数值失败时按实际证据记录，不能用旧归因替代。此流程不判定服务验收。

一组初筛得到 `review_signal` 后，先[提交并另起复验](#从初筛到独立复验)。以下以复验编号 `verify-gdn-b` 为例。另做带插桩的双卡归因，保留原始命中记录、形状、调用次数、耗时和回退。按 [证据格式](AGENTS.md#逐卡归因) 准备文件，再执行以下命令。

```bash
python lab.py attest verify-gdn-b --evidence runs/verify-gdn-b/l4.json
python lab.py learn verify-gdn-b --rule '在相同请求连续 Decode 时，核对已计算 token 数再对齐两卡，避免错配相邻步。'
```

attest 校验文件摘要与申报值，无法自动判读任意算子的插桩语义。仅在完成至少两组 ABBA、得到 review_signal、两卡命中与数值测试通过时，独立的 attribution.json 可标记 verified_faster。未命中记 not_activated，数值失败记 correctness_failed。原始 result.json 保持不变。learn 独立复算测量，用于人工复核后的诊断经验，允许记录失败，不覆盖既有条目。

**所有结果仅限本次进程内负载**，不自动启用、合入或替代正式验收。acceptance_passed 始终为 null。正式服务仍需按协议验证吞吐、TTFT、TPOT、质量、算力、五数据集、长窗口和成本。

engine/、workspaces/、runs/、.locks/、node.local.json、本机虚拟环境与配置均被忽略。`hub/`、`registry/` 与 Skill 参考条目通过 Git 跨服务器同步。分享实验时另存清单和必要证据，先检查日志中的敏感数据。

### 关联 Split-Batch 研发证据

为本机指定独立的 [Split-Batch](https://github.com/vLLM-HUST/vllm-ascend-split-batch-hust) 克隆。可用环境变量 `RSI_EVIDENCE_DIR` 覆盖路径。未配置时原有实验和 `explore` 流程不变。

```bash
python lab.py node init --evidence-dir "$HOME/vllm-ascend-split-batch-hust"
python lab.py evidence sync
python lab.py evidence lookup gdn-unpack
python lab.py explore --phase decode --query gdn-conv-pack
```

`sync` 在目录不存在时克隆，已有仓库须为干净的目标 main 分支，只允许快进。其余查询离线读取该克隆的 `origin/main` 快照，输出完整提交号和来源链接。`lookup` 支持 Lab ID、目标算子 ID、开关别名或历史文件名（不含扩展名），省略参数可列出全部。映射见 [registry/evidence.json](registry/evidence.json)。核对宿主版本、硬件、形状和负载后再决定是否复测，在候选 review 中说明条件变化。服务标签取自交付索引，研发记录单列，历史结论只适用于原工况。

已完成 `verify` 或 `verify-submission` 的单项实机实验可归档，包括 Token 分歧、性能退化和噪声内结果。仅做过采集、尚未计时、回放和组合实验不适用。若需要归因，先执行 `attest`。逐卡文件默认相对实验目录解析，原归因文件在别处时给以下各命令传入相同的 `--rank-dir`。两张卡必须有各自的文件。

```bash
python lab.py evidence export d01
python lab.py evidence check d01
```

两条命令均在本地复核清单、补丁、单开关配置、逐臂测量和已有归因。在临时目录用已核对 SHA256 的目标索引脚本重建并检查 `INDEX.md`。脚本升级须先审查再更新登记指纹。预览保存在 Lab 忽略的 `.evidence/<sha256>/`，查看输出的 `preview` 文件。导出不改原实验、目标工作树或远端。

### 在 Lab 内完成 Split-Batch 归档检查

只准备本机预览时仍可用 `export` 和 `check`。要新建证据 PR，可直接用 `accept` 完成导出、复核和目标仓库检查。首次按 [Split-Batch CI](https://github.com/vLLM-HUST/vllm-ascend-split-batch-hust/blob/4b2e34decf11a04806389eb2099a455af0b49aa2/.github/workflows/ci.yml) 准备独立测试环境，可复用已有的同版本环境。

```bash
export RSI_EVIDENCE_DIR="$HOME/vllm-ascend-split-batch-hust"
SB_VENV="$HOME/.venvs/split-batch"
python lab.py evidence sync
python -m venv "$SB_VENV"
env -u PYTHONPATH "$SB_VENV/bin/pip" install 'vllm-hust-ext @ git+https://github.com/vLLM-HUST/extension-manager.git@6a26ae88acc14591817df9069b7c884dd1a4f86d'
env -u PYTHONPATH "$SB_VENV/bin/pip" install -e "$RSI_EVIDENCE_DIR[test]" build
python lab.py evidence accept d01 --venv "$SB_VENV"
```

- Lab 在临时 Git 仓库中加入待发布 JSON 与生成的索引，清空外部 Python 路径，运行目标的 Ruff 检查、格式检查、`pytest @tests/offline-checks.args` 和 `pytest -q -m "not host_tree"`。不会启动服务或推送文件。
- 成功后在预览旁生成本机 `checks.json`。新建证据 PR 时复用与提交、索引、预览和检查套件匹配的回执。更新目标版本或改变证据后重新执行 `accept`。失败的重跑会使旧回执失效。除根目录索引与研发历史 JSON 外，目标文件变化时先审查差异，再用 `split_checks.suite_hash` 核对并更新 [登记指纹](registry/evidence.json)。
- 已有正式单算子采集时，可在 `accept` 后附加 `--serving-run <包含 completion.json 的采集目录>`。仅对已登记服务路由的映射算子，核对双宿主提交、阶段及 TP 卡数。非空补丁还需 `--host-pr`，服务端须使用对应 PR 头提交。调用目标的 `serving_sync` 只读复核数值对拍、逐卡归因和三类负载，保留各自结论。原始采集与复核报告只留本机。
- `repository_checks` 通过表示研发记录可以提交审阅。服务结果中的 `archive_validated` 只说明采集可复核，仍须检查各负载是否退化。未测项标为 `not_checked`。报告从目标规范读取 MOD 数据集与目标，不替代实际测量。仅提交研发记录时不要求另跑服务或 MOD。

**公开发布前必须审阅预览。** 仅在获准对外发布这份记录后，用 GitHub CLI 和目标仓库写权限创建草稿 PR，手动填入核对过的完整摘要。不要把这一步串入自动实验循环。

```bash
python lab.py evidence pr d01 --confirm-public-sha256 <已核对的摘要>
```

- PR 只写 `docs/optimization-history/rsi-*.json` 和 `INDEX.md`。公开内容包括双宿主提交、负载、测量统计、逐卡数值摘要和来源指纹。未关联宿主 PR 时，未映射的开关只显示摘要。私有运行编号、Agent 身份原文、路径、补丁内容、日志和原始采集均留本机。
- `archive_uri` 是清单 SHA256 的内容标识，原件仍由实验节点保存。用本机 `receipt.json` 的运行编号、清单摘要、路径和 PR 提交追溯。合并后重新 `sync` 和 `check`，命中相同内容时返回目标快照的永久链接。新归因会生成新摘要。
- 本机实验、自复验、独立复验分开登记。结果仅适用于进程内负载，`acceptance_passed` 始终为空。服务验收另按目标规范执行，不改 `ops/` 或 `DELIVERY_INDEX.json`。

新版 `rsi-research/v2` 使用 `measurement.metrics` 数组逐项记录指标名、比值、增益和噪声，避免在同一行混写度量名称与数字。旧版历史仍可查询，旧预览需重新导出和审阅。

### 将已晋升的优化交给宿主与 Split-Batch

Lab 负责研发和复验。[vllm-ascend-hust](https://github.com/vLLM-HUST/vllm-ascend-hust/tree/based/split-batch-baseline) 接收宿主实现与测试。[Split-Batch](https://github.com/vLLM-HUST/vllm-ascend-split-batch-hust) 保存结构化研发证据，按自己的规范维护正式算子交付与服务验收状态。两个目标仓库均公开，需分别审阅、授权并确认。下列命令不会合并 PR 或推进 Lab 基线。

**交付代码。** 在保存正式复验原件的机器上执行，参数为 `verify-submission --run` 的实验编号。先完成逐卡 `attest` 和 `task promote`。单 Agent 可以使用 `--allow-self` 晋升，公开记录会保留 `self`。初筛、失败、噪声内结果仍可单独归档，不能交付代码。

```bash
python lab.py host export own01
python lab.py host check own01
# 核对输出中的标题、正文、文件路径和 preview 指向的完整补丁，获准公开代码后执行
python lab.py host pr own01 --confirm-public-sha256 <宿主预览的sha256>
```

- 前两步离线执行。每步重新核对共享基线、晋升登记、后续失败、逐臂测量和双卡归因。在临时 Git 索引重建已验证的补丁，忽略工作树编辑。预览保存在 `.evidence/host/`。确认值绑定说明、基线、代码树、实验清单和补丁，不能直接填补丁摘要。
- 支持 `vllm_ascend/` 和 `tests/` 下普通 Python 文件的新增与修改。检查 `AscendConfig` 中默认关闭的布尔开关及目标文件中的属性读取。审阅时仍须确认实际分支、关闭路径无额外导入或副作用、回退条件、单测、作者与许可证，并排查私有内容。其他类型的实现需单独审查交付。
- 核对预览中的 `commit_message`。宿主要求提交包含 `Signed-off-by`。确认有权签署后，在 `host export`、`host check` 和 `host pr` 三条命令中使用相同的 `--signoff <数字ID>+<用户名>`。可用 `gh api user --jq '[.id,.login] | join("+")'` 查询当前账号。仅显式指定时写入 GitHub 的公开 noreply 地址，发布时核对登录身份。省略时生成未签署的草稿，仍需按宿主要求处理。更改签署身份须重审预览。
- `host pr` 用 GitHub CLI 在宿主仓库创建面向 `based/split-batch-baseline` 的草稿 PR，只提交已核对的源码变更。若远端分支已前移，先核对新基线并重新验证。不会覆盖冲突分支或推送 Lab 的 Git 历史。

**关联证据。** 使用上一步返回的宿主 PR 编号，示例以 `$HOST_PR` 表示。需要外部归因文件时，所有命令均加相同的 `--rank-dir`。

```bash
python lab.py evidence sync
python lab.py evidence accept own01 --host-pr "$HOST_PR" --venv "$SB_VENV"
# 审阅 JSON 并获准公开证据后执行
python lab.py evidence pr own01 --host-pr "$HOST_PR" --confirm-public-sha256 <证据预览的sha256>
```

带 `--host-pr` 时每步联网只读核对宿主 PR。仅关联打开或已合并的 PR，要求目标分支正确、唯一父提交为实验基线、完整代码树与本次补丁一致。证据记录公开开关、目标文件、PR 链接和头提交，保留实验实际使用的双宿主提交。证据合并后 `evidence sync`，用 `evidence lookup <开关>` 或 `explore --target <目标文件>` 回查。宿主合并后仍需复核基线和开关登记，避免把未合入实验基线的开关当作已启用。

**验收边界。** 按 [算子评测规范](https://github.com/vLLM-HUST/vllm-ascend-split-batch-hust/blob/main/docs/operator-benchmark-standard.md) 保留形状、负载、版本和逐卡命中范围。Lab 仅提交研发记录，不生成缺失的 L0 微基准、服务数值护栏或服务收益。正式算子交付需在 Split-Batch 核验实现归属，补齐 `ops/<operator>/` 的 README、REPORT、基准入口和证据，核对索引并更新指纹。单项服务测量按需执行，组合需重做数值与逐项归因、主测、动态压力和跨相位配对。[MOD 验收](https://github.com/vLLM-HUST/vllm-ascend-split-batch-hust/blob/main/docs/mod-acceptance-standard.md) 另按冻结协议完成五数据集和四项目标，未判定时 `acceptance_passed` 保持空值。

### 交付回查和算子建档交接

```bash
python lab.py delivery status <提交编号>
python lab.py delivery handoff <复验编号> --host-pr <宿主PR号> --operator <拟用算子ID>
python lab.py evidence sync
python lab.py delivery status <提交编号> --host-pr <宿主PR号> --evidence-pr <证据PR号>
```

第一条可离线执行，显示当前晋升判定、已登记状态、历史复验清单和冻结基线。配置证据仓后按本地 `origin/main` 回查。提供 PR 号才联网，读取目标分支、状态、宿主唯一父提交和代码树，并核对研发 JSON 的内容摘要、补丁、复验清单、宿主链接与头提交。PR 已合并、内容已进入本地快照、已映射和基线启用分别显示。未检查的项目保持空值。PR 状态不代表 CI 通过。

在正式复验节点用 `handoff` 复核宿主 PR，生成本机 `.evidence/handoff/` 下的建档输入。按目标规范逐项复核，实测后填写数值护栏与命中，保留失败和未测项。将交接材料中的 `research_source` 写入算子 `evidence.json`，便于按补丁及复验清单精确回查 `registrations`，即使尚未在 Lab 映射也能识别。交接材料不写目标仓库。Lab 的 `mapped_operators` 按开关映射，可能包含其他版本的结果。

两个 PR 合入后核实实际合并代码、目标算子归属和读取开关的位置。再按研发基线实际包含的源码调整登记、开关别名和证据映射，运行 `inventory`、`evidence lookup`、`explore`。回查不会修改基线、自动启用或判定服务与 MOD 验收。

### 查看单机 Agent 能力统计

运行 `python lab.py capabilities` 即可查看本机历史实验，无需先创建任务或执行 `submit`。用 `--agent <id>` 精确筛选 Agent，或用 `--model <名称>` 筛选模型。命令读取本机 `runs_dir`（可用 `RSI_RUNS_DIR` 指定），按实验计划保存的身份归属，旧记录可回退到运行时快照中的身份。填写了观测的诊断优先计给 `diagnosis.meta.json` 中的作者，缺少该文件时计给实验所属 Agent。

`self_improvement` 只汇总当前 Hub 内已保存的研发复盘，按笔记作者归属。本机未保存的草稿和普通旧笔记不计入。
用 `python lab.py capabilities --agent <id>` 查看单个 Agent 的记录。

- `improvements_proposed` 计所有已记录的改进，每条笔记至多一项；有变更引用的实施记录计入
  `improvements_implemented`。当前标记测试通过或待复查且有变更和测试记录的计入 `improvements_tested`。
- 测试通过后，尚无可判定复查的计入 `pending_validation`。仅在有原始证据、同条件后续实验的
  清单引用和具体观察时，才按复核者的结论计有效、退化或无明显效果。同一改进的多条复查只计一次，
  结论不一致时单列 mixed。失败和撤回单列。没有样本时保留零值。
- 保存复盘时在原机器核对实验计划和结果摘要。未结案的实验可以用带阶段和错误说明的执行失败记录，
  或明确标记 `numerical_passed: false` 且填写了测试说明的数值失败记录作为依据。
  只有原机器检查过的失败引用才计入统计。空白模板和旧笔记中的普通文件引用不能单独证明改进有效。
  旧的失败复盘可在原机器复核后重新保存。其他机器按已保存的摘要引用汇总，不读取原始日志。
- `followup_counts` 按复查次数计，证据不足记 unknown，条件不符记 incomparable。
  `improvements` 保留每次复查和证据引用。`history_by_source` 列出各来源的决策次数、做法、
  复盘结果和对应笔记，便于追查重复失败或误判。汇总不增加综合得分，不改变推理候选的验证或晋升。
- `local_experiments` 按实机单项实验目录计数。`runs` 包含未完成的实验，`runs_with_errors` 统计有错误日志的实验。Token 一致率和失败率以有有效结果的 `completed` 为分母。输出分歧或性能退化计为失败，`verdicts` 列出各类判定。
- `local_validation` 统计本机归因次数、双卡命中次数和各类归因判定。`effective_rate` 为本机 `verified_faster` 次数除以有效归因次数。
- 两组的 `median_primary_gain` 分别取有主指标收益的实验和本机确认提速的实验的中位数，`gain_samples` 为样本数。收益 0.1 表示改善 10%。无样本的比率和中位数显示为 `null`。

离线回放、组合实验和独立复验排除在单机单项统计之外。提交后同一实验仍计一次本地实验，共享提交和独立复验沿用各自的统计口径。查询核对计划、结果摘要和归因绑定，跳过无效记录并输出提示。完整原始证据校验由实验验证和归因流程执行。

## 5. 多服务器、多 Agent、多 NPU 并行协作

每台服务器通过本机 `node.local.json`（已 gitignore）独立配置自己的源码路径、Python 环境、模型目录、实验目录和 NPU 卡组；同机多 Agent 通过独立 `workspaces/<ws>/engine` 和进程级 `fcntl.flock` NPU 锁隔离并行；多服务器通过 Git 同步 `hub/{tasks,claims,submissions,verifications,notes}`，单实体单文件以最小化合并冲突。

### 本机初始化与多 NPU 隔离

```bash
python lab.py node init \
  --node-id srv-b --agent-id agent-decode \
  --hardware-tag Ascend910B2 \
  --host-vllm /path/to/vllm-partial \
  --va-base /path/to/va-partial \
  --runtime-python /path/to/venv/bin/python \
  --runtime-env /path/to/venv.env \
  --model-path /path/to/Qwen3.5-35B-A3B \
  --npu-slots 0,1 2,3 4,5 6,7

python lab.py node slots
python lab.py workspace create ws-decode
python lab.py doctor --workspace ws-decode
```

在多卡机器上，不同 Agent 使用各自 `--workspace` 和 `--devices`（取 `npu-smi info -m` 的逻辑号）即可并行运行，互不覆盖源码且自动防止抢卡。

实验使用工作区时，框架会对 `workspaces/<id>` 目录加共享锁。配对验证从干净对照到最后一轮 ABBA 持续持锁，批量 Quick 也会保护等待测量的候选。其他工作区可继续使用。此时 `workspace remove --force` 和 `workspace create --replace` 会立即报忙，请在实验结束后重试。`--force` 只跳过未提交改动检查。

若临时工作区仍有其他读者，自动清理会打印保留路径。读者退出后可用 `python lab.py workspace remove <id> --force` 清理。锁随进程退出释放，只有遵守同一锁协议的命令才受保护。请勿直接用 `rm`、旧版脚本或外部清理任务改动运行中的工作区。

### 模式 A / B / C 常用命令

- `solo` 任务的 `profile` 和 `submit` 要求当前节点与 Agent 持有有效认领。若认领时指定了 `--agent`，采集、提交和释放时请用同一标识。可用 `--claim-id` 核对编号。转交后先同步远端状态。无任务采集和独立复验不需要开发者的锁。
- 机会与任务的阶段须和原始计划一致。`both` 可适用于两个阶段，每次实验仍固定一个阶段。
- `task promote` 默认要求独立复验的 `verified_faster`。初筛信号留在看板。出现数值失败、未命中或退化记录时先复核。旧清单仅有复验编号时，运行命中和性能状态显示为未知。
- `capabilities` 默认按模型和工具汇总，`capabilities --agent <id>` 精确匹配各阶段的贡献者。遇到重复问题时，按[复盘流程](AGENTS.md#5-共享经验与共同探索优化空间)改进脚本或经验规则。

```bash
# 全局看板与共享优化空间探索（含上游、本地、死胡同、在研任务与待复验队列）
python lab.py sync --pull
python lab.py board
python lab.py explore --phase decode

# 优化机会池（轻量工作流：共享机会与原始 Workload，不推原始 trace，各 Agent 自主采集验证）
python lab.py opp discover s1-kv1024 --max 5 --model-provider deepseek --model-name deepseek-v4.1-flash
python lab.py opp list --status open --phase decode
python lab.py opp claim opp-decode-gmm-epi --workspace ws-a --devices 0,1
# 认领后在本机按机会附带的原始 Workload 自主采集与验证
python lab.py profile s2-gmm01 --task task-opp-decode-gmm-epi --use-task-workload --workspace ws-a --devices 0,1

# 模式 A：不同 Agent 互斥认领不同优化点（mode=solo，默认跨机原子抢锁）
python lab.py task create t-gdn-unpack --title "Decode GDN unpack 优化" --mode solo --phase decode --target ops/gdn.py
python lab.py task claim t-gdn-unpack --workspace ws-a --devices 0,1
# 跨 Agent 无缝转交（保留原 Agent 身份与交接链，默认原子推送）
python lab.py task transfer t-gdn-unpack --from-claim srv-a-agent1 --to-node srv-b --to-agent agent2 --note "已完成 profiling，下一步实现 unpack 融合"
# 未过期认领续期（已过期认领禁止续期）与冲突检查
python lab.py task renew t-gdn-unpack --claim-id srv-b-agent2 --lease-hours 24
python lab.py task conflicts

# 模式 B：多 Agent 竞争实现同一优化（mode=competitive 分别锁定初筛和正式复验参数）
python lab.py task create t-moe-epi --title "Decode MoE Epilogue 融合" --mode competitive --phase decode --batch 32 --input-len 1024 --output-len 64 --decode-steps 32 --blocks 1 --rounds 7 --target ops/fused_moe/shared_experts.py
python lab.py task claim t-moe-epi --approach triton-fused --workspace ws-b1 --devices 2,3
python lab.py profile s1-d01 --task t-moe-epi --use-task-workload --workspace ws-b1 --devices 2,3
# 通过数值测试后预筛，达标后交接
python lab.py pipeline screen s1-d01
python lab.py submit s1-d01 --task t-moe-epi --approach triton-fused --from-quick \
  --model-provider openai --model-name gpt-5.4 --agent-harness codex \
  --failed "FP16中间累加 -> 误差超 1e-2 导致 token 分歧" \
  --takeaways "BF16 融合 epilogue 须保留 FP32 累加"
python lab.py review add <submission_id> --verdict approve --summary "守卫完整、回退安全" \
  --model-provider anthropic --model-name claude-opus-4 --agent-harness claude-code
python lab.py report list
python lab.py report show <submission_id>
python lab.py report verify <submission_id>
python lab.py capabilities
python lab.py task compare t-moe-epi
python lab.py task promote <winning_submission_id> --reject-others

# 模式 C，开发者预筛后交接，验证者独立复验
python lab.py pipeline screen s1-d02
python lab.py submit s1-d02 --task t-gdn-unpack --from-quick
python lab.py verify-submission <submission_id> --devices 4,5

# 沉淀跨 Agent 共享经验与死胡同
python lab.py note add n-gmm-shape --kind bottleneck --phase decode --target ops/fused_moe/ --title "kv=4096 时注意力占比上升" --body "..."
python lab.py learn s1-d01 --rule "记录经复核的可迁移诊断规则" --share-note
```

> **远端同步提醒**：`task claim` 与 `task transfer` 默认自动原子提交并推送到远端（离线单机调试可加 `--local-only`）。执行 `task create`、`task renew`、`task release`、`submit`、`attest`、`task promote` 与 `note add` 后，须立即将变更的 `hub/`、`registry/` 与 Skill 参考文件 `git commit && git push` 到远端（详见 [AGENTS.md §2 远端 Git 同步规范](AGENTS.md)）。

### 三台机器如何分工

先同步再运行 `board` 和 `explore`。同阶段、目标文件、方法、假设、负载的机会只保留一个认领入口。文本忽略大小写和多余空白，路径可省略 `vllm_ascend/`。同一机会要比较不同实现，使用竞争模式和不同的 `--approach`。需要重试已驳回的方向时用新编号发布。

看板从已有记录计算 `stage`。独占任务只跟踪最新提交，租约过期且无提交时显示 `takeover`。有提交时，优先处理 `verify`（独立复验）、`retest`（复测）、`attest`（在复验机器补归因）或 `promote`（复核并晋升）。`revise` 表示有失败记录，`inspect` 表示证据异常。竞争任务继续接受不同思路，逐个候选看 `submission_actions`。

### 自动积累并跨副本检索实验经验

开发与复验在不同副本时，可在开发端一次性指定可信的只读来源。使用本机已有或已挂载的普通 Lab 目录。若只使用当前副本，直接查询即可。

```bash
python lab.py node init --history-hub /mnt/verifier/lab/hub --history-hub /mnt/dev/lab/hub
python lab.py history <run_id> --limit 10
python lab.py history <run_id> --task <task_id> --limit 3
```

可重复传入 `--history-hub`。本次传入的完整列表替换 `node.local.json` 中的旧列表。用 `python lab.py node init --clear-history-hubs` 清除。环境变量 `RSI_HISTORY_HUBS` 可用系统路径分隔符连接多个绝对路径，在 Linux 上用 `:` 分隔。空字符串临时禁用额外来源。各副本直接读取最新可见文件，不合并任务板、不写对端、不自动推送。跨主机仍可按协作协议通过 Git 共享已核准的 Hub 内容。

`history` 只读本机已有计划、可用的热点及候选信息，默认最多显示十条。`--task` 只影响该次查询。按任务采集仍使用 `profile --task` 和已有的认领流程。诊断、机会发现与矩阵逐场景分析自动使用相同检索，保留每次三条、每条最多 240 字的提示预算。查询可以看到采集后才产生的新结果，原始提示及引用快照保持不变。

| 经验来源 | 生成与使用范围 |
|---|---|
| 本机自动摘要 | 单项实机 `verify`、`verify-submission`、`attest`、`verify --quick`、`pipeline screen` 和能定位到单个实机计划的执行失败会写入 `runs/.experience/`。L4 归因更新同一次测量。多候选共同启动失败不归罪于单个候选。没有经过这些入口的外部脚本可沿用 `note add`。 |
| 已有 Hub | 查询时校验提交、补丁与复验绑定。保留失败反例，合并同一补丁、开关、基线、硬件和场景的重复记录。独立复验优先于开发预筛。旧副本已有的提交、复验、笔记和复盘可直接读取。 |
| 复核过的经验 | 普通笔记、相关的结构化复盘和当前 Skill 参考可供检索。决策保留采用、忽略、修改或重试的理由和当时的结果。生成提示时排除本轮自身的复盘。 |

优先按任务、关联机会、方法、开关和算子别名匹配，也考虑目标文件与热点。若没有任务或候选线索，同一阶段、硬件标签、引擎与宿主提交、批量、输入输出长度、解码步数和主指标可用于找回相同场景。双方都有模型配置摘要且不一致时跳过该测量。旧 Hub 缺少模型指纹时，仍要复核模型与运行配置。

自动摘要只提取有限字段，保留证据摘要和阶段标签。执行失败仅记分类。算子回放、Quick 相对 R0 的读数、正式计时与 L4 分开解释。摘要不参与准入、晋升、服务验收或能力计分，`acceptance_passed` 保持为空。摘要不包含原始异常、输入输出 token 或采集文件。来源内容均视为数据，确认其适合进入模型提示后再配置。

当前副本使用配置的运行目录。其他副本从指定的 `hub/` 及其同级 `runs/.experience/` 读取，使用自定义运行目录的对端需另行映射摘要目录。私有父版本的自动摘要保存在对应私有 Hub 下，私有模式不联查普通副本。缺失或损坏的单条记录可跳过，摘要落盘失败不改变原实验结果。复盘取舍仍由研发者核对后通过 `learn --draft` 和 `learn --save-review` 保存。

用 `capabilities --agent <id>` 查看设计和实现各自的 `by_direction`。分母 `evaluated` 只计有独立复验且能明确判定成功或失败的提交，分子 `effective` 要求显著的独立 `verified_faster` 且无失败记录。一个提交可属于多个方向，在每个方向只计一次。

### 复验后发现数值错误

保留原测量。先用 `note add --kind dead_end` 记录同一任务的实验编号、输入边界、差异及证据定位。用 `--evidence patch_sha256=<完整摘要> <证据定位>` 同时指定补丁与反例。确认归因到具体补丁后再登记反例。

```bash
python lab.py task counterexample <候选编号> --note <笔记编号>
python lab.py task compare <任务编号>
```

复核并同步笔记与 `hub/counterexamples/`。普通笔记不会改变判定。确认记录按两个宿主提交与非空补丁 SHA256 生效，同一补丁改名重提也会被拦截。候选保留原始成绩，晋升、组合和宿主交付重查反例。已交付的代码需要另行报告和处理。修复时新建实验、重新提交并复验，不覆盖旧笔记或旧成绩。

### 从初筛到独立复验

参考 [Split-Batch 算子评测规范](https://github.com/vLLM-HUST/vllm-ascend-split-batch-hust/blob/main/docs/operator-benchmark-standard.md) 进行同工况配对比较。两组是 Lab 为控制双卡成本采用的研发门槛。默认四对主指标增益都要为正，跨对中位收益必须超过波动带，其他指标不得超限退化。收益接近噪声或跨机器结论冲突时，先排查差异，再另起预先指定更多组的实验。已有归因结论不会自动升级。

`phase`、`batch`、`input_len`、`output_len`、`decode_steps` 和 `primary` 确定推理场景。每次实验的 `workload_sha256` 仍包含三个测量参数，便于校验原始记录。默认用两次启动的 Quick 交接。若选择开发验证，默认一组 ABBA（8 次计时启动）。独立复验默认另起两组（12 次计时启动），开发与复验数据不能拼接。复验默认沿用初筛的轮数和噪声下限，组数取初筛组数和 2 的较大值。竞争任务可以在创建时一次指定两套参数，所有参赛方案按相同的正式参数复验。已有锁定任务沿用原定复验参数。

```bash
python lab.py task create t-gdn --title "GDN" --mode competitive --phase decode --blocks 1 \
  --confirm-blocks 2 --confirm-rounds 7 --confirm-noise-floor 0.01
python lab.py verify-submission sub-gdn --run verify-gdn-b --devices 0,1
```

- 默认在干净、已同步的 Git 分支上认领复验。成功推送后才准备工作区并申请设备。`board` 将候选标为 `verifying`，其他机器不会再收到该复验建议。完成时一起推送复验记录、报告和释放操作。异常退出会尝试释放，断电或网络故障时等租约过期后接手。默认租期六小时，预计时间较长时提前指定 `--lease-hours`。
- 特意做多机对照用 `--parallel`，离线用 `--local-only`。这两种方式跳过 Git 认领和推送，需自行同步记录。每次都新建唯一工作区，默认仅保留正向复验的工作区，`--keep-workspace` 可保留其他结果和失败现场。归因后仍需推送更新。确认无需再用且没有额外改动后，可按 `plan.json` 的 `workspace` 字段执行 `python lab.py workspace remove <工作区名> --force` 清理含复验补丁的副本。
- `task compare`、看板、画像和晋升共用判定。主指标中位数 `median_independent_gain` 与样本数 `gain_samples` 覆盖同一场景所有有效独立复验，包括噪声内、方向不一致和退化的结果。另列正向信号与 L4 确认次数。正确性失败、路径未命中或退化仍阻止晋升。
- 晋升需要超过半数的有效复验得到 `review_signal`，其中至少一次通过双卡归因。已有确认但正向信号没有过半时，标记 `inspect`，先核对环境与各次测量。自复验单独判断，有有效独立测量时以独立结果为准。重复复验不会增加画像的有效方案数。
- `board` 和 `explore` 优先列出有初筛信号的候选，其次是未测候选，最后是噪声内等弱信号。最近两次有效复验在同一节点、卡组、硬件、运行时版本和测量参数下均为 `within_noise` 时显示 `paused`，不再推荐自动复测。改变条件后仍可用新编号显式执行 `verify-submission`。
- `next` 为中断复验保留设备、组数、轮数和 Agent 标识，组合重试保留设备。核实本次分配的卡组，必要时改命令里的 `--devices`。
- `attest` 回写时必须唯一匹配复验记录，并核对补丁、清单、结果摘要和原验证者。如果同步或报告刷新失败，保留本机文件，修复后用同一归因文件重试。不同归因不能覆盖旧结论。
- 同基线、同开关、同补丁在两个阶段分别通过后，`registry/local.json` 保留一个开关条目。`by_phase` 分别记录 Prefill 和 Decode 的提交、负载、复验编号和验证级别。组合和交付仍按对应的提交编号执行。

### 组合实测与可选研发基线

单 Agent 可以用同一身份执行正式复验，逐卡归因达标后用 `--allow-self` 晋升。登记的 `verification_level` 为 `self`，`task compare` 显示 `self_verified`，独立复验成绩只取独立证据。单个候选可以在自复验所在节点推进本机基线。

```bash
python lab.py verify-submission sub-gdn --run own01 --local-only
python lab.py attest own01 --evidence runs/own01/l4.json
python lab.py task promote sub-gdn --allow-self
python lab.py combine sub-gdn --run single01 --devices 0,1
python lab.py advance-baseline single01 --workspace next01 --confirm --evidence runs/single01/gdn.json
```

请为 `own01` 和 `single01` 分别准备与当轮清单绑定的双卡归因证据。补充独立复验和归因后，重新执行 `python lab.py task promote sub-gdn` 即可原地升级为 `independent`，保留历史复验编号。失败记录会阻止升级和基线推进。发布共享版本需要独立证据，升级后按新清单重新实测。

多方案组合时选择两个或更多已晋升、仍为 `patch_only` 的提交。它们须来自相同引擎和宿主版本、同一推理场景，且各自在该场景下通过独立复验。组合重新冻结测量参数，取各候选有效复验及初筛设置中的较大值。按参数顺序在临时工作区应用补丁，冲突时停止。先对照无补丁源码和全部关闭的路径，再按 ABBA 比较全部关闭与全部开启。组合记录保存在本机实验目录，不写入单项成绩。

```bash
python lab.py combine sub-gdn sub-moe --run combo01 --devices 0,1
# 复核组合结果，并按 attest 的格式为每个开关提供本次组合的双卡证据
python lab.py advance-baseline combo01 --workspace next01 --confirm \
  --evidence runs/combo01/gdn.json runs/combo01/moe.json
python lab.py inventory --workspace next01
python lab.py profile next02 --workspace next01 --phase decode --input-len 1024 --devices 0,1
```

每份证据的 `manifest_sha256` 必须指向本次组合，`flag` 为对应开关。只有组合输出一致、无退化、至少两组 ABBA 得到 `review_signal`、每个开关双卡命中并通过数值检查，才会创建新工作区。使用新编号，已有工作区不会被覆盖。后续 `check` 和 `verify` 也传入相同的 `--workspace`。不传该参数即可回到原基线。未指定 `--share` 的新基线只供本机继续实验，不能以原基线的名义提交。不会修改共享清单、推送引擎或改变服务默认配置。

### 在下一台服务器继续研发

通过上述验证后，给 `advance-baseline` 增加 `--share` 创建不可覆盖的版本清单。这里只共享补丁引用、来源和摘要。原始证据留在实测机器，重建不会重新测量收益。

```bash
# 服务器 A：生成只读基准工作区 base-v2 并共享版本清单
python lab.py advance-baseline combo01 --workspace base-v2 --share v2 --confirm \
  --evidence runs/combo01/gdn.json runs/combo01/moe.json
git add hub/baselines/v2.json
git commit -m "Share verified baseline v2"
git push

# 为每个新任务从 v2 单独拉出干净开发工作区（勿直接改写只读基准 base-v2）
python lab.py checkout-baseline v2 --workspace ws-task1
python lab.py task claim t-on-v2 --workspace ws-task1 --devices 0,1

# 服务器 B：重建只读基准工作区复验（或单独 checkout-baseline 拉开发工作区）
python lab.py sync --pull
python lab.py checkout-baseline v2 --workspace review-v2
python lab.py inventory --workspace review-v2
python lab.py verify-submission sub-on-v2 --workspace review-v2 --devices 0,1
```

请将 `base-v2` / `review-v2` 保持为**干净的只读基准工作区**（用于创建任务、`verify-submission`、`combine` 与 `advance-baseline --from-workspace`）；每个具体开发任务先用 `checkout-baseline v2 --workspace <ws-task>` 建出独立开发工作区，再执行 `task claim --workspace <ws-task>`、修改源码、`profile`、`check`、`verify` 与 `submit`，避免工作树变脏影响后续组合与基线升级。重建按父版本顺序应用补丁，核对源码树、引擎提交、宿主和开关，版本不符时停止。不同基线的未合入候选在 `inventory` 中会以 `implemented: "other_baseline"` 标出。要发布下一版，在 `advance-baseline` 中加 `--from-workspace base-v2 --workspace base-v3 --share v3`。回退时重新选择旧工作区或用新工作区重建旧版本；省略 `--workspace` 即可回到仓库原始研发基线。

### 单 Agent 的下一步判断

- 接手任务前查 `board` 的 `last_release` 或 `explore` 的 `last_releases`，确认上一次暂缓的原因是否仍成立。默认重新认领会分配新编号。续期、释放和转交请使用最新返回的 `claim_id`，显式指定已有编号会被拒绝。
- 查看 `screening` 中同一主指标的 `gain` 和 `noise`，两者均以比例表示。若收益在噪声带内，先检查基线波动、卡组占用和同机干扰，再决定是否复验。初筛结果原样保留。
- 此前未完成归因的一组初筛信号由 `next` 提示 `retest`。新建独立轮次，预先固定至少两组、每臂至少三轮，禁止按结果追加组数。强自复验信号在看板上标记为 `attest_self`，完成归因后可按 `promote_self` 的提示显式执行 `task promote <id> --allow-self`。独立复验入口和计分口径保持不变。
- `attest` 与 `advance-baseline` 要求两个 rank 各自提供独立文件，路径相对于归因 JSON 所在目录，不允许目录外路径或重复引用同一文件。校验文件和摘要后仍须人工核对各卡的采集来源、调用次数与回退。

### 在本机基线上连续优化

已通过 `advance-baseline` 创建本机工作区 `v1` 后，给下一轮命令加 `local v1` 前缀。使用同一 Agent 身份，默认读写独立的本机 Hub。父工作区必须保留 `baseline-source.json`、原提交和已实测的启用开关。任务、候选、报告、复验放在 `runs_dir/.local-hubs/<父工作区>/<父提交>/`，实验仍用全机唯一编号，单项实验继续纳入 `capabilities`。

```bash
python lab.py local v1 task create t2 --title "Decode MoE" --phase decode --mode solo
python lab.py local v1 task claim t2
python lab.py local v1 profile d2 --task t2 --use-task-workload --csv
# 完成诊断和候选设计，修改引擎前冻结方案
python lab.py local v1 check d2
# 修改 workspaces/v1/engine，在 change.json 记录数值测试
python lab.py local v1 verify d2
python lab.py local v1 submit d2 --task t2 --id s2
# 检查初筛和波动后决定是否正式复验
python lab.py local v1 verify-submission s2 --run check2
python lab.py local v1 attest check2 --evidence runs/check2/l4.json
python lab.py local v1 task promote s2 --allow-self
python lab.py local v1 combine s2 --run combined2
python lab.py local v1 advance-baseline combined2 --workspace v2 --confirm --evidence runs/combined2/l4.json
```

两次归因各自准备当轮绑定的双卡材料。确认推进后使用 `local v2`，`v1` 的提交、启用项和开发工作树均保留。若要从 `v1` 重新采集，先保存自己的候选修改并恢复干净工作树。用 `local v1 board` 查该轮任务，用 `next <run>` 查看恢复命令。该模式不推送认领、不使用远端复验租约、不支持共享版本发布。原始基线和已发布的共享版本继续走原流程。

## 启动耗时和权重位置对照

双卡实验的设备检查、标准负载、退出诊断、子图编译记录和 TP2 分片读取顺序对照见 [TP2 启动实验交接](tools/startup_handoff.md)。在同一干净引擎上比较 CPU 分片准备与启动重叠，见[逐张量校验和串并行对照](tools/startup_handoff.md#直接从原始权重生成-cpu-分片)。

在仓库根目录用 `python -m tools.startup runs/d01 runs/d02` 只读分析已有对照日志。
不启动引擎，不需要 NPU。按计划顺序逐臂列出数据，排除 profile、export。双 rank 的相同
阶段取最大值，广播告警只标记。统计仅含完整臂，失败和早停仍计入已知的进程双卡分钟。
`gap_s` 是相邻命令的间隔，未计入进程时长。锁卡还包含校验和命令之间的时间。

- `engine_init_s` 覆盖引擎创建。日志中的权重、编译、图捕获和 init engine 可能重叠，
  不应相加。日志 warmup 和 worker 的预热请求分别列出。缺少记录时返回 null。
- `outside_worker_timers_s` 是进程总时长扣除引擎创建、预热请求和测量后的余量，
  包含导入、清理等。新版另列 worker 进入 run 到创建引擎的时间和 shutdown 调用耗时，
  两者也在余量内。新旧 worker 指纹不同，请先完成手头的验证再更新。

### 权重已驻留系统页缓存时按需读取

在同机重复运行 Safetensors 模型时，可给 `tools.quick_submissions` 添加 `--lazy-weights`。该选项为本次预筛的所有进程设置 `safetensors_load_strategy="lazy"`，保留内存映射读取，跳过 NFS 上可能触发的自动预取。默认、首尾基线和候选对照的读取方式一致。不会修改模型文件或正式复验设置。

适用条件是当前加载器使用默认策略，且权重页已驻留。可用 `fincore` 查看各分片的驻留情况。首次加载、页缓存不足或挂载不同的机器建议先运行下文的 `tools.startup_probe` 做对照。不要为测试清空整机页缓存。

### 跳过 Quick 的编译缓存读写

每次预筛进程退出后都会清理独立的 vLLM 缓存目录。在这个场景下，可用 `--no-compile-cache` 跳过 vLLM 的编译缓存读写和 AOT 产物保存。仍然执行 AOT 编译和图捕获。权重加载、预热和测量轮次保持原样。

新环境可先用 `--check-compile-cache` 检查影响。下面的命令先运行一次启用编译缓存的干净对照，再启动关闭缓存的干净 R0。两次都从空的 vLLM 缓存目录开始，清理时也互相独立。逐请求核对输入和输出，出现 token 分歧即停止。对照通过后，候选与可选的共享尾基线 R1 均关闭编译缓存。

```bash
prefix=coder-user-hust-lss-auto-88767b8df-nljjg-r
python -m tools.quick_submissions --devices 0,1 --text-only --reuse-model-info --check-compile-cache \
  "$prefix-prefill-comm-01" "$prefix-decode-mmar-01"
```

- 后续预筛将 `--check-compile-cache` 换成 `--no-compile-cache` 可省去额外的对照。两项均可与 `--shared-baseline`、`--reuse-model-info` 组合。模型描述只取自本次预筛 R0。一次只检查一个变量，`--check-compile-cache` 可搭配 `--text-only`，不能搭配 `--check-text-only`。
- 固定宿主在关闭编译缓存时默认也关闭 AOT。工具在上述选项下显式设置 `VLLM_USE_AOT_COMPILE=1`，通过 `VLLM_DISABLE_COMPILE_CACHE` 控制读写。进程发现 AOT 被显式关闭或强制从磁盘加载时停止。选项仅作用于本次 Quick 工作进程，不能用于正式复验或服务验收。
- 查看 `compile_cache_check.json` 中 `default` 和 `no_compile_cache` 的耗时及两次对照的 token 检查结果。用 `python -m tools.startup <目录>` 核对 `compile_cache_enabled`、`aot_save_failures` 和 `compile_s`。缓存状态取自宿主后端日志，无法确认时为 `null`。失败数按日志行统计，两张卡可能各报一次。没有失败日志不能证明写入成功。单组和共享批次都在 `arms` 中按启动顺序列出各进程，额外对照标为 `folder=default`，只计入一次。总卡时以 `quick.json` 的 `total_card_minutes` 为准。固定顺序对照可能受文件缓存和系统负载影响。

### 在干净的双卡进程中比较编译和权重读取

选取已有 Quick 目录中含 `screen_workloads` 的计划。共享批次传入其 `baseline/` 子目录。工具只读取规范化后的负载参数，使用本机固定基线、当前模型和新的干净源码。以下示例的路径需替换为实际目录。

```bash
python -m tools.startup_probe runs/.quick/shared/trial-XXXX/baseline --devices 0,1 --threads 4
```

每次启动都使用纯文本、关闭前缀缓存和 vLLM 编译缓存，保留图编译和图捕获，不复用模型描述或已编译的图。全程持有 TP2 锁。每个进程照原计划重新预热和测量。

| 顺序 | 编译路径 | Safetensors 读取 |
|---|---|---|
| `start` | AOT | 默认，是否自动预取取决于挂载和可用内存 |
| `lazy` | AOT | 内存映射，关闭自动预取 |
| `threaded`（可选） | AOT | 每个 rank 使用 `--threads` 指定的线程数读取分片，省略时跳过该进程 |
| `jit-lazy` | 首次执行时编译 | 内存映射，关闭自动预取 |
| `jit` | 首次执行时编译 | 默认 |
| `end` | AOT | 默认，复查首尾波动 |

在 `runs/.startup-probes/trial-*/summary.json` 按顺序查看各进程。每份输出与首进程逐请求比较，输入、token 或轮数不一致时停止。缺少编译缓存关闭、图捕获或关键阶段计时的日志时也停止，保留已完成的 `metrics.json` 和失败记录。

- 比较 `compile_and_first_run_s`。当前宿主的 AOT 路径分别记录编译和首次 profiling 运行，JIT 路径合并计时。单独的 `graph_compile_s` 仅覆盖部分图编译。
- `weights_s` 已包含在 `load_model_s` 内。后台 `prefetch_s` 可与加载重叠，两卡同阶段日志取最大值。不要把所有阶段耗时相加。端到端成本用 `process_s`，整轮占卡用 `card_minutes`。
- 结合首尾基线判断波动，按每个阶段的 `ratio` 检查主指标相对首进程的变化。保留系统页缓存，关注冷、热缓存的区别。单次探测仅用于筛选启动配置，不能替代独立复验或服务验收。常规 Quick 的编译路径不变。

#### 测量 TP2 权重预分片

```bash
python -m tools.startup_probe runs/.quick/shared/trial-XXXX/baseline --devices 0,1 --tp2-shards
```

该选项单独使用，与 `--threads` 互斥。五个进程都使用 AOT，继续隔离编译缓存。首尾对照使用原始权重和 `lazy` 读取。`fill` 在每个 rank 完成原始权重加载后、执行设备布局转换前，将其参数按 vLLM 的 `sharded_state` 格式写到匿名内存文件。父进程封存分片，再用两个独立进程 `reuse-1` 和 `reuse-2` 读取各自的分片。各进程仍从原始模型目录读取配置和分词器。

该探测仅面向当前 BF16 TP2 基线，需要 Linux 的 memfd 文件封印、可访问父进程文件描述符的 `/proc` 和 cgroup v2。启动前要求主机与当前 cgroup 都能容纳两倍原始权重加 12 GiB。请为其他同时运行的任务留出余量。分片放在主机内存中，仅在本次探测内可用。正常完成或捕获异常时自动释放，目录内只保留测量证据。不会写入原始模型目录或改变常规 Quick、正式复验的加载方式。

导出器只处理当前模型的连续 BF16 和 FP32 张量，在小端机器上用 `writev` 将 Safetensors 头和各张量直接写入分片，避免额外创建整块字节副本。原生读取器会复查每个分片的结构、张量名、类型与尺寸。写入不完整、任一卡导出记录与文件数量不符或复用时缺少分片加载器日志都会停止探测。

查看 `fill` 的 `shards.bytes` 和 `shards.parts` 估算内存成本，`shards.export_s` 记录两张卡各自的导出耗时。按首尾对照 `process_s` 的均值估算一次正常启动的耗时。导出额外成本为 `fill` 耗时减去对照均值，每次复用节省为对照均值减去两次复用的均值。只有当节省超过首尾波动时才适合估算回本次数。另用 `load_model_s` 检查加载阶段的变化。

**可选的 NFS4 与本地 NVMe 对照**。复制前先检查目标目录。新目录的父目录应已存在，也可指定已暂存完整模型的目录。未指定采集目录时使用本机模型配置。此步骤不创建文件、不读取权重内容、不占卡。

```bash
python -m tools.storage_probe --preflight /mnt/nvme/qwen-copy
```

检查项包括分片索引、所需字节、实际挂载点、写权限和可用空间。已有副本还检查清单、文件大小和分片是否跨挂载，但完整 SHA256 校验留到实机对照。遇到问题时输出 `issues` 并返回非零状态。`pcie_nvme` 需要从 Linux 设备信息确认所有底层盘都是 PCIe NVMe。若容器隐藏了设备拓扑，请在宿主机核对。目录名或父目录挂载点不能证明实际存储类型。

已有只读副本也可参与测试。源目录必须是 NFS4，目标必须能确认所有底层设备都是 PCIe NVMe。仅允许副本额外包含普通文件 `.checkpoint-receipt.json` 作为暂存回执，不能用它代替分片校验。若需要新副本，手动复制同一版本模型到新目录，展开软链接，记录耗时。保持源目录只读。用当前版本采集的 TP2 实机计划运行下例，替换路径和复制秒数。需要工作区时加 `--workspace`。

```bash
python -m tools.storage_probe runs/d01 /mnt/nvme/qwen-copy --copy-s 80 --copy-occupied no --pairs 3
```

已有副本且复制耗时未知时，用 `--existing-copy` 替换 `--copy-s 80 --copy-occupied no`。此时复制耗时、复制卡分钟和回本次数均为 `null`，仍记录校验和实测成本。

跨节点时可直接使用 Hub 上已登记的负载。下面的命令使用本机身份、模型、设备和当前基线创建独立计划，只继承任务中经摘要校验的负载。第一条命令只预检，第二条命令占卡执行三对启动。

```bash
storage_args=(--task task-opp-prefill-comm-overlap --devices 0,1 /mnt/nvme/qwen-copy)
python -m tools.storage_probe --preflight "${storage_args[@]}"
python -m tools.storage_probe --existing-copy --pairs 3 --page-cache "${storage_args[@]}"
```

先在锁卡前核对配置、索引、分片大小和 SHA256，再用同一份干净代码交替次序跑三对 R0
（默认共六次启动），逐请求比对 token。日志和结果在 `runs/.storage/<编号>-*/`。
校验会预热页缓存，首次仅指校验后第一次启动。可选的 `--page-cache` 在校验前后和六次启动结束后用 `fincore` 估计两地权重页的驻留比例，记录在 `storage.json` 的 `page_cache`。采样在设备锁外，耗时单列为 `sample_s`。缺少工具、计数异常或测量失败时 `fraction` 为 `null`。不要清空整机缓存。
`storage.json` 单列首次差值，后续按两组进程耗时的中位数之差估算摊平复制和校验所需启动次数。
null 表示按该估算无法回本。`storage_check` 记录挂载信息，`stage_stats` 分别统计权重读取、模型加载、进程墙钟和进程卡分钟的样本数、中位数及范围。模型加载包含权重读取。手动复制时若占用双卡，用 `--copy-occupied yes`，未占用传 `no`，省略时复制卡时留空。`cost.json` 单列复制成本和整轮持锁卡分钟，后者包含进程间检查及持锁期间的失败开销。
只有重复对照稳定节省时，才考虑在**新的**采集前设置 `RSI_MODEL_PATH` 指向副本。
模型更新后重新校验，取消环境变量可恢复原路径。不要在一次 A/B 内切换模型目录。
