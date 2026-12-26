# 采集与解释双卡数据

[返回实验室首页](../README.md) · 请在仓库根目录执行命令。

已有采集可直接从下方的离线分析开始。首次实测先做 [msAgent 依赖检查](#msagent-依赖检查)，再按[新实验](#新实验)选择设备和负载。多场景对照见[采集矩阵](#按场景采集双卡性能)。

以下命令只分析旧采集。输入应为同一次 TP2 采集，目录名包含 rank0、rank1，逐卡各有一份 op_statistic.csv。旧采集不能直接用于实机 verify。

```bash
python lab.py analyze offline01 --raw examples/prefill
cat runs/offline01/ask-msagent.md
```

[msprof.py](../msprof.py) 默认调用本地 msprof-mcp 提取算子统计。若同目录有 kernel_details.csv、trace_view.json、communication_matrix.json，另尝试分析 kernel、重叠和通信，缺项见 mcp.json。可用 MSPROF_PYTHON 指定解释器，默认优先使用 /root/.venvs/msprof-mcp/bin/python。加 `--csv` 跳过 MCP，仍会进行双卡配对。

**调用模型需显式启用。** 本机已准备 .msagent-venv，新环境可按以下步骤安装和配置。示例需预先设置 OPENAI_API_KEY、LLM_BASE_URL 和 LLM_MODEL。仅使用允许处理相关性能数据和源码的服务，凭证不要写入仓库。

```bash
python -m venv .msagent-venv
.msagent-venv/bin/python -m pip install -r requirements-agent.txt
.msagent-venv/bin/msagent config --llm-provider openai --llm-base-url "$LLM_BASE_URL" --llm-model "$LLM_MODEL" -w "$PWD"
python lab.py diagnose offline01
```

[analyst.py](../rsi_lab/agent/analyst.py) 按 MSAGENT_BIN、本地虚拟环境、PATH 的顺序查找 msagent，调用 Profiler 角色，使用手动执行审批，保存 msagent-*/session.log、trace.jsonl 和结构化响应。仅接受正常结束且未截断的结果。已填写的 diagnosis.json 不会被覆盖。也可给 analyze 或 profile 加 `--msagent` 直接衔接。未启用时由分析者按 ask-msagent.md 填写 diagnosis.json，注明实际作者。证据不足时留空 target、填写 missing，停止研发。

## msAgent 非交互分析

`diagnose` 和 `opp discover` 默认把算子摘要、最多 64 对逐步数据、已登记方法和源码文件名附在提示中，请 Profiler 直接返回 JSON。采集文件中的指令不可信。模型看到的文件名不能证明源码路径命中，未核对的时间线或依赖须在 `missing` 里说明。诊断或发布前仍要复查原始证据。

```bash
# 用已有、尚未生成 opportunities.json 的采集试跑，不写共享机会池
python lab.py opp discover <run_id> --max 5 --no-publish
```

如需沿用原任务提示读取文件，可为单次调用设置 `MSAGENT_EVIDENCE_MODE=files`。两种模式均保留手动执行审批，标准输入关闭。需要审批的请求无法在批处理中交互处置。查看对应 `runs/<run_id>/msagent-*/` 下的 `prompt.txt`、`session.log` 和 `trace.jsonl`，取消 `files` 后重试，或在交互会话中人工复查。会话报错、缺少完整最终答复或 JSON 无效时，Lab 不接受结果。即使 CLI 返回 0 也按失败处理。已保存的诊断与机会文件不会被重试覆盖。

## msAgent 依赖检查

在运行 Lab 的同一终端和项目目录设置好 `MSAGENT_BIN`（如需）、`MSAGENT_HOME` 和 PATH。以下检查独立于 `lab.py doctor` 的引擎检查，无需 NPU 和模型密钥。

```bash
python tools/check_msagent.py
# 确认允许启动 MCP、访问文档服务及可能的 npm 下载后执行
.msagent-venv/bin/python tools/check_msagent.py --probe
```

第一条只检查 msAgent CLI、msprof-mcp 与 ascend-doc-mcp 的本地配置和依赖，不启动服务、不联网、不安装软件。`installed` 只表示找到 CLI，`unverified` 表示尚未验证连接。第二条对已启用的标准 stdio 服务执行初始化和工具枚举，检查 `analyze_op_statistic`，并通过 `search_docs` 查询公开算子 `aclnnGroupedMatmul`，命中对应文档才将文档服务标为 `available`。检查失败返回非零退出码。自定义服务标为 `unsupported`，需要按自己的配置验证。此处检查的是 Profiler 的工具，独立运行的 [msprof.py](../msprof.py) 仍可指定其他解释器。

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

## 新实验

按 [环境说明](../../优化环境说明书.md) 选择空闲设备，使用 `npu-smi info -m` 的 Chip Logic ID 设置 ASCEND_RT_VISIBLE_DEVICES。doctor 和 plan.json 中的 logical_to_physical 保存逻辑号与物理设备的映射。从干净的引擎和宿主工作树开始。下例预先选定 Decode 的 TPOT 为主指标，每个长度默认一组 ABBA 初筛，共 8 个计时进程（含四次对照），另有一个采集进程。

```bash
npu-smi info
npu-smi info -m
export ASCEND_RT_VISIBLE_DEVICES=0,1
python lab.py profile d01 --phase decode --batch 32 --kv-lens 1024 --decode-steps 32 --rounds 7 --blocks 1 --primary tpot_s --msagent
```

[配置](../qwen35.json) 固定 BF16、TP2、图模式、种子和调度上限。Prefill 输入 1024、输出 1，采集批次由 `--profile-rounds` 指定，默认 5。Decode 输出 64，`--kv-lens` 指定不同的初始 prompt 长度。每个进程先预热一轮。

固定 Prefill 允许批次间出现空调度步，逐请求核对两卡的输入分块从位置 0 连续覆盖到提示末尾。分块有重叠、缺口或请求数不符时停止分析，保留原始采集和失败记录。成功时在 `prefill_coverage.json` 和 P 系列矩阵摘要的 `coverage` 中查看批次、请求与输入 token 数。指定 `--output-len` 大于 1 时，首批后会进入 Decode，纯 Prefill 只采集一批，计时轮数仍由 `--rounds` 控制。

实验室使用 `FULL_AND_PIECEWISE`，对符合条件的纯 Decode 批次捕获整图，对 Prefill 和混合批次捕获分段图。采集和正式计时均使用引擎默认图档位，不指定 `cudagraph_capture_sizes` 或 `max_cudagraph_capture_size`。设备、软件版本和调度上限会影响最终档位。切换模式或档位后新建编号重新采集和计时，避免与旧基线混用。

启动后查看 `profile.graph.json` 和各计时进程的 `<arm>.graph.json`，其中记录引擎解析出的图模式、档位及上限。同一实验目录内，图配置与已有采集或 R0 不一致时停止。实际回放与填充量仍需核对调度和逐卡执行形状。

**多长度 Decode 实验**默认分别采集 128、1024、4096 三档。下例生成 d02-kv128、d02-kv1024、d02-kv4096 三个独立实验，各自有 plan、原始数据和判定。若只指定一个长度，保留原编号，如上例的 d01。当前最大长度为 8128，需为输出保留 64 个 token。

```bash
python lab.py profile d02 --phase decode --batch 32 --kv-lens 128 1024 4096 --decode-steps 32
```

Decode 在所有档位采集结束后统一释放本机设备锁，再逐档导出、分析、诊断和发现机会。逐档执行 diagnose、check 和 verify。若多个长度验证同一补丁，在改动前先完成各档 check，随后保持相同补丁逐档验证。各档结果分别报告，不混算收益。

**Decode 采集窗口**使用单批持续生成。仅采集进程启用 [StepWorker](../step_worker.py)。先根据原始 prompt 长度、已计算位置和本步调度区间判断每个请求的阶段。区间完整落在 prompt 内属于 Prefill，完整落在 prompt 后属于 Decode，跨界或多阶段同批记 mixed，缺失元数据记 unknown。单独记录推测 token 数。预热结束后只准备采集，等全批都进入 Decode 再同步设备并启动 Profiler，连续采集固定请求集合的 `--decode-steps` 步（默认 32，范围 1 到 63）。遇到其他阶段或请求变化即停止，步数不足或双卡不一致时拒绝分析。

本机 torch_npu 的 TP Worker 为守护进程，仅负责采集。为避免停止采集时的 Python 模块跟踪异常，默认关闭 torch_profiler_with_stack。launch.sh 在 Worker 退出后用独立进程同步调用 `torch_npu.profiler.profiler.analyse`，再读取两份 op_statistic.csv 和 step_trace_time.csv。如果已有完整原始采集、缺少导出表，可在 NPU 环境单独运行以下命令。保留失败记录，重新分析用新编号。

```bash
run="$PWD/runs/d01"
(source /root/.venvs/vllm-ascend-npu.env && python -c 'from torch_npu.profiler.profiler import analyse; import sys; analyse(sys.argv[1])' "$run/raw")
python lab.py analyze d01-recovered --raw "$run/raw"
```

raw/step_map.json 保存逻辑步、每请求实际已计算的 KV 长度和推测 token 数。固定 Decode 窗口逐请求检查相邻步，正常每步 KV 增加 1，使用推测生成时最多再增加该请求上一步的推测 token 数。停滞、回退或跳步会阻止分析。分块调度时不同请求可能先后进入 Decode，因此采集窗口内的实际 KV 范围以 alignment.json 的 kv_range 为准。raw/skipped-*.json 记录窗口前跳过的步。测量进程不启用 Profiler，整批输出吞吐仍包含首 token 阶段，诊断 Decode 优先看 TPOT。

[alignment.py](../alignment.py) 将逐卡 step_trace_time.csv 映射到同一逻辑步，核对阶段、实际 batch、token 数、图配置和请求摘要。图配置不能证明实际回放命中。重复、缺失、上下文冲突和未配对的步见 alignment.json。按上下文分组，选两卡共同的 P50、P95、最慢步，少于 20 步标记 small_sample。profile.json 的算子排名覆盖整次采集，不能单凭排名确定关键路径。

无校时证据时使用两卡 Stage 较大值作代理。外部 step_map.json 可按 `ranks[rank][本地Step]` 提供 logical_step、phase、batch、tokens、graph、request_hash，并用 evidence 注明来源。仅当 clock_aligned 为 true 且各步有同一时基的 start_us、end_us 时计算跨卡时间跨度。只有 CSV 步号时标为 step_id_only，仅供初筛。check 要求目标阶段存在 anchored 配对。

## 复用本机已有的双卡采集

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

## 按场景采集双卡性能

用 [profile_matrix](../tools/matrix/profile_matrix.py) 比较同一引擎在不同批量、上下文和到达方式下的行为。只给前缀时打印全部计划，不创建目录、不占卡。正式运行沿用上文的环境、设备映射和干净基线要求。新建矩阵时使用新前缀，恢复时沿用原前缀。

```bash
python -m tools.matrix.profile_matrix preview
python -m tools.matrix.profile_matrix fixed01 --cases P1 D3 D6 --devices 0,1 --execute
python -m tools.matrix.profile_matrix dynamic01 --cases M1 M2 --devices 0,1 --csv --execute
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
python -m tools.matrix.profile_matrix next01 --cases P1 P2 D1 --reuse-profile --reuse-r0 --devices 0,1 --csv
```

默认每项独立启动采集和无插桩 R0 计时，全部 12 项需要 24 次引擎启动。加 `--reuse-r0` 后，先独立采集各项，再用一个新的干净 R0 进程按原顺序计时，完整矩阵共 13 次启动。每项使用独立的请求编号和预热，切换时检查 KV 是否释放。要求关闭前缀缓存，各项的设备、基线、环境和实际图配置必须一致。跨场景仍可能受缓存和执行顺序影响。此选项仅用于诊断，正式验证保持独立进程。

```bash
python -m tools.matrix.profile_matrix shared01 --reuse-r0 --devices 0,1 --csv --execute
# 中断后先核对原计划，再恢复
python -m tools.matrix.profile_matrix shared01 --resume
python -m tools.matrix.profile_matrix shared01 --resume --execute
python -m tools.matrix.matrix_report shared01
```

- 可选 `--workspace <id>` 选择独立工作区，`--csv` 跳过 MCP。先检查高并发场景的显存与 KV 容量。请求无法进入目标 Decode 窗口时不缩批或减少步数。
- 新矩阵在 `progress/` 保存采集、分析和 R0 的完成记录。恢复时按原计划检查设备、工作区、代码和文件摘要，跳过已完成的采集。导出或分析失败后从保留的原始采集重新分析。共享 R0 在 `baseline/shared/<序号>/` 按场景写数据，完整进程成功后才提交结果。中途失败的计时移到 `interrupted-*/`，整次重测。旧矩阵仍可生成离线报告。
- 在 `runs/.matrix/<前缀>/failures.jsonl` 查看失败场景、操作和初步分类。单实验的 `lab.py next` 区分环境失败、数值分歧和性能结论。分类只用于排查。正式 ABBA 计时中断后仍用新编号重测，禁止拼接。

在 `runs/.matrix/<前缀>/` 查看 `matrix.json` 和逐项摘要（如 `D6.json`）。`scheduled_batches` 和 `scheduled_tokens` 来自两卡对齐后的实际调度，可能与提交量不同。P、D 复用 `lab.py profile`，完整数据在 `runs/<前缀>-<编号>/`，如 `runs/fixed01-D3/`。可按下文单独执行诊断、查重和验证。D 系列矩阵输出 128 个 token，普通 `lab.py profile` 仍默认输出 64 个。

M 系列在矩阵目录下单独归档，使用固定种子的合成输入、不同输出预算并保留 EOS。先采集至多 48 个调度步，按 `phase_counts`、`coverage.mixed_observed` 和 `coverage.target_batch_observed` 核对实际阶段和批量。只有观测到 mixed 步才能据此分析混合调度。再用独立的无插桩 R0 进程按相同请求规格计时，预热不计入结果。两次调度可能不同。

在 M 系列摘要的 `baseline` 查看实际峰值在途请求数、输出吞吐和 TTFT、TPOT、请求总时延的均值及 P95、P99。吞吐按首个提交至最后一个完成的墙钟时间计算，单 token 输出不计入 TPOT。分位数须结合样本数解读。逐请求数据见 `R0.requests.json`。

`output_comparison` 列出采集与 R0 各自生成的 token 总数，以及输出哈希、长度或结束原因有差异的请求编号。存在差异时，不能将采集轨迹直接归因到 R0 的逐请求耗时。M 系列仅用于进程内诊断，不进入单开关晋升或 HTTP 服务验收。各场景分别报告，不汇总为一个加速比。

## 统一基线、跨场景报告和机会发现

先用小矩阵验证流程。以下命令中的 `sweep01` 是同一次采集的前缀。首次执行采集后，后续命令可单独运行，无需重复占卡。

```bash
python -m tools.matrix.profile_matrix sweep01 --cases D3 D7 M1 --devices 0,1 --csv --execute
python -m tools.matrix.matrix_report sweep01
python -m tools.matrix.matrix_discover sweep01
# 确认所选模型服务可处理本机采集摘要、代码索引及历史记录后再执行
python -m tools.matrix.matrix_discover sweep01 --per-case 3 --max 5 --execute
```

**计时口径。** 每个场景都独立启动 profiler 和干净源码的无插桩 R0，跳过预热。配置、设备、引擎提交和实际图档位须一致。P、D 的 R0 在 `runs/.matrix/<前缀>/baseline/<实验编号>/`，独立于原实验的 `check`、`verify`。固定请求默认测 7 轮，按请求等权汇总 TTFT、TPOT、E2E，吞吐用总 token 数除以各批计时窗口之和。多请求固定批次从恢复调度开始计时，排除预先入队时间。仅比对采集与计时共有的输入轮次，差异编号为从 0 开始的 [轮次, 批内序号]。M 系列仍按一轮动态到达计时，差异编号为请求 ID。时延及吞吐均取自 R0。

固定场景在生成摘要和离线报告时都逐轮校验 R0 的 `elapsed_s`。按批量和输入、输出 token 数复算吞吐，并检查每个请求的首 token 时延、总时延和整批耗时依次不减。仅当全部 R0 轮次都没有 `elapsed_s` 时，才从输出吞吐反推耗时。新旧格式混用、吞吐不符或请求时延超出计时窗口时停止生成结果。

**离线报告。** `matrix_report` 在矩阵目录新建 `report-*/REPORT.md` 和 `report.json`。它校验所用证据的清单和摘要，从原始计时记录复算指标。旧采集可以没有 `inventory.json` 或 `prefill_coverage.json`。一旦清单记录了这些文件，缺失或内容变化都会中止报告生成。缺失场景单列，未记录独立基线的旧固定场景仅展示采集信息。Prefill 轨迹输入总量与计划不符时保留计时、标出缺口，并跳过该场景的机会发现。未完成任何场景、证据变化或跨场景基线不一致会停止。

- 对比 P1→P2、P2→P3、D1→D2→D3→D4、D5→D6、D3→D7、D3→M1 和 D4→M2。只比较同一矩阵内实际完成的组合。报告列出右侧与左侧的指标比值，JSON 还包含相同阶段逐卡中位耗时差（右减左，μs）。动态对照涉及多项变量，不能据此宣称加速。
- 逐阶段查看双卡计算、未重叠通信、空闲与 Stage 差，核对 KV 范围、推测 token、各卡累计耗时前五的算子及实际调度量。无校时时步耗时用两卡 Stage 较大值。只有两卡每步都检出 40 次形状一致的目标 BF16 投影时才计算投影填充占比，证据不足时 `projection` 为空。此处不推断实际图回放命中。
- 报告保留均值、P95、P99 和样本数。少量请求的分位数只供排查，跨批量、跨输入长度的比值不代表候选开关的 A/B 收益。

**本地机会发现。** `matrix_discover` 默认预览可分析的场景、缺口和最大调用次数，不写文件、不调用模型。加 `--execute` 会生成独立报告，先让 msAgent 逐场景检查证据，再归并根因和排序。完整矩阵最多调用 13 次，全部缺证据时跳过归并。沿用手动执行审批。分析期间请保持引擎工作区干净，并停留在采集时的提交。工具在逐场景调用前后和保存最终排序前复核工作区，并检查候选源码路径是否属于采集提交。每次最多申请 1–5 条单场景候选，`--max` 控制最终优先展示的条数。

在新报告目录的 `opportunities.json` 查看优先候选、排序理由、对应工况、源码、正确性风险、否证条件和关联 Hub 记录。`deferred` 保留其余根因，`missing` 记录证据缺口。按源码、方法和假设合并相同项，模型归并必须完整覆盖候选且不得重复或虚构引用。关联 Hub 项仅按路径和方法提示复查。中断或返回无效时检查 `failures.jsonl` 和会话子目录，重试会另建目录。不会改写原实验、发布共享机会或触发验收。复核后按[查重步骤](../README.md#3-先查重再实施)准备单项验证。
