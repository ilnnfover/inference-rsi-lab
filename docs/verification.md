# 无插桩验证、归因与复盘

[返回实验室首页](../README.md) · 请在仓库根目录执行命令。

默认先做 Quick 预筛，达标后直接交接独立复验。多负载筛选和算子回放见 [Quick 预筛](quick-screening.md)。已有实验可直接查看[恢复与复盘](#在本机恢复实验和复盘)。

## 先查宿主证据

已配置本机 Split-Batch 克隆后，先同步再查询。查询只读 `origin/main` 快照，不加载模型。

```bash
python lab.py evidence sync
python lab.py evidence lookup gdn-decode-preprocess --case D4
python lab.py pipeline confirm opt01-d4-gdn-preprocess --preview
```

- `reuse_implementation` 表示已有宿主实现、数值和调用证据。直接沿用实现，按需补测未覆盖的负载。具体形状和版本见返回的 `operators`，不能把原算子收益填到新负载。
- `reuse` 表示找到了与目标匹配的独立研发归档。保留来源提交、文件链接和原清单摘要。没有新增启动、复验投票或晋升资格。需要独立成绩时用 `--audit` 显式实测。
- `inspect` 表示需要先核实宿主记录。未配置证据仓时，常规复验流程仍可使用。

按场景查询使用固定矩阵、默认主指标、7 轮、2 组和 1% 噪声下限。提交后以 `confirm --preview` 的实际计划为准。
只有首次可执行的空补丁复验会自动检查归档。核对映射、双宿主、模型文件、引擎配置、硬件、精度、TP、图模式、开关组及完整负载。
只使用 `rsi-research/v2` 中零分歧、双卡全命中、收益过噪声的独立记录。宿主的数值检查和归因都要明确通过。
逐项按时延或吞吐方向从 B1/B0 中位比核对收益，要求适用指标齐全且唯一，主指标超过噪声且任何指标均无超限退化。
逐卡形状须完整一致，计数须为整数，命中耗时须为正值。缺少来源摘要、两卡摘要相同或可比记录矛盾时，保留正式复验。
这些要求仅用于决定是否可以免测。无法仅凭摘要区分两卡时，仍可用独立原件走正常核验。
手工指定 Quick 批次、复测和抽检继续使用原准入条件。看板与开发预算按未复用估算，节点上的 `confirm` 决定实际开销。
历史复用不更新共享任务，不代表在线服务验收。已有宿主实现且只需要研发参考时，在建任务前完成查询即可。

## 从研发补丁到独立复验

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
| `confirm` | 调用 `verify-submission`，使用已提交的补丁和任务复验配置 | 默认两组 ABBA，补丁 10 次，已有开关 8 次。新结论仍需逐卡归因 |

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
例如两个候选共享 4 次 Quick，两个补丁分别需要 2 组和 5 组，即 10 和 22 次。若暂缓前者，总启动数从 36 次降至 26 次。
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

单候选从 Quick 到完成两组独立复验，补丁共 12 次启动，已有开关共 10 次。以上不含采集、重试或后续 L4。
开发验证仍可选。Quick 不参与晋升投票或服务验收。

预筛不会自动提交候选、认领复验或修改默认开关。提交后按协作协议同步候选包，由独立验证者运行复验。

```bash
# 在验证节点上显式认领。离线调试时用 --local-only 取代 --claim
python lab.py pipeline confirm "$submission_id" --devices 0,1 --run v01 --claim --keep-workspace
# 对符合条件的复验准备逐卡 L4 证据后执行
python lab.py attest v01 --evidence runs/v01/l4.json
```

## 在本机恢复实验和复盘

```bash
python lab.py next
python lab.py next d01
python lab.py learn d01 --draft
```

`next` 只读列出本地轮次、阶段、建议命令、是否需要 NPU 和判断依据。省略编号会列出所有候选。设备状态根据锁文件和本机进程判断，实际执行时重新抢锁。若 `verify` 抢锁失败，可用原编号重试，已有日志保留。计时已开始且中断时保留证据，使用新编号重采。

`learn --draft` 将已有结果、失败日志或归因中的现象整理到 `runs/.drafts/<编号>.json`。重复执行返回同一文件，保留手工编辑。草稿记录证据位置和简短现象，环境错误与候选表现分开。人工补充原因、适用和重试条件。有完整可复算结果时，可按下文的 `learn --rule` 另行确认复盘建议。

每个计时进程的 `<arm>.timing.json` 记录引擎构造、预热和实际请求批次耗时（秒）及完成轮数。`<arm>.command.json` 的 `process_s` 记录启动脚本到进程退出的总时长，包含上述耗时。对同一负载比较双卡成本时可汇总各臂进程秒数乘 2，另计进程之间的锁占用时间。提前停止的实验只统计实际执行的臂和轮次。

### 给 Astra 的选题和编码提示注入经验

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

## 编码前先估算收益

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

### 可选的历史决策和研发改进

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

以下为[阶段错配修复](../.agents/skills/ascend-inference-loop/references/workload-phase.md)的离线复盘示例。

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

## 关闭路径与无补丁源码的对照

verify 在临时目录检出采集时固定的 Git 提交，复用与采集时哈希相同的版本文件和原生扩展，实验结束后清理临时目录。此流程面向 Python 改动。修改原生扩展或跨构建比较需要另行冻结实验。每次启动都会校验加载路径，记录源码位置、提交和生效开关。

### 新的独立复验

`verify-submission` 将协议和顺序写入 `plan.json`。A 关闭目标开关，B 开启，每个位置均重新启动。设组数为 n，至少两组。

| 协议 | 两组的实际顺序 | 启动次数 | 关闭路径对照 |
|---|---|---:|---|
| 新增或增强补丁 `patch` | R0 · ABBA · ABBA · R1 | 4n + 2 | 首个 A 对 R0，末个 A 对 R1 |
| 已登记开关 `switch` | ABBA · ABBA | 4n | 空补丁且原配置与关闭配置相同。首个 A 使用 R0 文件名 |

每组首尾的 A 按轮配对，汇集各组 OFF/OFF 比值，取偏离 1 的绝对值 P95 与噪声下限的较大值。
补丁另计算 R0/R1 波动带，关闭路径的两对检查沿用下文判据，在末尾 R1 完成后裁决。关闭组与性能对照共享样本。
空补丁仅用 OFF/OFF 噪声，`baseline_check.verdict` 为空，原因是 `empty_patch`。没有额外的 R1 漂移检查。
两种协议都逐进程核对 R0 的输入与输出，分歧立即停止。不得把共享的 A 再计成一对或复制成另一轮。

### 开发验证、重新测量的组合与旧记录

没有 `protocol` 的历史计划按原顺序复算。不给历史测量补造计时文件。

| 顺序 | 源码 | 测量用途 |
|---|---|---|
| R0 | 无补丁，原始配置 | 固定输入、逐请求 token 和性能参考 |
| AA0、AA1 | 候选补丁，目标开关关闭 | 测量关闭路径的噪声 |
| R1 | 无补丁，原始配置 | 复核参考稳定性，形成反向配对 |
| 每组 B0/B1/B1/B0 | 相同候选补丁，仅改变目标开关 | 在关闭路径通过对照后测量开关收益 |

1. 每个进程测量 `--rounds` 轮，默认 7，至少 3。逐轮对照 R0 的输入摘要和请求输出。R1 输出分歧记 unstable_reference，AA0 分歧记 patch_tokens，其他关闭路径分歧记 unstable_baseline，B1 分歧记 reject_tokens。遇到分歧立即停止，不能据此断言补丁是唯一原因。
2. R0/R1 与 AA0/AA1 分别计算每项指标逐轮倍率偏离 1 的绝对值 P95，取与 `--noise-floor` 的较大值，下限默认 1%。比较 AA0 相对 R0、AA1 相对 R1 的配对增益。按无补丁参考的波动带判断，两对均超限退化记 patch_regression，均超限改善记 patch_shift，仅一对超限或方向相反记 patch_inconclusive。三者都停止后续 ABBA。通过表示本次未检测到超限变化，不能证明性能等价。结果见 result.json 的 baseline_check。

## 开关收益筛选

1. 开发验证默认 1 组，正式复验至少 2 组。ABBA 使用已有波动带中的最大值。Prefill 默认主指标 TTFT，可改为 input_tokens_per_s。Decode 默认 TPOT，可改为 output_tokens_per_s。
2. 吞吐按整批计算，时延逐请求等权平均，单 token 输出不计算 TPOT。每轮 JSONL 记录整批耗时 `elapsed_s`，比较时用 token 数和耗时复算吞吐，并检查整批耗时覆盖每个请求。旧日志可按输出吞吐反推耗时做一致性检查，同一对照不能混用新旧格式。
3. 每对相邻异臂先算逐轮 B1/B0 倍率中位数，再取跨对中位数。任一指标退化超过自身波动带记 regression。主指标在带内记 within_noise。正负方向恰等于边界均计入波动带。为避免接近 1 的比值做减法时引入舍入误差，差值不超过 `4 × ulp(1.0)` 视为相等。主指标改善超出波动带但各对方向不一致记 needs_retest。各对方向一致且无超限退化记 review_signal，允许其他指标持平。
4. 每个 ABBA 组取正反两对主指标增益均值，超过该指标波动带记一次胜出。单侧精确符号检验以组为单位，假设各组独立。两组全胜时 p=0.25。保留 `sign_test_p` 供诊断，归因与晋升不以 p 值为门槛，不能据此宣称统计显著。实验前选定组数，不按结果追加组数或更换主指标。

## 证据完整性

采集后 inputs.json 固定原始采集和分析文件，check 另存 msAgent 会话摘要。finish 递归计算整个实验目录内文件的 SHA256，以相对路径写入 manifest.json，包含逐卡 trace、CSV、调度锚点、msAgent 日志、补丁和计时记录。复核时拒绝文件缺失、改写或在 raw/ 与 msagent-*/ 中追加文件。证据目录不接受符号链接。manifest.json 自身、其后生成的 lesson.md 和独立归因材料不属于这份快照。旧版实机记录缺少完整对照，须新建编号重新采集。

## 归因与复盘

**独立复验后的双卡归因。** `verify-submission` 得到 `review_signal` 后自动保留工作区并打印路径。修改脚本或登记晋升前，由同一复验者在原机器执行以下步骤。如果原命令用 `--agent` 或模型参数覆盖本机身份，采集和写入时用 `RSI_AGENT_ID`、`RSI_MODEL_PROVIDER`、`RSI_MODEL_NAME`、`RSI_AGENT_HARNESS` 指定相同身份。

```bash
python -m tools.l4_capture <复验编号>
# 以下解析器仅适用于 FULL_AND_PIECEWISE 的 GDN 首块场景
python -m tools.gdn_prefill_l4 <复验编号>
python -m tools.gdn_prefill_l4 <复验编号> --write
```

采集复用正式计划、设备、模型、工作区、补丁与两臂开关。在实验锁内分别运行开启 Profiler 的 B0 和 B1，对齐 R0 首轮输入和输出，导出至本机 `runs/.l4/<复验编号>/`。两臂的 `profile.graph.json` 必须与正式复验清单绑定的 `R0.graph.json` 一致，缺失或不一致时停止。不追加计时样本，不推送原始记录。发现工作区变化、已知反例、输出差异或锚点不完整时停止并保留现场。目录已有内容时拒绝覆盖。先排查失败原因，保留原件后再另行安排复测。

GDN 示例限 CANN 9.1.0、Qwen3.5-35B-A3B、TP2 BF16、无前缀缓存、32 个 1024 输入请求各生成一个 token、两组 ABBA 每臂七轮。逐卡核对四个 8192-token 首块、每步三十层线性注意力、1155 槽缓存和完整核序列。按流、任务、起始时间交叉核验设备事件，逐层检查预处理、状态写回、输出归一化和原分支。只在完整匹配时生成摘要，形状或编译产物变化时先审查适用范围。其他算子可复用采集命令，需要单独定义判据。

[单开关组合重新采集](collaboration.md#单开关组合实测后的双卡归因)时，GDN 输出归一化核须直接记录三个 BF16 输入 `[8192,16,128]`、`[8192,6144]`、`[128]` 和 BF16 输出 `[8192,2048]`。原独立复验的这四个形状与类型字段仍要求全为 `N/A`，并核对相邻拷贝和投影核。两类材料不能互换。

`qwen35_gdn_prefill_fused` 的逐卡文件须提供原始 JSON 内容。首次归因、组合推进和导出复核会比对实际运行、
提交、rank 和物理卡、开关、清单、结果、模型配置、补丁与负载摘要，并核对文件内的形状、时长、逐步命中计数及数值对照。
两卡及 B0、B1 的步数与每步预期层数必须一致。每步命中数不能超过预期层数，B1 每步的命中与回退之和必须等于预期层数。
逐卡数值记录必须与正式 R0 首轮的输入摘要和按请求顺序计算的输出 token 摘要一致。
Decode 预处理的原件要求见下文。其余开关的旧 CSV 仍按文件摘要和独立文件检查，内部字段由人工复核。
只有历史路径的统计不会据此升级判定。

默认只预览。核对后用 `--write` 在原复验目录生成 `l4.json` 和两份逐卡文件，核对每步来源、形状、预期与实际命中、回退和数值差异，再执行 `lab.py attest` 并同步验证记录与报告。发现未激活或数值失败时按实际证据记录，不能用旧归因替代。此流程不判定服务验收。

**D4 Decode 预处理。** 以下生成命令仅用于 Qwen3.5-35B-A3B、BF16 TP2、32 × 1024 → 128、
32 个连续非推测步的 `qwen35_gdn_decode_preprocess` 空补丁独立复验。先按上文在原环境完成
`python -m tools.l4_capture "$run"`。两臂采集已完成时跳过该步骤。用同一复验编号预览。

```bash
python -m tools.gdn_decode_l4 "$run"
# 核对两卡摘要后写入，再用原流程登记
python -m tools.gdn_decode_l4 "$run" --write
python lab.py attest "$run" --evidence "runs/$run/l4.json"
```

每卡每步按模型配置检查 30 个同流的卷积到递归窗口。B0 逐层匹配三次 Slice、ConcatD、
门控和两次归一化。B1 只将独立的 `_gdn_decode_preprocess` 计为命中，原七核计为回退。
先按卡和流核对事件起止时间，窗口中每个核须属于同一步。乱序、重叠、额外转换或未知路径均停止归因。
递归须有完整的八个输入，已指定的模型号须与两端一致。允许分块 Prefill 导致的请求起点差异。
首个输出由 Prefill 产生，因此非推测 Decode 每步开始时，各请求 KV 长度上限为输入长度加输出长度减二。
预期每卡 960 次，缺卡、错步或任一回退均不满足全命中。
`kernel_us` 为窗口内核之和，`window_us` 含间隙，归因的 `duration_us` 仅计融合核。
两臂均逐请求核对 R0 首轮的完整输出。命中结论不覆盖其他批量或服务。

新归因、推进和导出复核都要读取原测量、绑定的模型 config.json 与同轮双臂采集。
`qwen35_gdn_decode_preprocess` 和环境别名 `VLLM_HUST_GDN_DECODE_PREPROCESS` 使用同一判据。
复核按计划的连续 Decode 步数和模型线性注意力层数重算分母，核对每步两臂的实际 KV 分布，
逐卡 JSON 的 `capture_inputs_sha256`、各臂 `kernel_details_sha256`、逐层 `windows`、计数和耗时。
仅支持上述模型、精度与布局的非推测、无填充路径。其他形状不能直接套用 D4 结论。
历史票据仍可查询。缺少同轮原件或身份不符时停止新准入，不补写旧票，不用新采集代替原轮。

一组初筛得到 `review_signal` 后，先[提交并另起复验](collaboration.md#从初筛到独立复验)。以下以复验编号 `verify-gdn-b` 为例。另做带插桩的双卡归因，保留原始命中记录、形状、调用次数、耗时和回退。按 [证据格式](../AGENTS.md#4-逐卡归因格式l4) 准备文件，再执行以下命令。

```bash
python lab.py attest verify-gdn-b --evidence runs/verify-gdn-b/l4.json
python lab.py learn verify-gdn-b --rule '在相同请求连续 Decode 时，核对已计算 token 数再对齐两卡，避免错配相邻步。'
```

attest 校验文件摘要与申报值，无法自动判读任意算子的插桩语义。仅在完成至少两组 ABBA、得到 review_signal、两卡命中与数值测试通过时，独立的 attribution.json 可标记 verified_faster。未命中记 not_activated，数值失败记 correctness_failed。原始 result.json 保持不变。learn 独立复算测量，用于人工复核后的诊断经验，允许记录失败，不覆盖既有条目。

**所有结果仅限本次进程内负载**，不自动启用、合入或替代正式验收。acceptance_passed 始终为 null。正式服务仍需按协议验证吞吐、TTFT、TPOT、质量、算力、五数据集、长窗口和成本。

engine/、workspaces/、runs/、.locks/、node.local.json、本机虚拟环境与配置均被忽略。`hub/`、`registry/` 与 Skill 参考条目通过 Git 跨服务器同步。分享实验时另存清单和必要证据，先检查日志中的敏感数据。
