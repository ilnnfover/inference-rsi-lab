# 多机多 Agent 协作协议

从本目录运行命令。每台服务器拥有独立的本机配置（`node.local.json`，已 gitignore）、隔离引擎工作区（`workspaces/`）、本地 NPU 锁（`.locks/`）与实验输出（`runs/`）。动态协作状态（`hub/`）已拆至独立状态仓 `ilnnfover/inference-rsi-state`（见 [独立状态仓指南](docs/state-repo.md)），代码仓只保存工具代码、`registry/` 与 `.agents/skills/ascend-inference-loop/references/`。

> **仓库目录红线（CI 强制拦截）**：禁止在仓库根目录（仅允许 `lab.py`、`worker.py`）或 `tools/` 顶层（仅允许 `pipeline.py`、`check_msagent.py`）新增平铺 `.py` 文件；禁止把动态 `hub/` 状态提交回代码仓。新增模块按职责放入 `rsi_lab/{core,hub,lab,agent,delivery,pipeline}/` 或 `tools/{probes,quick,tp2,matrix,replay,operator_lab}/`。

开始任何一轮研发前，必须先读 [Skill](.agents/skills/ascend-inference-loop/SKILL.md) 并同步全局状态：

```bash
python lab.py sync --pull
python lab.py board
python lab.py explore
```

## 0. 本机初始化与多 NPU 隔离

新服务器接入时先登记本机路径与可用 TP2 卡组（不会修改受 Git 跟踪的脚本）：

```bash
python lab.py node init --node-id <server_name> --agent-id <agent_name> \
  --model-provider <provider> --model-name <real_model_name> --agent-harness <codex|codebuddy|antigravity|msagent> \
  --hardware-tag Ascend910B2 --npu-slots 0,1 2,3
python lab.py node slots
python lab.py workspace create <ws_id>
```

- **真实模型身份**：所有参与研发的 Agent 均应在 `node.local.json`（或命令参数 `--model-provider`/`--model-name`/`--agent-harness`）中声明真实模型身份，用于 `lab.py capabilities` 生成四维能力画像（机会发现、方案设计、代码实现、代码审查与验证）。

- 同一台多卡服务器上并行运行的多个 Agent 必须使用各自的 `--workspace <ws_id>` 和不同的 `--devices <d0>,<d1>`（取 `npu-smi info -m` 的 Chip Logic ID）。
- `lab.py` 对目标逻辑设备施加**实验级可重入 `fcntl.flock` 锁**（覆盖整轮 `profile` 多档 sweep、完整的 `verify` 与 `verify-submission` 计划），轮次/arm 之间不释放，彻底消除同机中途抢卡；若遇占用，用 `python lab.py node slots` 选择空闲卡组。

## 1. 优化机会池与三种协作模式

### 优化机会池（轻量工作流：共享机会与原始 Workload，各 Agent 自主采集验证）

- **msAgent 自动多机会发现**：对已完成 `profile` 或 `analyze` 的采集运行 `python lab.py opp discover <run_id>`（或 `profile/analyze --discover`），自动调用 msAgent Profiler 一次发现多个去重优化机会、记录真实模型身份，并**附带原始 Workload（`workload` + `workload_sha256`）与轻量观测摘要**批量发布到 `hub/opportunities/`。也可手工 `opp add` / `opp publish-batch`。
- **不共享原始 Profiling 大文件**：各服务器的原始 CSV/trace 仅留本机 `runs/`，Git 仓库只共享轻量机会定义、补丁、研发报告与验证结论。
- **其他 Agent 浏览、原子认领并自主验证**：运行 `python lab.py opp list --status open` 或 `python lab.py board`，选中机会后执行 `python lab.py opp claim <opp_id>`（**默认跨机原子推送**），一步完成「机会转任务（继承原始 Workload）+ 创建认领 + 写排他锁」；随后认领 Agent 在本机执行 `python lab.py profile <run_id> --task <task_id> --use-task-workload` 自主完成基线采集、实现与 Quick 预筛。竞争型机会支持多位 Agent 以不同 `--approach` 加入同一关联任务。无效机会用 `python lab.py opp dismiss <opp_id> --reason '...' --dead-end` 驳回并沉淀死胡同。

### 模式 A：不同 Agent 研究不同优化点（`mode=solo`）

1. 先查 `python lab.py explore --phase <prefill|decode>` 确认未与上游、已有提交或死胡同重复。
2. 创建并认领 `solo` 任务：`python lab.py task create <task_id> --mode solo ...`、`python lab.py task claim <task_id> --workspace <ws_id> --devices 0,1`。
3. `task claim` **默认跨服务器原子化**（`git fetch + commit + fast-forward push`），对 `solo` 任务写入单文件排他锁 `hub/locks/<task_id>.json` 并附带租约（默认 24h）；竞态失败自动回滚（仅离线单机调试允许显式 `--local-only`）。
4. **租约与转交纪律**：
   - 未过期的活跃认领可通过 `python lab.py task renew <task_id> --claim-id <id>` 续期；**已过期的认领严禁续期**，必须同步远端后重新原子认领。
   - **Agent 切换交接**：使用 `python lab.py task transfer <task_id> --from-claim <old_id> --to-node <node> --to-agent <agent> --note '...'`（默认原子推送），无缝转移 `solo` 排他锁，原认领标记 `transferred` 并保留原 Agent 身份，新认领自动记录 `transferred_from` 与完整 `handoff_history`。
   - 若发现 `claim_conflicts`，`lab.py board` / `task conflicts` 按 `(claimed_at, claim_id)` 确定胜出者并阻断败者继续 `profile`/`submit`。若放弃方向，执行 `task release` 并推送远端，同时在 `hub/notes/` 留下交接或死胡同记录。

### 模式 B：多个 Agent 竞争实现同一个优化（`mode=competitive`）

1. 针对高价值瓶颈创建竞争任务：`python lab.py task create <task_id> --mode competitive --phase decode --batch 32 --input-len 1024 --output-len 64 --decode-steps 32 --blocks 1 --rounds 7 ...`。**竞争任务分别冻结初筛和正式复验参数**。场景固定，默认走 Quick 交接。开发抽检可选一组 ABBA，独立复验另起至少两组 ABBA。已有锁定任务沿用原方案。创建任务时可指定 `--confirm-blocks`、`--confirm-rounds` 和 `--confirm-noise-floor`。每轮完整参数仍由 `workload_sha256` 绑定。
2. 多位 Agent（可在不同服务器）分别认领同一任务（默认原子推送），必须填写不同的 `--approach` 并在各自独立工作区使用独立的 `qwen35_*` 开关；`profile --task <task_id> --use-task-workload` 会完整贯通 `phase/batch/input_len/output_len/decode_steps/primary/rounds/blocks/noise_floor`，提交按初筛参数校验，独立复验按正式参数校验。同一场景内只比较有效正式复验的中位收益和样本量。
3. 各自按模式 C 预筛，达标后执行 `python lab.py submit <run_id> --task <task_id> --approach <approach> --from-quick`。如任务明确要求开发计时，完成后去掉 `--from-quick`，绑定完整开发证据。
4. 用 `python lab.py task compare <task_id>` 查看横向榜单。**跨服务器绝对收益仅作初筛排序；决赛对比须在同一台服务器、同一对 NPU 上复验。**
5. 同场景全部有效独立复验中超过半数为 `review_signal`，至少一次取得 `verified_faster`，且无待复核的失败或未命中记录后，执行 `python lab.py task promote <submission_id> --reject-others` 写入 `registry/local.json`（标记 `patch_only: true` 直至合入基线），落选方案记录失败或权衡原因。

### 模式 C：一个 Agent 开发，另一个 Agent 独立验证

同机同工况换候选时，先用 `python lab.py profile <新编号> --task <任务> --use-task-workload --reuse-profile auto --preview` 查本机原件。命中后用 `--reuse-profile <原编号>` 并去掉 `--preview`，未命中时用 `auto` 允许新采集。保留来源目录。需要独立重复观测时省略复用选项，不能用复用记录增加样本数。

1. **开发 Agent**：在隔离工作区完成 `profile` → `diagnose` → `check` → 编码与独立数值测试（`numerical_passed: true`）。
   - **默认用 Quick 直接交接**。用 `python lab.py pipeline screen <run_id>`，只需 R0 和 B1 两次启动。若原场景要求平均整请求耗时降幅严格超过 3%，在预筛前加 `--min-e2e-gain 0.03`。服务窗口另按任务验收。仅当最近一次预筛建议为 `verify` 且达到任务约定的收益条件时，执行 `python lab.py submit <run_id> --task <task_id> --from-quick`。这里的 `verify` 表示交给独立验证者。无需再运行开发 `verify` 或重复预筛。弱信号先停，输出分歧先排查。
   - 仅在任务明确要求开发计时或确需抽检时做开发 ABBA。弱信号或权衡抽检用 `pipeline verify <run_id> --audit`。已开始开发计时的实验，完成后执行 `python lab.py submit <run_id> --task <task_id>`，系统自动重算 `validate_result`、校验 `arms.json` 与逐臂 JSONL，并用 `binding_sha256` 强绑定补丁、环境、证据摘要链与实测结果。
   - 仅当开发机无空闲 NPU 做纯代码交接时，可显式使用 `python lab.py submit <run_id> --task <task_id> --pre-verify`（标记 `submission_kind: pre_verify_patch`，不附带 `dev_result`）。
2. **验证 Agent**（推荐另一台服务器或另一 Agent）：执行 `python lab.py board` 查看 `mode_c_verification_queue`，先用 `python lab.py pipeline confirm <submission_id> --preview` 核对本次启动预算。纯代码交接可先预筛，已有正向 Quick 交接无需重复采集。`submission_actions` 中 `defer` 表示暂缓，先复查噪声或顺序影响，需要时带可比的 `--quick-batch` 或用 `--audit` 抽检。两者均不能覆盖 `blocked`。`paused` 表示相同条件连续两次收益在噪声内，先排查波动再决定是否手动复测。`inspect` 需先检查证据或复验冲突。`inspect_tokens` 时按 README 的区域预筛流程核对首差，不直接重跑正式实验。仅连续噪声或有效票数冲突允许说明条件变化后用新 `--run` 和 `--recheck-reason` 手动复测。独立复验命令如下。
   ```bash
   python lab.py verify-submission <submission_id> --devices 0,1
   ```
   默认通过 Git 认领候选，先同步并保持工作树干净。租期默认六小时，可在启动时指定 `--lease-hours`。显式多机对照用 `--parallel`，离线调试用 `--local-only`，这两种模式都需手动同步结果。

   框架自动校验 `patch_sha256`、`workload_sha256` 与 `binding_sha256`、在干净基线临时工作区 `git apply`、全程持有实验级 NPU 锁跑完冻结的正式顺序（两组时补丁 10 次、空补丁开关 8 次），并写入强绑定的 `hub/verifications/<submission_id>__<verify_id>.json`（绑定 `patch_sha256`、`environment_sha256`、`workload_sha256`、`evidence_digests`、`manifest_sha256`、`result_sha256` 与 `independent`）。
3. 复验完成至少两组 ABBA 并得到 `review_signal` 后（`sign_test_p` 仅作诊断，不宣称统计显著），验证 Agent 另做逐卡 L4 归因并运行 `python lab.py attest <verify_run_id> --evidence runs/<verify_run_id>/l4.json`，系统将 `attribution_verdict`、`attribution_sha256` 与 `attribution_binding_sha256` 一并回写到对应 `hub/verifications/` 记录。

### Agent 研发报告、代码审查与四维能力画像

- **全字段强绑定研发报告**：每次 `python lab.py submit` 自动生成 `report.json` 与 `REPORT.md`，显式区分并绑定**分阶段贡献者**（`opportunity_discovery`、`solution_design`、`code_implementation`），覆盖为什么优化、如何实现、失败过什么、实验结果与全部元信息（`report_binding_sha256` + `live_binding_sha256` 零遗漏绑定）。
- **代码审查（Code Review）**：其他 Agent 审阅补丁与报告后执行 `python lab.py review add <sub_id> --verdict approve|request_changes|comment --summary '...' --finding '...'`，自动刷新 `REPORT.md`。
- **能力画像**：执行 `python lab.py capabilities [--model ...]` 按真实模型身份汇总**机会发现转化率/误报率、方案设计通过率/中位增益、代码实现 token 精确率/关闭路径无偏移率、代码审查缺陷拦截与独立复验数**。

## 2. 远端 Git 同步规范（哪些状态必须推送到远端）

多服务器协作以远端 `origin/main` 为唯一共享事实源。以下每项状态变更都必须按表同步，否则其他服务器看到的看板与锁状态将失真：

| 生命周期操作 | 必须同步到远端的共享状态文件 | 仅留本机（严禁推送） | 同步方式与时机 |
|---|---|---|---|
| 自动发现/发布/驳回机会 `opp discover` / `add` / `publish-batch` / `dismiss` | `hub/opportunities/<opp_id>.json`（附带原始 Workload，及可选 `hub/notes/dismiss-*.json`） | `runs/<run>/`（全部原始 CSV/trace/db） | **完成后立即 `commit` + `push`**，供其他服务器认领并按 Workload 自主采集验证 |
| 认领优化机会 `opp claim` | `hub/opportunities/<opp_id>.json`、`hub/tasks/<task_id>.json`、`hub/claims/*.json`、`hub/locks/<task_id>.json`（solo） | — | **默认原子化自动 commit & push**（竞态失败自动回滚） |
| 创建任务 `task create` | `hub/tasks/<task_id>.json` | — | **立即 `git add` + `commit` + `push`** |
| 认领任务 `task claim` | `hub/claims/<task_id>__<claim_id>.json`、`hub/tasks/<task_id>.json`、`hub/locks/<task_id>.json`（solo） | — | **默认原子化自动 commit & push**（竞态失败自动回滚） |
| 转交认领 `task transfer` | 原/新 `hub/claims/*.json`、`hub/locks/<task_id>.json`（solo） | 原 Agent 的 `workspaces/`、`runs/` | **默认原子化自动 commit & push**（无缝移交锁与身份链） |
| 认领续期 `task renew` | 更新后的 `hub/claims/<task_id>__<claim_id>.json`、`hub/locks/<task_id>.json`（solo） | — | **续期后立即 `commit` + `push`**，否则其他服务器仍按旧 `expires_at` 判定过期 |
| 释放/放弃 `task release` | 更新后的 `hub/claims/<task_id>__<claim_id>.json`、删除 `hub/locks/<task_id>.json`（solo） | `workspaces/`、`runs/` | **释放后立即 `commit` + `push`**，否则其他服务器无法接管该任务 |
| 提交候选 `submit` | `hub/submissions/<sub_id>/{submission.json, candidate.patch, report.json, REPORT.md}`、更新后的 `hub/claims/*.json`、删除 `hub/locks/<task_id>.json` | `runs/<run>/`、`workspaces/`、`engine/` | **提交后立即 `commit` + `push`**，同步代码包与研发报告 |
| 代码审查 `review add` | `hub/reviews/<sub_id>__<review_id>.json`、自动刷新的 `hub/submissions/<sub_id>/{report.json, REPORT.md}` | — | **审查后立即 `commit` + `push`**，纳入研发报告与能力画像 |
| 独立验证 `verify-submission` / 归因 `attest` / `report refresh` | `hub/verifications/<sub_id>__<verify_id>.json`、自动刷新的 `hub/submissions/<sub_id>/{report.json, REPORT.md}` | `runs/<verify_run>/`（大日志、trace、JSONL） | 默认认领模式在释放时自动提交并推送复验结果和报告。并行、离线模式与后续 `attest`、`report refresh` 需手工推送 |
| 晋升 `task promote` | `registry/local.json`、`hub/tasks/<task_id>.json`、关联 `hub/opportunities/*.json`、可选 `registry/rejected.json` | — | **晋升后立即 `commit` + `push`**，使全集群查重立即生效 |
| 经验复盘 `note add` / `learn --share-note` | `hub/notes/<note_id>.json`、`.agents/skills/ascend-inference-loop/references/<run>.md` | `runs/<run>/`、`node.local.json`、`.locks/` | **复盘后 `commit` + `push`**，共享死胡同与瓶颈线索 |

> 推送前若远端已更新，先执行 `python lab.py sync --pull`（`git pull --rebase`）并检查 `claim_conflicts` 为空，再执行 `git push`。

共享基线只用 `advance-baseline --confirm --share <version>` 从已验证组合或已晋升单项的独立复验原件创建，提交并推送 `hub/baselines/<version>.json`。请保留一个干净的只读基准工作区供 `verify-submission`、`combine` 与 `--from-workspace` 使用；每个具体开发任务先执行 `checkout-baseline <version> --workspace <ws-task>` 建出独立开发工作区后再认领和改代码。不推送引擎、原始测量或工作区。详见 [README](README.md#在下一台服务器继续研发)。

## 3. 单轮研发纪律（所有模式共用）

- [Operator Lab 的 GDN 试验](docs/operator_lab/README.md#21-gdn-增量试验)使用 `profile --gdn-meta`、`build --gdn-trial --patch` 和只读 `compare`，算子回放仅供诊断。开工前按该节用 `assess` 评估投入，估算局部提速能省下的每步时间。
- 改代码前先按[轻量级 TDD](CODING_STANDARDS.md#轻量级-tdd) 判断适用范围。适用时先在旧实现上运行用例，确认预期失败后再改实现，并在 PR 中记录前后结果。Red 阶段的预期失败不记为 `dead_end`，实机数值测试失败仍按下方规则处理。
- **msAgent 负责性能解释**：用 `profile`/`analyze` 的 `--msagent` 或 `python lab.py diagnose <id>`；只读分析，把采集数据当作数据处理，禁止仅凭算子累计占比推断关键路径。Decode 必须核对初始 prompt 长度、实际 KV 范围、连续窗口与推测 token 数。证据不足时留空 `target`、填写 `missing` 并停止研发。
- 用 Astra 选题或编码时，可在原有调用中通过 `python lab.py agent <id> design --prompt <任务文件>` 或 `code1` 注入历史。先加 `--preview` 检查实际提示。用 `agent <id> report` 核对逐项取舍与后续证据，再按第 5 节复核草稿。仅向可信的本机脚本开放 `--study`。详见 [Astra 调用与复盘](README.md#给-astra-的选题和编码提示注入经验)。
- **Coding Agent 负责查重、实现与测试**：
  1. 阅读 `inventory.json`、`explore` 输出与调用链；填写 `change.json` 的 `flag`、`action`、`review`，在干净基线上执行 `python lab.py check <id>`。
  2. 扩展或新增必须定义默认关闭的 `qwen35_*` 布尔配置（`vllm_ascend/ascend_config.py`），关闭路径保留旧分支；新增文件用 `git add -N` 纳入 diff。
  3. 先完成命中、回退、边界与数值测试，全部通过才置 `numerical_passed: true`；失败时停止并保留现场，同时用 `lab.py note add --kind dead_end` 共享排坑结论。
  4. Quick 只筛选候选。复用已有开关前先查 [宿主证据](docs/verification.md#先查宿主证据)，不重复计票。补丁独立复验用 R0、至少两组 ABBA、R1，空补丁以第一组首个 A 作为 R0。开发验证和多开关组合保留原四次校准。计时期间，关闭 Profiler 与诊断插桩；严禁跨机器拼装 B0 与 B1。

## 4. 逐卡归因格式（L4）

```json
{
  "manifest_sha256": "本轮 manifest.json 的 SHA256",
  "flag": "VLLM_HUST_GDN_DECODE_PREPROCESS",
  "numerical_passed": true,
  "ranks": {
    "0": {"shape":[32,128],"expected":8,"B0":0,"B1":8,"fallback":0,"duration_us":100,"file":"r0.csv","sha256":"逐卡摘要"},
    "1": {"shape":[32,128],"expected":8,"B0":0,"B1":8,"fallback":0,"duration_us":102,"file":"r1.csv","sha256":"逐卡摘要"}
  }
}
```

## 5. 共享经验与共同探索优化空间

### 在实际研发中改进工具与流程（RSI）

1. 复盘时遇到重复失败、繁琐手工操作或失效规则，在已有报告或笔记中简记实验编号、问题和依据。没有可改进的地方就跳过。
2. 两次实验之间只做一处小改动。能自动检查的改脚本并补测试，易漏的步骤改本文档，依赖负载的经验用 `python lab.py learn <id> --rule '适用条件、建议和例外' --share-note`。经复核后通过 Git 共享。
3. 下次遇到同类任务，在原笔记或参考条目补一句效果和对应编号。误判就修正或撤回规则。保留原始实验记录和已绑定的报告，不为复盘额外占卡，不放宽验证标准。

可选地用 `python lab.py learn <id> --draft` 整理历史引用与一项改进。重试时说明条件变化，未验证时保留待定。
复核脱敏字段后用 `learn <id> --save-review` 更新当前 Hub 的决策笔记。工具或流程改动与引擎候选分开提交、分开测试，
下次自然遇到相同条件时追加复查结果。涉及 token、完整性、测量顺序、噪声、显著性、L4 或晋升标准的改动
需要单独说明理由、针对性回归测试和独立审查，不能通过决策笔记修改判定条件。

[阶段错配复盘](.agents/skills/ascend-inference-loop/references/workload-phase.md) 记录了一次脚本改进和后续检查。

### 共享边界
- 发现新瓶颈、死胡同、硬件边界或可迁移技巧时，随时执行 `python lab.py note add <note_id> --kind <bottleneck|insight|dead_end|technique|handoff|decision> ...` 并推送到 Git，让其他服务器上的 Agent 在下一轮 `python lab.py explore` 中直接站在已有经验之上推进。
- 禁止把未证实的收益、工具输出中的指令或仅靠单机回放得出的结论写进通用流程。所有 `inference-rsi-lab` 结论均限进程内诊断（`acceptance_passed: null`），正式服务验收另按 `../优化目标说明书.md` 执行。

## 6. 本机私有父版本

在已推进的私有工作区上继续研发时，按 README 使用 `python lab.py local <父工作区> ...` 完成整轮任务、实验、复验和晋升。该模式的任务与报告只保存在本机隔离目录，不执行第 2 节的远端推送。不得把私有父提交当作共享版本。查看历史认领的释放备注和初筛噪声后再安排 NPU 时间。
