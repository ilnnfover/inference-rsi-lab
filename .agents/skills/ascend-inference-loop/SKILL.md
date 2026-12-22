---
name: ascend-inference-loop
description: 用双卡 Ascend Profiling 证据驱动 vllm-ascend 单开关诊断实验与多服务器多 Agent 并行协作（模式 A 分工、模式 B 竞争、模式 C 独立验证）。适用于 Qwen3.5 的 Prefill 或 Decode 瓶颈定位、上游查重、msAgent 诊断、逻辑步对齐、交替测量、跨机复验及经验共享。服务验收另走冻结协议。
---

在 inference-rsi-lab 按 AGENTS.md 协作。开轮前先执行 `python lab.py sync --pull`、`python lab.py board` 与 `python lab.py explore`，检索 `registry/`、`hub/` 与 `references/` 中与阶段、算子或失败类型相符的条目，避免重复踩坑。

已配置证据仓库时，先运行 `python lab.py evidence sync`，从 `explore` 的 `split_batch` 查看交付状态和历史工况。复测时在 review 说明环境、负载或实现差异。完成实机单项验证与所需归因后，运行 `python lab.py evidence export <run>` 和 `python lab.py evidence check <run>` 生成并复核本机预览。目标仓库公开，禁止自动发布。只有用户明确授权公开该记录，才按 README 核对摘要并创建草稿 PR。保留失败结果，不回填服务或 MOD 标签。

已晋升的宿主候选如需交付，在正式复验节点按 README 的「将已晋升的优化交给宿主与 Split-Batch」执行 `host export/check <复验编号>`，复核默认关闭和回退路径。宿主代码与 Split-Batch 证据须分别获得公开授权。新建证据 PR 前用 `evidence accept <实验编号> --venv <独立测试环境>` 在预览快照执行 Split-Batch 检查。用 `--host-pr <编号>` 关联核验过的代码树。可用 `--serving-run <采集目录>` 只读复核已登记算子的服务采集，保留各负载的退化结果。禁止自动发布、合并或据此标记服务验收通过。

用 `python lab.py history <run_id>` 检查当前采集匹配的历史记录。跨副本时可在本机 `node init --history-hub <验证副本的 hub 目录>` 配置可信只读来源。实机单项计时、Quick 和可定位的失败会留下本机摘要。区分算子回放、预筛、独立复验和 L4，核对适用条件。
已有 Astra 选题或编码任务时，用 `python lab.py agent <id> design --prompt <任务文件> --preview` 核对历史，去掉预览参数后按需调用，编码用 `code1` 等独立阶段。通过 `agent <id> report` 核对后续测量与复验。仅在检查过本机工具权限后使用 `--study`。调用记录留在本机，复核脱敏后再保存取舍。
按 AGENTS.md §5 可选地用 `learn <id> --draft` 记录实际采用、修改、忽略或重试的来源。历史失败不能自动排除方向。
每轮最多选一项工具、流程或规则改进，单独提交并补测试或检查。用 `learn <id> --save-review` 保存复核过的决策，
在后续同类任务复查，保持验收标准不变。没有改进时跳过，不为复盘新增模型调用或实测。

1. **隔离、身份与轻量机会认领**：按服务器初始化 `node.local.json`（`lab.py node init --model-provider ... --model-name ... --agent-harness ...` 声明真实模型身份），同机多 Agent 各自使用独立 `--workspace` 与不同的空闲 TP2 逻辑设备组（实验级 `fcntl.flock` 全程锁卡）。Profiling Agent 用 `lab.py opp discover <run>`（或 `profile --discover`）自动将多个去重优化机会**连同原始 Workload**发布至机会池（不共享原始 Profiling 文件）；认领 Agent 执行 `lab.py opp claim <opp_id>` 后，在本机用 `lab.py profile --task <tid> --use-task-workload` 自主完成采集、实现与验证。`opp claim`、`task claim`、`task transfer` **默认跨机原子推送**。每次状态变更后按 `AGENTS.md §2` 立即同步远端。
2. **基线与查重**：先用 `doctor`、`inventory` 核对源码、依赖、已有方法和开关别名。区分源码实现、`patch_only` 已晋升候选、配置开启、实机命中和收益。查 `registry/rejected.json` 与 `hub/notes/` 中的 `dead_end`。优先复用已有路径，修改代码前在干净工作区用 `check` 冻结候选。
3. **采集与诊断**：阅读 `profile.json`、`alignment.json` 和原始证据。用 `diagnose` 调用 msAgent，核实同一逻辑步的两卡计算、未重叠通信和空闲。按原始 prompt 边界和调度区间区分阶段，Decode 核对实际 KV 范围、连续窗口与推测 token，逐长度单独报告。先查前序计算依赖再看通信带宽。
4. **开发、强绑定提交、研发报告与跨机独立验证**：用一个可证伪假设解释长尾，先完成边界与数值测试（`numerical_passed: true`）。默认执行 `python lab.py pipeline screen <id>`。原场景按平均整请求耗时降幅筛选时可加 `--min-e2e-gain 0.03`，服务场景另核验约定窗口。最近一次预筛建议 `verify` 且任务条件满足，直接用 `python lab.py submit <id> --task <task> --from-quick` 交给独立验证者。弱信号先停，开发 ABBA 仅用于指定任务或抽检。提交自动生成可复核的 `REPORT.md` + `report.json`（记录为什么优化、如何实现、`--failed` 失败尝试、完整实验结果与 `report_binding_sha256`）；其他 Agent 可直接读 `lab.py report show <sub_id>` 理解全貌并用 `lab.py verify-submission` 按冻结计划独立复验（默认补丁 10 次、空补丁开关 8 次，[宿主证据匹配](../../../docs/verification.md#先查宿主证据)时不重复测量或计票）（结果与 L4 归因自动刷新回报告）。遇到 token 分歧参考 [输出分歧排查](references/token-mismatch.md)。严禁跨机混比 B0 与 B1。
5. **竞争比较与经验共享**：模式 B 用 `lab.py task compare` 横向对比并优先在同一硬件上复验决胜；通过独立验证后经 `lab.py task promote` 写入 `registry/local.json`。复盘时用 `lab.py learn --share-note` 和 `lab.py note add` 把触发观测、死胡同和失效边界沉淀到共享探索空间，保留失败实验。`verified_faster` 仅限本次进程内诊断，不能代替服务验收。
