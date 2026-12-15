# 首轮 Agent 实验

**目标**　比较同一个 Agent 在固定题目上，分别增加历史经验或一项诊断 Skill 后的决策变化。两个 Agent 各 24 次，共 48 次。使用 Python 标准库，无需模型权重和 NPU。先用独立会话做小样本试验，避免在正式测量前把题目发给参测 Agent。

| 条件 | 每套配置的题数 | 给 Agent 的上下文 |
| --- | ---: | --- |
| baseline | 8 | 固定基础规范和当题证据 |
| history | 8 | 基础组加按技术方向选出的脱敏历史摘要 |
| skill | 8 | 基础组加一项排障 Skill 及其边界检查引用 |

## 1. 本地控制端出题

在仓库根目录运行。先用下面的自检验证流程，测试使用模拟答卷，不访问模型。下列模型名和强度是实验声明，按实际设置填写。命令只记录配置，模型和强度仍需在各自客户端选好。

```bash
python -m unittest discover -s tests -p 'test_agent_replay.py'
export LAB_TRIAL="$(mktemp -d)"
echo "$LAB_TRIAL"

RSI_NODE_CONFIG="$LAB_TRIAL/a.json" RSI_NODE_ID=coder_50-auto RSI_AGENT_ID=codex \
RSI_MODEL_PROVIDER=openai RSI_MODEL_NAME=gpt-6.3-astra RSI_AGENT_HARNESS=codex \
RSI_REASONING_EFFORT=max python lab.py replay prepare astra-01 --out "$LAB_TRIAL/a"

RSI_NODE_CONFIG="$LAB_TRIAL/b.json" RSI_NODE_ID=coder_50-86 RSI_AGENT_ID=codebuddy \
RSI_MODEL_PROVIDER=deepseek RSI_MODEL_NAME=deepseek-v4.1-flash RSI_AGENT_HARNESS=codebuddy \
RSI_REASONING_EFFORT=max python lab.py replay prepare flash-01 --out "$LAB_TRIAL/b"
```

在干净终端运行，使用默认 `runs/`。如用自定义目录，出题、评分和画像查询都设置相同的 `RSI_RUNS_DIR`。每批使用新编号和新导出目录。保留输出的清单摘要和临时目录位置，避免重启后丢失题包。控制端的 `runs/.replay/<批次>/plan.json` 含答案、题目、规则、来源、版本、实际注入的 `history_refs` 和回执映射，只留本地。

## 2. 两台答题机独立运行

将 `a/`、`b/` 分别交给两台机器的操作人，各自重命名为 `prompts/`。只需另外复制 [replay_runner.py](../tools/replay_runner.py)。也可在控制端由人逐题转发。不要让参测 Agent 运行出题、收卷、评分命令，或读取完整题包。

每题新建空白会话，只把当前一题的完整文字发给 Agent。使用与日常研发分开的无工具会话，关闭历史记忆、联网、自动项目上下文和目录访问。受测进程不能访问代码仓库、Git 历史、其他题目、评分器或先前答卷。不能满足隔离时只做联调。已有仓库经验或公开题目可能造成污染，记录暴露情况，必要时另留新题。

```bash
python replay_runner.py prompts answers --limit 1
python replay_runner.py prompts answers
```

默认手工模式。复制单题、粘贴返回的单行 JSON。第二条命令跳过已有记录，可以断点续收。每题一次回答、零工具、180 秒，手工用时包含转发。超时、格式错误保留原状态，不能看分数挑答案。两批各有 24 份 JSON 后把 `answers/` 分别带回控制端的 `$LAB_TRIAL/a-answers/` 和 `$LAB_TRIAL/b-answers/`。

已有可信的无状态模型适配器时，可从第一题起统一用 `python replay_runner.py prompts answers --adapter /absolute/path/to/adapter`。适配器是本机可执行文件，从 stdin 读取单题，stdout 只写一行模型 JSON。必须在适配器侧隔离模型、固定参数并禁用工具。临时工作目录本身无法隔离文件系统。脚本不内置任何厂商登录、API 调用或自动付费。两种模式都只保存结构化选择、回执和计时，不保存推理文本。

## 3. 控制端评分和复算

```bash
python lab.py replay score astra-01 --answers "$LAB_TRIAL/a-answers" --summary
python lab.py replay score flash-01 --answers "$LAB_TRIAL/b-answers" --summary
python lab.py replay score astra-01 > "$LAB_TRIAL/astra-report.json"
python lab.py replay score flash-01 > "$LAB_TRIAL/flash-report.json"
python lab.py capabilities --group-by model_harness --replay astra-01 --replay flash-01
```

答卷按随机题号和提示摘要绑定。支持分批导入和同内容重读，拒绝串批、串题和覆盖。清单及答卷摘要用于发现意外变动，操作人和控制端须可信。离线报告在画像的 `offline_replays` 中单列，不能计入实机通过率、候选晋升或 `learn` 的真实复查。

- 先看 `arms` 的总数、已评分数和未知数。三项选择分别是诊断、行动和关键证据，全部正确才记成功。重复失败和错误排除按预先标注的行动选项统计，只反映离线决策倾向。耗时为秒，速率为 0 到 1。未实测的数值正确率、代码通过率、工具量和 token 成本保留为空。
- 再看 `paired.history` 和 `paired.skill` 各自与基础组的共同样本。先看 `pairs`、`missing`、`unknown` 和 `mixed_settings`，再看改善、退化、持平数和 `delta`（处理组减基础组）。进入比较需同题、同批、同模式、同适配器版本、相同执行器报告及完整回执。回执只能证明返回了随内容提供的标记，无法证明行为采纳。缺失回执的答题结果单列，不用它推断 Skill 有效。
- 完整报告可按任务类型、技术方向、阶段和逐题结果检查。部分题取自同一次采集，`source_cluster` 相同即相关，空值表示来源未给出运行编号。8 题最多形成 8 对，出现全对时先检查题目区分度。不要从两套不同 Harness 的差异推断模型胜负。切换模型做归因时保持 Harness、任务、预算和评测版本一致。
- 重点复查“原本正确、加入经验后变错”的案例。由控制端选一处工具或流程改进，提交前做回归测试，再换未参与修改的新任务验证。下一次真实双卡实验按原有 `learn --draft` 和 `--save-review` 流程记录。不得依据历史答案自动排除候选。

## 实机身份与版本

实机开发可在原节点配置上补充 `python lab.py node init --reasoning-effort max --harness-version <版本> --skill-files ascend-inference-loop/references/token-mismatch.md`。可选 `--model-revision`、`--prompt-sha256`、`--tools-sha256`。只声明实际提供的文件，路径相对于 `.agents/skills/`，声明引用会连同所属的 SKILL.md 和基础规范一起计算版本。单独传 `--skill-files` 清空文件声明。变更贡献者时重新确认配置。

声明在身份的 `execution` 下，执行器确实暴露时才设置 `RSI_REPORTED_MODEL`、`RSI_REPORTED_REVISION`、`RSI_REPORTED_EFFORT`，否则留空。回放以收卷端的报告为准。旧身份缺字段视为未知。实机的声明状态为 `declared`，离线每道题分别记录 `received` 或 `unknown`。

首版从历史记录改编 8 道闭卷选择题。出题按来源笔记、采集、根因和路径检查历史与题目的分隔。每次改题还需人工检查近重复和措辞泄漏。离线基础规范仅供闭卷评测，不更改仓库的实机规范。回放不会执行 Agent 生成的代码或重现算子性能。
