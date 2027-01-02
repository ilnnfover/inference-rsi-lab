# 限时自主优化

适合在一份已验证的 R11 对照窗口上连续试几个方向。每轮一个全新 CodeBuddy 会话。先在独立开发分支和可信环境里试跑。需要能通过 `python lab.py r11 plan` 校验的工作区与原件。不会自动起服务重采对照。

## 先预览，再授权

从仓库根目录运行。将示例中的工作区和窗口换成同一组合的实际路径。非 short 窗口需追加对应的 `--scenario`。

```bash
python lab.py locks
python lab.py optimize runs/control --workspace r11-off
python lab.py optimize runs/control --workspace r11-off --review --review-model glm-5.3-flash
```

第一条 optimize 只读本地对照，按双卡共同形状列出预算内的热点、硬件假设和固定窗口推算。第二条会把候选摘要交给两个模型。DeepSeek 和 GLM 在不同空目录中独立提 3 到 5 项，候选不足时全列。GLM 再看两份方案，从并集中选一项或全部否决。三次调用都禁用工具。默认研发前审查模型为 GLM 5.3 Flash，可用 --review-model 替换。模型 ID 以本机 CodeBuddy 为准。

**如何读结果**　先看 window_scope。fixed_window 的 saved_pct 固定每条流的空隙，exclusive_scenario_pct 假设独占时间可以压缩。键为局部耗时降幅百分比，值为设备窗口降幅百分比。两者都不能当成吞吐、TTFT 或 TPOT 预测。roofline 只支持能识别的 BF16 矩阵乘。inconsistent 为真时放弃对应假设。详见[历史盲测和反例](selection-replay.md)。

```bash
python lab.py optimize runs/control --workspace r11-off --devices 0,1 \
  --duration 8h --session-minutes 45 --out runs/night-01 \
  --model deepseek-v4.1-flash --review-model glm-5.3-flash --execute
```

执行模型默认 DeepSeek V4.1 Flash。显式提供 `--review-model` 才会追加实验后的独立审查，未超过噪声的初测直接留档。两个模型均请求 max 推理强度。使用现有 CodeBuddy 登录和计费。有长时间断线需求时在 tmux 里启动。工作区决定设备，--devices 仅核对顺序。使用与原采集一致的 RSI_WORKSPACES_DIR 和共享 RSI_LOCKS_DIR。

**权限边界**　--execute 授权本机文件操作和 Bash。启动器禁止在 main、master 或游离提交下执行，并在每轮检查设备锁。实际单卡命令仍需执行者用 node.acquire_devices，双卡采集由 screen 自行加锁。文件范围、禁止发布、禁止后台任务等是提示约束，不能替代系统隔离。请在无推送权限、不含无关凭据的专用环境运行。只放可交给模型的脱敏代码和记录。

## 优先复用低成本初测

每次保存进度都会导出同目录的 history.json，与 r11 plan 使用相同格式。原任务继续用 --resume。新任务需要复用旧证据时，指向已有记录即可。

```bash
python lab.py optimize runs/control --workspace r11-off --history runs/night-01/history.json
```

- 只接受同一 profile_id。切换窗口、设备、输出或 MOD 组合后不能套用旧值。恢复时仍用原始输入文件，不能换成刚导出的新结果。
- 先按两卡较小的累计耗时 ×（初测节省 − 同条件波动）÷ 初测原生耗时估算可节省的设备时间，再除以预计卡分钟排序。局部收益未超过波动就停止。已结束的方向跳过。
- 新导入的正收益初测只把排名第一的可负担项交给模型复核或否决。模型看不到本地证据路径。执行阶段由模型核对原件，摘要本身不证明正确性。没有历史时仍按已有开销筛选，先做一个方向的初测。
- fixed_window 中的 synchronization 记录同名 task_time 导出的事件配对。只有相同设备、唯一记录、不同执行流且时序成立的 event_id 才建立依赖。没有编号时退回同流分析。critical_target_us 是已知依赖下一条最长路径上的目标时间，多个并列路径时不能作为实际节省。

## 每轮如何决定下一步

1. 沿用 r11 plan 的双卡共同形状、累计设备时间和预算排序。当前一次任务限定一个窗口和已有热点，不自动切换模型、基线或合入候选。
2. 新方向先做上述双模型审查。同任务刚完成初测或需要重试时，沿用上一轮已审方案。执行模型查历史与重叠，查看 `r11 inspect` 的 `rsi_ops`，在新轮目录实现或复核独立 MOD，留下 evidence.md、代码和实验命令。输出分歧或环境问题应报告 blocked。检查实际分支、状态、回退开销与整链，固定窗口不能替代服务验收。按[交接说明](delivery.md)移交候选，自主任务不推送到发布仓库。
3. 启用实验后审查时，独立会话只接收本轮结论、evidence.md 和本轮目录中的 Python/C++ 等源码，合计最多 64 KB 文件内容。无工具权限。pass 允许记录该轮结果，revise 将意见交还执行模型修改一次，同一方向同一阶段再次要求修改或收到 blocked 时暂停，中间的执行失败不重置次数。审查无法独立证明机器实测结果。不要把原始请求、密钥、张量或完整日志写入证据。
4. 初测 pilot 需要原生耗时、节省和噪声。超过噪声才进入独立复核。其余保留记录并换方向。done 和 failed 不重复执行。连续两次执行失败或缺证停止。没有通过模型审查的结果不会进入已完成记录。
5. 总时间包括模型推理、审查和中断。--card-minutes 可选，按双卡全程占用保守折算，例如 900 会将 8 小时缩短至 7.5 小时。单项规划成本沿用 5 卡分钟，剩余不足时停止。此处不测量真实 NPU 利用率。审查每次最多 10 分钟，受总期限约束。

## 实验结束后怎样成文

上面的 `--execute --review-model glm-5.3-flash` 例子会自动启用独立写作。运行前确认本轮材料可以交给这两个模型。和实验后审查一样，写作会消耗 CodeBuddy 额度。要保留实验审查但关闭独立写作，追加 `--article-minutes 0`。不指定 `--review-model` 时由执行会话直接写 evidence.md。

| 已记录的实验结果 | 收尾时怎样处理 |
|---|---|
| 复核轮 done 且 finding 为 confirmed | 写技术报告，解释改动、收益范围和复算方法 |
| failed 且 finding 为 regression 或 incorrect | 写失败复盘，讨论可能原因和判别实验 |
| 初测、低收益、未分类、审查退回、未审结或 blocked | 保留实验记录，不自动成文 |

独立写作启用后，执行会话先保留可复核的 `evidence.md`，不再赶写长文。出现符合条件的记录后，规划后续实验时最多预留任务总时长的 10%，上限为 `--article-minutes`，默认 10 分钟。收尾按轮次顺序共享这份写作预算，并受原任务截止时间约束。最后一轮可能用尽时间，此时报告排队等待补写。

每篇文章通常需要两次无工具调用。执行模型在独立空目录中读随提示提供的脱敏资料与[七节样稿](experiment-guide.md)，返回 Markdown。审稿模型在另一个空目录中核对原件和讲解。退回时附具体意见改稿一次，再次退回或缺少关键依据则留给人工。两个角色可以使用不同模型，独立会话不保证结论正确。程序不会为成文重新启动设备或改变实验判定。

- `round-NNN/evidence.md` 和本轮 Python/C++ 等源码合计最多 64 KB。复用历史材料时在证据中摘录必要的脱敏对照和原实现，写作会话不会自己寻找其他目录。不得包含密钥、原始请求、机器私有路径。
- `article-draft.md` 保存最近的草稿，最多 32 KB。只有审稿通过且包含原件链接才生成 `article.md`。总报告的推荐链接随之指向成稿，原件入口仍保留。
- `state.json` 的每轮 `article` 记录写作阶段、模型、最近审稿意见或错误。稿件退回不影响 `history.json`、试验状态和发布决策。

### 只补写，不再做实验

```bash
python lab.py optimize runs/night-01 --articles-only --article-minutes 15 \
  --model deepseek-v4.1-flash --review-model glm-5.3-flash
```

第一个路径换成**已保存任务的输出目录**。此命令单独授权一次模型写作与审稿，允许处理早期没有实验后审查、但有合格 finding 的已结束轮次。它不会补做实验后审查。仅使用可信任务，确认材料允许发送给所选模型。命令使用同一任务锁，不读取工作区或设备状态，不延长原任务，也不修改调度历史。不能和 `--execute` 或 `--resume` 混用。

超时后重复此命令即可。已有草稿时从审稿继续，已通过和需人工核对的轮次会跳过。材料或草稿摘要发生变化、同名成稿已存在时先人工核对，不覆盖已有内容。

## 查看与恢复

```bash
cat runs/night-01/REPORT.md
```

state.json 保存原始截止时间、组合、分支、模型、逐轮状态和试验结果。round-NNN 内查看 selection.json、evidence.md、answer.txt 和可选的 review.txt。无需重选基线。Ctrl-C 或 SIGTERM 请求停止，启动器清理会话进程组。意外断电或强杀后先核对进程与设备锁。

在原命令末尾加 `--resume` 恢复，不会延长截止时间。selection_pending 表示研发前审查未完成，veto 表示没有通过的候选，两者都会停止。review_pending 在剩余期限内只重试审查。到期仍未完成的记录标为 unreviewed，任务以 budget 结束，结果不进入后续选题。busy 表示设备占用。blocked 需先检查原因。中断的执行轮保留现场，恢复后用新目录重试。换窗口、模型、分支或预算需新建任务。长任务结束后由人复核独立证据并决定是否交付。

## 如何读一轮实验

打开 REPORT.md，点击推荐方向就能读本轮文章。推荐优先覆盖已收尾的实验、反例和待处理事项，同一方向只取最近一轮。展开逐轮对照可查初测数字和耗时，历史导入的初测不计入本次运行。每轮下方保留选题理由、审查意见和原件链接。

[共享专家门控报告](experiment-guide.md) 先给出收益与启用决定，再用模型位置图、源码对照和实验数据解释 48 行回退退化。文末附归档计时的复算步骤。报告作者和审查者另见[内部十问与结果字段](reporting.md)。
