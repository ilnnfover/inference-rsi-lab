# 单轮协作协议

从此目录运行命令。一次只验证一个阶段、一个 batch、一个默认关闭的开关。以 runs/<id>/ 中的文件交接，可在不同会话继续。先读 .agents/skills/ascend-inference-loop/SKILL.md 和相关复盘。

## msAgent 负责性能解释

读取 plan.json、profile.json、mcp.json（若有）和 raw/。如果是外部采集，原路径见 profile.json 的 raw。按 rank 报告采集范围、热点、单位和调用数，从时间线核实依赖。需要时调用 msprof-mcp 的 analyze_kernel_details 或 analyze_overlap，保留可复核的位置。单靠算子累计时间不能断言端到端瓶颈。

把结论写进 diagnosis.json。author 记录实际分析者，observation 给出文件、rank、step 与观察，hypothesis 仅写一个可测假设，falsifier 给出否证条件，target 给出相对引擎根的源码路径。证据不足就写明还要采集什么并留空 target。分析角色只读引擎。

## Coding Agent 负责实现与验证

核对 diagnosis.json 和实际调用链。先查是否已有可复用开关。新代码写在 engine/ 或指定的 ASCEND_QWEN_SOURCE，遵守其中的 AGENTS.md。通过 vllm_ascend/ascend_config.py 定义默认关闭的布尔选项。关闭时保留旧分支。覆盖命中、回退和边界条件，先做算子数值测试，失败时停止并保留记录。

填写 change.json 的 flag、change、test，说明改动、守卫和测试命令及结果。新文件用 git add -N 纳入 diff。验证前保留当前 HEAD。执行 python lab.py verify <id>，看 result.json 和日志。回滚时关闭该开关。运行器不会改写引擎工作树。实机证据异常时记录失败原因，另开编号，保留原轮次。

## Skill 负责下轮复用

阅读 lesson.md 和原始证据，区分现象与因果。用 learn 写入已复核的诊断经验，包含触发条件、可验证动作和边界。禁止仅凭回放或一次 A/B 推荐开启优化。按相同阶段和负载重采下一轮，比较先前假设预测与实测结果。
