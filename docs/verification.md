# 如何判定优化值得启用

1. 固定输入和调度，验证输出、状态、布局、未命中回退和下游整链开销。启动、首次编译、稳定重放要分开。
2. 检查两卡实际命中及可比形状。设备、包或输入不一致时拒绝复用。参见[预筛](profiling.md)。
3. 用动态服务单独评估吞吐、首字和后续延迟，记录补位差异、质量与自然波动。证据不足时维持原选择。[交接记录](delivery.md)保留风险。

可以用 `python -m tools.probes.service_review 目录` 只读分析已有的 #224 服务结果，用 `python -m rsi_lab.pipeline.decode_noise 目录` 检查已封存的旧解码日志。两者都不会触发晋升。

以下工具可单独处理旧日志，不启动引擎。缓存审计区分图描述和实际编译产物。MoE 统计要求与历史 BF16 双卡、批量 32 的双投影实验匹配，输出代表实测速率。

```bash
python -m tools.probes.cache_audit 服务日志 --cache-root 缓存目录
python -m tools.probes.fit_moe_rates 回放.csv 工况.json
```

## 只读分析 R11 服务日志

```bash
python -m tools.probes.startup control.log candidate.log
python -m tools.probes.cache_audit control.log candidate.log
```

每份日志应来自一次启动。两个入口均给出初始化总时间 `init_engine_log_s`、捕图时间 `capture_s`、引擎汇总编译时间 `engine_compile_s` 和最大单次 torch.compile 时间 `compile_s`，单位为秒。各字段有重叠，不相加。日志缺项为 null，不从单次计时推导汇总。缓存报告还显示各 rank 已观测到的单次最大值、缓存事件与可选的磁盘清单。缺少加载证据时不能判定命中或未命中。
