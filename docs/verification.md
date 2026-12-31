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
