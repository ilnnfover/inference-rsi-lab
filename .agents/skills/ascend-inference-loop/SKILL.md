---
name: ascend-inference-loop
description: 面向个人的 Ascend R11 双卡热点采集、单候选增量预筛和本机研究交接。
---

使用仓库根目录的 [README](../../../README.md) 作为命令来源。成果移交 vllm-hust-rsi-ops 维护，交接后保留准确的提交和原包摘要。发布与更新已验证组合各自独立决定。

- 运行 `python lab.py history 关键词` 查找已有实验，再用 `python lab.py r11 inspect 关键词` 核对 rsi_ops 中的私有候选和官方结果。读取命中的摘要。先检查实际调度、已接管的优化和未测条件。历史记录只提供线索。
- 按[示例](../../../examples/r11_gate/README.md)准备关闭和开启工作区。核对包、开关、模型及设备顺序。先做单卡正确性与边界测试，包含非连续布局和回退整链。
- 按[采集指南](../../../docs/profiling.md)复用已有对照。逐卡确认实际内核、输入行数和回退。若输出分歧，先看[定位方法](references/token-mismatch.md)。不能从累计内核时间推断端到端收益。
- 按[交付指南](../../../docs/delivery.md)保存身份摘要、结论、未测项和恢复方法。由使用者决定是否更新已验证组合。旧实验恢复见[归档索引](../../../docs/baselines/README.md)。
