# 本地研究交付

```bash
python lab.py delivery status r11-on --r11 --screen r11-off runs/control runs/trial
python lab.py delivery handoff r11-on --r11 --screen r11-off runs/control runs/trial > handoff.json
```

两条命令都只读。省略 `--screen` 时仅检查配置和匹配的历史组件证据。交接时保留代码、包摘要、启停方式、实际命中与回退、未测项和负结果。见[双卡示例](../examples/r11_gate/README.md)。门控沿用原有判据。其他独立 MOD 的规则见[预筛说明](profiling.md)，交付中保留 Wheel 路径与摘要。

按相同输入和状态验证数值，再比较下游整链及回退耗时。动态服务需要另测吞吐、首字和后续延迟、输出质量。调度差异和低于噪声的结果单列。预筛不会自动启用、发布或晋升。

恢复用 `python lab.py workspace select r11-off`，回到官方配置用 `python lab.py workspace select r11-base`。选择只影响下一次启动，已启动的服务需重新启动和捕图。
