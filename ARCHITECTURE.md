# 代码导航

| 入口 | 职责 |
|---|---|
| [lab.py](lab.py) | 本机选择、命令入口、算子实验所需的环境检查 |
| [r11.py](rsi_lab/core/r11.py) | 校验官方启动计划、插件清单与安装内容 |
| [r11_run.py](rsi_lab/lab/r11_run.py) | 设备锁、启动、采集、导出与复用 |
| [r11_trace.py](rsi_lab/core/r11_trace.py) | 两卡热点、匹配形状、命中与回退 |
| [delivery](rsi_lab/delivery/r11.py) | 只读复核与研究交接 |
| [Operator Lab](tools/operator_lab) | 算子计划、执行、分块与审计 |
| [分析工具](tools/probes) | 调度、启动、服务窗口分析 |

本机保存 `runs/`、`workspaces/`、`.locks/`、`node.local.json`。历史证据核验仍保留旧格式的读取能力。恢复旧流程见[归档](docs/baselines/README.md)。
