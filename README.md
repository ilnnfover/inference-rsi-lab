# Qwen3.5 推理优化实验室

以官方 R11 和本机选定的 MOD 组合作为对照，先定位热点，再验证一个候选。当前示例验证共享专家门控乘法。

1. 按[安装和复现说明](examples/r11_gate/README.md#如何复现)准备冻结发行版、模型、独立插件包和工作区。官方原版为 `r11-base`，同包关闭和开启为 `r11-off`、`r11-on`。
2. 按[采集与预筛](docs/profiling.md)运行下面的命令。只有 `--execute` 会补采缺失的窗口。已有同条件数据会直接复用。
3. 查看[交付与恢复](docs/delivery.md)。结果保存在本机，默认不启用候选。

```bash
python lab.py workspace select r11-off
python lab.py workspace show
python lab.py r11 profile runs/control --execute
python lab.py r11 screen runs/control --candidate r11-on --candidate-run runs/trial --execute
python lab.py delivery handoff r11-on --r11 --screen r11-off runs/control runs/trial
```

**离线使用**需 Python 3.12。运行 `python -m pip install -e '.[dev]'` 后可直接用 `python -m tools.operator_lab demo --out runs/demo` 体验算子实验，无需 NPU。真实采集要求匹配的 R11 安装、CANN 9.1.0、模型和两张可用卡。

## 常用资料

- [Operator Lab](docs/operator_lab/README.md)提供算子对拍、分块探索、计时和留出验证。
- [历史经验](docs/baselines/lessons.md)记录 12 项优化的适用条件和反例。[归档索引](docs/baselines/README.md)保留旧入口和版本恢复方式。
- [代码导航](ARCHITECTURE.md)和[参与开发](CONTRIBUTING.md)说明各模块职责与离线测试。

旧的开发版 profile、矩阵、补丁提交和基线晋升命令已移除。复查旧实验请使用归档副本，当前入口不会自动切回开发版。
