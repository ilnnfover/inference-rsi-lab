# Qwen3.5 推理优化实验室

从 `REPORT.md` 的推荐链接阅读单轮实验。示例报告 [Qwen3.5 共享专家门控乘法优化](docs/experiment-guide.md) 附可运行的复算代码。[写作与审查说明](docs/reporting.md)

[限时自主优化](docs/autonomous.md) · `python lab.py optimize runs/control --workspace r11-off` 默认只预览。加 `--history runs/night-01/history.json` 优先复用同窗口初测。加 `--review` 可让 DeepSeek 和 GLM 独立提案，再由 GLM 审查。见[离线盲测](docs/selection-replay.md)。

指定 `--execute --review-model` 后，重要复验与关键失败会在任务结束时独立写作和审稿，默认共用最多 10 分钟。加 `--article-minutes 0` 关闭。已结束任务可[只补写报告](docs/autonomous.md#只补写不再做实验)，不会重新执行实验。

以官方 R11 和本机选定的 MOD 组合作为对照，先定位热点，再验证一个候选。可[接入单算子或同流融合候选](docs/profiling.md)，screen 加 --summary 查看简报。

研发前运行 `python lab.py r11 inspect gdn --refresh`。首次联网只读官方 R11 清单、main 注册表和开放 PR 标题与正文，可设置 GH_TOKEN。后续去掉 --refresh 使用 runs 下的本机缓存。支持 --target 函数名或 --workspace 工作区。default、registered、open_pr 分别表示发行版收录、主线登记、开发中，均不能证明本机命中。单独的 `rsi_ops` 列出本地索引中的外部候选，即使未配置网络也可查询。结果还列出已选组合、历史摘要路径和优化经验。离线缺缓存或刷新失败时按提示人工复核。

1. 查重时可用 `python lab.py r11 inspect gate --rows 24` 查看最近行数的双卡记录和工具提示。按[安装和复现说明](examples/r11_gate/README.md#如何复现)准备冻结发行版、模型、独立插件包和工作区。官方原版为 `r11-base`，同包关闭和开启为 `r11-off`、`r11-on`。
2. 按[采集与预筛](docs/profiling.md)运行下面的命令。只有 `--execute` 会补采缺失的窗口。已有同条件数据会直接复用。
3. 查看[交付与恢复](docs/delivery.md)。需要保存受测 Wheel 时用 `delivery pack`，它只在本机离线重装并核对启动计划。结果保存在本机，默认不启用候选。

```bash
python lab.py workspace select r11-off
python lab.py workspace show
python lab.py locks
python lab.py r11 profile runs/control --execute
python lab.py r11 plan runs/control --card-minutes 90 --reserve 80 --probe 5
python lab.py r11 screen runs/control --candidate r11-on --candidate-run runs/trial --execute > runs/screen.json
python lab.py delivery handoff r11-on --r11 --screen r11-off runs/control runs/trial > runs/handoff.json
python lab.py workspace select r11-off
```

**离线使用**需 Python 3.12。运行 `python -m pip install -e '.[dev]'` 后可直接用 `python -m tools.operator_lab demo --out runs/demo` 体验算子实验，无需 NPU。真实采集要求匹配的 R11 安装、CANN 9.1.0、模型和两张可用卡。

采集和预筛默认用 short。看长输入或更多解码步骤时可选 `--scenario 4k`、`16k` 或 `decode`，见[场景说明](docs/profiling.md#按需选择主力场景)。

[vllm-hust-rsi-ops](https://github.com/vLLM-HUST/vllm-hust-rsi-ops) 是优化成果的统一维护与发布仓库。实验室保留研究工具、教学示例和[历史版本索引](registry/rsi-ops.json)。MoE、GDN 的实现、单测、Wheel 和组合报告均在该私有仓库。见[版本交接与复现](docs/delivery.md)。

## 本机记录

无需注册、同步或常驻服务。默认工作区在 `workspaces/`，实验输出在 `runs/`，设备锁在 `.locks/`。可用 `RSI_WORKSPACES_DIR`、`RSI_RUNS_DIR` 和 `RSI_LOCKS_DIR` 调整。采集命令里的路径由你显式指定。不同副本并行使用同一组设备时应指定相同的锁目录。

`history` 按关键词检索实验根目录及下两级的窗口、预筛、交接、结果、诊断、失败记录与报告。它跳过链接、缓存、原始轨迹和超过 1 MiB 的文件。匹配仅用于找线索。复用前用原目录重放，保留版本、模型和两卡一致性检查。

## 常用资料

- 第二个独立示例为 [GDN 四行预处理](examples/r11_gdn/README.md)，已完成双卡预筛，默认关闭。
- [Operator Lab](docs/operator_lab/README.md)提供算子对拍、分块探索、计时和留出验证。
- [R11 GDN 输入回放](examples/r11_inputs/README.md)在独立诊断进程采集真实输入，核对局部输出和状态写回。
- [历史经验](docs/baselines/lessons.md)记录 12 项优化的适用条件和反例。[归档索引](docs/baselines/README.md)保留旧入口和版本恢复方式。
- [服务验收](docs/quality-gates.md)与[测量方法](docs/verification.md)说明局部收益的使用限制。
- [代码导航](ARCHITECTURE.md)和[参与开发](CONTRIBUTING.md)说明各模块职责与离线测试。

旧的开发版 profile、矩阵、补丁提交和基线晋升命令已移除。复查旧实验请使用归档副本，当前入口不会自动切回开发版。
