# R11 采集与增量预筛

先按[示例](../examples/r11_gate/README.md)准备两份同配置计划。手工核对已验证的 MOD，只有候选的开关可改变。首次使用要明确选择对照，之前的开发版选择不会被继承。

```bash
python lab.py workspace select r11-off
python lab.py locks
python lab.py r11 profile runs/control --execute > control.json
python lab.py r11 screen runs/control --candidate r11-on --candidate-run runs/trial --execute > screen.json
```

去掉 `--execute` 即为只读重放。`--workspace` 可临时指定对照。只有创建新窗口才占用两卡，原有目录如缺文件、身份变化或校验失败，保留现场并停止。确认原因后改用新目录。保留两组工作区、安装包、运行目录和同名的 `-traces` 目录，缓存按启动分开。

每组预热一批，采集一批 8 条合成请求，每条输入 512 token、输出 12 token。逐卡热点按累计耗时排序，有重叠，不能相加当作关键路径。预筛按相同行数比较中位耗时，检查实际内核命中、回退和输出文本摘要。分批变化见 `schedule_changed`，端到端服务收益保留为空。

历史算子实验可单独用 [Operator Lab](operator_lab/README.md)复核。它的 build 需要有对齐记录的算子输入，不能将 R11 的窗口摘要直接当作这类输入。
