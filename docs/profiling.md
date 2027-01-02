# R11 采集与增量预筛

先按[示例](../examples/r11_gate/README.md)准备两份同配置计划。手工核对已验证的 MOD，只有候选的开关可改变。首次使用要明确选择对照，之前的开发版选择不会被继承。

```bash
python lab.py workspace select r11-off
python lab.py locks
python lab.py r11 profile runs/control --execute > control.json
python lab.py r11 screen runs/control --candidate r11-on --candidate-run runs/trial --execute > screen.json
```

去掉 `--execute` 即为只读重放。`--workspace` 可临时指定对照。只有创建新窗口才占用两卡，原有目录如缺文件、身份变化或校验失败，保留现场并停止。确认原因后改用新目录。保留两组工作区、安装包、运行目录和同名的 `-traces` 目录，缓存按启动分开。

双卡可使用非连续逻辑编号。轨迹目录里的 rank 0、1 按采集时 `device-mapping.json` 中的 `logical_cards` 顺序对应 CSV 的 `Device_id`。例如逻辑卡为 1、3 时，rank 1 应记录设备 3。映射缺失、重复或与轨迹不符时停止。

每组预热一批，采集一批 8 条合成请求，每条输入 512 token、输出 12 token。逐卡热点按累计耗时排序，有重叠，不能相加当作关键路径。预筛按相同行数比较中位耗时，检查实际内核命中、回退和输出文本摘要。分批变化见 `schedule_changed`，端到端服务收益保留为空。

历史算子实验可单独用 [Operator Lab](operator_lab/README.md)复核。它的 build 需要有对齐记录的算子输入，不能将 R11 的窗口摘要直接当作这类输入。

## 先查已有经验，再安排预算

`python lab.py r11 inspect gate --rows 24` 在现有检索范围内，每份预筛或打包记录最多取一个最近的双卡同算子、同行数测点，按行数差返回前五条。按候选名或算子名匹配，区分 `matched` 与 `fallback`。每卡节省微秒为关闭组减开启组，负值表示变慢。未配对的点只保留原摘要线索。相似度不校验布局、设备或版本。查 `gmm` 时也会查 MoE 相关登记，工具提示中的旧探针需核对当前接口。

```bash
python lab.py r11 plan runs/control --card-minutes 90 --reserve 80 --probe 5
python lab.py r11 plan runs/control --card-minutes 90 --reserve 80 --probe 5 --screen r11-on runs/trial
```

规划始终只读，场景和工作区沿用原采集参数。示例预留 80 卡分钟，每项估计 5 卡分钟，最多安排两项。只取两卡都能定位的形状，用两卡累计时间的较小值排序。同流后继仅供定位。查看 `review` 核对已预筛、回退和缺对照的方向。每次完成实验后自行扣减预算。

有同窗口初测记录时另传 `--history FILE`。记录只供排序，人工填写的来源和结论未经自动核验。下面是虚构的格式示例，替换上轮的 `profile_id`、目标名、来源和实测值。

```json
{
  "profile_id": "上轮输出的窗口摘要",
  "trials": {
    "AddRmsNormBias": {
      "state": "pilot", "cost": 4, "source": "同形状计时表",
      "native_us": 100, "gain_us": 6, "noise_us": 1
    }
  }
}
```

`pilot` 只填已经核对目标形状、分支和输出的单卡记录。优先值等于目标累计微秒乘以（初测节省减同实现波动）除以初测原生耗时，再除以预计卡分钟。余量非正时停止。已完成填 `done`，算错或不应再测填 `failed`，两者只需状态和来源。用 `new` 和 `cost` 可单独调整预计成本。不同场景、设备、组合或原始轨迹不共用记录。不要将某个形状的经验写给另一形状。

## 接入另一个独立 MOD

用 `python -m rsi_lab.lab.r11_serve` 代替门控示例的启动入口。仍只接受 Manifest 0.3、一个通用插件入口和一个 VLLM_HUST_ 开关，无依赖服务、额外配置或扩展。两组必须使用同一个独立 Wheel 和安装目录，区别仅为 --enable。新候选把以下 screen.json 放进 Wheel 的顶层 Python 包，安装内容和包摘要随工作区校验。旧门控按原有 sigmoid 相邻规则回放。

```json
{"mod_id":"org.example.fused","native":["first","second"],"candidate":"fused_kernel","shape":"{n},64","min_rows":1,"max_rows":32}
```

- native 只有一项时比较单内核。多项要求连续、同流、有序且不重叠，计算首个开始至最后结束的时间（含间隙）。不能识别多流融合或推算整机收益。
- shape 匹配首个输入形状字段的完整文本，{n} 只捕获一个正整数。可用 anchor 指定同流紧邻前驱，改读其输出形状。successor 可限定同流紧邻后继。候选位置、行数或形状错误即停止。无法归因的原生末端单列，不能认作回退。
- 有前驱锚点时，可加 `"native_input_shape":"{n},1;{n},2048"` 核对原生链首个算子的完整输入。每处 `{n}` 都必须与锚点行数一致，宽度或行数不符计为无法归因。旧规则可省略。
- screen 加 --summary 查看简报。coverage 的分母仅为可归因的候选和原生事件。新候选的 unmatched_fallback 单列没有有效耗时对照的原生事件，不估算节省时间。fallback 只列有同形状对照的原生执行，不证明是哪个分派条件触发。schedule_changed 只反映观测到的形状计数变化。缺少形状、布局、状态或确定性证据时继续做组件验证。
- 只用来源可信且已审查的 Wheel。读取预筛规则不导入插件，实际启动会在引擎进程执行插件代码。

## 按需选择主力场景

`profile` 和 `screen` 都接受 `--scenario`。按热点选择一个即可，省略时仍是 short。每个窗口各发一批预热和一批采集，每批 8 条合成文本请求。

| 场景 | 输入 token / 条 | 输出 token / 条 | 观察重点 |
|---|---:|---:|---|
| short | 512 | 12 | 沿用已有轻量窗口 |
| decode | 512 | 128 | 连续解码步骤 |
| 4k | 4115 | 12 | 4K 附近预填充 |
| 16k | 16407 | 12 | 长上下文分块与混批 |

```bash
python lab.py r11 profile runs/control-4k --scenario 4k --execute
python lab.py r11 screen runs/control-4k --scenario 4k --candidate r11-on --candidate-run runs/trial-4k --execute --summary
```

不同场景用不同目录。非默认场景保存两批确定性请求的摘要，读取时重建并核验。交接从回执读取场景，不允许跨场景比较。这是单批热点采集，不能代替 60 秒预热、300 秒持续补位的服务验收。
