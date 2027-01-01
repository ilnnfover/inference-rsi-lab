# 本地研究交付

```bash
python lab.py delivery status r11-on --r11 --screen r11-off runs/control runs/trial
python lab.py delivery handoff r11-on --r11 --screen r11-off runs/control runs/trial > handoff.json
```

两条命令都只读。省略 `--screen` 时仅检查配置和匹配的历史组件证据。交接时保留代码、包摘要、启停方式、实际命中与回退、未测项和负结果。见[双卡示例](../examples/r11_gate/README.md)。门控沿用原有判据。其他独立 MOD 的规则见[预筛说明](profiling.md)，交付中保留 Wheel 路径与摘要。

按相同输入和状态验证数值，再比较下游整链及回退耗时。动态服务需要另测吞吐、首字和后续延迟、输出质量。调度差异和低于噪声的结果单列。预筛不会自动启用、发布或晋升。

恢复用 `python lab.py workspace select r11-off`，回到官方配置用 `python lab.py workspace select r11-base`。选择只影响下一次启动，已启动的服务需重新启动和捕图。

## 保留可恢复的研究包

打包只写入新目录，保留 `promoted=false`。交付包不包含模型、宿主、已验证的父插件或原始轨迹。复原时另行准备它们。多内核融合或其他有状态组件暂用只读交接。

沿用[双卡预筛](profiling.md)的同包关闭、开启工作区和原始目录。门控使用[匹配的组件记录](../examples/r11_gate/evidence.json)。GDN 还要指定 [Operator Lab 的输入目录和回放结果](../examples/r11_inputs/README.md)。下面是两种独立用法。

```bash
python lab.py delivery pack r11-on --screen r11-off runs/control runs/trial \
  --out runs/gate-pack

python lab.py delivery pack gdn-on --screen gdn-off runs/gdn-off runs/gdn-on \
  --replay runs/gdn-inputs runs/gdn-result.json --out runs/gdn-pack
```

工具复核实测分派、同形状对照、文本输出摘要和回退，在临时目录离线重装受测包，干跑开启和关闭，逐一比对实测身份。成功后新目录中只有原 Wheel 和 `handoff.json`。完整配置、原始轨迹和输入张量留在原机。已存在的输出目录会被拒绝。

只使用自己审查过的包。将命令输出的两项摘要单独保留。接收端在相同 R11 环境和本仓库根目录复核，设置 `BUNDLE`、`WHEEL_SHA`、`HANDOFF_SHA`、`R11`、`MODEL`，按实际设备映射替换示例中的卡号。

```bash
set -eu
wheel=("$BUNDLE"/*.whl)
test "${#wheel[@]}" -eq 1
printf '%s  %s\n' "$WHEEL_SHA" "${wheel[0]}" "$HANDOFF_SHA" "$BUNDLE/handoff.json" | sha256sum -c -
dest=$(mktemp -d)
python -m pip --isolated install --no-index --no-deps --no-compile \
  --target "$dest/lib" "${wheel[0]}"
plan=(python -m rsi_lab.lab.r11_serve "$R11" --model "$MODEL" --physical-devices 1,2
      --plugin "$dest/lib" --wheel "${wheel[0]}" --dry-run)
"${plan[@]}" --enable --out "$dest/on"
"${plan[@]}" --out "$dest/off"
RSI_WORKSPACES_DIR="$dest" python lab.py delivery status on
RSI_WORKSPACES_DIR="$dest" python lab.py delivery status off
```

分别核对上面两个 `runtime` 与交付记录的 `screen.candidate.runtime`、`screen.control.runtime`。改变模型、环境或卡序后需重新评估适用性。关闭计划仍加载同一个 Wheel。恢复完全未加载候选的原始环境，需按[原工作区](../README.md)重启并重新捕图。

## 新单内核如何接入

用 `--component` 读取独立的两卡组件记录。原有门控和 GDN 继续使用上面的专用检查。缺少组件记录时仍可只读交接，不能打包。

```bash
python lab.py delivery pack tile-on --screen tile-off runs/off runs/on \
  --component runs/component.json --out runs/tile-pack
```

同一个 Wheel 要有 [单内核预筛规则](profiling.md)。先按预定分派冻结 `expected`，再汇合两卡的逐点实测。文件为一个 JSON 对象。

| 字段 | 内容 |
|---|---|
| `control`、`candidate` | 受测关闭、开启工作区的完整 `runtime`。用 `delivery status` 读取 |
| `kernel`、`producer_sha256` | Wheel 规则里的候选核名，采集脚本的 SHA-256 小写摘要 |
| `expected` | 物理行数字符串到分支名的映射，例如 `{"1":"native","24":"2x2048"}`。必须覆盖命中和回退 |
| `samples`、`service_gain` | 每个计划点两卡各一条记录。组件没有服务结论，后者为 `null` |

每条记录含 `rank`（0 或 1）、`n`（物理行数）、`rep`（每轮重放次数）、`exact`、`actual` 和 `samples`。后两项分别存分支名和 20 轮同序微秒计时数组，键都用 `native`、`control`、`new`。前两臂独立捕获原生图，第三臂记录实际启动参数对应的分支，未启动时记 `native`。采集器必须核对启动、输出与相关状态，再设置 `exact`。实际分支要根据启动记录填写，不能照抄计划。打包能检查数组长度和数值，无法还原实际执行顺序。见[离线格式样例](../tests/test_delivery_bundle.py)。

打包时从逐轮时间重算两张原生图的绝对差中位数，以及原生均值减去新路径耗时的中位数。负值和回退成本都保留，忽略上游分数。`shared_with_screen` 只列两卡在引擎与组件中都有同形状对照的交集。没有共同命中时拒绝。引擎没有走到组件回退点时，交集里的 `fallback` 为空。

工具不执行采集脚本。脚本摘要用于追溯，文件本身无法证明采集者真的做过数值对拍。请使用可信的采集记录，保留独立的预定分派表，并按原工作区的环境重装。
