# 从本机研究到 RSI Ops 交付

实验室保存原型与实测身份，成熟 MOD 的源码、测试、安装说明和发布包由私有仓库 [vllm-hust-rsi-ops](https://github.com/vLLM-HUST/vllm-hust-rsi-ops) 统一维护。

## 复核受测版本

```bash
python lab.py delivery status r11-on --r11 --screen r11-off runs/control runs/trial
python lab.py delivery handoff r11-on --r11 --screen r11-off runs/control runs/trial > handoff.json
```

两条命令都只读。省略 `--screen` 时仅检查配置和匹配的历史组件证据。交接时保留代码、包摘要、启停方式、实际命中与回退、未测项和负结果。见[双卡示例](../examples/r11_gate/README.md)。门控沿用原有判据。其他独立 MOD 的规则见[预筛说明](profiling.md)，交付中保留 Wheel 路径与摘要。

按相同输入和状态验证数值，再比较下游整链及回退耗时。动态服务需要另测吞吐、首字和后续延迟、输出质量。调度差异和低于噪声的结果单列。预筛不会自动启用、发布或晋升。

恢复用 `python lab.py workspace select r11-off`，回到官方配置用 `python lab.py workspace select r11-base`。选择只影响下一次启动，已启动的服务需重新启动和捕图。

## 交给 RSI Ops 维护

1. **研发前**运行 `python lab.py r11 inspect moe` 或 `python lab.py r11 inspect gdn`。官方结果见 `matches`，私有候选见 `rsi_ops`。后者只读[本地版本索引](../registry/rsi-ops.json)。缺失或损坏时会告警并跳过私有匹配，需人工复核。`--refresh` 仅刷新官方数据。已有模块从对应提交开始验证增量，候选原型留在本轮实验目录。
2. **交接时**保留实测 Wheel 和交接记录。交接结果及研究包内的 `handoff.json` 都含 `rsi_ops.repository`。仅当扩展 ID、版本和 Wheel SHA-256 同时匹配时，`references` 才列出具体提交。其 `wheel_matches` 用 `tested` 表示实测包，`release` 表示发布包。空列表表示无精确匹配，不阻止新候选研究。匹配只说明包身份，不授予复用实验、加载或晋升权限。
3. **维护与发布**在 RSI Ops 的 `mods/<模块名>/` 修改交付代码和测试，更新 `mod.json`、报告和版本说明。运行 `bash scripts/check.sh`，按其发布流程单独审核并发布。多入口 A、B 沿用该仓库的检查和组合报告，不能套用本实验室的单内核打包结论。
4. **发布后**在索引的 `releases` 末尾追加标签、完整提交和模块条目。实测哈希取自封存原包，发布哈希取自下载校验通过的 Wheel。保留旧条目。确认独立恢复后，实验室只保留指针、实验脚本和必要原始证据。模型、私有路径和原始响应留在实验机。官方 Engine 登记单独处理。

## 恢复首个候选版本

[首个候选版](https://github.com/vLLM-HUST/vllm-hust-rsi-ops/releases/tag/v0.2.0-rc.1) 的两个插件均为 0.2.0。以固定提交读取当轮实现、负结果和报告，无需 NPU。需要私有仓库读取权限，已有克隆可直接指定其路径。

```bash
set -eu
ops=../vllm-hust-rsi-ops
snapshot=$(mktemp -d)
git -C "$ops" archive c4202002c2312c8913a3f945a82641113ccf3c0c | tar -x -C "$snapshot"
python "$snapshot/scripts/summary.py"
```

脚本从封存汇总复算 4K、16K 和 MMLU-Pro 的组合结果。模块目录内 `evidence/` 为 0.1.1 旧证据。0.2.0 的报告在 `reports/`，原始请求、调度记录和复算脚本留在实验机。

如需复原当时的目录和包，在实验机设置 `RSI_ARCHIVE` 为受信的迁移归档路径，然后执行以下命令。归档保留迁移前的说明与测试，其中测试依赖实验室，过时说明以固定提交中的报告为准。

```bash
archive=${RSI_ARCHIVE:?请指定本机归档文件}
echo "5be2c5db0122af9637e1f44552de098a1add7e570f05bd24872874337601853f  $archive" | sha256sum -c -
restore=$(mktemp -d)
tar -xzf "$archive" -C "$restore"
sha256sum "$restore"/tested/*.whl
```

核对索引的 `tested_sha256` 后按下方隔离安装流程使用原包。发布时更新了包内说明，虽然运行文件一致，整包哈希不同。恢复历史工作区必须使用原包和对应宿主、模型、开关及设备映射。原包缺失时仍可复算报告，不能拿同版本发布包替换历史身份。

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
