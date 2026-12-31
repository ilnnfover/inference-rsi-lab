# GDN 四行预处理 · 双卡预筛

**默认关闭。** R11 的 BetterScale 在 17 行以上已用四行分块。这个实验复用历史 C₄.₁ 内核，比较的差异主要是直接读写 2048 个 V 元素和 16 个门值，省去扩展到 4096 和 32 后的掩码。编译器可能消掉这些差异，暂不主张加速。

仅在冻结的 Qwen3.5 模块、48 个向量核、16–64 行、4096 列、BF16 的 x/a/b、同设备和末维连续时尝试。带 token_map 或 Q 头优先布局等情况原样转发。候选不接收卷积和递归缓存。本次复核覆盖一层递归状态，未独立对拍卷积缓存。切换开关必须重启、重新捕图。

## 真实引擎结果

**24 行局部耗时下降，暂不启用。** 两张卡分别累计节省约 36 和 46.5 微秒（按中位数差乘次数估算，不能将两卡相加）。没有证据表明服务吞吐或延迟改善。保留候选以便组合验证。

官方 R11 2026.11.26.11，双 910B2，Qwen3.5-35B-A3B BF16，TP2、MTP2、FULL。两组加载同一个 Wheel，关闭后再开启，分别重启。每组预热一批、采集一批，每批 8 条 512 token 合成请求，生成 12 token。两批请求的输出文本摘要在开关前后一致。见[脱敏证据](evidence.json)。

| 24 行中位耗时（微秒） | 卡 0 关闭 → 开启 | 卡 1 关闭 → 开启 |
|---|---:|---:|
| 预处理 | 4.62 → 4.38（降低 5.2%） | 4.69 → 4.38（降低 6.6%） |
| 预处理开始至递归内核结束 | 65.56 → 62.81 | 65.80 → 63.63 |

- 两组每卡各 150 次 24 行可比事件，开启组全部命中。只统计同流上紧接 CausalConv1d 且后接递归内核的调用。开启组另有 30 次 3 行回退，关闭组没有同形状对照。每卡还有关闭组 180 次、开启组 120 次同名原生事件不能归因。不能把 150/180 当作全部服务的命中率。
- 分批发生变化。表中第二行仅用于描述同一窗口内的观察，不能把下游全部变化归功于候选。各形状重复出现不等于多轮独立试验。
- 单卡真机 16、17、24、64 行实际命中，3、15、65 行回退。24 行另测逆序行映射、头优先布局及二者叠加。五个输出均与原生逐值一致，特殊布局的步长也相同。只核验了给定样本。
- 两组完整启动计划另行叠加门控 MOD，干跑确认插件顺序及开关隔离，未据此认定组合有效。

## 固定输入复核

用[独立探针与回放](https://github.com/ilnnfover/inference-rsi-lab/pull/246)补齐 3 行对照。两张卡各取 24 行和 3 行真实输入，原生递归输出与引擎记录逐值一致，候选的五个预处理输出、递归输出和引用槽位的写回状态也与原生一致。

轮换两张原生图和一张开启图的执行顺序，每图测 120 次。24 行开启后的整链中位耗时落在两个原生对照之间。3 行回退在卡 0 比两个对照都略快，卡 1 比较慢的对照多 1.19 微秒。没有稳定收益，不能排除小幅回退开销。首次探针单请求生成 12 token 时发生 gather 异常，原因未定，已剔除该轮。有效单请求只生成 2 token。

## 复核

从仓库根目录使用已安装好匹配依赖的 Python。R11 指向含 installation.json 的发行目录，MODEL 指向模型。先用本机实际卡号替换示例 1,2，并确认设备可用。为新窗口和工作区使用空目录。

```bash
set -e
pkg=$(mktemp -d)
cp -r examples/r11_gdn "$pkg/src"
python -m pip wheel --no-deps --no-build-isolation "$pkg/src" -w "$pkg"
python -m pip install --no-deps --no-compile -t "$pkg/lib" "$pkg"/*.whl
PYTHONPATH="$pkg/lib:$R11/sdk/mods/betterscale" python examples/r11_gdn/check.py
base=(python -m rsi_lab.lab.r11_serve "$R11" --model "$MODEL" --physical-devices 1,2
      --plugin "$pkg/lib" --wheel "$pkg"/*.whl --dry-run)
"${base[@]}" --out workspaces/gdn-off
"${base[@]}" --enable --out workspaces/gdn-on
python lab.py r11 inspect gdn --workspace gdn-on
python lab.py locks
```

单卡检查时在匹配的 Ascend 环境中指定可用设备，保留该环境的 vLLM 搜索路径。通过后再做双卡对照。用显式工作区临时对照，不会改变日常选择。

```bash
set -e
PYTHONPATH="$pkg/lib:$R11/sdk/mods/betterscale:$PYTHONPATH" python examples/r11_gdn/check.py --device npu
python lab.py r11 screen runs/gdn-off --workspace gdn-off --candidate gdn-on \
  --candidate-run runs/gdn-on --execute --summary
python lab.py delivery handoff gdn-on --r11 --screen gdn-off runs/gdn-off runs/gdn-on
```

恢复时使用原来的工作区重启服务。若需要用同包关闭组，使用 gdn-off 重启。不要将设备局部时间当作用户可见收益。
