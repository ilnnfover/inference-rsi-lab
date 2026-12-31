# GDN 四行预处理 · 待双卡验证

**默认关闭。** R11 的 BetterScale 在 17 行以上已用四行分块。这个实验复用历史 C₄.₁ 内核，比较的差异主要是直接读写 2048 个 V 元素和 16 个门值，省去扩展到 4096 和 32 后的掩码。编译器可能消掉这些差异，暂不主张加速。

仅在冻结的 Qwen3.5 模块、48 个向量核、16–64 行、4096 列、BF16 的 x/a/b、同设备和末维连续时尝试。带 token_map 或 Q 头优先布局等情况原样转发。候选不接收卷积和递归缓存。涉及这些缓存的正确性仍需引擎实测。切换开关必须重启、重新捕图。

## 已验证

- 官方发行版 2026.11.26.11 生成关闭、开启两份启动计划，通过同包对照校验。再把门控 MOD 放入两组的已验证列表，检查启动计划的插件顺序和开关隔离，未据此认定组合已获准启用。CPU 用 Triton 解释器直接比较两个内核，16、17、24、64 行的 Q/K/V/g/beta 在固定样本上逐值相同。3、15、65 行检查原生转发。24 行另测逆序行映射、头优先布局及二者叠加，五个输出及步长均与原生一致。解释器不会验证 NPU 编译和设备数值。
- 用 #236 门控关闭组原始轨迹验证识别规则。每卡 300 次同名原生内核中，仅计同一流上紧接 CausalConv1d 且后接递归内核的调用。24 行各 150 次，原生中位耗时分别 4.70 和 4.41 微秒。3 行各 30 次，另 120 次无法按该路径归因。旧窗口没有加载本候选，不能作双卡开关对照。
- **待测**。真实命中、NPU 输出与状态、回退成本、下游整链和服务收益。若编译后内核没有优势，记录结果后停止。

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
