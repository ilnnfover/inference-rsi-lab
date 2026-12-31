# R11 共享专家门控乘法 · 研究验证

**默认关闭，保留官方 R11 和 #224 的历史基线。** 这个候选只替换共享专家最后的广播乘法。测试的 24 行输入，两张卡的共享专家局部计算分别快了 12.77% 和 11.45%。目前没有整机收益结论。

## 为什么先不启用

| 验证 | 卡 0 | 卡 1 | 结论 |
|---|---:|---:|---|
| 固定 8 行 | +11.44% | +10.71% | 40 层共享专家局部耗时下降 |
| 固定 24 行 | +12.77% | +11.45% | 两卡各 8 对均更快 |
| 固定 32 行 | +7.20% | +5.28% | 边界内仍有收益 |
| 48 行回退，独立捕图两轮 | −4.13%、−5.24% | −2.04%、−0.17% | 需排查，不能视为零成本 |

**正确性与波动。** 1、8、24、32 行命中，33、48 行与非连续输入回退，逐位一致。重放前更换了 40 层组件的输入。第一轮 A/A 只反复播放同一张原生图，低估了捕图差异。再用两张独立原生图交叉验证，48 行卡 0 的 A/A 最大差分别为 6.96 和 49.18 µs，候选分别慢 43.52 和 54.58 µs。仅凭这些数据不能把全部差距归因于门控。

**把回退乘法单独拿出来。** 单卡分别捕获两张原生图与一张回退图，交错执行 10 组，每组每张图重放 80 次。48 行两次的配对耗时差为 −0.038 和 −0.097 µs。512、1536、3072、4096 行，以及门值或输出不连续的 8 行，差值绝对值均不超过 0.136 µs，均在各自原生图之间的最大波动内。更换输入后结果逐位一致。这里测的是设备重放，未计 Python 调用开销。下一步应看 48 行整段的分配位置和上下游算子。

**历史启停实验（先开后关）。** 启用与关闭重启的捕图分别耗时 315 和 314 秒，单组结果不足以判断编译成本。物理卡 1、2 各自记录 210 次候选执行，24 行 208 次、16 行 2 次。大图 512、1536、3072 行各 42 次走原生。重启关闭后两卡均为 0 次候选执行，24 行出现 210 次原生门控。取 sigmoid 后的广播乘法，24 行候选耗时中位数为 5.02 / 4.52 µs，原生为 9.26 / 9.22 µs。两次请求的文本摘要相同，但合成提示产生了重复文本，且两次分批不同。这只验证了业务重放和恢复，不能推断质量或服务提速。

## 何时生效

- 冻结版 `2026.11.26.11`，Qwen3.5-35B-A3B BF16，BetterScale、TP2、FULL、MTP2、E36/R54。插件独占 `AscendSharedExperts.part2`，校验原函数来源和源码摘要，保持原下投影与 sigmoid。该位置位于 `moe_forward_shared` 内部，不能靠查看外层编译图统计命中。
- 同一 NPU 上连续的 BF16 门值 `[N,1]` 与输出 `[N,2048]`，1–32 行。每行一个 Triton 程序，FP32 相乘后写回 BF16。结果缓冲最多 128 KiB，不持有缓存。行数取实际张量，包括填充，和请求数没有固定换算关系。
- 其他布局、类型或行数走原生乘法。无门控时直接返回下投影。宿主变化或其他插件同时替换该方法时停止启动。关闭后重启并重新捕图。
- [清单](rsi_gate/vllm-hust-extension-v0.3.json)用于发现。R11 的修正入口只接受两个指定的 Manager 扩展。这里保留原配置，用独立安装目录和 `vllm.general_plugins` 显式加载候选，未将它登记为第三个 Manager 扩展。不能仅靠用户目录的 enable 启用。

## 如何复现

从 Lab 根目录执行。先按[官方发行版](https://github.com/vLLM-HUST/vllm-hust-engine/releases/tag/full-answer-b1-20261126-r11)安装，设置 `R11` 为含 installation.json 的目录，`MODEL` 为模型目录。下面采用逻辑卡 0、1 对应物理卡 1、2，换机先用 `npu-smi info -m` 确认。每次使用新的输出目录。

```bash
PY=$(python -c 'import json,sys;print(json.load(open(sys.argv[1]))["python"])' "$R11/installation.json")
pkg=$(mktemp -d)
cp -r examples/r11_gate "$pkg/src"
python -m pip wheel --no-deps --no-build-isolation "$pkg/src" -w "$pkg"
python -m pip install --no-deps --no-compile -t "$pkg/lib" "$pkg"/*.whl
base=(python -m examples.r11_gate.serve "$R11" --model "$MODEL" --physical-devices 1,2)
# 已有验证过的独立 MOD 时，在三份计划中按同一顺序加入，可重复追加
# base+=(--verified /path/verified.whl /path/installed)
mod=(--plugin "$pkg/lib" --wheel "$pkg"/*.whl)
"${base[@]}" --dry-run --out workspaces/r11-base
"${base[@]}" "${mod[@]}" --dry-run --out workspaces/r11-off
"${base[@]}" "${mod[@]}" --enable --dry-run --out workspaces/r11-on
python lab.py profile r11check --phase decode --batch 8 --preview --workspace r11-on
python lab.py delivery status r11-on --r11
python lab.py delivery handoff r11-on --r11
```

双卡组件验证读取 40 层真实权重，每卡一个 TP 分片，输入和路由加数由固定种子生成。分别检查原函数、候选函数、改输入及覆写输出后的图重放。更换输入后对照两条输出，计时采用 8 对交错测量，每次 12 次重放。核对两个 `probe.log` 的 PASS 与 actual_branch。缺少任一卡的内核命中时，不能认定优化有效。

```bash
"$PY" -m examples.r11_gate.component workspaces/r11-off runs/before
"$PY" -m examples.r11_gate.component workspaces/r11-on runs/enabled
"$PY" -m examples.r11_gate.component workspaces/r11-off runs/restored
# 专查 48、40、33 行，交换捕图顺序
"$PY" -m examples.r11_gate.component workspaces/r11-on runs/fallback --fallback
```

### 日常流程

每个工作区保留官方启动计划和 `r11.json`。只将已验证的本机 MOD 放入 `--verified`，由使用者确认资格。支持 Manifest 0.3 中无额外依赖、单一 general plugin 和单一 `VLLM_HUST_*` 启用开关的独立包。每包单独安装。共享专家门控仍是本例唯一具有专用命中判据的候选。

```bash
# 两臂使用同一安装包。先选关闭组，后续默认继承
python lab.py workspace select r11-off
python lab.py r11 profile runs/control --execute > control.json
python lab.py r11 screen runs/control --candidate r11-on --candidate-run runs/trial --execute > screen.json
python lab.py delivery handoff r11-on --r11 --screen r11-off runs/control runs/trial > handoff.json
```

- 默认只读。加 `--execute` 后仅补采不存在的目录。已有目录缺文件、摘要变化或候选未命中会停止。失败现场保留，重试用新目录。原始输出、相邻的 `-traces` 与工作区配置要一并保留。
- 每臂由官方启动器分配双卡，独立缓存，预热后只采一个 8×512、每条输出 12 token 的合成请求窗口。结束后关闭服务，导出两卡的 `op_summary`。按设备累计时间列前十个热点，重叠时间不能相加推算端到端耗时。
- 预筛同时检查输出摘要、两卡命中与回退。只对相同行数比较中位耗时。正的 `saved_us` 表示每次少用的微秒数。`matched` 是候选，`fallback` 是原生回退。分批不同会标记 `schedule_changed`。历史样例须匹配已归档的启动、设备轨迹和输出摘要，不能与新采集拼成一对。
- 用 `delivery status` 替换 `delivery handoff` 可以复核同一对证据。保留默认关闭，手工切换用 `workspace select`。恢复官方原版选 `r11-base`。#224 的完整矩阵和晋升规则继续供开发版使用。

## 自动采集实测（先关后开）

**流程通过，门控继续默认关闭。** [预筛摘要](screen.json)保留了两组的版本与包摘要、插件顺序、逐卡热点、轨迹摘要、命中和回退，已去掉本机路径和进程号。上文历史启停实验用于验证恢复，两轮数据分别比较。

按「日常流程」在两张 Ascend 910B2 上运行官方 R11（BetterScale、MTP2、FULL、E36/R54）。两组安装同一份门控包，只切换 `VLLM_HUST_RSI_GATE`，缓存独立。预筛复用关闭组窗口，只需启动一次开启组。两组共 34 分 18 秒，含启动与导出，约 1.14 卡时。去掉 `--execute` 后在原机重放，Profiling、预筛与交付输出均与首次结果逐字节一致。

| 请求窗口内单次乘法耗时中位数 | Rank 0 关闭 → 开启 | Rank 1 关闭 → 开启 |
|---|---:|---:|
| 24 行命中 | 9.26 → 4.78 µs（降 48.38%） | 9.98 → 4.80 µs（降 51.90%） |
| 512 行回退 | 18.18 → 18.49 µs | 19.83 → 19.80 µs |

- **实际命中**。关闭时每卡候选执行 0 次。开启后每卡 24 行执行 208 次，16 行执行 2 次。关闭组有 210 次 24 行调用，没有 16 行对照。只有 512 行可比较回退开销，每卡每组 42 次。
- **固定输入组件**。上文 12.77% 和 11.45% 衡量整段共享专家计算。本表只统计单个乘法。历史 48 行组件回退风险仍在，本次窗口未出现该形状。
- **动态服务**。两组输出文本摘要一致，但分批不同（`schedule_changed=true`）。合成文本重复，不能据此判定模型质量。保留 `service_gain=null`，不推算服务收益。

## 证据范围

[双卡组件记录](evidence.json)包含源码、Wheel 和安装文件清单摘要，逐卡分支与成对计时。候选来自 #224 共享专家门控乘法，旧环境成绩未计入。未验证五数据集质量、吞吐、TTFT、TPOT、尾延迟和正式服务噪声。申请对外登记前需核对引擎 mod.json、registry 和说明文档。本例不写官方注册表。
