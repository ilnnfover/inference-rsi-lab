# GDN Decode 预处理增量试验（Ascend 910B2 TP2）

## 结论

1. **工具链可用。** 两档真实采集均完成双卡绑定。三个隔离补丁都通过数值对拍并在两卡命中，`compare` 从同一 F 和负载复算出六组发现集结果。
2. **未观察到相对 F 的稳定增量收益。** 热缓存下，D4 三轮的配对降幅中位数均为负。六组结果均在噪声带内，判为 `inconclusive`。
3. **不建议进入 Quick。** D4 无 `win`，未触发留出复核、`audit` 或换种子复测。未执行 Quick、独立复验或晋升。结果仅限进程内算子回放，`acceptance_passed: null`。

## 双卡采集

- Qwen3.5-35B-A3B，BF16，TP2，Ascend 910B2，逻辑卡 `0,1` 对应物理卡 `5,6`。实验仓库 `8c9277efdfde`，引擎 `432430529560`，宿主 vLLM `f18cf803c5f6`，F 源文件 SHA-256 前缀 `b8a6c0d18451`。
- CANN 9.1.0，Torch 2.13.0+cpu，torch-npu 2.13.0rc1，Triton Ascend 3.2.2。D4、D2 均先预览，未命中复用，各启动完整引擎一次，共 **2/3 次**。算子回放不启动模型。
- 两档初始 prompt 均为 1024，输出长度 128，各取连续 32 个 Decode 步，无推测 token。两卡 `raw/gdn-meta-{0,1}.json` 均通过 `inputs.json` 摘要校验。下表的步长单位为元素。

| 负载 | 实际 KV 范围 | op_rows / valid_tokens | packed 形状 / 步长 | a、b 各自形状 / 步长 | inputs.json SHA-256 前缀 |
| --- | --- | --- | --- | --- | --- |
| D4 主测，batch 32 | 1024–1059 | 32 / 32 | [32,4096] / [4096,1] | [32,16] / [16,1] | `5dd4fd358117` |
| D2 对照，batch 8 | 1024–1055 | 8 / 8 | [8,4096] / [4096,1] | [8,16] / [16,1] | `299b264dafb2` |

D4 排除了 1 个预填充步和 4 个混合步，首个纯 Decode 步的 KV 已分布在 1024–1028。D2 仅排除 1 个预填充步。两卡均无未匹配步。

三路输入均为 BF16，Q/K 各 8 头，V 16 头，头维 128。每档每卡 960 个窗口（32 步 × 30 次）均为未融合七算子链。有效 token 来自调度锚点，布局来自同一采集内行数唯一匹配的 FULL 图捕获（`uniform=true`，`unfused`）。三路步长均为 `observed`，逐步回放的 `runtime_mode` 和 `graph_key` 仍为 `unknown`，`envelope_closed=false`。

## 发现集 · 热缓存 `repeats=20`

按观测布局生成随机张量（种子 42），在隔离检出中只新增试验入口。未融合 R 做数值对照，固定融合版 F 做性能基线和 A/A 两臂。F 每行用一个 Triton program，分别对 Q、K 的 `8×128` 块做 FP32 L2 归一化，搬运 `16×128` 的 V，并计算 16 个头的门控。下列试验均从 F 单独出发，保持一次内核启动。

每档用 NPUGraph 预热 3 次后交替测 8 对 AB/BA。表中依次给出 **F → V 每次调用耗时（μs），配对降幅 / A/A 噪声地板 δ**。各臂逐对取两卡较慢值，耗时和降幅分别取中位数。正值表示 V 更快。所有补丁均通过 R 对拍、输入保护、非连续布局及图回放检查。

| 试验与补丁 SHA-256 前缀 | 假设及唯一改动 | D4 | D2 | 观察与决定 |
| --- | --- | --- | --- | --- |
| V1 `24d717be4f83` | 将门控移到独立 program，每 8 行一组，尝试与 Q/K/V 并行 | 13.54 → 13.68，−0.54% / 4.95% | 10.66 → 10.79，+1.63% / 9.87% | D4 仅 2/8 对正向，D2 的 AB/BA 异号。转测 Q/K 归约。 |
| V2 `9052d30d558e` | 合并相邻 Q/K 为 `16×128` 块，做一次逐头归一化再切分，尝试减少指令 | 13.41 → 13.69，−2.29% / 10.37% | 10.28 → 11.09，−7.12% / 16.94% | D4 0/8 对正向，合块未见收益。转测分开调度。 |
| V3 `7e96ec0d6d90` | 每行两个 program，Q 与门控一组、K 与 V 一组，尝试并行两次归约 | 13.22 → 14.03，−6.29% / 13.52% | 10.15 → 10.66，−6.61% / 7.94% | D4 仅 1/8 对正向，增加并行度未缩短耗时。三轮结束。 |

D4 的 AB / BA 降幅依次为 −0.54% / −1.21%、−2.20% / −2.29%、−6.60% / −6.14%。D2 两卡均无超过各自试验 δ 的退化。V1 在 D2 上的配对降幅为正，耗时中位数却高于 F，且 AB 为 +2.56%、BA 为 −1.06%，无法据此判胜。

## V1 单次参照 · `repeats=1`

使用同一 V1 补丁和种子，在独立目录 `cold` 运行 8 对。两档双卡命中、数值通过。此冷态参照包含 Python 调度和同步开销，未强制清空缓存，单独复算。

| 负载 | F → V1（μs） | 配对降幅 | δ | 判定 |
| --- | ---: | ---: | ---: | --- |
| D4 | 50.40 → 49.84 | +0.98% | 32.15% | `inconclusive` |
| D2 | 48.15 → 47.81 | +1.50% | 10.67% | `inconclusive` |

## 一轮实测命令

在已配置节点的仓库根目录执行。两档均按 [GDN 增量试验](README.md#21-gdn-增量试验) 使用 `--gdn-meta --reuse-profile auto --csv`，以 `--preview` 预览后采集。原始采集与补丁仅留本机。示例使用已从隔离副本导出的 V1 补丁及本轮两个采集目录，重跑时应使用新的输出目录。

```bash
ROOT="$PWD/runs/.operator-lab/gdn-trial-8c9277e"
MAIN="$ROOT/D4"
CONTROL="$ROOT/D2"
python3 -m tools.operator_lab build --op gdn_decode_preprocess \
  --profile "$MAIN" --profile "$CONTROL" --devices 0,1 --rounds 8 --repeats 20 \
  --gdn-trial --patch "$ROOT/v1.patch" --out "$ROOT/v1"
python3 -m tools.operator_lab run "$ROOT/v1" --stage discovery --execute
python3 -m tools.operator_lab fit "$ROOT/v1"
python3 -m tools.operator_lab compare "$ROOT/v1"
```
