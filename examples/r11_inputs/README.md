# 用 R11 的真实输入复核 GDN 四行预处理

这条路径只验证 Qwen3.5 BF16、TP2、MTP2 下的预处理和递归注意力。它保存合成请求经过真实模型后产生的张量。输入探针会向捕获的图增加复制操作，因此用独立工作区，禁止将其当成性能对照。无需改动官方安装目录。

## 1. 准备独立探针

在仓库根目录，使用已有 R11、模型及匹配的 CANN 环境。按实际映射替换物理卡号。另备 [#244](https://github.com/ilnnfover/inference-rsi-lab/pull/244) 的同版本 gdn-on 工作区，两份计划使用相同的模型、端口、设备和官方组合。首版不叠加其他插件。

```bash
set -e
pkg=$(mktemp -d)
cp -r examples/r11_inputs "$pkg/src"
python -m pip wheel --no-deps --no-build-isolation "$pkg/src" -w "$pkg"
python -m pip install --no-deps --no-compile -t "$pkg/lib" "$pkg"/*.whl
python -m rsi_lab.lab.r11_serve "$R11" --model "$MODEL" --physical-devices 1,2 \
  --plugin "$pkg/lib" --wheel "$pkg"/*.whl --enable --dry-run --out workspaces/probe
```

## 2. 一次采集，重复对拍

```bash
python lab.py locks
python -m tools.operator_lab r11-gdn capture runs/gdn-inputs --workspace probe --execute
python -m tools.operator_lab r11-gdn replay runs/gdn-inputs --workspace gdn-on --execute > runs/gdn-result.json
```

去掉 --execute 只做预检。预热后发送 8 条合成请求，再单发 1 条只生成 2 token 的请求以覆盖首张小图回退。只在这两次请求期间写出每卡、每种目标图首次有效回放中的一层。24 行和 3 行必须两卡都采到。保留张量步长、行边界、接受数、槽位、引用的初始状态与下游输出。原始数据和完整安装目录留在本机，不上传或从其他人处导入。已有现场不会被覆盖。

回放先核对宿主、模型、卡序和输入摘要，压缩槽位编号并保留别名。先要求原生递归输出匹配真实引擎，再用同一初始状态比较五个预处理输出、递归输出和写回状态。每次重放前恢复状态，计时区间不含恢复。median_us 按原生图 A、候选图、独立原生图 B 排列。两张原生图的差距用来观察捕图噪声。结果属于单层局部计算，不覆盖上游卷积、全模型状态和动态服务指标。不能直接导出分派表。

## 双卡复核结果

**逐值一致，未观察到稳定的单层加速或回退退化。** 官方 R11 2026.11.26.11，双 910B2，TP2、MTP2、FULL。两卡各采到 24 个有效行和 3 个有效行。24 行确认命中 #244，3 行确认调用原生。原生递归输出与引擎记录一致，两条路径的五个预处理输出、递归输出和本层引用槽位的最终状态一致。

每种形状轮换三张图的六种执行顺序，预热 6 轮，再各测 120 次。下表为预处理和递归注意力一起回放的中位耗时，单位为微秒。

| 卡 / 行数 | 原生 A | 开关开启 | 原生 B |
|---|---:|---:|---:|
| 0 / 24 | 84.07 | 83.85 | 83.56 |
| 1 / 24 | 92.02 | 89.21 | 88.83 |
| 0 / 3 | 77.21 | 76.39 | 76.47 |
| 1 / 3 | 81.24 | 82.97 | 81.78 |

24 行两卡都落在两个原生图之间。3 行卡 0 略快，卡 1 比较慢的原生图多 1.19 微秒。首次固定顺序每图测 30 次时两卡均偏慢，轮换顺序后方向不一致。暂不启用。这里只检查捕图后的执行，不计 Python 分派和首次编译。

首次用单请求生成 12 token 时，服务在已输出 4 token 后报 gather 设备异常。未确认原因，该轮未用于上表。2 token 只覆盖首张小图，不能证明更长的单请求已稳定。
