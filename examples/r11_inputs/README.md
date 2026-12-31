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

去掉 --execute 只做预检。预热后发送 8 条合成请求，再单发 1 条以覆盖小图回退。只在这两次请求期间写出每卡、每种目标图首次有效回放中的一层。24 行必须两卡都命中，3 行若出现也需成对。保留张量步长、行边界、接受数、槽位、引用的初始状态与下游输出。原始数据和完整安装目录留在本机，不上传或从其他人处导入。已有现场不会被覆盖。

回放先核对宿主、模型、卡序和输入摘要，压缩槽位编号并保留别名。先要求原生递归输出匹配真实引擎，再用同一初始状态比较五个预处理输出、递归输出和写回状态。每次重放前恢复状态，计时区间不含恢复。median_us 按原生图 A、候选图、独立原生图 B 排列。两张原生图的差距用来观察捕图噪声。结果属于单层局部计算，不覆盖上游卷积、全模型状态和动态服务指标。不能直接导出分派表。
