# 历史研发基线索引

**先读[12 项优化经验](lessons.md)。** [#224](https://github.com/ilnnfover/inference-rsi-lab/issues/224) 记录的是旧宿主上的本机试用。当前官方 R11 的用法见 [MOD 示例](../../examples/r11_gate/README.md)。两条路径的开关、性能和质量结论不能直接互用。

## 找到正确版本

| 版本 / 包内目录 | 引擎提交前缀 | 开关摘要前缀 | 相对上一版 |
|---|---|---|---|
| C₀ / c0 | `6cae2f6bc1` | `85efc1d9d7` | 关闭研究开关 |
| C₁ / c1 | `a89e0cebd7` | `414e6decc8` | [解码预处理](https://github.com/ilnnfover/inference-rsi-lab/blob/d3d0cfaf87bb38cfe062d5fda19179dd9bff6e8d/docs/baselines/C0-to-C1-gdn-decode-preprocess.md) |
| C₂ / c2 | `99ee61373b` | `94e6249e83` | [卷积权重预打包](https://github.com/ilnnfover/inference-rsi-lab/blob/d3d0cfaf87bb38cfe062d5fda19179dd9bff6e8d/docs/baselines/C1-to-C2-gdn-conv-pack.md) |
| C₃ / c3 | `9b994768e6` | `e341469189` | 混批预填充融合 |
| C₃.₁ / c31 | `4426ed4969` | `e341469189` | 放宽混批分派 |
| C₄ / c4 | `f5fb613b8e` | `8869dcfed3` | 统一预处理 |
| C₄.₁ / c41 | `3f1fb546e8` | `8869dcfed3` | 16–64、2048–8192 行采用四行分块 |
| C₅ / c5 | `16fb30576c` | `2adb1bcc26` | 统一投影解包与共享专家门控 |
| C₅.₁ / c51 | `0dae0022b4` | `2adb1bcc26` | 直接读取门控输入，省去两份复制 |

前三版源码树相同，后面有三对版本开关相同。恢复必须同时核对提交、源码树、开关和版本目录内的注册表。C₅.₁ 回退到 C₅ 需要换回代码。

## 在独立目录复核

**清理前的 Lab** 可从 [#237 合并提交](https://github.com/ilnnfover/inference-rsi-lab/tree/d3d0cfaf87bb38cfe062d5fda19179dd9bff6e8d) 或本地 `lab.bundle` 内的 `legacy-c5.1` 标签取回。这个标签只保存 Lab。八份晋级报告、引擎快照和补丁在实验机的独立归档 `issue238/archive/`，未上传模型或本机配置。

在匹配的 aarch64、Python 3.12.13、CANN 9.1.0 环境中，激活既有依赖，从归档根目录执行。使用空目录，无需原工作区或远端。

```bash
set -e
sha256sum -c --quiet SHA256SUMS
dst=$(mktemp -d)
git clone -q --branch legacy-c5.1 lab.bundle "$dst/pre-cleanup"
mkdir "$dst/bundle"
tar -xzf history-through-c51.tar.gz -C "$dst/bundle"
cd "$dst/bundle"
python -B restore.py "$dst/out"
git -C "$dst/out/lab" apply "$dst/bundle/c4/probe.patch"
python -B check.py "$dst/out" c0 c1 c2 c3 c31 c4 c41 c5 c51 c5
python -B "$dst/out/lab/lab.py" --help
```

最后一次检查重新加载 C₅，以验证父版可用。要节省时间，可给 `restore.py` 与 `check.py` 同时指定所需目录名。每个版本均使用独立引擎目录，勿将恢复分支推送到上游。

- `history-through-c51.tar.gz` 的 SHA-256 为 `05bf938068c333208dee805ad58e7db7c470c2967d1ac4385ddbafd030710ad6`。包内 `versions.json` 给出完整摘要，`recovery-runtime.json` 记录环境。宿主为 `f18cf803c5`，恢复用插件为 `3a49838474`，恢复用 Lab 为 `946670301c` 加补丁。旧记录未锁定全部历史插件和 Lab 提交。
- `baselines/` 保存八份报告，`patches/` 保存相邻版本有变化的源码或开关差异。前两步只改开关。包内已有完整版本，无需再次应用这些差异。
- 恢复检查覆盖源码、配置、扩展、依赖和实际导入路径。驱动、模型、完整 Python 环境与原始性能数据不在包内。离线检查无法确认历史性能或服务质量。

## 每次晋级的交付要求

1. 本机试用和共享晋级都要在同一轮交付中按[模板](TEMPLATE.md)提交一份独立报告并更新本表。仅认定候选、切回已记录的版本或在其他机器检出同一版本时无需重复撰写。
2. 文件名用 `旧版本-to-新版本-英文功能名.md`。标题先说改了什么，再附旧代号。首次出现时解释术语，写全父版本启用的功能。代号用于检索实验，避免把优化编号 C2 和基线 C₂ 混用。
3. 决策前写清依据和反证，切换后补实际选择、回退检查与证据编号。缺项标明原因、影响和处置。报告与索引齐全才算完成晋级交付。审核人应能断开实验服务器，仅凭正文解释收益、代价、未决问题及撤销条件。
4. 保留历史判断，后续推翻结论时追加更正和新证据。提交可读摘要，原始文件留在实验目录。报告不改变[验证和准入规则](../verification.md)。
