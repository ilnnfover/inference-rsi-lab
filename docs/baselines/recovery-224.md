# 恢复 #224 的历史研发基线

选定版本后，同时恢复引擎、宿主、插件、实验工具和开关。下表给出离线包中的版本号和摘要前 12 位。完整提交、源码树和开关摘要见包内 `versions.json`。例如 C₅ 和 C₅.₁ 开关相同，只有恢复对应的引擎才能区分两次实验。

|基线|包内编号|引擎提交|开关摘要|与上一版的差别|
|---|---|---|---|---|
|C₀|c0|6cae2f6bc1e8|85efc1d9d780|原始对照|
|C₁|c1|a89e0cebd762|414e6decc875|开启解码预处理|
|C₂|c2|99ee61373b0a|94e6249e8334|开启卷积权重预排|
|C₃|c3|9b994768e6a0|e34146918976|开启混批预填充融合|
|C₃.₁|c31|4426ed49692e|e34146918976|扩大混批分派范围|
|C₄|c4|f5fb613b8e3a|8869dcfed360|统一预处理|
|C₄.₁|c41|3f1fb546e8a4|8869dcfed360|调整分块|
|C₅|c5|16fb30576c5f|2adb1bcc2694|统一投影解包并开启共享专家门控|
|C₅.₁|c51|0dae0022b432|2adb1bcc2694|预填充直接读取门控视图|

## 独立恢复和核对

需要实验归档保管者提供 `history-through-c51.tar.gz`，并提前启用兼容的 Python、CANN 和驱动环境。归档含本地快照和原生扩展，未纳入 Git。宿主 vLLM 固定在 `f18cf803c5f63625e2c71253ddaf8b0bad0bad1a`。只使用可信归档，先核对整包摘要。

在归档所在目录执行以下命令，恢复 C₅.₁ 和可回退的 C₅。去掉两条 Python 命令末尾的 `c51 c5` 可检查全部九版。使用普通 Python，保留断言。

```bash
set -e
echo '05bf938068c333208dee805ad58e7db7c470c2967d1ac4385ddbafd030710ad6  history-through-c51.tar.gz' | sha256sum -c -
work=$(mktemp -d)
mkdir "$work/bundle"
tar -xf history-through-c51.tar.gz -C "$work/bundle"
cd "$work/bundle"
sha256sum -c --quiet SHA256SUMS
python -B restore.py "$work/out" c51 c5
git -C "$work/out/lab" apply "$work/bundle/c4/probe.patch"
python -B check.py "$work/out" c51 c5
```

每个选定版本应输出一行 `PASS`，附引擎提交和开关摘要。探针补丁只应用到恢复的实验工具，兼容两代预处理入口。检查覆盖源码树、开关、扩展、依赖版本和实际导入路径。它不启动推理服务，也不证明性能或数值复现。早期版本缺失的运行环境以包内标明的参考版本为准。

检查失败时保留日志，核对归档和环境后换空目录重试。恢复的引擎是独立浅快照，不要推送覆盖远端分支。恢复过程不会切换本机默认版本。
