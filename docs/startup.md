# 启动耗时和权重位置对照

[返回实验室首页](../README.md) · 请在仓库根目录执行命令。

先用已有日志区分编译、权重加载和进程退出耗时。需要对照实测时，按下文固定设备和工况，并保留首尾基线。

双卡实验的设备检查、标准负载、退出诊断、子图编译记录和 TP2 分片读取顺序对照见 [TP2 启动实验交接](../tools/startup_handoff.md)。在同一干净引擎上比较 CPU 分片准备与启动重叠，见[逐张量校验和串并行对照](../tools/startup_handoff.md#直接从原始权重生成-cpu-分片)。

在仓库根目录用 `python -m tools.startup runs/d01 runs/d02` 只读分析已有对照日志。
不启动引擎，不需要 NPU。按计划顺序逐臂列出数据，排除 profile、export。双 rank 的相同
阶段取最大值，广播告警只标记。统计仅含完整臂，失败和早停仍计入已知的进程双卡分钟。
`gap_s` 是相邻命令的间隔，未计入进程时长。锁卡还包含校验和命令之间的时间。

- `engine_init_s` 覆盖引擎创建。日志中的权重、编译、图捕获和 init engine 可能重叠，
  不应相加。日志 warmup 和 worker 的预热请求分别列出。缺少记录时返回 null。
- `outside_worker_timers_s` 是进程总时长扣除引擎创建、预热请求和测量后的余量，
  包含导入、清理等。新版另列 worker 进入 run 到创建引擎的时间和 shutdown 调用耗时，
  两者也在余量内。新旧 worker 指纹不同，请先完成手头的验证再更新。

## 权重已驻留系统页缓存时按需读取

在同机重复运行 Safetensors 模型时，可给 `tools.quick_submissions` 添加 `--lazy-weights`。该选项为本次预筛的所有进程设置 `safetensors_load_strategy="lazy"`，保留内存映射读取，跳过 NFS 上可能触发的自动预取。默认、首尾基线和候选对照的读取方式一致。不会修改模型文件或正式复验设置。

适用条件是当前加载器使用默认策略，且权重页已驻留。可用 `fincore` 查看各分片的驻留情况。首次加载、页缓存不足或挂载不同的机器建议先运行下文的 `tools.startup_probe` 做对照。不要为测试清空整机页缓存。

## 跳过 Quick 的编译缓存读写

每次预筛进程退出后都会清理独立的 vLLM 缓存目录。在这个场景下，可用 `--no-compile-cache` 跳过 vLLM 的编译缓存读写和 AOT 产物保存。仍然执行 AOT 编译和图捕获。权重加载、预热和测量轮次保持原样。

新环境可先用 `--check-compile-cache` 检查影响。下面的命令先运行一次启用编译缓存的干净对照，再启动关闭缓存的干净 R0。两次都从空的 vLLM 缓存目录开始，清理时也互相独立。逐请求核对输入和输出，出现 token 分歧即停止。对照通过后，候选与可选的共享尾基线 R1 均关闭编译缓存。

```bash
prefix=coder-user-hust-lss-auto-88767b8df-nljjg-r
python -m tools.quick_submissions --devices 0,1 --text-only --reuse-model-info --check-compile-cache \
  "$prefix-prefill-comm-01" "$prefix-decode-mmar-01"
```

- 后续预筛将 `--check-compile-cache` 换成 `--no-compile-cache` 可省去额外的对照。两项均可与 `--shared-baseline`、`--reuse-model-info` 组合。模型描述只取自本次预筛 R0。一次只检查一个变量，`--check-compile-cache` 可搭配 `--text-only`，不能搭配 `--check-text-only`。
- 固定宿主在关闭编译缓存时默认也关闭 AOT。工具在上述选项下显式设置 `VLLM_USE_AOT_COMPILE=1`，通过 `VLLM_DISABLE_COMPILE_CACHE` 控制读写。进程发现 AOT 被显式关闭或强制从磁盘加载时停止。选项仅作用于本次 Quick 工作进程，不能用于正式复验或服务验收。
- 查看 `compile_cache_check.json` 中 `default` 和 `no_compile_cache` 的耗时及两次对照的 token 检查结果。用 `python -m tools.startup <目录>` 核对 `compile_cache_enabled`、`aot_save_failures` 和 `compile_s`。缓存状态取自宿主后端日志，无法确认时为 `null`。失败数按日志行统计，两张卡可能各报一次。没有失败日志不能证明写入成功。单组和共享批次都在 `arms` 中按启动顺序列出各进程，额外对照标为 `folder=default`，只计入一次。总卡时以 `quick.json` 的 `total_card_minutes` 为准。固定顺序对照可能受文件缓存和系统负载影响。

## 在干净的双卡进程中比较编译和权重读取

选取已有 Quick 目录中含 `screen_workloads` 的计划。共享批次传入其 `baseline/` 子目录。工具只读取规范化后的负载参数，使用本机固定基线、当前模型和新的干净源码。以下示例的路径需替换为实际目录。

```bash
python -m tools.startup_probe runs/.quick/shared/trial-XXXX/baseline --devices 0,1 --threads 4
```

每次启动都使用纯文本、关闭前缀缓存和 vLLM 编译缓存，保留图编译和图捕获，不复用模型描述或已编译的图。全程持有 TP2 锁。每个进程照原计划重新预热和测量。

| 顺序 | 编译路径 | Safetensors 读取 |
|---|---|---|
| `start` | AOT | 默认，是否自动预取取决于挂载和可用内存 |
| `lazy` | AOT | 内存映射，关闭自动预取 |
| `threaded`（可选） | AOT | 每个 rank 使用 `--threads` 指定的线程数读取分片，省略时跳过该进程 |
| `jit-lazy` | 首次执行时编译 | 内存映射，关闭自动预取 |
| `jit` | 首次执行时编译 | 默认 |
| `end` | AOT | 默认，复查首尾波动 |

在 `runs/.startup-probes/trial-*/summary.json` 按顺序查看各进程。每份输出与首进程逐请求比较，输入、token 或轮数不一致时停止。缺少编译缓存关闭、图捕获或关键阶段计时的日志时也停止，保留已完成的 `metrics.json` 和失败记录。

- 比较 `compile_and_first_run_s`。当前宿主的 AOT 路径分别记录编译和首次 profiling 运行，JIT 路径合并计时。单独的 `graph_compile_s` 仅覆盖部分图编译。
- `weights_s` 已包含在 `load_model_s` 内。后台 `prefetch_s` 可与加载重叠，两卡同阶段日志取最大值。不要把所有阶段耗时相加。端到端成本用 `process_s`，整轮占卡用 `card_minutes`。
- 结合首尾基线判断波动，按每个阶段的 `ratio` 检查主指标相对首进程的变化。保留系统页缓存，关注冷、热缓存的区别。单次探测仅用于筛选启动配置，不能替代独立复验或服务验收。常规 Quick 的编译路径不变。

### 测量 TP2 权重预分片

```bash
python -m tools.startup_probe runs/.quick/shared/trial-XXXX/baseline --devices 0,1 --tp2-shards
```

该选项单独使用，与 `--threads` 互斥。五个进程都使用 AOT，继续隔离编译缓存。首尾对照使用原始权重和 `lazy` 读取。`fill` 在每个 rank 完成原始权重加载后、执行设备布局转换前，将其参数按 vLLM 的 `sharded_state` 格式写到匿名内存文件。父进程封存分片，再用两个独立进程 `reuse-1` 和 `reuse-2` 读取各自的分片。各进程仍从原始模型目录读取配置和分词器。

该探测仅面向当前 BF16 TP2 基线，需要 Linux 的 memfd 文件封印、可访问父进程文件描述符的 `/proc` 和 cgroup v2。启动前要求主机与当前 cgroup 都能容纳两倍原始权重加 12 GiB。请为其他同时运行的任务留出余量。分片放在主机内存中，仅在本次探测内可用。正常完成或捕获异常时自动释放，目录内只保留测量证据。不会写入原始模型目录或改变常规 Quick、正式复验的加载方式。

导出器只处理当前模型的连续 BF16 和 FP32 张量，在小端机器上用 `writev` 将 Safetensors 头和各张量直接写入分片，避免额外创建整块字节副本。原生读取器会复查每个分片的结构、张量名、类型与尺寸。写入不完整、任一卡导出记录与文件数量不符或复用时缺少分片加载器日志都会停止探测。

查看 `fill` 的 `shards.bytes` 和 `shards.parts` 估算内存成本，`shards.export_s` 记录两张卡各自的导出耗时。按首尾对照 `process_s` 的均值估算一次正常启动的耗时。导出额外成本为 `fill` 耗时减去对照均值，每次复用节省为对照均值减去两次复用的均值。只有当节省超过首尾波动时才适合估算回本次数。另用 `load_model_s` 检查加载阶段的变化。

**可选的 NFS4 与本地 NVMe 对照**。复制前先检查目标目录。新目录的父目录应已存在，也可指定已暂存完整模型的目录。未指定采集目录时使用本机模型配置。此步骤不创建文件、不读取权重内容、不占卡。

```bash
python -m tools.storage_probe --preflight /mnt/nvme/qwen-copy
```

检查项包括分片索引、所需字节、实际挂载点、写权限和可用空间。已有副本还检查清单、文件大小和分片是否跨挂载，但完整 SHA256 校验留到实机对照。遇到问题时输出 `issues` 并返回非零状态。`pcie_nvme` 需要从 Linux 设备信息确认所有底层盘都是 PCIe NVMe。若容器隐藏了设备拓扑，请在宿主机核对。目录名或父目录挂载点不能证明实际存储类型。

已有只读副本也可参与测试。源目录必须是 NFS4，目标必须能确认所有底层设备都是 PCIe NVMe。仅允许副本额外包含普通文件 `.checkpoint-receipt.json` 作为暂存回执，不能用它代替分片校验。若需要新副本，手动复制同一版本模型到新目录，展开软链接，记录耗时。保持源目录只读。用当前版本采集的 TP2 实机计划运行下例，替换路径和复制秒数。需要工作区时加 `--workspace`。

```bash
python -m tools.storage_probe runs/d01 /mnt/nvme/qwen-copy --copy-s 80 --copy-occupied no --pairs 3
```

已有副本且复制耗时未知时，用 `--existing-copy` 替换 `--copy-s 80 --copy-occupied no`。此时复制耗时、复制卡分钟和回本次数均为 `null`，仍记录校验和实测成本。

跨节点时可直接使用 Hub 上已登记的负载。下面的命令使用本机身份、模型、设备和当前基线创建独立计划，只继承任务中经摘要校验的负载。第一条命令只预检，第二条命令占卡执行三对启动。

```bash
storage_args=(--task task-opp-prefill-comm-overlap --devices 0,1 /mnt/nvme/qwen-copy)
python -m tools.storage_probe --preflight "${storage_args[@]}"
python -m tools.storage_probe --existing-copy --pairs 3 --page-cache "${storage_args[@]}"
```

先在锁卡前核对配置、索引、分片大小和 SHA256，再用同一份干净代码交替次序跑三对 R0
（默认共六次启动），逐请求比对 token。日志和结果在 `runs/.storage/<编号>-*/`。
校验会预热页缓存，首次仅指校验后第一次启动。可选的 `--page-cache` 在校验前后和六次启动结束后用 `fincore` 估计两地权重页的驻留比例，记录在 `storage.json` 的 `page_cache`。采样在设备锁外，耗时单列为 `sample_s`。缺少工具、计数异常或测量失败时 `fraction` 为 `null`。不要清空整机缓存。
`storage.json` 单列首次差值，后续按两组进程耗时的中位数之差估算摊平复制和校验所需启动次数。
null 表示按该估算无法回本。`storage_check` 记录挂载信息，`stage_stats` 分别统计权重读取、模型加载、进程墙钟和进程卡分钟的样本数、中位数及范围。模型加载包含权重读取。手动复制时若占用双卡，用 `--copy-occupied yes`，未占用传 `no`，省略时复制卡时留空。`cost.json` 单列复制成本和整轮持锁卡分钟，后者包含进程间检查及持锁期间的失败开销。
只有重复对照稳定节省时，才考虑在**新的**采集前设置 `RSI_MODEL_PATH` 指向副本。
模型更新后重新校验，取消环境变量可恢复原路径。不要在一次 A/B 内切换模型目录。
