# TP2 启动实验交接

启动诊断使用登记的 Qwen3.5-35B-A3B BF16 负载。每组以同一份干净引擎为准，正式 verify、profile 和交付验收独立进行。代码和脚本指纹必须对得上，完成当前测量后再切换分支。只共享 Git 中的脚本和脱敏摘要，保留本机的模型、凭据、设备配置和原始日志。

## 先确认节点

从实验仓库根目录运行。使用本机配置的真实身份，检查 `doctor` 输出的软件版本和物理映射，并用 `npu-smi info` 确认设备空闲。设备参数填逻辑编号。

```bash
python lab.py doctor
python lab.py node slots
npu-smi info -m
npu-smi info
workloads=(--tasks task-opp-prefill-comm-overlap task-decode-mm-allreduce-fused --devices 0,1)
```

两项任务均为 batch 32、输入 1024、预热后测 7 轮。Prefill 输出 1 个 token，Decode 输出 64 个 token。各条件在新进程中测两种负载，按请求核对输入与 token，任一分歧立即停止。每条命令会占用一组 TP2 卡，依次串行运行，原始结果在 `runs/.startup-probes/trial-*`。若没有 `summary.json`，先看 `failures.jsonl` 和相应的 `R0.log`。

## 连续启动与资源回收

```bash
python -m tools.startup_probe "${workloads[@]}" --diagnostic shutdown
```

两次均关闭编译缓存并按需加载。对比每次的 `shutdown.json` 和 `exit/rank-*.jsonl`。外层 SIGTERM 正常通知 EngineCore，宽限期后的 Worker SIGTERM 单独计数。探针记录队列关闭、NPUWorker 清理、通信组销毁时间以及 pidfd 观察到的实际退出。不同 rank 的时间不可相加。设备锁一直覆盖退出后 npu-smi 采样，整批耗时中含采样开销。显存记录为可见物理卡的单次采样，新增共享内存条目数覆盖整个容器。两项都需要结合下一轮启动检查。探针不会缩短宽限期或额外发送信号。

### 拆解 Worker 清理后的退出时间

```bash
python -m tools.startup_probe "${workloads[@]}" --diagnostic shutdown-runtime
```

一次独立启动，保留原有退出回调。按卡查看 `runtime/shutdown.json` 中的 `ranks`。从 Worker 清理完成到第一个回调内设备调用开始的间隔为 `runtime_start_after_cleanup_s`。在 `spans` 中依次查找 `_npu_shutdown_synchronize`、`_destructor_process_group`、`_npu_shutdown`。最后一项返回到 pidfd 观察到进程退出的时间为 `exit_after_npu_shutdown_s`，仍可能包含其他退出回调与解释器清理。以上时间都包含在 `exit_after_cleanup_s` 内。任一 rank 缺少有序的完整计时即停止诊断。该模式依赖当前固定的 torch_npu 版本。

### 对照 Worker 退出前的循环垃圾回收

```bash
python -m tools.startup_probe "${workloads[@]}" --diagnostic shutdown-gc
```

按原始、冻结、冻结、原始的顺序启动四次。仅对即将退出的一次性 Worker 启用实验。收到关闭队列通知、父进程仍在、没有正在处理的异常且 Worker 清理成功时，调用一次 `gc.freeze()`，让后续循环垃圾回收跳过存活对象。此时设备和通信清理已经完成。若没有观测到两卡按计划执行、清理不完整或发生 SIGKILL，则停止该批。检查清理结束到实际退出的时间、整体 `shutdown_s`、总进程时间、显存变化和下一次启动，并检查首尾波动。该开关不改变 Quick 或正式运行。

## 编译缓存和子图

```bash
python -m tools.startup_probe "${workloads[@]}" --diagnostic subgraphs
```

先启动正常基线，再启动插桩基线。两次都启用 AOT 和进程内独立的编译缓存目录，记录删除前的 `R0.inventory.json`。对比 `trace/subgraphs.json` 的真实后端调用、取键次数和命中次数。摘要覆盖算子、参数、输入形状、步幅、共享存储分组和部分编译选项。它们不涵盖全部动态约束、对象状态和内核绑定，不能作为复用键。需要 B0、B1 补丁对照时另见 [编译探针](cache_probe.md)。

### 编译阶段的 Python 垃圾回收

在两个干净的 TP2 进程上对照默认回收阈值和调高年轻代阈值的效果。两组使用同一套
固定纯文本负载、按需加载、AOT 和精简图档位，关闭编译缓存。每次命令包含两次启动。

```bash
python -m tools.startup_probe "${workloads[@]}" --diagnostic compile-gc
# 如需检查顺序效应，下一批先调高阈值再测默认值
python -m tools.startup_probe "${workloads[@]}" --diagnostic compile-gc-reverse
```

只在 Worker 的 `determine_available_memory` 内把第一个回收阈值提高到 32768。
保留宿主显式回收和其余代的设置，退出该阶段时恢复，即使内存测量失败也会清理回调。
如原进程已禁用回收、初始阈值不低于目标、缺少任一 rank 或未恢复原值，对照无效。
此选项仅供启动诊断，不影响 Quick、正式复验或服务。

- `summary.json` 的 `arms[].compile_gc` 按卡记录原始和实际阈值、各代回收次数、
  回收对象数、累计时间、返回的 KV 可用字节数和此时 Worker 的进程峰值 RSS。
  RSS 包含之前的导入与权重加载，不能解读为本阶段增加的内存。
- `compile_gc.saved` 按默认组减调高阈值组给出各阶段的秒数。首次内存测量包含编译及
  显式回收。不要将嵌套阶段或两卡并行时间相加。优先检查从导入到就绪和整进程的差值。
- `compile_gc.ranks` 的内存差值使用调高阈值组减默认组。`compile_gc.workloads`
  总是按调高阈值组除以默认组复算主指标，每个负载独立检查噪声下限。
  输出不一致立即停止。即使回收时间减少，也须复核 KV 容量、内存压力和请求指标。

## 主机 TP2 分片

### 直接从原始权重生成 CPU 分片

仅在固定的 Qwen3.5-35B-A3B、BF16、TP2、关闭专家并行的干净文本引擎中使用。先核对当前物理卡、设备锁和主机内存。需要 Linux memfd、文件封印、可读取父进程 fd 的 /proc、cgroup v2，以及可在实验控制进程中导入的 CPU 版 PyTorch 和 safetensors。按上文设置 `workloads`。可用空间检查和进程退出回收与原 TP2 导出实验相同。

```bash
python -m tools.startup_probe "${workloads[@]}" --diagnostic tp2-native
native=runs/.startup-probes/trial-NATIVE
OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 python -m tools.startup_probe "${workloads[@]}" --cpu-reference "$native"
trial=runs/.startup-probes/trial-CPU
python -m tools.tp2_cost "$trial/summary.json"
```

将两个示例目录换成各次命令首行打印的路径。第一次用原生加载器采集设备布局转换前的双卡参数摘要，记录名称、形状、类型、精确别名、内容 SHA-256 和原始负载。采集本身需一次完整启动，包含额外的设备到主机复制，单列成本。此对照仅适用于创建它的可信本机环境。参数、基线、设备、脚本或索引变化后需要重新核对。

第二条探测依次运行原始按需加载、串行准备、并行准备、同批再用一次、原始尾对照，共五次启动。串行和并行均从原始文件重新构造，不共享预制分片。控制进程按两个 rank 同时生成，封存后用 safetensors 从头回读，最多用八个线程核对逐张量摘要。覆盖拆分后合并的 QKV、GDN 和 MoE，保留注意力默认缩放标量及共享专家的规范键。两卡等待同一份就绪记录。准备失败时回退到原始加载并停止该批比较。进入分片加载后出错则停止，不在单卡重试。所有分片仅存在于本批匿名内存，退出后回收。普通 Quick 和正式复验不使用此入口。

- `arm_wall_s` 从进入本次准备或启动到退出和本次清理完成，包含串行准备。每次执行的结果检查、臂间准备和等卡另计，整批占卡看 `card_minutes`。
- `cpu_shards` 单列写入、后验校验、准备墙钟、准备 CPU 时间和每个 Worker 在加载前等待的时间。并行时这些时间有重叠。内存是每 0.5 秒采样的 cgroup 使用量，包含同组其他进程和文件页。
- 控制进程在创建线程和锁卡前导入 CPU 版 PyTorch，仅在导入期间关闭设备后端自动加载，随后恢复环境。不要在启动引擎的 shell 中全局禁用 NPU 扩展。若控制进程已加载 torch_npu，探测直接停止。
- 单次启动估算另加末轮复用后的释放时长，连续两次按并行准备和复用两轮合计，回收只算一次。两种估算都在墙钟里加一次锁外 `cpu_setup_s`，该项不计卡分钟。初始原生摘要采集单列。比较前先查 `incomparable`。如果主指标漂移超限或按每次启动计算的收益未超过首尾波动，保留原始时间。该实验不证明跨补丁复用安全。

### 同一补丁的两次 Quick 启动

已有本机 `tp2-native` 校准时可以直接运行，无需先跑五次诊断。校准命令见上文。配置、源码或模型变化后须重新核对校准。校准本身需要一次完整的原生启动和设备到主机复制，评估短任务时要单列这笔开销。以下示例使用已登记的同一补丁，依次运行 Prefill 和 Decode。

```bash
prefix=coder-user-hust-lss-auto-88767b8df-nljjg-r
targets=("$prefix-prefill-comm-01" "$prefix-decode-mmar-01")
native=runs/.startup-probes/trial-NATIVE
python -m tools.quick_submissions --devices 0,1 --fast-start --tp2-reference "$native" "${targets[@]}"
```

- 仅适用于单补丁 `--fast-start`，不支持共享基线。当前仅审查了 `qwen35_mm_allreduce_fused` 的 `bb7e3cee` 版本。按完整补丁摘要、引擎提交、宿主提交与实际开关匹配。该版本只在加载后检查布局并选择前向路径。新增版本应先核实原始参数、别名、切分、加载和后处理约定，再与各自的原始加载对照。禁止仅按文件路径或开关名放行。
- R0 启动时在 CPU 生成并验证分片，R0 和候选各自启动新引擎。两者只共享本批次封存的只读分片和原有模型描述。候选两卡都成功返回 `load_model` 后，控制进程在后台关闭分片，设备锁保留到进程和回收工作都结束。首次加载、单卡完成以及失败返回均不会触发提前回收。
- 未审查的补丁、失配的校准、内存不足或构建校验失败会让两次启动都使用原始权重。发布分片后若任一卡加载失败、缺少确认或批内脚本、校准文件发生变化则停止。移除 `--tp2-reference` 恢复原有行为。
- 先确认 `quick.json` 的 `tp2_shards.used`。未命中时检查 `fallback` 或 `arms.parallel.fallback`。命中时 `arms.parallel` 记录两卡验证和准备开销，`arms.again` 记录释放耗时 `release_s`、释放结束到候选命令返回的间隔 `release_lead_s` 及命令返回后仍需等待的时长 `release_tail_s`。并行时间不可相加。内存峰值按整个 cgroup 采样。
- 按相同顺序执行一次不带 `--tp2-reference` 的对照，再运行 `python -m tools.quick_value --compare <对照目录> <分片目录>`。要求相同的 Quick 脚本指纹，拒绝把回退当作命中。仅当四组请求的 token 一致且主指标变化在各自噪声阈值内时，才将时间差用于判断收益。

#### 一次同版 Quick 对照

2026 年 12 月 15 日，在下文同一台 910B2 TP2 节点上复用已有原生校准，先跑分片再跑原始按需加载。两组均执行两次独立启动，保留模型描述复用。开始时两组权重页驻留率均超过 99.8%。

| 测量项 | 原始 Fast Quick | 额外启用分片 |
|---|---:|---:|
| R0 模型加载 | 31.82 s | 12.20 s |
| 候选模型加载 | 27.36 s | 12.72 s |
| 两次引擎初始化合计 | 360.45 s | 327.37 s |
| 双卡持锁 | 522.96 s | 495.22 s |
| 从执行预筛到拿到结果 | 527.93 s | 503.45 s |

本次少等 24.48 秒（4.64%），少占用 0.92 卡分钟。分片构建和校验共 56.60 秒，卡上等待均不到 0.3 毫秒。释放用时 13.52 秒，在候选命令返回前 117.62 秒完成。分片组 cgroup 峰值约 148.69 GiB。两组按相同启动阶段核对 896 个请求，输入和输出 token 全部一致，四个主指标偏移绝对值最大 0.41%。只做了一组相邻对照，不代表跨机器、不同补丁或冷读时的长期收益。

对照使用提交 `4a6caa0`。后续将控制进程中每个 rank 的 PyTorch 算子线程数限制为最多 4，避免新线程重新读取宿主核数。线程限制只影响分片构建，未计入上表。

### 比较设备导出分片的读取顺序

```bash
python -m tools.startup_probe "${workloads[@]}" --diagnostic tp2-order
```

依次执行原始加载、导出、按键读取、按物理偏移读取两次、按键读取、原始尾对照。用同一批封存分片比较读取顺序。各轮保持 AOT 和独立缓存。需要可容纳双倍模型文件加 12 GiB 的主机和 cgroup 可用内存。结束或异常时回收临时内存分片。以下命令使用实际输出目录及模型目录。CPU 侧需要与目标节点兼容的 torch 和 safetensors。

```bash
python -m tools.tp2_cost "$trial/summary.json"
TORCH_DEVICE_BACKEND_AUTOLOAD=0 OMP_NUM_THREADS=2 python -m tools.tp2_slices "$model" --export-log "$trial/fill/R0.log"
```

`tp2_cost` 的 2、4、8 次结果是按进程时间估计的摊销，不含批间调度和预处理成本。实测占卡看汇总的 `card_minutes`。CPU 核对只取第 0 层 GDN、MoE 和第 3 层 QKV 的两卡张量，按名称、dtype、shape、内容与别名核验。任一不一致先排查加载布局，不得将样本摘要用于加载模型。

保留同目录的 `probe.json`。若首尾任一负载的主指标漂移超过其登记的噪声阈值，或平均进程节省未超过首尾进程时间差，`tp2_cost` 保留原始耗时并在 `incomparable` 列出原因，跳过回本估算。

## 2026 年 12 月 15 日实测

同一对 910B2，Qwen3.5-35B-A3B BF16 TP2，干净引擎 `432430529` 与宿主 `f18cf803c`。三个实验各自对照，不能相加。均为本机探测，未据此改变默认启动和正式验收。

| 议题 | 观测 | 对后续实验的意义 |
|---|---|---|
| [#58](https://github.com/ilnnfover/inference-rsi-lab/issues/58) CPU 生成 TP2 分片 | 纯文本按需加载，五次依次测首对照、串行、并行、复用和尾对照。原始模型加载均值 23.59 秒，并行首次 10.59 秒，复用 9.76 秒。并行准备 52.77 秒，Worker 等待均小于 0.3 毫秒，释放 11.07 秒。 | 已有可信摘要时，单次估计少 5.44 秒，低于首尾差 6.56 秒。连续两次从 538.83 秒到 518.11 秒，少 20.72 秒（3.85%）和 0.77 卡分钟。仅一组，下一步验证跨补丁等价性。 |
| [#61](https://github.com/ilnnfover/inference-rsi-lab/issues/61) Worker 退出 | 常规、冻结、冻结、常规四次，退出均值从 9.83 秒到 8.83 秒，差值小于对照波动 1.75 秒。四次均有宽限期后的 SIGTERM，无 SIGKILL。 | 一次独立插桩观察到两卡从 `_npu_shutdown` 返回到进程退出仍有 4.04 和 3.34 秒。继续区分剩余回调和解释器退出成本，保留超时和现有清理顺序。 |
| [#43](https://github.com/ilnnfover/inference-rsi-lab/issues/43) NFS4 与 NVMe | 默认初始化，三对交替顺序各 3 次 Prefill。两地权重读取中位数 27.81 和 27.86 秒，模型加载 32.37 和 31.82 秒，进程耗时 300.50 和 297.13 秒。 | 既有副本，锁外完整校验 387.45 秒。校验后两地权重驻留率均超过 98%，编译时间也有波动。无法据此推断冷读或暂存回本次数，保留原路径。 |

#58 按两卡共 1,226 个独立张量和 480 个额外别名核对，封存分片为 64.60 GiB，cgroup 内存峰值 151.25 GiB。控制进程首次尝试曾在封存阶段异常终止。隔离 CPU PyTorch 导入后，纯 CPU 复测和完整对照通过，异常根因仍未确认。估算包括锁外初始化 2.36 秒和一次释放。原生摘要校准另占双卡 294.56 秒，若需为本批单独校准，连续两次无法回本。以上三组各自与首轮比对 1,792、1,344 和 1,120 个请求，输入与输出 token 均一致。
