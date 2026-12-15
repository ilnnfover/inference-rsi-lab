# TP2 启动实验交接

四个诊断使用登记的 Qwen3.5-35B-A3B BF16 负载。每组以同一份干净引擎为准，正式 verify、profile 和交付验收独立进行。代码和脚本指纹必须对得上，完成当前测量后再切换分支。只共享 Git 中的脚本和脱敏摘要，保留本机的模型、凭据、设备配置和原始日志。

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

## 主机 TP2 分片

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
