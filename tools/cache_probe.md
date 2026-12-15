# 一次性编译缓存对照实验

对应 #44。Quick、verify、profile 和交付验收保持原有隔离。探针只在单次调用内为相同配置的两个进程设置相同的 `VLLM_CACHE_ROOT`，无法保证其他底层缓存也按臂隔离。

## 先看已有日志

```bash
python -m tools.cache_audit runs/d01/00-0-B{0,1}.log
python -m tools.cache_audit --cache-root /root/.cache/vllm-cache
```

日志和目录可分别检查。日志结果按文件列出进程耗时、各 rank 报出的编译时间和事件，`logs_with_event` 统计包含该事件的日志数。单次启动的编译时间取可见 rank 的最大值。部分日志仅由一个 rank 输出，缺失值保留为未知。

- `directory` 只说明 vLLM 选择了某个目录。`aot_save_failed` 表示整模型 AOT 写入失败，仍需检查后端子图。
- `backend_miss` 后可能重新编译。即使同时出现 `manager_load`，也不能据此判断磁盘命中。分别检查 `backend_loaded` 和 `aot_loaded`。
- `--cache-root` 指向 `torch_compile_cache` 的父目录。只读取并扫描文件字节，不导入代码或反序列化。目录结果和日志来源相互独立，历史缓存不会传给启动器。
- 当前版本将 `computation_graph.py` 用于记录图结构。仅有该文件或 `vllm_compile_cache.py` 索引时，没有证据表明能加载已编译的图。

## 实机对照

选择当前版本、当前工作区已经完成全部对照且 token 一致的实机实验。保持引擎补丁、权重位置、负载、设备、驱动、CANN 和底层缓存策略一致。未使用工作区时省略 `--workspace`。

```bash
python -m tools.cache_probe runs/d01 --workspace ws1
python -m tools.cache_probe runs/d01 --workspace ws1 --reverse
```

每次占用一组 TP2 卡，默认依次执行 B0、B1 隔离，B1、B0 填充，B0、B1 各自复用。`--reverse` 交换每对的顺序。两次调用分别从空目录开始。每次实际启动都与原始 R0 核对提示和 token。

结果保存在 `runs/.cache-probes/<编号>-*/`。

- `stack.json` 记录本机默认安装位置可见的驱动和 CANN 版本、插件及环境摘要。版本缺失时应另行核实。每臂前后校验实验快照、运行脚本和补丁。配置摘要包含原计划中的模型与权重元数据、形状、TP、设备、软件版本、代码和编译选项，以及分臂设置和补丁。
- `B0.inventory.json` 和 `B1.inventory.json` 记录填充后的编译文件、摘要及索引标记。复用前重查配置和文件清单。识别当前版本的非空 AOT `model` 或带同目录索引的后端 `artifact_compile_range_*`。某臂两者都没有时跳过该臂复用，记录 `no_compiled_artifact`，两臂都没有时只启动四次。
- 实际产物含 Triton 包装器、`kernel_idx` 或 `constant_args_idx` 字节标记时阻止复用。字节扫描可能误报或漏报，不足以证明安全。复用检查失败、进程出错、出现索引异常或 token 分歧时保存 `reuse_failure.json` 并停止，在环境仍一致时用独立空目录复测一次。即使重试成功也保留原错误并以失败退出。所有临时缓存最终清理。参见 [历史故障](../hub/notes/insight-vllm-compile-cache-triton-kernel-idx.json)。
- 每个成功或跳过的步骤单独写 `<臂>.cache.json`，全部完成后汇总到 `cache.json`。`cache_hit_log` 只标识命中提示，null 表示未知。`loads_from_fill` 只列出明确加载且路径对应本臂填充产物的文件。仍需检查逐 rank 覆盖和回退记录。
- `summary.json` 中 `process_saved_s` 和 `compile_saved_s` 分别用隔离耗时减复用耗时。两者重叠，不可相加。`estimated_two_start_net_s` 用两倍隔离进程耗时减去填充、复用进程耗时和两次文件检查耗时。正数表示节省，估计值不覆盖实验调度开销。单批差值或未确认加载的结果不能用于判断稳定收益。
