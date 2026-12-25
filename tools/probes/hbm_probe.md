# 权重常驻的最小可行性检查

## 现有加载路径

[上游 torch_npu 的张量序列化实现](https://github.com/Ascend/pytorch/blob/adcc640733cb6aab20d6d34576cdec9a20c9e655/torch_npu/multiprocessing/reductions.py#L103-L184)
提供 NPU 张量的跨进程传递路径。当前节点安装的版本、CANN 和设备能否实际使用该路径需实测。
仅有文件缓存命中或成功传值，均不足以证明两个进程访问同一块 HBM。

[固定版本的 Ascend runner](https://github.com/vLLM-HUST/vllm-ascend-hust/blob/432430529560260f942b880c609c590fe2ba7752/vllm_ascend/worker/model_runner_v1.py#L3970-L4008)
在 load_model 中调用 get_model，并可在构图前合并 GDN 权重。
[宿主默认加载器](https://github.com/vllm-project/vllm/blob/f18cf803c5f63625e2c71253ddaf8b0bad0bad1a/vllm/model_executor/model_loader/default_loader.py#L415-L427)
会读取权重交给模型加载。Lab 当前每臂启动独立进程，没有跨进程权重持有者。
单靠设置模型路径无法保持显存分配。即使共享可行，重新创建 Worker 时仍会产生初始化和编译成本。

## 双卡小张量探测

在节点已配置的 Ascend 运行环境中，从仓库根目录执行。先确认空闲卡和驱动、CANN 版本。

```bash
python lab.py node slots
python -m tools.hbm_probe --devices 0,1
python -m tools.hbm_probe --devices 0,1 --abort-first
python -m tools.hbm_probe --devices 0,1
```

父进程持有两张卡的节点锁。持有者进程在两张卡上依次分配 4096 个 BF16 元素，
每张卡先后启动两个独立读取进程。每次都由持有者在首次读取后修改原张量，
读取者必须看到修改。第二条探测命令让首个读取者直接退出，再由新进程挂接。
发生异常时停止并保留终端日志。记录每次执行前后 npu-smi 的进程和空闲显存，若有残留先排查。
输出的 free_before 和 free_after 属于持有者退出前的设备读数，不能单独证明退出后已完全释放。
探测不读取模型，不建立 HCCL 通信组，不创建常驻服务。

## 持有者退出前的回收对照

```bash
python -m tools.hbm_probe --devices 0,1 --audit-release
```

使用同一个持有进程。每张卡先测两个读取者正常退出，再让首个读取者异常退出并用第二个进程重新挂接。
每次在分配前、删除持有者引用后、首次显式回收后、等待 2 秒再次回收后记录分配器读数。
显式回收包括 Python 垃圾回收、`ipc_collect()` 和 `empty_cache()`。
`allocated_delta_bytes` 是末次已分配字节数减去本次分配前的值，和缓存池保留的 `reserved` 分开观察。
若异常退出后仍有残留，保留本轮记录，待持有者退出后复查卡上进程和显存。小张量读写成功不能证明模型参数可零拷贝重用。

本机 910B2 双卡实测中，正常退出后两卡分别增加 0 字节，异常退出并再次回收后每卡仍增加 8,704 字节。
原始对照见 [PR #62 的交接记录](../hub/notes/handoff-pr62-tp2-spawn-replay.json)。在这个软件组合上继续让各次引擎启动相互独立。

## 进入下一步的条件

- **只保留权重**。两张卡都通过正常退出、异常退出及再次挂接后，再试每个 TP rank 的一小块真实分片。
  核对分片、dtype、设备、布局、共享参数别名和原地修改。检查是否需要额外转换或全量拷贝，
  以及加载器能否直接绑定已有存储。若缺乏稳定支持，保留版本和报错，停止扩大规模。
- **保留引擎**。当前 worker 只在创建引擎前读取开关。需先找到不影响布局、建组和编译图，
  且可以在两个 rank 上确认命中的运行期开关。记录关闭、开启、再关闭的命中次数和回退，
  确认请求、KV 状态清空，逐轮核对独立进程的 token。新代码、NZ 格式、HCCL 初始化和图变更仍重启。

两种方案分别与本地权重的独立启动对照。记录首次成本、后续每候选耗时、持有期间空闲卡时、
峰值和释放后显存、异常恢复及再次启动结果。未测得净收益前保留现有独立验证与验收流程。

## 双卡异常后重建

在已配置的 Ascend 环境中，从仓库根目录运行。先用小张量，再用真实分片。省略 `--fault-rank` 时只检查正常复用。
原有 `hbm_probe --abort-first` 和 `--audit-release` 保留故障现场，便于对照同一持有者内的残留。

```bash
python lab.py node slots
python -m tools.hbm_recovery --devices 0,1 --fault-rank 0
python -m tools.hbm_recovery --devices 0,1 --projection --fault-rank 1
```

1. CPU 监督进程持有两张卡的实验锁。在两张卡上分别独立加载，生成权重与投影输出的 SHA-256 对照。两侧进程结束后再启动持有者。
2. 持有者保留两片权重。每轮用 spawn 启动两个新的读取进程，按 rank 通过专用管道传输 NPU 张量。按序号、设备、BF16、形状、步幅、存储偏移和内容核对，绑定 meta 线性层时检查参数和张量在本进程内使用同一地址。读取前后检查哈希，发现原地修改即停止。
3. 故障注入让第二轮指定的读取进程在持有张量时直接退出，退出码为 23。即使已发送结果，本次请求也作废。先回收两个读取进程，再退出旧持有进程，关闭与它关联的全部管道。无需手工修改 NPU IPC 引用计数。
4. 确认两卡的驱动进程表为空，并等待驱动显存读数回到独立加载前的水平。驱动以整数 MiB 报告，允许高于基线最多 1 MiB。进程内另行记录分配器字节数。只有满足上述条件才重新加载，两次新读取均需对照成功。最多重建一次，不重放失败的请求。超时、校验失败或第二次故障均停止。

`--projection` 从 Qwen3.5-35B-A3B 的 `model.language_model.layers.3.self_attn.o_proj.weight` 沿输入列拆分。单卡形状 2048 × 2048，BF16 共 8 MiB。
初次加载和故障重建需要从主机上传。读取进程直接绑定收到的参数。为检验内容，诊断会把分片读回 CPU 并用三个单位向量检查输出，耗时包含这些检查。
这里没有全模型的共享参数别名、混合布局、HCCL、图捕获或 KV 缓存。不能将本项结果当作整机零拷贝、token 一致或加速的证据。

查看本机 `runs/.hbm-probe/recovery-*/` 下的 `summary.json`。常规复用为 `reused`，重建成功为 `recovered`。
各次持有者记录包含成功读取、崩溃退出码、退出前分配器字节数和退出后双卡 HBM。故障轮可见运行库的 IPC 未释放告警。
`cost.json` 包含锁内等待和恢复时间。异常中止时查看 `attempt.json` 与 `failures.jsonl`，缺少成功摘要时不得据此认为设备已恢复。
