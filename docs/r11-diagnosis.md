# R11 性能诊断

先复用现有窗口，按卡分别判断。诊断数据不参与正式计时。下列命令在仓库根目录执行。示例的 RUN 指向带 window.json 的采集目录，设备轨迹在同级的同名 -traces 目录。

## 1. 查已有流水线计数

```bash
RUN=runs/control
python -m tools.probes.r11_pipes "$RUN" GroupedMatmul SwiGlu
# 可选。只运行自己审查过的本地脚本
PROF="$CANNBOT/plugins-official/ops-perf-optimize/skills/ops-profiling-report/scripts/prof.py"
python -m tools.probes.r11_pipes "$RUN" GroupedMatmul SwiGlu --prof "$PROF"
```

按 CSV 的 OP Type 精确选取，按卡、调用名称、输入形状、类型和格式分组。核对原始两卡摘要、进程、设备和计时。可选的 [CANNBot](https://gitcode.com/cann/cannbot/tree/3d03978812c7e9466eaf22f7e95db1b7d848c0f0/plugins-official/ops-perf-optimize/skills/ops-profiling-report) 在临时目录逐条核对调用身份与耗时。流水线统计直接来自原始 CSV。返回部分结果、错卡或重复记录时停止。

count 是组内全部调用数。median_us 是任务耗时中位数。column_present 标明列是否存在，missing 统计缺失值（缺列时为全部调用数），零值计入有效读数。每列 positive 是严格正值的数量，positive_median_us 仅统计这些值，缺失时为 null。流水线可能重叠。相同形状不保证同一数据路径，判断真实命中仍用 [screen](profiling.md)。

## 2. 离线生成 Advisor 报告

使用单独虚拟环境安装 [msprof-analyze](https://github.com/Ascend/msprof-analyze)。只解析可信原件。torch_npu 的解析会改写目录，务必使用副本，勿向原目录补文件。

```bash
set -e
OUT=$(mktemp -d)
python -m venv "$OUT/env"
"$OUT/env/bin/pip" install msprof-analyze==26.2.0
cp -a "${RUN}-traces" "$OUT/data"
# R11_PYTHON 指向匹配的 R11 Python 解释器
cat > "$OUT/parse.py" <<'PY'
if __name__ == '__main__':
    import sys, torch_npu
    torch_npu.profiler.profiler.analyse(sys.argv[1], max_process_number=2, export_type='text')
PY
"$R11_PYTHON" "$OUT/parse.py" "$OUT/data"
for rank in 0 1; do
    set -- "$OUT"/data/*_rank${rank}_*_ascend_pt
    test "$#" = 1 && test -s "$1/ASCEND_PROFILER_OUTPUT/trace_view.json" || exit 1
    "$OUT/env/bin/msprof-analyze" advisor schedule -d "$1" -o "$OUT/schedule$rank"
done
```

核对每卡日志、时间线和 log 下的工作簿。缺少框架或设备原件时记录缺口。单独的 op_summary.csv 不足以还原调度。本次仅采用两卡 schedule 结果，advisor all 在 OperatorBoundAnalyzer 阶段未在 150 秒内完成。融合建议存在重叠，不能累加为服务收益。

## 3. 查算子实现

在仓库外保留参考源码，记录各文件的 Git blob SHA。研发前先核对芯片、数据类型、算子入口和版本。

- [GroupedMatmul](https://gitcode.com/cann/ops-transformer/tree/master/gmm/grouped_matmul) 从 op_host/op_tiling 的 FindBestSingleN 追到 op_kernel 的实际调用，核对专家分组与任务分配。
- [SwiGLU](https://gitcode.com/cann/ops-nn/tree/master/activation/swi_glu) 核对 BF16 的缓冲区、向量分块和对齐。
- [GroupedMatmulSwigluQuant](https://gitcode.com/cann/ops-transformer/tree/master/gmm/grouped_matmul_swiglu_quant) 的 x 为 INT8，不能直接替代 BF16。[Ascend C MatMul 示例](https://github.com/Ascend/samples/tree/fc2aea93e48be8f8cee51d0c6c1b13a08155f83a/cplusplus/level1_single_api/4_op_dev/6_ascendc_custom_op/kernel_invocation/MatMul) 用于学习独立调用。

## 4. 只补缺失指标

按仓库约定检查工作区并持有设备锁后，在独立单卡回放中执行。先验证输出和实际命中。

```bash
msopprof --output="$OUT/pmu" --aic-metrics=PipeUtilization --kernel-name="$KERNEL" --launch-count=1 "$R11_PYTHON" "$REPLAY"
# 若缺计数文件、耗时为 NA 或目标指标无效，改用普通设备采集
msprof --output="$OUT/events" --task-time=on --aic-metrics=PipeUtilization "$R11_PYTHON" "$REPLAY"
```

检查目标内核、形状、设备、正耗时和所需正计数。退出码 0 或显示解析结束仍可能没有有效数据。普通采集不能替代源码热点、缓存和 Roofline 的专项指标。

## 本次验证记录

R11、TP2、910B2、CANN 9.1.0，复用 16K 固定请求窗口。两卡各 6,384 次 GMM 和 SwiGLU 调用通过 CANNBot 核对。每卡共 19 组，下表只列 3 组大形状，共 4,032 次，其余 16 组共 2,352 次。按 rank 0 / rank 1 列出中位数，单位微秒，每组每卡 1,344 次。

| 输入形状 | 任务 | 流水线活动 |
|---|---:|---:|
| GMM 32768 × 2048 | 314.45 / 311.10 | MAC 202.83 / 202.77 |
| SwiGLU 32768 × 512 | 37.18 / 36.24 | Vector 21.82 / 21.82，MTE2 12.94 / 12.87 |
| GMM 32768 × 256 | 214.53 / 215.21 | MAC 102.56 / 102.59 |

Advisor schedule 给出 8663.765 / 8665.558 ms 的时间线，空闲 161.031 / 134.078 ms。报告中的融合序列耗时总和超过窗口跨度，不能作为节省量。下一步用真实专家分布核对第二次投影负载与第一投影到激活之间的数据依赖。

msOpProf 26.1.0 在门控核及同尺寸原生 Mul 上都缺 DeviceProf 和 duration 文件。原生 BasicInfo 显示完成但 CSV 为 NA。设备日志同时记录 prof_aicpu_grp 查询返回 9，尚未证实因果。相同原生 Mul 用 msprof 查组成功，得到 12.280 µs 和有效 Vector 周期。该样本只证明备用采集可用。
