# 单行 MoE 路由核对

`VLLM_HUST_MOE_DECODE_DISPATCH` 默认关闭。以下实验针对当前登记的 Qwen3.5-35B-A3B、BF16、TP2、非 EP、256 个本地专家、Top-8 和空补丁。只读报告不改变开关、晋升、Hub 或正式验收。单个 D1 的加速结论只适用于已通过独立复验和逐卡 L4 的工况。

## 采集

从仓库根目录运行，选择本机空闲的逻辑双卡和干净工作区。下例使用 0,1 和新目录。预筛固定场景和路由诊断分别运行。不要设置 `VLLM_HUST_GMM_ROUTE_TRACE_DIR`，宿主会因它关闭快路径。

```bash
python lab.py node slots
python lab.py workspace create moe192
export ASCEND_QWEN_SOURCE="$PWD/workspaces/moe192/engine"
python -m tools.quick.region_screen --switch moe-decode-dispatch --devices 0,1 --cases D1 D2 --compact-text --execute
```

记录首行的预筛目录。以下命令复用 `worker.py` 的合成请求和图配置，各进程只运行本臂的请求生成入口 `R0`，开关实值由 `R0.settings.json` 和两卡日志核实。每个负载预热一轮、采集一轮。每臂都重启整个 TP 组并重新捕图。若中断，保留现场并用新目录重跑。

```bash
python - runs/moe192 <<'PY'
import hashlib
import subprocess
import sys
from pathlib import Path

import lab
from tools.quick import region_screen

preview = region_screen.screen([], ["moe-decode-dispatch"], ["D1", "D2"], "0,1", compact_text=True)
flag = preview["candidates"][0]["flag"]
engine = dict(preview["engine"], worker_cls="tools.probes.moe_route.RouteWorker")
cases = [("D1", 1, 1024, 128), ("D2", 8, 1024, 128), ("single", 1, 1, 1),
         ("tail", 3, 2731, 1), ("mixed", 3, 2731, 3), ("short", 1, 4, 1)]
work = [dict(case=c, batch=b, input_len=n, output_len=m, rounds=1) for c, b, n, m in cases]
root = Path(sys.argv[1]).resolve()
root.mkdir(parents=True)
probe = lab.ROOT / "tools/probes/moe_route.py"
plan = dict(mode="route", quick=True, order=["R0"], quick_compile_cache=False, devices="0,1",
            engine=engine, baseline=preview["baseline"], flag=flag, acceptance_passed=None,
            screen_workloads=work, patch_sha256=hashlib.sha256(b"").hexdigest(),
            probe_sha256=lab.digest(probe))
cfg = lab.NODE_CFG
with lab.node.workspace_guard(lab.ENGINE, cfg), lab.node.acquire_devices(
    ["0", "1"], dict(run=root.name, stage="moe-route"), cfg["locks_dir"]
):
    if lab.git(lab.ENGINE, "status", "--porcelain"):
        raise ValueError("需要干净宿主")
    plan["environment"] = lab.snapshot(plan)
    for arm in ("B0", "B1", "rollback"):
        dest = root / arm
        dest.mkdir()
        for i in range(len(work)):
            (dest / str(i)).mkdir()
        settings = lab.catalog.switches(flag, arm == "B1")
        lab.save(dest / "plan.json", plan)
        lab.save(dest / "R0.settings.json", settings)
        env = dict(lab.runtime_env(plan, lab.ENGINE), **settings["env"], RSI_MOE_ROUTE_DIR=str(dest))
        with (dest / "R0.log").open("x") as log:
            subprocess.run(["timeout", "-k", "30s", "900s", "bash", "launch.sh", str(dest), "R0"],
                           env=env, stdout=log, stderr=subprocess.STDOUT, check=True)
        if (lab.git(lab.ENGINE, "status", "--porcelain") or lab.digest(probe) != plan["probe_sha256"]
                or lab.snapshot(plan) != plan["environment"]):
            raise ValueError("宿主、运行环境或探针已改变")
        lab.save(dest / "manifest.json", lab.evidence_files(dest))
PY
```

## 复核

把 `REGION` 设为本轮预筛目录。下面的命令只读磁盘，缺证时保留关闭建议。不要把输出重定向到已生成清单的目录。

```bash
python -m rsi_lab.pipeline.moe_scope runs/moe192 --region "$REGION"
```

| 输入 | B1 要核实的行为 |
| --- | --- |
| D1，单路 1024 → 128 | 先核实 Prefill 走原生。随后的 127 步 Decode 每卡每步 40 层全命中 |
| D2，8 路 1024 → 128 | 物理多行走原生，检查回退原因和预筛退化 |
| 单 token 提示、单行尾块 | 前者 KV 为 0，后者已处理 2730 个 token。分别确认图模式。前者可能走 PIECEWISE，后者可能与 Decode 共用单行 FULL 图 |
| 混批、短提示、NONE、PIECEWISE | 以实际调度和图模式判定覆盖。三路各 2731 个 token 在 8192 的上限下可留下一个尾块，其他两路继续生成时可出现混批 |
| 单行填充为多行、不支持的布局 | 必须直接观察原生回退。普通多行不能替代填充，未触发的条件保留缺口 |

两卡分别记录 `rank0.jsonl`、`rank1.jsonl`。调度器给出阶段、提示长度、KV 进度和调度量。探针读取 Dispatcher 返回的 `group_list_type`，将捕获时的分支绑定到 ACL 图对象，按实际重放次数核对。每个非空步的预期调用数来自模型层数。检查命中、按原因回退与未知的总数，B0 和 rollback 全程零命中。诊断进程的耗时不能用于性能判定。

## 何时能给出范围内启用建议

上例的精简图只用于发现缺口。完整复核需要同一配置的证据。默认正式复验用全图档位时，预筛去掉 `--compact-text`，采集示例里的 `compact_text` 设为 `False`，删除 `quick_compile_cache=False`，重新采集。缺档位、缺原件或有失败记录时保留 `keep_disabled`。不支持布局或填充条件未出现时，需补充实际触发该守卫的同配置输入，不能只改名字。若守卫覆盖了无法验证的输入，先在 `vllm-ascend-hust` 收窄条件，再在对应的新基线上重测。

完整核对可传入下面三个目录。它们都由调用者显式指定，报告不跟随路径启动补测。

- `--timed` 指向无探针的边界补测目录。沿用 Quick 的 `baseline` 和 `candidate-00` 结构，顺序为 `R0`、`00-0-B1`、`R1`，候选只打开目标开关并保留空 `candidate.patch`。两份 `plan.json` 使用 `mode=live` 和原 worker。按采集的 `screen_workloads` 顺序去掉 D1、D2，只将 `rounds` 改为 7。保留每臂的 `<臂>.settings.json`、`<臂>.graph.json` 和 `<负载序号>/<臂>.jsonl`，由 `lab.evidence_files` 生成根目录 `manifest.json`。复算成对 token、两端退化与基线漂移，单输出检查 TTFT，其余检查 TPOT，阈值 1%。
- `--verify` 指向[独立复验](verification.md)的 D1 目录，需可从当前 Hub 核实独立性并找到逐卡 L4 原件。复验的提交与单开关、空补丁、双宿主和配置必须一致。历史双开关结果不能复用。
- `--smoke` 指向独立复验和 L4 通过后，使用同一提交和复验编号执行 `pipeline smoke` 得到的目录。沿用既有混流和确定性 QA 判据。

```bash
python -m rsi_lab.pipeline.moe_scope "$ROUTES" --region "$REGION" \
  --timed "$TIMED" --verify "$VERIFY" --smoke "$SMOKE"
```

命令正常输出 JSON 时退出码为 0。读取 `decision` 查看建议，`counts` 以臂和 rank 列出各场景、阶段、图模式与实际分支的调用数。`expected_` 前缀标识预期次数，不计入实测总数。预热步也检查越界命中，但不计入覆盖。查看 `missing` 和 `gaps` 定位缺项与错误，`rollback_verified` 表示重启关闭对照是否通过。即使为 `ready_to_enable_within_scope` 也不自动启用，`acceptance_passed` 保持 `null`。后续若接入晋升或正式启用判定，按 [R4](quality-gates.md) 另行独立验证、审计与审批。
