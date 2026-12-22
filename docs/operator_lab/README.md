# Operator Lab（S0–S6）

统一算子实验与 Shape Dispatch 离线框架，对应任务书 v2.1（2026-12-20）。当前分支包含：
- **S0–S1**：基线冻结、迁移台账、纯 CPU 闭环与确定性样例
- **S2**：公共采集/双卡执行抽取、`mm_allreduce` 与 `gdn_decode_preprocess` 适配及 worker（已通过 Ascend 910B2 TP2 NPU 冒烟）
- **S3**：`pipeline_matrix` 静态解析（B1）、`tools/pipeline.py` 双格式复算与 CLI（B2）、`operator_replay_summary`（B3）
- **S4**：五类旧合成子图薄适配器（`replay_only`）与 B4 证据驱动场景规划器（`planner.py`）
- **S5**：`qwen35_gdn_decode_preprocess` 910B2 TP2 形状扫描报告（结论：`no_incremental_value`，见 [s5_gdn_sweep.md](s5_gdn_sweep.md)）

迁移台账与 C1–C5 延后边界见 [migration.md](migration.md)。所有算子回放产物均标明 `acceptance_passed: null`，**不等价于端到端整机验收**，且不修改 `engine/`、`hub/`、既有 `runs/` 归档及 C1–C5 Quick 脚本。

## 1. 纯 CPU 快速演示

在仓库根目录执行（不依赖 `torch`、`torch_npu`、vLLM 或 NPU 设备）：

```bash
ROOT=runs/.operator-lab/demo01
python -m tools.operator_lab demo --out "$ROOT"
python -m tools.operator_lab fit "$ROOT"
python -m tools.operator_lab explain "$ROOT" --case demo-5
python -m tools.operator_lab audit "$ROOT"
python -m tools.operator_lab render "$ROOT" --test-only
```

预期结果（任务书第 10.1 节确定性样例）：
- `demo-1`（1 档）→ `v1`
- `demo-2`（2 档）→ `baseline`（改善恰好 1.0%，未严格大于噪声地板 `δ = 0.01`）
- `demo-3`、`demo-4`（4 档）→ `v2`（最差裕量 `4% > v1 的 3%`）
- `demo-5..8`（8 档）→ `baseline`（`explain --case demo-5` 同时列出 `v1@demo-5` 与 `v2@demo-8` 两处冲突）
- 命中 `3 / 8`，局部加权降幅 `2.75%`，`acceptance_passed: null`、`fixture_only: true`（`render --experiment` 会拒绝导出测试夹具）。

## 2. 真实 NPU 算子实验（build / run / fit / audit / render）

```bash
ROOT=runs/.operator-lab/gdn01

# 1) 严格提取（缺失动态 stride/graph_key 时保持 source_kind=unknown、envelope_closed=false）
python -m tools.operator_lab build --op gdn_decode_preprocess \
  --profile runs/opt01-D4 --profile runs/opt01-D5 --devices 0,1 --out "$ROOT"
python -m tools.operator_lab run "$ROOT" --devices 0,1

# 2) 在可用 Ascend NPU 节点上执行探索性实测（source_kind=derived，仍禁止 --experiment 导出）
python -m tools.operator_lab build --op gdn_decode_preprocess \
  --profile runs/opt01-D4 --profile runs/opt01-D5 --devices 0,1 \
  --rounds 8 --repeats 20 --allow-derived-layout --out "${ROOT}-explore"
python -m tools.operator_lab run "${ROOT}-explore" --devices 0,1 --stage discovery --execute
python -m tools.operator_lab fit "${ROOT}-explore"
python -m tools.operator_lab run "${ROOT}-explore" --devices 0,1 --stage heldout --execute
python -m tools.operator_lab fit "${ROOT}-explore"
python -m tools.operator_lab audit "${ROOT}-explore"
python -m tools.operator_lab render "${ROOT}-explore" --test-only
```

说明：
- `run` 默认仅预览，显式传 `--execute` 才获取设备锁并拉起双卡 worker。
- 省略 `run --devices` 时沿用构建时的设备。要更换设备，请在新目录重新构建。
- 旧版双卡批次缺少 `batch_plan.json` 中的 `plan_sha256` 时，无法核对原始计划。请保留旧归档，在新目录重新构建并执行回放。
- `mm_allreduce` 必须额外传入 `--patch <path/to/candidate.patch>`（非空真实补丁）。
- 仅当 `source_kind` 完整、`envelope_closed=true`、非 `fixture_only` 且非 `replay_only` 时，才允许 `render --experiment`。

### 2.1 GDN 增量试验

见 [910B2 双卡实测报告](gdn_trial_report.md)，包含 D4、D2 的真实布局与三个候选相对固定融合版的计时结果。

**开工前估算收益。** 后续选题时任选一条命令。`assess` 只读，不调用模型，无需也不接受 `--preview`。`RUN_ID` 取原始采集名，勿传 Operator Lab 试验目录。

```bash
# RUN_ID 是 runs/ 下的原始采集名。已有匹配的选题回执时使用这一条。
python lab.py agent "$RUN_ID" assess --choice primary

# 没有回执时，使用已有的方案 JSON。R0_DIR 指向同工况原生基线所在的完整实验目录。
python lab.py agent "$RUN_ID" assess --case "$CASE_JSON" --baseline "$R0_DIR"
```

方案 JSON 至少含仓库相对路径 `target`、方法标识 `method` 和算子名列表 `ops`，须符合 `opportunity.validate_case`。不指定基线时可省略 `--baseline`。开工前在已有实验记录里用一两行回答下面两个问题。

1. **值得投入吗？** 写明主测、对照、当前实现、每步调用次数和耗时来源。沿用 `decision`（`reject` 停止、`probe` 补证、`implement` 进入实现）、`reason`、`required_ms_per_hit`（每个命中区间需节省的毫秒数）和 `coverage_known`。缺匹配基线或覆盖数据时对应项记为未知，不补造数据，也不为填表启动模型。
2. **假设局部耗时再降 10% 或 20%，每步能省多少？** 同场景、同实现下按「每步调用次数 × 单次耗时 × 假设降幅」逐卡计算，或取配对慢卡值，不将两卡相加。仅用于排优先级，不能当作 TPOT 实测、硬上界或自动淘汰门槛。

例如 #136 主测 D4（对照 D2）每卡 960 个窗口 / 32 步 = 30 次/步。原采集观察到未融合链，F 来自独立回放。假设固定融合 F 仍每步调用 30 次，按 V1 对照臂 F 的 13.54 μs/次估算，降幅 10% / 20% 约省 40.62 / 81.24 μs/步。原生整机基线 R0、未融合数值参考 R 和固定融合 F 的耗时不可混用。

`--gdn-meta` 和 `--gdn-trial` 分别控制采集与回放，默认都关闭。以下命令以 D4 为例。先预览，再按需去掉 `--preview` 采集。复用命中时把原始目录传给 `--profile`。

```bash
python lab.py profile gdn-d4 --phase decode --batch 32 --input-len 1024 --output-len 128 \
  --decode-steps 32 --devices 0,1 --gdn-meta --csv --reuse-profile auto --preview

ROOT=runs/.operator-lab/gdn-v1
python -m tools.operator_lab build --op gdn_decode_preprocess --profile runs/gdn-d4 \
  --gdn-trial --patch v1.patch --rounds 8 --repeats 20 --devices 0,1 --out "$ROOT"
python -m tools.operator_lab run "$ROOT" --stage discovery --execute
python -m tools.operator_lab fit "$ROOT"
python -m tools.operator_lab compare "$ROOT"
# 第二份补丁在独立目录按相同参数测试后，可一起比较
python -m tools.operator_lab compare "$ROOT" runs/.operator-lab/gdn-v2
```

复盘时在原记录中写一行即可，无需采集 msProf。

> 假设与唯一改动｜主测和对照的 gain、δ、AB/BA、正向比例｜证据能解释什么｜下一步或停止条件

`compare` 对实际测到 V 的行以小数输出 `ab_median`、`ba_median`、`pos_fraction`、`p10_gain`、`p90_gain` 和 `margin`（`gain − noise_floor`）。只测 F 的留出回退行这六项均为 `null`。例如 #136 D2/V1 的 `gain=+1.63%` 低于 `δ=9.87%`，`ab=+2.56%`、`ba=-1.06%` 方向相反，正向比例 5/8，`margin≈-0.0824`。证据不足以判胜，停止沿此方案推进。

- **元数据**只在 Decode 诊断采集时观察。固定的 FULL 图包装器写入 `raw/gdn-meta-{0,1}.json`（版本 2），由 `inputs.json` 绑定。正式计时关闭 `--gdn-meta`。旧引擎没有该包装器时保留版本 1。旧档仅用同一步的布局，或同次采集内同行数且唯一的捕获布局。旧 FULL 图键保持未知，禁止从行数生成。
- **补丁**只新增 `vllm_ascend/ops/triton/gdn_decode_preprocess_trial.py`，在其中定义 `trial_gdn_decode_preprocess(packed, a, b, a_log, dt_bias, key_heads)`，返回 `(query, key, value, g, beta)`。在隔离开发副本用 `git add -N` 标记新文件后导出 `git diff --binary HEAD > v1.patch`。只执行可信补丁。构建不导入代码，执行时在临时检出中应用补丁。`--candidate` 保留给合成子图。
- **计时**以未融合的 R 做数值对照，固定提交的融合版 F 做基线和 A/A 双臂，补丁入口 V 做候选。F 和 V 分别对拍 R，检查有限值、形状、类型、输入保护和图回放。失败立即停止，诊断留在 `attempts/`。关闭试验时沿用原 R/F 对比。
- **计时外检查**仅在实际执行 V 时增加。逐卡用相同头数、头维和类型对拍 1、33、128 行，129 行只查越界拒绝。原 case 按观测到的有效 token 数、满行和一个 Padding 边界去重检查下游状态。逐卡 `rank-*.log` 中 `recurrent=skipped` 表示下游算子不可用，`recurrent=passed` 表示检查通过。合成边界不参与统计或覆盖判定。#136 原 V1 补丁只接受 8、32 行，无法通过新增边界检查，历史批次仍可只读复算。
- **复算**支持仅有 discovery 的目录，无需先写入选择结果。留出按已有 `fit → run --stage heldout --execute → fit → audit` 流程复核。冻结基线时仅测 F，留出行显示 `fallback` 和 `v_us=null`。只读 `compare` 按阶段和 case 分组，按配对降幅排序，输出 JSON，含补丁摘要、双卡命中、每次调用的微秒数、降幅和噪声地板（小数）、状态与原因。F、设备、环境、负载、图模式及计时参数须一致。主测 `repeats=20` 标注热缓存，`repeats=1` 单独比较。缺证、篡改或错配时向 stderr 报错并返回非零。结果保留 `acceptance_passed: null`。

构建时逐步核对两卡的执行链。能识别的未融合七算子链和融合预处理链还须与所选元数据的 `branch` 一致。冲突时停止构建。

版本 2 还要核对两卡的原始 `raw/anchors-*.json`、`raw/step_map.json`、`alignment.json` 及本地步号。构建时以采集目录中的启动记录、设置和登记表快照核对引擎版本及开关。对登记了两个融合开关的实现，只有 `additional_config.qwen35_gdn_decode_preprocess=true` 或 `VLLM_HUST_GDN_DECODE_PREPROCESS=1` 才允许采集结果声明命中融合。未融合采集仍可用于对照。

含实测图证据的 GDN 实验会在 `plan.json` 保留采集原件路径，并将计划和完整负载的联合摘要写入 `build_report.json`。预览、执行及导出审计会只读核对该摘要，重新从原件提取各步证据与覆盖范围。请保留原始目录。路径变更、构建回执缺失或需要更新负载时，在新目录重新构建。

#### 重算 FULL 图覆盖

以下命令针对 Qwen3.5-35B-A3B、910B2、BF16、TP2、EP 关闭、无推测的单 token Decode。逐项预览，确认设备、预算、来源和新编号后，按需去掉 `--preview` 串行采集。使用复用时，构建要指向原始目录。

```bash
for n in 3 4 8; do
  python lab.py profile "gdn-graph-$n" --phase decode --batch "$n" --input-len 1024 \
    --output-len 128 --decode-steps 32 --devices 0,1 --gdn-meta --csv --reuse-profile auto --preview
done
ROOT=runs/.operator-lab/gdn-graph
python -m tools.operator_lab build --op gdn_decode_preprocess --out "$ROOT" \
  --profile runs/gdn-graph-3 --profile runs/gdn-graph-4 --profile runs/gdn-graph-8
python - "$ROOT" <<'PYTHON'
import json, pathlib, sys
root = pathlib.Path(sys.argv[1])
for line in (root / 'workloads.jsonl').read_text().splitlines():
    case = json.loads(line)
    for occ in case['occurrences']:
        print(occ['profile'], occ['logical_step'], occ['scheduled_tokens'], case['op_rows'],
              occ.get('expected_descriptor'), occ.get('descriptor'), occ.get('graph_instance'),
              occ.get('layout_source'), occ['rank_counts'], case['route_key_id'])
for key, env in json.loads((root / 'plan.json').read_text())['route_envelopes'].items():
    print(key, env['envelope_closed'], [k for k, v in env['class_coverage'].items() if v == 'missing'])
PYTHON
```

- `step_worker.py` 仅在开启诊断时记录主模型的实际分发选择和 FULL 包装器缓存边界。`captures` 含从 1 开始的图实例序号、完整 descriptor、捕获调用数、分支和三路形状、类型、元素步长。`events` 逐逻辑步记录有效 token、选择和实际重放。图实例序号仅在同一次采集、同一 rank 内可比较。跨进程相同的图键只说明调度路径相同。
- 固定采集窗口内请求集合不变。如需验证同一实例可服务不同有效行，另以 `--batch 4 --input-len 5120` 观察长提示分块后的自然收尾。对照两卡原件的 `tail` 和 `events`，核对行数变化、descriptor 和实例序号。只记录每次缩小批量的第一个纯 Decode 步。收尾无对齐 CSV，不能计入覆盖、调用权重或性能。
- `dispatch_map` 在采集结束时用实际序列并行 padding 和调度器查询 1–128 个有效 token 的预期选择，只查 CPU 映射，不执行模型。`profile_reuse.py` 复核双卡摘要、逻辑步、实测图档位和实例关联。适配器逐步核对两卡算子行数、布局、分支及调用数。缺少重放来源时保持未知，冲突则停止。
- 版本 2 校验计划中的 `config.json` 摘要（本次 Qwen3.5-35B-A3B 为 `5e4d7f74fec2…`）、BF16、TP2、DP1、PCP1、EP 关闭、实际图档位及两卡无推测锚点。摘要只标识模型配置。调度表查询没有指定 LoRA 状态，开启 LoRA 的图仅保留诊断，不能据此证明其他行数不可达。
- 相同 descriptor 重新建图后只接受最新实例。逐步核对捕获调用总数，再按执行链归类。同一 case 的任一来源有无法识别的链，整键保留缺项。采集顺序不改变结论。
- 默认档位下，3、4 预期映射到 4，8 映射到另一键。图键按运行模式与完整 descriptor 的规范 JSON 计算摘要。有效行和 padding 类分开成为 case，同图内共享 `route_key`。`class_coverage` 区分已测、调度映射证明不可达及缺证。只测 8 时仍缺 5–7。补采项见 `build_report.json`。输入覆盖闭合后，仍须同图各类有共同赢家、留出复核并通过导出审计。推导布局、未知图键均不能用于实验策略。所有结果限进程内诊断，不授予部署或服务验收资格。

`compare` 在发现集和留出集的每行列出采集名 `profiles`、布局来源 `layout_sources` 和缺失字段 `missing_required_fields`。
其中 `step` 表示逐步实测，`capture` 表示取自匹配的建图记录，`derived` 表示显式推导，`unknown` 表示未采到步长且回放使用默认连续布局。
后两种来源的 `win` 只适用于探索性回放，不能证明真实布局下有收益。

## 3. 旧合成子图薄适配器（`replay_only`）

五类旧子图（对应 6 个适配器 ID：`gdn_chunk`、`gdn_recurrent`、`moe_router`、`rmsnorm`、`rope`、`attention`；其中 `gdn` 按阶段自动解析为 `gdn_chunk`/`gdn_recurrent`）已通过 `tools/operator_lab/adapters/subgraphs.py` 接入统一 `build` / `run` 入口：

```bash
# 多算子联合构建（--candidate 仅记录 SHA-256，build 绝不导入或执行候选代码）
python -m tools.operator_lab build \
  --op gdn rmsnorm --step 1 --candidate /path/to/trusted_candidate.py \
  --profile runs/fixed01-D3 --devices 0,1 --out runs/.operator-lab/sub01

# 仅预览或显式双卡回放
python -m tools.operator_lab run runs/.operator-lab/sub01 --devices 0,1
python -m tools.operator_lab run runs/.operator-lab/sub01 --devices 0,1 \
  --candidate /path/to/trusted_candidate.py --execute
```

构建和预览均不导入候选。若构建时指定了候选，执行时需再次传入可信文件，摘要与冻结计划一致后才会启动 worker。只测基线时，两条命令均省略 `--candidate`。多份采集按输入顺序各执行一次旧子图回放，输出的 `replays` 逐项给出结果和 `runs/.operator-replay/` 下的归档目录。该协议每轮计时一次，仅支持 `--repeats 1` 和默认阶段。

旧版合成子图计划缺少清单或执行脚本摘要，请在新目录重新运行 `build`。

> **⚠️ `replay_only` 限制**：合成子图适配器设置 `backend="tp2_synthetic"`、`replay_only=true`，仅用于只读/委托回放对比：
> - `fit` 会直接返回 `{"status": "replay_only", "export_allowed": false}`，不执行选路拟合；
> - `render --experiment` 会被硬拒绝（抛出 `ValueError`）；
> - 不能替代真实算子证据或整机验收。

## 4. Pipeline 集成命令（`lab.py pipeline replay / analyze / dispatch`）

```bash
# 复用候选绑定生成或执行 Operator Lab 回放（默认仅预览）
python lab.py pipeline replay <RUN_ID> --out runs/.operator-lab/pipe01 \
  --devices 0,1 --stage discovery --rounds 8 --repeats 20 --allow-derived-layout
python lab.py pipeline replay <RUN_ID> --out runs/.operator-lab/pipe01 \
  --devices 0,1 --stage discovery --rounds 8 --repeats 20 --allow-derived-layout --execute

# 冻结发现集选择，然后运行并复算留出批次
python lab.py pipeline analyze runs/.operator-lab/pipe01
python lab.py pipeline replay <RUN_ID> --out runs/.operator-lab/pipe01 \
  --devices 0,1 --stage heldout --rounds 8 --repeats 20 --allow-derived-layout --execute
python lab.py pipeline analyze runs/.operator-lab/pipe01

# 此例采用推导布局，仅允许导出测试策略
python lab.py pipeline dispatch runs/.operator-lab/pipe01 --test-only
```

`tools/pipeline.py` 的 `replay_result` 同时兼容旧 `scope=operator_replay` 与新 `scope=operator_lab, schema_version=1`；新格式在 `experience.py`/`history.py` 中写入/读取 `operator_replay_summary`（不再强依赖 `operator_replay_gain_by_rows`）。

## 5. B4 证据驱动场景规划器（`tools/operator_lab/planner.py`）

`tools/pipeline_matrix.py:select` 支持可选参数 `evidence_map`，在有校验通过的证据映射时替代硬编码关键词排序：

```python
from pathlib import Path
from tools import pipeline_matrix as matrix
from tools.operator_lab import planner

evidence_map = {
    "context_id": planner.context_id_for_plan(plan),
    "scenarios": {
        "D3": [
            {
                "case_id": "gdn-decode-op32",
                "baseline_weight_us": 35.06,
                "route_key": "rk-decode",
                "priority_tags": ["guard_boundary"],  # 支持 counterexample / shared_graph_conflict / guard_boundary
            }
        ],
        "D5": [
            {
                "case_id": "gdn-decode-op128",
                "baseline_weight_us": 42.32,
                "route_key": "rk-decode",
                "priority_tags": [],
            }
        ],
    },
    "uncovered_cases": [],
}
evidence_map["evidence_digest"] = planner.compute_evidence_digest(
    evidence_map["context_id"], evidence_map["scenarios"], evidence_map["uncovered_cases"]
)

entry = matrix.select(Path("runs/<RUN_ID>"), plan, limit=3, evidence_map=evidence_map)
# 返回字段包含 selection_source ("evidence" / "keyword_fallback" / "explicit")、
# covered_cases、uncovered_cases 与 evidence_summary
```

- 仅允许 `profile_matrix.FIXED` 中的固定场景（`P1–P3`、`D1–D7`）。
- 证据映射必须携带上下文和摘要，摘要包括 `uncovered_cases`。普通 live 计划未预填上下文 ID 时，按采集环境和引擎签名推导。上下文或摘要冲突会抛出 `ValueError`。
- 先排除超出引擎容量的场景，再排序。无法执行的场景记入 `skipped`，其独有用例计入 `uncovered_cases`。
- 优先级按 `(命中 priority_tags 的新覆盖案例数, 新覆盖案例 baseline_weight_us 之和)` 贪心排序；未传 `evidence_map` 时自动回退至 `controls()`（`selection_source="keyword_fallback"`）。

## 6. 模块分工

| 模块 | 职责 |
| --- | --- |
| `contracts.py` | 版本常量、有限数/样本校验、`context_id` / `case_id` / `route_key` / `variant_id` 四类键 |
| `artifacts.py` | 原子 JSON/JSONL 读写、代码摘要、清单防篡改/防符号链接、`policy_sha256` |
| `registry.py` | 静态适配器登记与确定性 `resolve(request)`（无子串匹配、冲突硬报错） |
| `sources.py` / `runner.py` | 公共 `profile_inputs` 提取与双卡 `launch_dual_rank` / 隔离执行发布 |
| `adapters/` | `gdn_decode_preprocess.py`、`mm_allreduce.py`、`subgraphs.py`（6 类旧子图 `replay_only` 薄适配器） |
| `workers/` | `gdn_preprocess_worker.py`、`mmar_lab_worker.py` |
| `planner.py` | B4 证据驱动固定 Quick 控制场景规划与摘要校验 |
| `compat/legacy.py` | 旧 `synthetic_subgraph` / `operator_replay` 只读复算与四向历史方向对比 |
| `stats.py` | 配对慢卡聚合、A/A 噪声地板、AB/BA 平衡、单卡防退化与 `min_abs_saved_us` |
| `dispatch/selector.py` | `envelope_is_closed` 判定、按 `route_key` 交集选路、冻结赢家留出复核、补测清单 |
| `dispatch/audit.py` | 从原始样本到策略及导出表的全链路复算审计 |
| `dispatch/render.py` | 只读白名单常量模块导出（拒绝 `replay_only` 与 `fixture_only` 的 `--experiment` 导出） |
| `analysis.py` / `report.py` | 两阶段幂等 `fit`（合成子图返回 `replay_only`）、`dispatch.md` 与 `explain` |
| `service.py` / `__main__.py` | 共享服务层与 `python -m tools.operator_lab` CLI |

## 7. 测试与回滚

```bash
# 运行 Operator Lab 全部离线测试
python -m unittest discover -s tests -p 'test_operator_lab*.py' -v

# 仅撤销 S4 工作区改动
git checkout -- tools/operator_lab/__main__.py \
  tools/operator_lab/adapters/__init__.py \
  tools/operator_lab/analysis.py \
  tools/operator_lab/dispatch/render.py \
  tools/operator_lab/service.py \
  tools/pipeline_matrix.py
rm -f tools/operator_lab/adapters/subgraphs.py tools/operator_lab/planner.py

# 按提交从新到旧回滚 S3 -> S2 -> S0/S1
git revert 4b2b7e2
git revert 99df84d 8e863c2
git revert c8d290c c319f71
```
