# Operator Lab（S0 + S1 + S2）

统一算子实验与 Shape Dispatch 离线框架，对应任务书 v2.1（2026-12-20）。当前分支包含 **S0（基线冻结与迁移台账）+ S1（纯 CPU 闭环）+ S2（公共采集/执行抽取、`mm_allreduce` 与 `gdn_decode_preprocess` 适配及 worker）**，不依赖 `torch`、`torch_npu`、vLLM 或 NPU 设备，不修改 `engine/`、`hub/`、`runs/` 及既有整机 Quick 脚本。

## 快速演示（纯 CPU）

在仓库根目录执行：

```bash
ROOT=runs/.operator-lab/demo01
python -m tools.operator_lab demo --out "$ROOT"
python -m tools.operator_lab fit "$ROOT"
python -m tools.operator_lab explain "$ROOT" --case demo-5
python -m tools.operator_lab audit "$ROOT"
python -m tools.operator_lab render "$ROOT" --test-only
```

预期结果（对应任务书第 10.1 节确定性样例）：
- `demo-1`（1 档）→ `v1`
- `demo-2`（2 档）→ `baseline`（改善恰好 1.0%，未严格大于噪声地板 `δ = 0.01`）
- `demo-3`、`demo-4`（4 档）→ `v2`（最差裕量 `4% > v1 的 3%`）
- `demo-5..8`（8 档）→ `baseline`（`explain --case demo-5` 同时列出 `v1@demo-5` 与 `v2@demo-8` 两处冲突）
- 命中 `3 / 8`，局部加权降幅 `2.75%`，产物标明 `acceptance_passed: null` 与 `fixture_only: true`（`render --experiment` 会拒绝导出测试夹具）。

## 模块分工

| 模块 | 职责 |
| --- | --- |
| `contracts.py` | 版本常量、有限数/样本校验、`context_id` / `case_id` / `route_key` / `variant_id` 四类键 |
| `artifacts.py` | 原子 JSON/JSONL 读写、代码摘要、清单防篡改/防符号链接、`policy_sha256` |
| `registry.py` | 静态适配器登记与确定性 `resolve(request)`（无子串匹配、冲突硬报错） |
| `compat/legacy.py` | `synthetic_subgraph`（先中位后最大）、`operator_replay`（逐轮慢卡）只读复算及四向历史方向对比 |
| `stats.py` | 唯一新口径配对慢卡聚合、A/A 噪声地板、AB/BA 平衡、单卡防退化及 `min_abs_saved_us` |
| `dispatch/selector.py` | `envelope_is_closed` 判定、按 `route_key` 交集选路、冻结赢家留出复核、补测清单 |
| `dispatch/audit.py` | 从原始样本到策略及导出表的全链路复算审计 |
| `dispatch/render.py` | 只读白名单常量模块导出（零 Lab 导入、零 IO、未知键默认回退基线） |
| `analysis.py` / `report.py` | 两阶段幂等 `fit`、`dispatch.md` 与 `explain` |
| `service.py` / `__main__.py` | 共享服务层与 `python -m tools.operator_lab` CLI |

## 测试与边界

```bash
python -m unittest discover -s tests -p 'test_operator_lab*.py' -v
```

迁移台账与 C1–C5 延后说明见 [migration.md](migration.md)。后续 S2（公共回放抽取 + `mm_allreduce` / `gdn_decode_preprocess` 试点）与 S3（Pipeline 接入）将单独评审实施。

## S2 真实采集构建与预览命令

```bash
ROOT=runs/.operator-lab/gdn01
# 严格提取（缺失动态 stride/graph_key 时保持 source_kind=unknown、envelope_closed=false）
python -m tools.operator_lab build --op gdn_decode_preprocess \
  --profile runs/opt01-D4 --profile runs/opt01-D5 --devices 0,1 --out "$ROOT"
python -m tools.operator_lab run "$ROOT" --devices 0,1

# 仅在有可用 Ascend NPU 的节点上执行探索性实测（source_kind=derived，仍禁止 --experiment 导出）
python -m tools.operator_lab build --op gdn_decode_preprocess \
  --profile runs/opt01-D4 --profile runs/opt01-D5 --devices 0,1 \
  --repeats 20 --allow-derived-layout --out "${ROOT}-explore"
python -m tools.operator_lab run "${ROOT}-explore" --devices 0,1 --stage discovery --execute
python -m tools.operator_lab fit "${ROOT}-explore"
python -m tools.operator_lab run "${ROOT}-explore" --devices 0,1 --stage heldout --execute
python -m tools.operator_lab fit "${ROOT}-explore"
python -m tools.operator_lab audit "${ROOT}-explore"
```
