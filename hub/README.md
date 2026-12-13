# Multi-Server Collaboration Hub (`hub/`)

本目录通过 Git 在多台服务器、多个 Agent 之间共享研发状态。每个任务、认领、提交、独立验证和经验均以**独立文件**保存，降低跨服务器并行提交时的 Git 合并冲突。

| 目录 | 文件命名 | 用途 |
|---|---|---|
| `opportunities/` | `<opportunity_id>.json` | 优化机会池：Profiling Agent 批量发布瓶颈机会，其他 Agent 筛选、原子认领并转为任务 |
| `tasks/` | `<task_id>.json` | 共享优化任务定义（含 `mode`: `solo` 模式 A / `competitive` 模式 B、负载契约与锁定基线） |
| `claims/` | `<task_id>__<claim_id>.json` | 任务认领记录（含租约 `expires_at`、服务器、Agent、思路 `approach`、转交链 `transferred_from/handoff_history`） |
| `locks/` | `<task_id>.json` | 模式 A（`solo`）单文件排他锁，配合默认原子化的 `task claim` / `task transfer` / `opp claim` 防止跨服务器竞态 |
| `submissions/` | `<submission_id>/{submission.json, candidate.patch, report.json, REPORT.md}` | 可跨机移植的候选包与自动生成的 Agent 研发报告（强绑定补丁、证据链、失败尝试与实验结果） |
| `verifications/` | `<submission_id>__<verify_id>.json` | 模式 C 独立验证记录（强绑定 `evidence_digests`、`binding_sha256` 及 L4 `attribution_binding_sha256`，并自动刷新对应 `REPORT.md`） |
| `notes/` | `<note_id>.json` | 结构化共享经验（`bottleneck`、`insight`、`dead_end`、`technique`、`handoff`、`decision`） |

所有原始 Profiler 采集与大日志保留在各服务器本地的 `runs/`（已 gitignore）；本目录只提交轻量的结构化元数据、补丁、SHA256 摘要和可迁移经验。
