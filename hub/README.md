# Multi-Server Collaboration Hub (`hub/`)

本目录通过 Git 在多台服务器、多个 Agent 之间共享研发状态。每个任务、认领、提交、独立验证和经验均以**独立文件**保存，降低跨服务器并行提交时的 Git 合并冲突。

| 目录 | 文件命名 | 用途 |
|---|---|---|
| `opportunities/` | `<opportunity_id>.json` | 优化机会池：msAgent / Profiling Agent 自动或批量发布多个瓶颈机会，记录真实模型身份与跨机证据包指针 |
| `evidence/` | `<evidence_id>/{bundle.json, plan/profile/alignment/mcp.json, raw/rank0,1/*.csv(.gz)}` | 跨服务器便携 Profiling 原始证据包（小/中表自动内联或 gzip 压缩，大 trace/db 记录精确 SHA256 与外部 URI 指针） |
| `tasks/` | `<task_id>.json` | 共享优化任务定义（含 `mode`: `solo` 模式 A / `competitive` 模式 B、负载契约与锁定基线） |
| `claims/` | `<task_id>__<claim_id>.json` | 任务认领记录（含租约 `expires_at`、服务器、Agent、思路 `approach`、转交链 `transferred_from/handoff_history`） |
| `locks/` | `<task_id>.json` | 模式 A（`solo`）单文件排他锁，配合默认原子化的 `task claim` / `task transfer` / `opp claim` 防止跨服务器竞态 |
| `submissions/` | `<submission_id>/{submission.json, candidate.patch, report.json, REPORT.md}` | 候选包与全字段密码学绑定的研发报告（含分阶段贡献者真实模型身份、失败尝试与实验结果） |
| `verifications/` | `<submission_id>__<verify_id>.json` | 模式 C 独立验证记录（强绑定 `evidence_digests`、`binding_sha256` 及 L4 `attribution_binding_sha256`，自动刷新 `REPORT.md`） |
| `reviews/` | `<submission_id>__<review_id>.json` | 结构化代码审查记录（`approve`/`request_changes`/`comment`、风险与守卫检查，自动刷新 `REPORT.md` 并计入能力画像） |
| `notes/` | `<note_id>.json` | 结构化共享经验（`bottleneck`、`insight`、`dead_end`、`technique`、`handoff`、`decision`） |

所有原始 Profiler 采集与大日志保留在各服务器本地的 `runs/`（已 gitignore）；本目录只提交轻量的结构化元数据、补丁、SHA256 摘要和可迁移经验。
