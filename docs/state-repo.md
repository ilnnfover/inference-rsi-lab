# 独立协作状态仓（`inference-rsi-state`）

为避免多机/多 Agent 并行认领锁、复验租约和实验报告污染代码仓库的 `main` 历史，原 `hub/` 目录（含完整历史提交）已独立拆分到私有状态仓 [`ilnnfover/inference-rsi-state`](https://github.com/ilnnfover/inference-rsi-state)。

## 新服务器 / 已有服务器迁移步骤

在 `inference-rsi-lab` 仓库根目录执行一次即可：

```bash
# 方式 1（推荐）：直接克隆到 gitignore 忽略的 ./hub 目录
git clone https://github.com/ilnnfover/inference-rsi-state.git hub

# 方式 2：克隆到任意路径，并通过本机配置或环境变量指向它
git clone https://github.com/ilnnfover/inference-rsi-state.git /data/inference-rsi-state
python lab.py node init --hub-dir /data/inference-rsi-state
# 或导出环境变量：export RSI_HUB_DIR=/data/inference-rsi-state
```

## 工作方式变化

- **代码仓 (`inference-rsi-lab`)**：只保存工具代码、测试、文档与基线注册表（`registry/`），`/hub/` 已加入 `.gitignore`。
- **状态仓 (`inference-rsi-state`)**：保存所有 `opportunities/`、`tasks/`、`claims/`、`locks/`、`submissions/`、`verifications/`、`reviews/`、`notes/` 与 `counterexamples/`。
- **自动识别**：当 `hub/`（或 `RSI_HUB_DIR`）本身是一个 Git 仓库时：
  - `python lab.py sync --pull` 自动拉取状态仓（即使代码仓处于功能分支或有未提交改动也不受阻塞）。
  - `task claim` / `task transfer` / `opp claim` / `verify-submission` 的原子提交与推送全部只作用于状态仓。
  - 手工提交实验记录（`submit` / `note add` / `review add`）时，在 `hub/` 目录内执行 `git add && git commit && git push`。
