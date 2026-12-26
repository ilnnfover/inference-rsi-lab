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

- **代码仓 (`inference-rsi-lab`)**：只保存工具代码、测试、文档与静态基线注册表（`registry/baseline.json`、`registry/upstream.json`），`/hub/` 已加入 `.gitignore`。
- **状态仓 (`inference-rsi-state`)**：保存所有动态协作状态——`opportunities/`、`tasks/`、`claims/`、`submissions/`、`verifications/`、`reviews/`、`notes/`、`counterexamples/`，以及动态晋升/淘汰台账 `registry/local.json`、`registry/rejected.json`（`catalog.read` 优先读取状态仓内文件，缺失时平滑回退到代码仓 `registry/`）。
  - `python lab.py task promote` 在独立状态仓模式下**只写入状态仓**（`hub/tasks/`、`hub/opportunities/`、`hub/registry/local.json`、`hub/registry/rejected.json`），恢复单仓单 commit 原子性，不再跨两个 Git 仓库写盘。
- **自动识别与轻量 CAS 推送**：当 `hub/`（或 `RSI_HUB_DIR`）本身是一个 Git 仓库时：
  - `python lab.py sync --pull` 自动拉取状态仓（即使代码仓处于功能分支或有未提交改动也不受阻塞）。
  - `python lab.py sync --push [-m "..."]` 自动提交并以严格 fast-forward（最多 2 次 `fetch → rebase → push`，绝不 `--force`）推送独立状态仓；拒绝向代码仓执行 `--push`。
  - 多机并行认领与晋升可直接加 `--push`：
    - `python lab.py task claim <task_id> --push` / `python lab.py opp claim <opp_id> --push`：推送前若远端已推进则自动 `fetch → rebase` 并重跑独占认领/思路查重校验，发现同任务独占冲突时立即回滚本地认领并报错，避免开卡白烧 NPU 卡时。
    - `python lab.py task promote <submission_id> --push`：将晋升任务、机会与 `hub/registry/local.json` 在状态仓内单 commit 原子推送。
