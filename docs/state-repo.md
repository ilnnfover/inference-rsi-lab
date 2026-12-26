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
- **状态仓 (`inference-rsi-state`)**：保存所有动态协作状态——`opportunities/`、`tasks/`、`claims/`、`submissions/`、`verifications/`、`reviews/`、`notes/`、`counterexamples/`，以及单实体单文件的动态晋升/淘汰台账 `registry/local/<id>.json`、`registry/rejected/<id>.json`（兼容读取旧单文件 `hub/registry/{local,rejected}.json`）。
  - 独立状态仓激活时，`catalog.read("local" | "rejected")` **物理单源只读状态仓**，不再回退读代码仓 `registry/local.json`。
  - `python lab.py task promote` 只写入状态仓（`hub/tasks/`、`hub/opportunities/`、`hub/registry/local/<id>.json`、`hub/registry/rejected/<id>.json`），多机并发晋升不同任务零文本冲突。
- **自动识别与轻量 CAS 推送**：当 `hub/`（或 `RSI_HUB_DIR`）本身是一个 Git 仓库时：
  - `python lab.py sync --pull` 自动拉取状态仓（即使代码仓处于功能分支或有未提交改动也不受阻塞）。
  - `python lab.py sync --push [-m "..."]` 提交并以严格 fast-forward（最多 2 次 `fetch → rebase → push`，绝不 `--force`）推送独立状态仓；拒绝向代码仓执行 `--push`。
  - 全部高频写入口均支持 `--push`：`task claim`、`opp claim`、`task release`、`task promote`、`submit`、`verify-submission`、`attest`、`review add`、`note add`。
    - 写入口带 `--push` 时，写前先校验状态仓无无关未提交改动、仅精确暂存本次写入路径；若遇并发冲突或 `rebase` 后校验失败（如 `solo` 抢占、`competitive` 同思路重复、同任务并发晋升），**仅回滚本次创建的单个 commit（`pre_head`）**，绝不误删无关文件或前序未推送提交。
