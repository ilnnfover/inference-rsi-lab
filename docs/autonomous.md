# 限时自主优化

适合在一份已验证的 R11 对照窗口上连续试几个方向。每轮一个全新 CodeBuddy 会话。先在独立开发分支和可信环境里试跑。需要能通过 `python lab.py r11 plan` 校验的工作区与原件。不会自动起服务重采对照。

## 先预览，再授权

从仓库根目录运行。将示例中的工作区和窗口换成同一组合的实际路径。非 short 窗口需追加对应的 `--scenario`。

```bash
python lab.py locks
python lab.py optimize runs/control --workspace r11-off
python lab.py optimize runs/control --workspace r11-off --review --review-model glm-5.3-flash
```

第一条 optimize 只列本地计划。第二条把前五项摘要交给指定模型评议，不提供命令和写权限。模型 ID 以本机 `codebuddy --help` 为准。未指定审查模型时，选题评议沿用执行模型。

```bash
python lab.py optimize runs/control --workspace r11-off --devices 0,1 \
  --duration 8h --session-minutes 45 --out runs/night-01 \
  --model deepseek-v4.1-flash --review-model glm-5.3-flash --execute
```

执行模型默认 DeepSeek V4.1 Flash。只有提供 `--review-model` 才逐轮独立审查。两个模型均请求 max 推理强度。使用现有 CodeBuddy 登录和计费。有长时间断线需求时在 tmux 里启动。工作区决定设备，--devices 仅核对顺序。使用与原采集一致的 RSI_WORKSPACES_DIR 和共享 RSI_LOCKS_DIR。

**权限边界**　--execute 授权本机文件操作和 Bash。启动器禁止在 main、master 或游离提交下执行，并在每轮检查设备锁。实际单卡命令仍需执行者用 node.acquire_devices，双卡采集由 screen 自行加锁。文件范围、禁止发布、禁止后台任务等是提示约束，不能替代系统隔离。请在无推送权限、不含无关凭据的专用环境运行。只放可交给模型的脱敏代码和记录。

## 每轮如何决定下一步

1. 沿用 r11 plan 的双卡共同形状、累计设备时间和预算排序。当前一次任务限定一个窗口和已有热点，不自动切换模型、基线或合入候选。
2. 选首个方向。执行模型查历史与重叠，在新轮目录实现或复核独立 MOD，留下 evidence.md、代码和实验命令。输出分歧或环境问题应报告 blocked。检查实际分支、状态、回退开销与整链，固定窗口不能替代服务验收。
3. 启用审查时，独立会话只接收本轮结论、evidence.md 和本轮目录中的 Python/C++ 等源码，合计最多 64 KB 文件内容。无工具权限。pass 允许记录该轮结果，revise 将意见交还执行模型修改一次，重复要求修改或 blocked 时暂停。审查无法独立证明机器实测结果。不要把原始请求、密钥、张量或完整日志写入证据。
4. 初测 pilot 需要原生耗时、节省和噪声。超过噪声才进入独立复核。其余保留记录并换方向。done 和 failed 不重复执行。连续两次执行失败或缺证停止。没有通过模型审查的结果不会进入已完成记录。
5. 总时间包括模型推理、审查和中断。--card-minutes 可选，按双卡全程占用保守折算，例如 900 会将 8 小时缩短至 7.5 小时。单项规划成本沿用 5 卡分钟，剩余不足时停止。此处不测量真实 NPU 利用率。审查每次最多 10 分钟，受总期限约束。

## 查看与恢复

```bash
cat runs/night-01/REPORT.md
```

state.json 保存原始截止时间、组合、分支、模型、逐轮状态和试验结果。round-NNN 内查看 evidence.md、answer.txt 和可选的 review.txt。无需重选基线。Ctrl-C 或 SIGTERM 请求停止，启动器清理会话进程组。意外断电或强杀后先核对进程与设备锁。

在原命令末尾加 `--resume` 恢复，不会延长截止时间。review_pending 优先重试审查，不重跑实验。busy 表示设备占用。blocked 需先检查原因。中断的执行轮保留现场，恢复后用新目录重试。换窗口、模型、分支或预算需新建任务。长任务结束后由人复核独立证据并决定是否交付。
