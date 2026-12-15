# 阶段错配复盘（#3，离线）

在 `c7da96c`，声明为 Prefill 的机会可以继承 Decode 计划。接手机器使用 `--use-task-workload` 会按 Decode 采集。

现在脚本会在写入和认领前校验阶段。混合发布时，给不同阶段的条目单独指定 `run_dir`。

后续运行 `test_pr1_opportunity_pool_batch_publish_filter_claim_and_dismiss` 时，原有的混合批次也触发了检查。错配的批次完整回滚，给 Prefill 条目指定独立计划后，三个机会均正常发布。此结果只验证协作流程。

## 工具改进复查（#40）

修复提交为 `2bb9b25`。本次重新运行 `python -m unittest discover -s tests -p test_opportunities_and_reports.py`，
4 项通过。其中 `test_workload_phase_checked_before_claim` 检查旧记录认领时拒绝阶段错配，
混合发布用例核对批次回滚。记录为 `tested`，后续同类实机任务中是否减少无效采集仍待观察。
