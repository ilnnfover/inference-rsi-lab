# 离线核对实验工况

在仓库根目录运行 `python -m unittest discover -s tests -p 'test_experiment_scope.py' -v`。合成计划只在内存构造，无需模型、NPU、Hub 或当前节点配置。

[scope](../rsi_lab/core/experiment_scope.py) 只处理已校验的计划快照。读取者负责校验原件摘要和私有父版本边界。保留节点、硬件、按 TP rank 排列的物理卡、提交和精度标识，其余设置只比较规范化摘要。模型依据配置文件摘要及权重大小、修改时间，不能据此证明权重逐字节相同。基线开关取运行时下发的 `baseline`，工作区路径和验证者身份不参与。公开基线在计划中省略 `local_parent`。

`compare(a, b)` 对比两份工况，`matched` 仅在 `differences` 与 `missing` 均为空时成立。R0 还须通过原件和同源检查。历史可展示差异和缺证，独立性另按复验记录判定。重复噪声另用 `repeat=True` 核对候选和测量协议。

| 单独变动 | R0 工况预期 | 重复噪声工况预期 |
| --- | --- | --- |
| 不变、仅工作区或挂载路径、验证者、未选卡变化 | 匹配 | 匹配 |
| 逻辑 0/1 的物理 3/4 换成 0/5 或 4/3 | 差异 physical | 同左 |
| 同号卡换节点 | 差异 node | 同左 |
| 引擎提交、宿主提交、父版本、实际开关 | 分别为 base、host、parent、baseline | 同左 |
| 模型、精度、并行、图、引擎其他选项 | 分别为 model、dtype、parallel、graph、engine | 同左 |
| 输入长度或运行时插件 | 分别为 workload、runtime | 同左 |
| 候选补丁、测量轮数或 ABBA 协议 | 匹配 | 差异 candidate 或 protocol |
| 任一方或双方缺少映射 | 缺证 physical | 同左 |
| 双卡重复、节点或硬件声明与快照冲突 | 拒绝 | 拒绝 |
