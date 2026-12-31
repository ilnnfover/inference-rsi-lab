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

## 复查和重复失败提案

在候选工作树运行以下命令，用相同的[入口测试](../tests/test_experiment_scope.py)对照 `learn --draft` 和 `learn --save-review`。仅操作临时目录，不调用模型和设备。

```bash
before=$(mktemp -d)
git archive 56ea45d | tar -x -C "$before"
cp tests/test_rsi.py "$before/tests/"
(cd "$before" && python -m unittest tests.test_rsi -q)
python -m unittest tests.test_rsi -q
```

旧版有 5 项失败。换卡、换节点、调换 rank、换父版本、缺映射、换测量协议或缺任一侧清单都可能被误判可比。旧版还接受冲突的节点声明，混用异组失败和撤回记录。修复后 19 项通过。同组仅更换验证者、工作区、模型挂载路径和补丁仍可复查。不同任务的不同补丁在同组内仍可触发一次提案。

新旧提案键只在同组内去重。已有草稿、共享记录和原始回执无需迁移，只有显式保存才更新对应复盘。回退时撤销修复提交，保留原件和草稿。旧版无法识别新键，回退期间请人工核对工况与撤回记录。

## 选题、历史与确认预算

在候选工作树执行以下 Bash 命令。旧版仅复制同一份合成夹具和消费者测试，预期出现失败断言。新版应全部通过。测试使用临时目录，不访问部署的 Hub、设备或模型。

```bash
before=$(mktemp -d)
git archive 3e59a14 | tar -x -C "$before"
cp tests/{scope_fixture,test_opportunity,test_scope_consumers}.py "$before/tests/"
(cd "$before" && python -m unittest tests.test_opportunity tests.test_scope_consumers -v)
python -m unittest tests.test_opportunity tests.test_scope_consumers tests.test_experiment_scope tests.test_history_refs -v
```

| 场景 | 3e59a14 | 修复后 |
| --- | --- | --- |
| 采集与 R0 同为 3/4 或同为 0/5 | 两格接受 | 两格接受 |
| 3/4 与 0/5 交叉 | 两格误用 | 两格排除，显式选择说明 physical |
| 较新的异组对照 | 覆盖本组 | 选较早的本组 |
| 仅有异组、双方缺映射 | 仍有预算 | missing_matched_r0，无数值预算 |
| 换卡后沿用预测、试验 | 参与校准和选题 | 校准条数为零，拒绝旧绑定 |
| 同卡、同候选、同配置连续两次噪声 | paused | paused |
| 3/4 独立复验与 0/5 自验，均在噪声内 | 只展示独立复验，paused | 双向可见两条，retest 和 defer，独立样本 1，计划启动 0 |
| 同卡切换基线开关 | paused | retest 和 defer，计划启动 0 |
| 两条旧噪声缺可核验映射 | paused | 两条工况未知，inspect，计划启动 0 |

新复验 v5 在原记录中仅增加 `execution` 和 `execution_sha256`。增量字段与原记录的节点、硬件、基线提交、候选和负载合并后，连同计划、环境和协议相关摘要核对。旧复验可由同名本机计划及 `evidence_digests.files["plan.json"]` 核实，私有父目录不参与跨域查找。原件与旧回执均不回写。

历史按完整工况保留各组观测，在组内按原有证据优先级和方法压缩。相同清单的本机与 Hub 副本展示一次。每条最多 240 字符，默认提示最多 3 条。自验不增加独立票数，缺证不增加启动。回退代码无需迁移历史数据，旧版本按原逻辑忽略新增字段。
