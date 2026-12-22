# GDN Decode 有界补测

沿用 [Operator Lab 的构建与独立回放](README.md#2-真实-npu-算子实验build--run--fit--audit--render)。只需要已完成的双卡 `discovery` 批次，不要求先冻结选择或执行留出。首次使用在当前版本和同一设备上构建实验。只执行可信的本地补丁。

```bash
ROOT=runs/.operator-lab/gdn-boundary
python -m tools.operator_lab build --op gdn_decode_preprocess \
  --profile runs/gdn-d4 --profile runs/gdn-d2 --devices 0,1 --out "$ROOT"
python -m tools.operator_lab run "$ROOT" --stage discovery --execute

# 默认预览，不写文件、不持设备锁、不加载模型
python -m tools.operator_lab probe "$ROOT" --max-rounds 2 --max-points 2 --max-card-minutes 8
# 核对预算和实际设备后启动。中断后使用同一命令复算并继续
python -m tools.operator_lab probe "$ROOT" --max-rounds 2 --max-points 2 --max-card-minutes 8 --execute
```

## 选点范围

- 只变更独立算子输入的物理行数 `op_rows`，取 1 至 128 的合法整数。固定实验上下文、设备、候选、图回放开关、布局来源、头数、BF16、步长及已知的来源图语义。不同的实测图键不拼成同一区间。
- 复算每个测点的慢卡配对结果及 A/A 噪声线。优先处理数值或状态反例及缺图证据。可独立构造的输入按相邻结果反转、接近噪声、边界邻点、覆盖空洞排序。同级按端点生产调用次数乘单次基线微秒数之和降序，再按行数与标识消除平局。每个区间取向下取整的中点，单点及已定位到相邻整数的边界可向外探一行。新样本不产生生产权重。
- 例如 4 行退化、8 行获胜先测 6 行。6 行获胜再测 5 行，6 行退化再测 7 行。多个反转分别处理，没有单调假设。每轮在剩余点数内将不同缺口合为一个双卡批次。
- `recapture` 列出需要 [重新采集 GDN 元数据](README.md#21-gdn-增量试验) 的图键、必测类和布局缺口。无步长时默认不构造。只有在 `build` 显式允许 `--allow-derived-layout` 才可使用推导步长。独立回放不能补齐真实图覆盖。

## 预算与恢复

三个正数上限默认为 1 轮、1 个不同测点、8 卡分钟。首次执行后固定整条链的预算。每轮保存在 `ROOT/probes/round-NNNN/`，版本沿用 `operator_lab` 1。子计划的 `probe` 记录正整数轮次、预算、原因和父计划、负载、发现集选择的联合摘要。执行沿用 `run` 的双卡锁、清理与先验证再发布机制。

- stdout 输出 JSON。预览的 `next_cases` 列出下一批候选及理由，`estimated_rank_starts` 为两次进程启动，`model_starts` 为零。下一批估算依据上一个成功发现批次的卡分钟，按至少 1 秒双卡时间保留预算。超时取 240 秒和剩余双卡秒数减 0.5 秒中的较小值，保留清理时间。超时清理也按实际占用记账。
- `rounds` 列出成功批次、测点、局部降幅与噪声线（均为小数）。`card_minutes` 按双卡锁内秒数除以 30 汇总，只计补测，包含 `failed_attempts` 的成本。重复执行复核已发布批次并补齐中断的冻结，不重新启动或累加同一笔成本。
- 正常预览和停止退出 0，`stop_reason` 分别为 `null` 或 `max_rounds`、`max_points`、`max_card_minutes`、`no_new_points`、`manual_review`、`failed_attempt`。读写或执行失败退出 1，参数解析失败退出 2，错误写 stderr。失败现场保留在 `attempts/`。已记账且没有数值反例的失败需排查后在原命令追加 `--retry-failed` 才允许重试。成本未知或摘要不符时拒绝继续。
- 每轮单独冻结 `selection.json`，合成边界只回退，不修改原实验的计划、选择或留出，不用旧留出替新候选背书。发生数值或状态错误时停止并禁止从父实验再导出实验策略。已有导出文件保留原样，须停止使用并人工核查。真实覆盖或候选改变时，在新目录按 `build → run --execute → fit → run --stage heldout --execute → fit → audit` 重新冻结并采集新留出。
- `export_allowed=false` 和 `acceptance_passed=null` 表示这些探索结果仅供诊断。未测、推导或不完整证据不能判胜或用于实验策略导出。停用时保留子目录以便追溯，不再调用 `probe`。

## 完整性与超时

- 父目录的 `probe-attempts.json`（`operator_lab` 版本 1）把每轮批次编号绑定到批次计划摘要。失败清单也绑定成本和已写出的诊断。索引、目录和清单不一致时停止。普通 `run` 不能对补测子目录另行启动发现或留出。
- 同图填充和满行提出同一个独立输入时合并来源，只测一次。R/F 与 F/V 回放都记录运行环境，补测前比对父批次的版本、设备映射、运行库和融合算子摘要。旧 R/F 档缺少此记录时只允许按原接口复算，补测需新建实验。
- 截止时间从双卡上锁后开始，包含创建进程。进程创建和清理有时无法及时返回。实际超限时保留失败成本、拒绝发布测点，恢复报告显示 `budget_overrun` 和超出秒数 `budget_overrun_s`。
- 任一必测图键未闭合、数值未验证或留有数值反例，禁止从父 GDN 实验导出实验表。已测但仅处于噪声内或慢卡退化的完整对照仍按原规则回退。
