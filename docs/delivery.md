# Split-Batch 证据与宿主交付

[返回实验室首页](../README.md) · 请在仓库根目录执行命令。

确认候选已经晋升后，分别准备宿主补丁和研发证据。先核对[归档检查](#在-lab-内完成-split-batch-归档检查)和[宿主交付步骤](#将已晋升的优化交给宿主与-split-batch)。对外发布前按[协作协议](../AGENTS.md)复核共享范围，分别取得公开授权。

## 关联 Split-Batch 研发证据

为本机指定独立的 [Split-Batch](https://github.com/vLLM-HUST/vllm-ascend-split-batch-hust) 克隆。可用环境变量 `RSI_EVIDENCE_DIR` 覆盖路径。未配置时原有实验和 `explore` 流程不变。

```bash
python lab.py node init --evidence-dir "$HOME/vllm-ascend-split-batch-hust"
python lab.py evidence sync
python lab.py evidence lookup gdn-unpack
python lab.py explore --phase decode --query gdn-conv-pack
```

`sync` 在目录不存在时克隆，已有仓库须为干净的目标 main 分支，只允许快进。其余查询离线读取该克隆的 `origin/main` 快照，输出完整提交号和来源链接。`lookup` 支持 Lab ID、目标算子 ID、开关别名或历史文件名（不含扩展名），省略参数可列出全部。映射见 [registry/evidence.json](../registry/evidence.json)。核对宿主版本、硬件、形状和负载后再决定是否复测，在候选 review 中说明条件变化。服务标签取自交付索引，研发记录单列，历史结论只适用于原工况。

已完成 `verify` 或 `verify-submission` 的单项实机实验可归档，包括 Token 分歧、性能退化和噪声内结果。仅做过采集、尚未计时、回放和组合实验不适用。若需要归因，先执行 `attest`。逐卡文件默认相对实验目录解析，原归因文件在别处时给以下各命令传入相同的 `--rank-dir`。两张卡必须有各自的文件。

```bash
python lab.py evidence export d01
python lab.py evidence check d01
```

两条命令均在本地复核清单、补丁、单开关配置、逐臂测量和已有归因。在临时目录用已核对 SHA256 的目标索引脚本重建并检查 `INDEX.md`。脚本升级须先审查再更新登记指纹。预览保存在 Lab 忽略的 `.evidence/<sha256>/`，查看输出的 `preview` 文件。导出不改原实验、目标工作树或远端。

## 在 Lab 内完成 Split-Batch 归档检查

只准备本机预览时仍可用 `export` 和 `check`。要新建证据 PR，可直接用 `accept` 完成导出、复核和目标仓库检查。首次按 [Split-Batch CI](https://github.com/vLLM-HUST/vllm-ascend-split-batch-hust/blob/4b2e34decf11a04806389eb2099a455af0b49aa2/.github/workflows/ci.yml) 准备独立测试环境，可复用已有的同版本环境。

```bash
export RSI_EVIDENCE_DIR="$HOME/vllm-ascend-split-batch-hust"
SB_VENV="$HOME/.venvs/split-batch"
python lab.py evidence sync
python -m venv "$SB_VENV"
env -u PYTHONPATH "$SB_VENV/bin/pip" install 'vllm-hust-ext @ git+https://github.com/vLLM-HUST/extension-manager.git@6a26ae88acc14591817df9069b7c884dd1a4f86d'
env -u PYTHONPATH "$SB_VENV/bin/pip" install -e "$RSI_EVIDENCE_DIR[test]" build
python lab.py evidence accept d01 --venv "$SB_VENV"
```

- Lab 在临时 Git 仓库中加入待发布 JSON 与生成的索引，清空外部 Python 路径，运行目标的 Ruff 检查、格式检查、`pytest @tests/offline-checks.args` 和 `pytest -q -m "not host_tree"`。不会启动服务或推送文件。
- 成功后在预览旁生成本机 `checks.json`。新建证据 PR 时复用与提交、索引、预览和检查套件匹配的回执。更新目标版本或改变证据后重新执行 `accept`。失败的重跑会使旧回执失效。除根目录索引与研发历史 JSON 外，目标文件变化时先审查差异，再用 `split_checks.suite_hash` 核对并更新 [登记指纹](../registry/evidence.json)。
- 已有正式单算子采集时，可在 `accept` 后附加 `--serving-run <包含 completion.json 的采集目录>`。仅对已登记服务路由的映射算子，核对双宿主提交、阶段及 TP 卡数。非空补丁还需 `--host-pr`，服务端须使用对应 PR 头提交。调用目标的 `serving_sync` 只读复核数值对拍、逐卡归因和三类负载，保留各自结论。原始采集与复核报告只留本机。
- `repository_checks` 通过表示研发记录可以提交审阅。服务结果中的 `archive_validated` 只说明采集可复核，仍须检查各负载是否退化。未测项标为 `not_checked`。报告从目标规范读取 MOD 数据集与目标，不替代实际测量。仅提交研发记录时不要求另跑服务或 MOD。

**公开发布前必须审阅预览。** 仅在获准对外发布这份记录后，用 GitHub CLI 和目标仓库写权限创建草稿 PR，手动填入核对过的完整摘要。不要把这一步串入自动实验循环。

```bash
python lab.py evidence pr d01 --confirm-public-sha256 <已核对的摘要>
```

- PR 只写 `docs/optimization-history/rsi-*.json` 和 `INDEX.md`。公开内容包括双宿主提交、负载、测量统计、逐卡数值摘要和来源指纹。未关联宿主 PR 时，未映射的开关只显示摘要。私有运行编号、Agent 身份原文、路径、补丁内容、日志和原始采集均留本机。
- `archive_uri` 是清单 SHA256 的内容标识，原件仍由实验节点保存。用本机 `receipt.json` 的运行编号、清单摘要、路径和 PR 提交追溯。合并后重新 `sync` 和 `check`，命中相同内容时返回目标快照的永久链接。新归因会生成新摘要。
- 本机实验、自复验、独立复验分开登记。结果仅适用于进程内负载，`acceptance_passed` 始终为空。服务验收另按目标规范执行，不改 `ops/` 或 `DELIVERY_INDEX.json`。

新版 `rsi-research/v2` 使用 `measurement.metrics` 数组逐项记录指标名、比值、增益和噪声，避免在同一行混写度量名称与数字。旧版历史仍可查询，旧预览需重新导出和审阅。

## 将已晋升的优化交给宿主与 Split-Batch

Lab 负责研发和复验。[vllm-ascend-hust](https://github.com/vLLM-HUST/vllm-ascend-hust/tree/based/split-batch-baseline) 接收宿主实现与测试。[Split-Batch](https://github.com/vLLM-HUST/vllm-ascend-split-batch-hust) 保存结构化研发证据，按自己的规范维护正式算子交付与服务验收状态。两个目标仓库均公开，需分别审阅、授权并确认。下列命令不会合并 PR 或推进 Lab 基线。

**交付代码。** 在保存正式复验原件的机器上执行，参数为 `verify-submission --run` 的实验编号。先完成逐卡 `attest` 和 `task promote`。单 Agent 可以使用 `--allow-self` 晋升，公开记录会保留 `self`。初筛、失败、噪声内结果仍可单独归档，不能交付代码。

```bash
python lab.py host export own01
python lab.py host check own01
# 核对输出中的标题、正文、文件路径和 preview 指向的完整补丁，获准公开代码后执行
python lab.py host pr own01 --confirm-public-sha256 <宿主预览的sha256>
```

- 前两步离线执行。每步重新核对共享基线、晋升登记、后续失败、逐臂测量和双卡归因。在临时 Git 索引重建已验证的补丁，忽略工作树编辑。预览保存在 `.evidence/host/`。确认值绑定说明、基线、代码树、实验清单和补丁，不能直接填补丁摘要。
- 支持 `vllm_ascend/` 和 `tests/` 下普通 Python 文件的新增与修改。检查 `AscendConfig` 中默认关闭的布尔开关及目标文件中的属性读取。审阅时仍须确认实际分支、关闭路径无额外导入或副作用、回退条件、单测、作者与许可证，并排查私有内容。其他类型的实现需单独审查交付。
- 核对预览中的 `commit_message`。宿主要求提交包含 `Signed-off-by`。确认有权签署后，在 `host export`、`host check` 和 `host pr` 三条命令中使用相同的 `--signoff <数字ID>+<用户名>`。可用 `gh api user --jq '[.id,.login] | join("+")'` 查询当前账号。仅显式指定时写入 GitHub 的公开 noreply 地址，发布时核对登录身份。省略时生成未签署的草稿，仍需按宿主要求处理。更改签署身份须重审预览。
- `host pr` 用 GitHub CLI 在宿主仓库创建面向 `based/split-batch-baseline` 的草稿 PR，只提交已核对的源码变更。若远端分支已前移，先核对新基线并重新验证。不会覆盖冲突分支或推送 Lab 的 Git 历史。

**关联证据。** 使用上一步返回的宿主 PR 编号，示例以 `$HOST_PR` 表示。需要外部归因文件时，所有命令均加相同的 `--rank-dir`。

```bash
python lab.py evidence sync
python lab.py evidence accept own01 --host-pr "$HOST_PR" --venv "$SB_VENV"
# 审阅 JSON 并获准公开证据后执行
python lab.py evidence pr own01 --host-pr "$HOST_PR" --confirm-public-sha256 <证据预览的sha256>
```

带 `--host-pr` 时每步联网只读核对宿主 PR。仅关联打开或已合并的 PR，要求目标分支正确、唯一父提交为实验基线、完整代码树与本次补丁一致。证据记录公开开关、目标文件、PR 链接和头提交，保留实验实际使用的双宿主提交。证据合并后 `evidence sync`，用 `evidence lookup <开关>` 或 `explore --target <目标文件>` 回查。宿主合并后仍需复核基线和开关登记，避免把未合入实验基线的开关当作已启用。

**验收边界。** 按 [算子评测规范](https://github.com/vLLM-HUST/vllm-ascend-split-batch-hust/blob/main/docs/operator-benchmark-standard.md) 保留形状、负载、版本和逐卡命中范围。Lab 仅提交研发记录，不生成缺失的 L0 微基准、服务数值护栏或服务收益。正式算子交付需在 Split-Batch 核验实现归属，补齐 `ops/<operator>/` 的 README、REPORT、基准入口和证据，核对索引并更新指纹。单项服务测量按需执行，组合需重做数值与逐项归因、主测、动态压力和跨相位配对。[MOD 验收](https://github.com/vLLM-HUST/vllm-ascend-split-batch-hust/blob/main/docs/mod-acceptance-standard.md) 另按冻结协议完成五数据集和四项目标，未判定时 `acceptance_passed` 保持空值。

## 交付回查和算子建档交接

```bash
python lab.py delivery status <提交编号>
python lab.py delivery handoff <复验编号> --host-pr <宿主PR号> --operator <拟用算子ID>
python lab.py evidence sync
python lab.py delivery status <提交编号> --host-pr <宿主PR号> --evidence-pr <证据PR号>
```

第一条可离线执行，显示当前晋升判定、已登记状态、历史复验清单和冻结基线。配置证据仓后按本地 `origin/main` 回查。提供 PR 号才联网，读取目标分支、状态、宿主唯一父提交和代码树，并核对研发 JSON 的内容摘要、补丁、复验清单、宿主链接与头提交。PR 已合并、内容已进入本地快照、已映射和基线启用分别显示。未检查的项目保持空值。PR 状态不代表 CI 通过。

在正式复验节点用 `handoff` 复核宿主 PR，生成本机 `.evidence/handoff/` 下的建档输入。按目标规范逐项复核，实测后填写数值护栏与命中，保留失败和未测项。将交接材料中的 `research_source` 写入算子 `evidence.json`，便于按补丁及复验清单精确回查 `registrations`，即使尚未在 Lab 映射也能识别。交接材料不写目标仓库。Lab 的 `mapped_operators` 按开关映射，可能包含其他版本的结果。

两个 PR 合入后核实实际合并代码、目标算子归属和读取开关的位置。再按研发基线实际包含的源码调整登记、开关别名和证据映射，运行 `inventory`、`evidence lookup`、`explore`。回查不会修改基线、自动启用或判定服务与 MOD 验收。

## 官方 R11 研究验证

[共享专家门控插件示例](../examples/r11_gate/README.md)包含独立安装、工作区预览、两卡证据、回退和本地交接命令。
