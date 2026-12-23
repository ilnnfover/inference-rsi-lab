"""Argument definitions for lab.py. Parsing does not start an experiment."""

import argparse
from pathlib import Path

import hub
import split_batch
from evidence import SCREEN_BLOCKS

HUB_COMMANDS = {
    "node",
    "workspace",
    "opp",
    "task",
    "submit",
    "verify-submission",
    "combine",
    "advance-baseline",
    "checkout-baseline",
    "review",
    "report",
    "capabilities",
    "note",
    "board",
    "explore",
    "evidence",
    "host",
    "delivery",
    "sync",
}


def _add_identity_args(p):
    p.add_argument("--agent", help="Agent 角色名")
    p.add_argument("--model-provider", help="真实模型提供方，如 openai/anthropic/google/deepseek")
    p.add_argument("--model-name", help="真实模型标识，如 gpt-5.4/deepseek-v4.1-flash")
    p.add_argument("--agent-harness", help="运行框架，如 codex/codebuddy/antigravity/msagent")


def _add_workload_args(parser, *, blocks_help=None):
    parser.add_argument("--batch", type=int)
    parser.add_argument("--input-len", type=int)
    parser.add_argument("--output-len", type=int)
    parser.add_argument("--decode-steps", type=int)
    parser.add_argument("--primary", choices=["ttft_s", "tpot_s", "input_tokens_per_s", "output_tokens_per_s"])
    parser.add_argument("--rounds", type=int)
    parser.add_argument("--blocks", type=int, help=blocks_help)
    parser.add_argument("--noise-floor", type=float)


def workload_from_args(args):
    """Keep omitted fields unset. The caller passes the declared phase separately."""
    values = vars(args)
    return {k: values[k] for k in hub.WORKLOAD_KEYS if k != "phase" and values[k] is not None}


def _add_node_commands(sub):
    p_node = sub.add_parser("node", help="管理本机服务器配置与本地 NPU 占用")
    node_sub = p_node.add_subparsers(dest="action", required=True)
    p_ninit = node_sub.add_parser("init", help="写入本机 node.local.json（已 gitignore）")
    p_ninit.add_argument("--node-id")
    p_ninit.add_argument("--agent-id")
    p_ninit.add_argument("--model-provider")
    p_ninit.add_argument("--model-name")
    p_ninit.add_argument("--agent-harness")
    p_ninit.add_argument("--host-vllm")
    p_ninit.add_argument("--va-base")
    p_ninit.add_argument("--runtime-python")
    p_ninit.add_argument("--runtime-env")
    p_ninit.add_argument("--model-path")
    p_ninit.add_argument("--mcp-python")
    p_ninit.add_argument("--runs-dir")
    p_ninit.add_argument("--evidence-dir")
    p_ninit.add_argument("--history-hub", dest="history_hubs", action="append",
                         help="额外只读历史 Hub 目录，可重复传入，替换本机来源列表")
    p_ninit.add_argument("--clear-history-hubs", dest="history_hubs", action="store_const", const=[])
    p_ninit.add_argument("--workspaces-dir")
    p_ninit.add_argument("--locks-dir")
    p_ninit.add_argument("--vllm-plugins")
    p_ninit.add_argument("--hardware-tag")
    p_ninit.add_argument("--npu-slots", nargs="+", help="本机可用 TP2 卡组，例如 0,1 2,3 4,5 6,7")
    node_sub.add_parser("show", help="查看当前生效的本机节点配置")
    node_sub.add_parser("slots", help="查看本机 NPU 映射与本地锁占用状态")

    p_ws = sub.add_parser("workspace", help="管理每 Agent 独立的 vllm-ascend 引擎工作区")
    ws_sub = p_ws.add_subparsers(dest="action", required=True)
    p_wsc = ws_sub.add_parser("create", help="创建干净基线工作区")
    p_wsc.add_argument("name")
    p_wsc.add_argument("--replace", action="store_true")
    ws_sub.add_parser("list", help="列出本机隔离工作区")
    p_wsr = ws_sub.add_parser("remove", help="删除隔离工作区")
    p_wsr.add_argument("name")
    p_wsr.add_argument("--force", action="store_true")


def _add_opportunity_commands(sub):
    p_opp = sub.add_parser("opp", help="优化机会池：Profiling Agent 批量发布机会，其他 Agent 浏览、认领与接手")
    opp_sub = p_opp.add_subparsers(dest="action", required=True)
    p_oa = opp_sub.add_parser("add", help="发布单个基于 Profiling 证据的优化机会")
    p_oa.add_argument("opportunity_id")
    p_oa.add_argument("--title", required=True)
    p_oa.add_argument("--phase", choices=["prefill", "decode", "both"], required=True)
    p_oa.add_argument("--target", required=True)
    p_oa.add_argument("--observation", required=True)
    p_oa.add_argument("--hypothesis", required=True)
    p_oa.add_argument("--falsifier", required=True)
    p_oa.add_argument("--method", default="")
    p_oa.add_argument("--priority", choices=hub.OPP_PRIORITIES, default="medium")
    p_oa.add_argument("--ops", nargs="*", default=[])
    p_oa.add_argument("--expected-impact", default="")
    p_oa.add_argument("--mode", choices=hub.TASK_MODES, default="solo")
    p_oa.add_argument("--run", help="关联本地 runs/<run_id> 自动提取 profile/alignment 证据摘要与 Workload")
    _add_workload_args(p_oa)
    p_oa.add_argument("--tags", nargs="*", default=[])
    _add_identity_args(p_oa)
    p_oa.add_argument("--workspace")

    p_ob = opp_sub.add_parser("publish-batch", help="一次 Profiling 分析批量发布多个优化机会（JSON 列表，附带原始 Workload）")
    p_ob.add_argument("--file", type=Path, required=True)
    p_ob.add_argument("--run", help="提取原始 Workload 与轻量摘要的本地 runs/<run_id>（不推送原始大文件）")
    _add_identity_args(p_ob)
    p_ob.add_argument("--workspace")

    p_odisc = opp_sub.add_parser("discover", help="调用 msAgent Profiler 自动发现多个优化机会并附带原始 Workload 发布至机会池")
    p_odisc.add_argument("run_name", help="已完成 profile 或 analyze 的 runs/<run_name>")
    p_odisc.add_argument("--max", dest="max_opps", type=int, default=5)
    p_odisc.add_argument("--no-publish", action="store_true", help="仅保存 runs/<run>/opportunities.json，不发布到 hub")
    p_odisc.add_argument("--workspace")
    _add_identity_args(p_odisc)

    p_ol = opp_sub.add_parser("list", help="浏览并筛选优化机会池")
    p_ol.add_argument("--status", choices=hub.OPP_STATUSES)
    p_ol.add_argument("--phase", choices=["prefill", "decode"])
    p_ol.add_argument("--priority", choices=hub.OPP_PRIORITIES)
    p_ol.add_argument("--target")
    p_ol.add_argument("--op")
    p_ol.add_argument("--query")

    p_os = opp_sub.add_parser("show", help="查看优化机会详情及关联任务")
    p_os.add_argument("opportunity_id")

    p_oc = opp_sub.add_parser("claim", help="认领优化机会（自动创建或加入关联任务，默认跨机原子推送）")
    p_oc.add_argument("opportunity_id")
    p_oc.add_argument("--task-id")
    p_oc.add_argument("--mode", choices=hub.TASK_MODES)
    p_oc.add_argument("--approach", default="")
    p_oc.add_argument("--claim-id")
    p_oc.add_argument("--workspace", default="")
    p_oc.add_argument("--devices", default="")
    p_oc.add_argument("--lease-hours", type=float, default=hub.DEFAULT_LEASE_HOURS)
    p_oc.add_argument("--local-only", action="store_true")
    p_oc.add_argument("--remote", default="origin")
    p_oc.add_argument("--branch")
    p_oc.add_argument("--agent")

    p_od = opp_sub.add_parser("dismiss", help="驳回无效/已覆盖的优化机会")
    p_od.add_argument("opportunity_id")
    p_od.add_argument("--reason", required=True)
    p_od.add_argument("--dead-end", action="store_true", help="同步写入 hub/notes dead_end 防止重复探索")
    p_od.add_argument("--agent")


def _add_task_commands(sub):
    p_task = sub.add_parser("task", help="管理共享任务（模式 A 并行 / 模式 B 竞争 / 晋升）")
    task_sub = p_task.add_subparsers(dest="action", required=True)
    p_tc = task_sub.add_parser("create", help="创建共享优化任务")
    p_tc.add_argument("task_id")
    p_tc.add_argument("--title", required=True)
    p_tc.add_argument("--mode", choices=hub.TASK_MODES, default="solo", help="solo=模式A, competitive=模式B")
    p_tc.add_argument("--phase", choices=["prefill", "decode", "both"], required=True)
    p_tc.add_argument("--target", default="")
    p_tc.add_argument("--method", default="")
    p_tc.add_argument("--hypothesis", default="")
    p_tc.add_argument("--acceptance", default="")
    _add_workload_args(p_tc, blocks_help="初筛 ABBA 组数（默认 1）")
    p_tc.add_argument("--confirm-blocks", type=int, help="复验 ABBA 组数（至少 2）")
    p_tc.add_argument("--confirm-rounds", type=int)
    p_tc.add_argument("--confirm-noise-floor", type=float)
    p_tc.add_argument("--lock-workload", action="store_true", help="即使为 solo 任务也锁定 Workload")
    p_tc.add_argument("--tags", nargs="*", default=[])
    p_tc.add_argument("--agent")
    p_tc.add_argument("--workspace")

    p_tl = task_sub.add_parser("list", help="列出任务")
    p_tl.add_argument("--status", choices=hub.TASK_STATUSES)
    p_tl.add_argument("--mode", choices=hub.TASK_MODES)
    p_tl.add_argument("--phase", choices=["prefill", "decode"])

    p_ts = task_sub.add_parser("show", help="查看任务详情、认领与提交")
    p_ts.add_argument("task_id")

    p_tcl = task_sub.add_parser("claim", help="认领任务（默认跨服务器原子抢锁，离线调试可加 --local-only）")
    p_tcl.add_argument("task_id")
    p_tcl.add_argument("--approach", default="")
    p_tcl.add_argument("--claim-id")
    p_tcl.add_argument("--workspace", default="")
    p_tcl.add_argument("--devices", default="")
    p_tcl.add_argument("--lease-hours", type=float, default=hub.DEFAULT_LEASE_HOURS)
    p_tcl.add_argument("--atomic", action="store_true", default=True, help="默认开启：通过 fetch + commit + push 原子抢锁")
    p_tcl.add_argument("--local-only", action="store_true", help="仅限离线单机调试：跳过远端原子推送（不防跨机竞态）")
    p_tcl.add_argument("--remote", default="origin")
    p_tcl.add_argument("--branch")
    p_tcl.add_argument("--agent")

    p_ttr = task_sub.add_parser("transfer", help="无缝转交活跃认领给另一 Agent/服务器并保留身份交接链（默认原子推送）")
    p_ttr.add_argument("task_id")
    p_ttr.add_argument("--from-claim", required=True, help="当前活跃认领的 claim_id")
    p_ttr.add_argument("--to-node", required=True, help="接手方服务器 node_id")
    p_ttr.add_argument("--to-agent", required=True, help="接手方 Agent 标识 agent_id")
    p_ttr.add_argument("--to-hardware", default="", help="接手方硬件标签（可选）")
    p_ttr.add_argument("--to-claim", help="接手方新 claim_id（默认 <to-node>-<to-agent>）")
    p_ttr.add_argument("--workspace", default="")
    p_ttr.add_argument("--devices", default="")
    p_ttr.add_argument("--approach", default="", help="默认继承原认领的 approach")
    p_ttr.add_argument("--lease-hours", type=float, default=hub.DEFAULT_LEASE_HOURS)
    p_ttr.add_argument("--note", default="", help="交接说明（已定位线索、下一步建议等）")
    p_ttr.add_argument("--local-only", action="store_true", help="仅限离线调试：跳过远端原子推送")
    p_ttr.add_argument("--remote", default="origin")
    p_ttr.add_argument("--branch")

    p_tren = task_sub.add_parser("renew", help="为活跃且未过期的认领续期（已过期认领禁止续期）")
    p_tren.add_argument("task_id")
    p_tren.add_argument("--claim-id", required=True)
    p_tren.add_argument("--lease-hours", type=float, default=hub.DEFAULT_LEASE_HOURS)

    p_trel = task_sub.add_parser("release", help="释放或放弃任务认领")
    p_trel.add_argument("task_id")
    p_trel.add_argument("--claim-id", required=True)
    p_trel.add_argument("--agent", help="认领时使用的 Agent 标识")
    p_trel.add_argument("--status", choices=["released", "abandoned", "submitted"], default="released")
    p_trel.add_argument("--note", default="")

    task_sub.add_parser("conflicts", help="检查跨服务器合并后的认领冲突及确定性胜出者")

    p_tcmp = task_sub.add_parser("compare", help="模式B/C：横向对比某任务的全部提交与独立验证结果")
    p_tcmp.add_argument("task_id")

    counter = task_sub.add_parser("counterexample", help="确认同一补丁的数值反例，阻止晋升与宿主交付")
    counter.add_argument("submission_id")
    counter.add_argument("--note", required=True)

    p_tpro = task_sub.add_parser("promote", help="将通过独立验证的胜出提交晋升至 registry/local.json")
    p_tpro.add_argument("submission_id")
    p_tpro.add_argument("--allow-self", action="store_true")
    p_tpro.add_argument("--require-l4", action="store_true", help="兼容旧命令，默认要求 L4 归因")
    p_tpro.add_argument("--guard", default="")
    p_tpro.add_argument("--reject-others", action="store_true")
    p_tpro.add_argument("--reason", default="")
    p_tpro.add_argument("--merged", action="store_true")


def _add_submission_commands(sub):
    p_sub = sub.add_parser("submit", help="打包本地实验的补丁、强绑定证据与自动生成的研发报告")
    p_sub.add_argument("run_name")
    p_sub.add_argument("--task", required=True)
    p_sub.add_argument("--id", dest="submission_id")
    p_sub.add_argument("--approach", default="")
    p_sub.add_argument("--claim-id")
    p_sub.add_argument("--workspace")
    _add_identity_args(p_sub)
    p_sub.add_argument("--designer-agent", help="若方案设计由另一 Agent 完成，指定其 agent_id")
    p_sub.add_argument("--designer-node", help="方案设计者所在 node_id")
    p_sub.add_argument("--designer-provider", help="方案设计者模型 provider")
    p_sub.add_argument("--designer-model", help="方案设计者真实模型名")
    p_sub.add_argument("--designer-harness", help="方案设计者 harness")
    route = p_sub.add_mutually_exclusive_group()
    route.add_argument("--pre-verify", action="store_true", help="显式声明仅提交数值通过的补丁交由他人独立验证（不附带 dev_result）")
    route.add_argument("--from-quick", action="store_true", help="复算最近一次 pipeline 预筛，通过后跳过开发 ABBA，直接交给独立验证者")
    p_sub.add_argument("--failed", action="append", default=[], help="记录失败尝试（可重复传参，如 'FP16累加 -> 误差 1e-2'）")
    p_sub.add_argument("--failed-file", type=Path, help="结构化失败尝试 JSON 列表文件")
    p_sub.add_argument("--design-notes", default="", help="设计权衡、守卫与回退说明")
    p_sub.add_argument("--takeaways", default="", help="给后续 Agent 的可迁移经验与延伸思路")
    p_sub.add_argument("--limitations", default="", help="已知局限与未覆盖工况")

    combo = sub.add_parser("combine", help="隔离验证一个或多个已晋升方案")
    combo.add_argument("ids", nargs="+")
    combo.add_argument("--run", required=True)
    combo.add_argument("--devices")
    combo.add_argument("--workspace")
    combo.add_argument("--remeasure", action="store_true", help="显式重新测量单开关，不复用独立复验")
    advance = sub.add_parser("advance-baseline", help="从已晋升独立复验或组合确认并创建研发基线")
    advance.add_argument("run")
    advance.add_argument("--workspace", required=True)
    advance.add_argument("--evidence", nargs="+", type=Path, default=[], help="组合必填。独立复验默认读取原归因")
    advance.add_argument("--confirm", action="store_true")
    advance.add_argument("--share", metavar="VERSION", help="在 hub/baselines 创建可共享清单")
    advance.add_argument("--from-workspace", help="组合实测所用的父版本工作区")
    checkout = sub.add_parser("checkout-baseline", help="在新工作区重建指定版本，保留原基线")
    checkout.add_argument("version")
    checkout.add_argument("--workspace", required=True)

    p_vs = sub.add_parser("verify-submission", help="模式C：在本机干净基线与独立 NPU 上复验他人提交")
    p_vs.add_argument("submission_id")
    p_vs.add_argument("--run", dest="run_name")
    p_vs.add_argument("--devices")
    p_vs.add_argument("--workspace")
    p_vs.add_argument("--blocks", type=int, help="复验 ABBA 组数（至少 2，锁定任务沿用预设）")
    p_vs.add_argument("--rounds", type=int)
    p_vs.add_argument("--quick-batch", type=Path, action="append", help="复算本机提交预筛目录，可重复指定")
    p_vs.add_argument("--audit", action="store_true", help="抽检暂缓候选，仍须完整复验")
    p_vs.add_argument("--recheck-reason", help="连续噪声或有效票数存疑时人工复测，说明条件变化")
    leases = p_vs.add_mutually_exclusive_group()
    leases.add_argument("--claim", action="store_true", help="通过 Git 认领复验（默认）")
    leases.add_argument("--parallel", action="store_true", help="显式允许独立并行复验，手工同步结果")
    leases.add_argument("--local-only", action="store_true", help="离线复验，手工同步结果")
    p_vs.add_argument("--lease-hours", type=float, default=6)
    _add_identity_args(p_vs)
    p_vs.add_argument("--keep-workspace", action="store_true", help="正向复验自动保留工作区，指定后其他结果也保留")


def _add_report_commands(sub):
    p_rev = sub.add_parser("review", help="记录与查看针对提交的结构化代码审查（纳入 Agent 能力画像）")
    rev_sub = p_rev.add_subparsers(dest="action", required=True)
    p_ra = rev_sub.add_parser("add", help="为指定提交添加代码审查")
    p_ra.add_argument("submission_id")
    p_ra.add_argument("--id", dest="review_id")
    p_ra.add_argument("--verdict", choices=hub.REVIEW_VERDICTS, required=True)
    p_ra.add_argument("--summary", required=True)
    p_ra.add_argument("--finding", action="append", default=[], help="可重复添加具体审查发现")
    p_ra.add_argument("--risk", choices=["low", "medium", "high"], default="low")
    p_ra.add_argument("--guard-check", choices=["pass", "warn", "fail"], default="pass")
    _add_identity_args(p_ra)
    p_rlv = rev_sub.add_parser("list", help="列出代码审查记录")
    p_rlv.add_argument("--submission")
    p_rlv.add_argument("--task")

    p_cap = sub.add_parser("capabilities", help="汇总本机实验、归因及共享研发记录，生成 Agent 能力画像")
    p_cap.add_argument("--model", help="按真实模型名或 identity_key 筛选")
    p_cap.add_argument("--agent", help="按各阶段贡献者的 agent_id 精确匹配")

    p_rep = sub.add_parser("report", help="查看、索引、刷新与核验每次提交的 Agent 研发报告")
    rep_sub = p_rep.add_subparsers(dest="action", required=True)
    p_rs = rep_sub.add_parser("show", help="查看提交的 Markdown 或 JSON 研发报告")
    p_rs.add_argument("submission_id")
    p_rs.add_argument("--json", dest="as_json", action="store_true")
    p_rl = rep_sub.add_parser("list", help="列出所有提交的研发报告索引")
    p_rl.add_argument("--task")
    p_rl.add_argument("--phase", choices=["prefill", "decode"])
    p_rl.add_argument("--verdict")
    p_rr = rep_sub.add_parser("refresh", help="将最新独立验证与 L4 归因刷新回 report.json 和 REPORT.md")
    p_rr.add_argument("submission_id")
    p_rv = rep_sub.add_parser("verify", help="密码学核验研发报告与补丁、结果、独立验证的一致性")
    p_rv.add_argument("submission_id")

    p_note = sub.add_parser("note", help="记录与检索跨 Agent 共享优化经验/死胡同/瓶颈观测")
    note_sub = p_note.add_subparsers(dest="action", required=True)
    p_na = note_sub.add_parser("add", help="新增一条结构化共享经验")
    p_na.add_argument("note_id")
    p_na.add_argument("--kind", choices=hub.NOTE_KINDS, required=True)
    p_na.add_argument("--title", required=True)
    p_na.add_argument("--body", required=True)
    p_na.add_argument("--phase", choices=["prefill", "decode", "both"], default="both")
    p_na.add_argument("--target", default="")
    p_na.add_argument("--task", default="")
    p_na.add_argument("--run", default="")
    p_na.add_argument("--tags", nargs="*", default=[])
    p_na.add_argument("--evidence", nargs="*", default=[])
    p_na.add_argument("--agent")
    p_nl = note_sub.add_parser("list", help="列出共享经验")
    p_nl.add_argument("--kind", choices=hub.NOTE_KINDS)
    p_nl.add_argument("--phase", choices=["prefill", "decode"])
    p_nl.add_argument("--target")
    p_nl.add_argument("--query")


def _add_query_commands(sub):
    sub.add_parser("board", help="多服务器/多 Agent 全局研发看板（含模式A/B/C待办队列）")

    split_batch.add_parser(sub)
    p_exp = sub.add_parser("explore", help="统一探索共享优化空间（上游/本地/死胡同/提交/经验）")
    p_exp.add_argument("--phase", choices=["prefill", "decode"])
    p_exp.add_argument("--target")
    p_exp.add_argument("--query")

    p_sync = sub.add_parser("sync", help="查看或拉取远端 Git 协作仓最新任务与经验")
    p_sync.add_argument("--pull", action="store_true", help="工作树干净时执行 git pull --rebase")
    p_sync.add_argument("--no-fetch", action="store_true")


def hub_parser():
    parser = argparse.ArgumentParser(prog="lab.py")
    sub = parser.add_subparsers(dest="cmd", required=True)
    _add_node_commands(sub)
    _add_opportunity_commands(sub)
    _add_task_commands(sub)
    _add_submission_commands(sub)
    _add_report_commands(sub)
    _add_query_commands(sub)
    return parser


def experiment_parser(description: str | None) -> argparse.ArgumentParser:
    """Construct the manual experiment parser without running any command."""
    parser = argparse.ArgumentParser(
        description=description,
        epilog="本机统一版本见 lab.py baseline --help。用 lab.py current <实验命令> 选择已批准的当前工作区。",
    )
    parser.add_argument(
        "cmd",
        choices=[
            "demo",
            "pipeline",
            "next",
            "analyze",
            "profile",
            "verify",
            "learn",
            "check",
            "doctor",
            "inventory",
            "diagnose",
            "attest",
        ],
    )
    parser.add_argument("name", nargs="?", help="唯一实验编号")
    parser.add_argument("--raw", type=Path)
    parser.add_argument("--csv", action="store_true", help="跳过 MCP，直接读取算子表")
    parser.add_argument("--phase", choices=["prefill", "decode"], default="prefill")
    parser.add_argument("--batch", type=int, default=32)
    parser.add_argument("--rounds", type=int, default=7)
    parser.add_argument("--quick", action="store_true", help="verify 仅预筛 R0 和首个 B1，不生成正式结论")
    parser.add_argument("--draft", action="store_true", help="learn 仅生成本地复盘草稿")
    parser.add_argument("--save-review", action="store_true", help="learn 将已复核的草稿保存到当前 Hub 的 notes")
    parser.add_argument("--rule", help="已复核的诊断建议")
    parser.add_argument("--gdn-meta", action="store_true", help="仅 Decode profile 采集 GDN 输入布局，默认关闭")
    parser.add_argument("--reuse-profile", metavar="RUN|auto", help="复用本机原始采集，只有 auto 在未命中时新采集")
    parser.add_argument("--preview", action="store_true", help="只检查 profile 来源与启动预算，不创建实验或锁卡")
    parser.add_argument("--profile-rounds", type=int, help="Prefill 采集请求批次，默认 5，多 token 输出限 1 批")
    parser.add_argument("--input-len", type=int, help="Prefill 输入长度（默认 1024）；Decode 可替代单档 --kv-lens")
    parser.add_argument("--output-len", type=int, help="输出长度（Prefill 默认 1，Decode 默认 64）")
    parser.add_argument(
        "--kv-lens", type=int, nargs="+", help="Decode 初始 KV 长度，默认 128 1024 4096，各自独立编号"
    )
    parser.add_argument("--decode-steps", type=int, help="单批连续 Decode 采集步数，默认 min(32, output_len-1)")
    parser.add_argument("--blocks", type=int, default=SCREEN_BLOCKS, help="开发初筛 ABBA 组数（默认 1）")
    parser.add_argument("--noise-floor", type=float, default=0.01)
    parser.add_argument(
        "--primary", choices=["ttft_s", "tpot_s", "input_tokens_per_s", "output_tokens_per_s"]
    )
    parser.add_argument("--msagent", action="store_true", help="采集分析后调用已配置的 msAgent Profiler 做单目标诊断")
    parser.add_argument("--discover", action="store_true", help="采集分析后调用 msAgent 自动发现多个优化机会并发布到机会池")
    parser.add_argument("--evidence", type=Path, help="逐卡归因 JSON")
    parser.add_argument("--workspace", help="使用本机隔离引擎工作区（workspaces/<id>/engine）")
    parser.add_argument("--agent", help="覆盖本轮记录的 Agent 标识")
    parser.add_argument("--task", help="关联 hub/tasks 中的共享任务编号")
    parser.add_argument("--claim-id", help="核对 profile 使用的认领编号")
    parser.add_argument("--use-task-workload", action="store_true", help="profile 时直接套用 --task 锁定的 Workload 参数")
    parser.add_argument("--devices", help="覆盖本轮 TP2 逻辑设备号，例如 2,3")
    parser.add_argument("--share-note", action="store_true", help="learn 时同步写入 hub/notes 共享经验")
    return parser


def history_parser():
    parser = argparse.ArgumentParser(description="只读查询一次采集对应的历史经验")
    parser.add_argument("run")
    parser.add_argument("--task", help="仅为本次查询补充任务编号，不改变采集或认领")
    parser.add_argument("--limit", type=int, default=10)
    return parser


def baseline_args(argv: list[str]) -> argparse.Namespace:
    """Parse local baseline requests. Invalid combinations exit with status 2 before access."""
    parser = argparse.ArgumentParser(
        prog="lab.py baseline", description="本机统一研发版本。默认只读 JSON 预览，缺证保留旧版本。"
    )
    sub = parser.add_subparsers(dest="action", required=True)
    sub.add_parser("status", help="检查唯一当前版本、启用开关与上一版本")
    coverage = sub.add_parser(
        "coverage", allow_abbrev=False, help="只读比较同版本双卡实测图、算子分支和输出，不生成审批摘要"
    )
    coverage.add_argument("reference", help="关闭侧诊断编号")
    coverage.add_argument("candidate", help="开启侧诊断编号")
    rollback = sub.add_parser(
        "rollback", allow_abbrev=False, help="退回最近通过复核的祖先，保留所有工作区"
    )
    plan = sub.add_parser(
        "plan",
        allow_abbrev=False,
        help="复核已完成的独立复验或组合，不自动补测",
        epilog="受阻单项可查看 originals 和 scope_gaps。历史计数不能代替当前准入，缺证不生成审批摘要。",
    )
    for command in (plan, rollback):
        command.add_argument("--approve", metavar="SHA256", help="用户明确批准后，给出本次预览摘要")
    plan.add_argument("ids", nargs="+", help="当前父版本上的提交编号")
    plan.add_argument("--workspace", required=True, help="新建本机工作区名称")
    plan.add_argument("--devices", default="0,1", help="复核双卡逻辑设备，默认 0,1")
    plan.add_argument("--run", help="指定原独立复验或已完成的组合实测编号")
    plan.add_argument(
        "--evidence", nargs="+", default=[], help="组合目录内每个开关的归因 JSON 文件名"
    )
    plan.add_argument("--profile", help="可选，指定新编号。切换前采集一次，切换后诊断并发现机会")
    plan.add_argument("--max-starts", type=int, default=0, help="批准的采集启动预算，默认 0")
    plan.add_argument("--max-card-minutes", type=int, default=0, help="双卡采集卡分钟上限，默认 0")
    args = parser.parse_args(argv)
    if args.action == "plan":
        if len(set(args.ids)) != len(args.ids) or (len(args.ids) == 1 and args.evidence):
            parser.error("提交不得重复，单开关只复核原独立归因")
        if min(args.max_starts, args.max_card_minutes) < 0:
            parser.error("预算不能为负")
    return args
