"""CLI entry point for `python -m tools.operator_lab` (S1 CPU + S2 build/run)."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from . import service
from .contracts import GdnTrial
from .probes import Budget, probe_experiment


def _replay_commands(sub):
    p_run = sub.add_parser("run", help="预览或执行双卡发现/留出批次（默认仅预览）")
    p_run.add_argument("root", type=Path)
    p_run.add_argument("--devices", help="默认沿用 build 时冻结的设备")
    p_run.add_argument("--stage", choices=("discovery", "heldout"), default="discovery")
    p_run.add_argument(
        "--candidate", type=Path, help="执行合成子图时显式指定与构建摘要匹配的可信本地候选"
    )
    p_run.add_argument("--execute", action="store_true", help="获取设备锁并实际执行双卡 worker")
    p_run.add_argument("--timeout", type=float, default=240.0)

    p_probe = sub.add_parser("probe", help="预览 GDN 独立回放补点，JSON 输出，错误退出 1")
    p_probe.add_argument("root", type=Path, help="已有 GDN discovery 的实验根目录")
    p_probe.add_argument("--max-rounds", type=int, default=1, help="补测轮数上限，默认 1")
    p_probe.add_argument("--max-points", type=int, default=1, help="新增测点总数上限，默认 1")
    p_probe.add_argument(
        "--max-card-minutes", type=float, default=8.0, help="双卡总预算，默认 8 卡分钟"
    )
    p_probe.add_argument("--execute", action="store_true", help="显式执行，默认预览且不写入")
    p_probe.add_argument(
        "--retry-failed", action="store_true", help="允许重试已记账且无数值反例的失败批次"
    )


def _build(args):
    ops = args.op[0] if len(args.op) == 1 else args.op
    if args.gdn_trial and args.patch is None:
        raise ValueError("--gdn-trial 需要 --patch")
    return service.build_experiment(
        op=ops,
        profiles=args.profiles,
        out_root=args.out,
        devices=args.devices,
        rounds=args.rounds,
        repeats=args.repeats,
        warmups=args.warmups,
        min_noise_floor=args.min_noise_floor,
        min_abs_saved_us=args.min_abs_saved_us,
        allow_derived_layout=args.allow_derived_layout,
        use_graph=not args.no_graph,
        patch_path=GdnTrial(args.patch) if args.gdn_trial else args.patch,
        step=args.step,
        candidate_path=args.candidate,
    )


def build_parser() -> argparse.ArgumentParser:
    """Define CPU planning, read-only comparison and opt-in dual-rank execution."""
    parser = argparse.ArgumentParser(
        prog="python -m tools.operator_lab",
        description="Unified operator experiment and shape dispatch framework (S1+S2).",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_demo = sub.add_parser("demo", help="生成第 10.1 节确定性 CPU 演示实验")
    p_demo.add_argument("--out", type=Path, required=True)

    p_build = sub.add_parser("build", help="从已校验采集提取并冻结实验计划（只读，不占卡）")
    p_build.add_argument("--op", nargs="+", required=True, help="算子适配器 ID（如 gdn_decode_preprocess / mm_allreduce / gdn rmsnorm）")
    p_build.add_argument("--profile", dest="profiles", action="append", type=Path, required=True)
    p_build.add_argument("--step", type=int, default=1, help="从 1 起的对齐步序号（旧子图适配器使用）")
    p_build.add_argument("--candidate", type=Path, help="可信本地 Python 文件（仅记录摘要，build 绝不导入或执行）")
    p_build.add_argument("--devices", default="0,1")
    p_build.add_argument("--out", type=Path, required=True)
    p_build.add_argument("--rounds", type=int, default=8)
    p_build.add_argument("--repeats", type=int, default=1)
    p_build.add_argument("--warmups", type=int, default=3)
    p_build.add_argument("--min-noise-floor", type=float, default=0.01)
    p_build.add_argument("--min-abs-saved-us", type=float, default=0.0)
    p_build.add_argument("--allow-derived-layout", action="store_true", help="探索性标记缺失的 stride/图键为 derived（仍禁止 --experiment 导出）")
    p_build.add_argument("--no-graph", action="store_true")
    p_build.add_argument("--gdn-trial", action="store_true", help="以固定融合版为基线测试 GDN 补丁入口，默认关闭")
    p_build.add_argument("--patch", type=Path, help="候选引擎补丁路径（mm_allreduce 和 --gdn-trial 必需）")

    _replay_commands(sub)

    p_compare = sub.add_parser("compare", help="只读复算同口径 GDN F/V 试验，分阶段输出 JSON")
    p_compare.add_argument("roots", nargs="+", type=Path)

    p_fit = sub.add_parser("fit", help="执行两阶段离线判定（发现冻结 + 留出复核）")
    p_fit.add_argument("root", type=Path)

    p_explain = sub.add_parser("explain", help="解释单个 case 的选路、噪声与共享图冲突")
    p_explain.add_argument("root", type=Path)
    p_explain.add_argument("--case", required=True, dest="case_id")

    p_audit = sub.add_parser("audit", help="从原始样本全量复算并校验产物与导出表")
    p_audit.add_argument("root", type=Path)

    p_render = sub.add_parser("render", help="导出只读白名单策略模块")
    p_render.add_argument("root", type=Path)
    group = p_render.add_mutually_exclusive_group(required=True)
    group.add_argument("--test-only", action="store_true")
    group.add_argument("--experiment", action="store_true")

    return parser


def main(argv: list[str] | None = None) -> int:
    """Emit JSON to stdout or a diagnostic to stderr, returning 1 on execution errors."""
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        if args.command == "demo":
            result = service.create_demo(args.out)
        elif args.command == "build":
            result = _build(args)
        elif args.command == "run":
            result = service.run_experiment(
                args.root,
                devices=args.devices,
                stage=args.stage,
                execute=args.execute,
                timeout_s=args.timeout,
                candidate_path=args.candidate,
            )
        elif args.command == "probe":
            result = probe_experiment(
                args.root,
                budget=Budget(
                    max_rounds=args.max_rounds,
                    max_points=args.max_points,
                    max_card_minutes=args.max_card_minutes,
                ),
                execute=args.execute,
                retry_failed=args.retry_failed,
            )
        elif args.command == "compare":
            result = service.compare_trials(args.roots)
        elif args.command == "fit":
            result = service.fit_experiment(args.root)
        elif args.command == "explain":
            result = service.explain_case(args.root, args.case_id)
        elif args.command == "audit":
            result = service.audit_experiment(args.root)
        elif args.command == "render":
            mode = "test-only" if args.test_only else "experiment"
            result = service.render_policy(args.root, mode=mode)
        else:  # pragma: no cover
            parser.error(f"未知命令: {args.command}")
            return 2
    except Exception as exc:
        print(json.dumps({"status": "error", "error": str(exc)}, ensure_ascii=False, indent=2), file=sys.stderr)
        return 1
    print(json.dumps(result, ensure_ascii=False, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
