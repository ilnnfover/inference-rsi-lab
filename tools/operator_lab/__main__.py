"""CLI entry point for `python -m tools.operator_lab` (CPU-only in S1)."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from . import service


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m tools.operator_lab",
        description="Unified CPU-first operator experiment and shape dispatch framework (S1).",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_demo = sub.add_parser("demo", help="生成第 10.1 节确定性 CPU 演示实验")
    p_demo.add_argument("--out", type=Path, required=True)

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
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        if args.command == "demo":
            result = service.create_demo(args.out)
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
