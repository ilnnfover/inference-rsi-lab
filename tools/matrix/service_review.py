"""Read-only diagnosis of #224 C8 service summaries. Never grants promotion."""

import argparse
import json
from pathlib import Path

from rsi_lab.core.service_review import review as review


def main() -> None:
    parser = argparse.ArgumentParser(
        description="只读复核已审计的 #224 C8 性能，输出 JSON，不修改基线"
    )
    parser.add_argument("directory", type=Path, help="含 plan.json 和 report.json 的服务目录")
    root = parser.parse_args().directory
    try:
        result = review(
            json.loads((root / "plan.json").read_bytes()),
            json.loads((root / "report.json").read_bytes()),
        )
        print(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False))
    except (OSError, KeyError, ValueError, TypeError, AttributeError) as exc:
        parser.error(f"请检查服务计划与报告，复核失败 {exc}")


if __name__ == "__main__":
    main()
