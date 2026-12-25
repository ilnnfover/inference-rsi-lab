"""Read experiment files, measurement markers and parent workspace identity."""

import hashlib
import json
from pathlib import Path

from rsi_lab.core import node

SCREEN_BLOCKS = 1
MIN_CONFIRM_BLOCKS = 2


def digest(path: Path) -> str:
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def read_record(path: Path) -> dict:
    if not path.is_file():
        return {}
    data = json.loads(path.read_text())
    if not isinstance(data, dict):
        raise TypeError(f"记录格式错误 {path.name}")
    return data


def measurement_started(run: Path) -> bool:
    markers = ("arms.json", "R0.settings.json", "R0.jsonl", "R0.log", "result.json", "manifest.json")
    return any((run / name).exists() for name in markers)


def review_parent(run: Path, plan: dict) -> str | None:
    scope = run / "scope.json"
    env = plan.get("environment")
    if scope.is_symlink() or (run / "plan.json").is_symlink():
        raise ValueError("实验归属不能使用符号链接")
    if scope.is_file():
        record = read_record(scope)
        if "local_parent" not in record:
            raise ValueError("实验缺少父工作区记录")
        parent = record["local_parent"]
        if plan and plan.get("environment", {}).get("local_parent") != parent:
            raise ValueError("实验计划与父工作区记录不一致")
    elif (isinstance(env, dict) and env) or plan.get("mode") == "replay":
        # Older runs only carry their scope in the completed plan.
        parent = (env or {}).get("local_parent")
    else:
        raise ValueError("无法确认实验所属父工作区，只能保留本地草稿")
    return node.sanitize_id(parent, "父工作区") if parent is not None else None
