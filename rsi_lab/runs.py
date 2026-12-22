"""Read experiment files, measurement markers and parent workspace identity."""

import hashlib
import json
from pathlib import Path

import node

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


def relocated(plan: dict, source: str | Path) -> dict:
    """Relocate only the rebuilt combination workspace. Reject independent trials."""
    if "combination" not in plan:
        raise ValueError("独立复验须使用原工作区")
    return dict(plan, environment=dict(plan["environment"], source=str(source)))


def profile_plan(plan: dict, rec: dict, arm: str, settings: dict) -> dict:
    """Return a single untimed profile plan bound to its measurement and arm."""
    return dict(
        plan,
        baseline=settings,
        profile_rounds=1,
        sweep="l4-" + rec["run_id"],
        capture_for=rec["run_id"],
        activation_arm=arm,
        purpose="only post-measurement per-rank attribution, never an ABBA sample",
        original_manifest_sha256=rec["manifest_sha256"],
        original_result_sha256=rec["result_sha256"],
    )


def check_round(ref: dict, trial: dict, plan: dict) -> None:
    """Raise ValueError if the captured prompt, batch or ordered output differs from R0."""
    if not (
        trial["prompt_sha256"] == ref["prompt_sha256"]
        and trial["round"] == ref["round"] == 0
        and trial["batch"]
        == ref["batch"]
        == plan["batch"]
        == len(trial["requests"])
        == len(ref["requests"])
        and all(
            x["tokens"] == y["tokens"] and len(x["tokens"]) == plan["output_len"]
            for x, y in zip(trial["requests"], ref["requests"], strict=True)
        )
    ):
        raise ValueError("归因采集与 R0 首轮输入、请求数或输出不一致")
