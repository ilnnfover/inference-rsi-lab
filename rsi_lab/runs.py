"""Read local experiment records without a shared service."""

import hashlib
import json
from pathlib import Path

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


def summaries(root: Path):
    """Yield small local summaries once, including when looking up multiple aliases."""
    names = {
        "window.json",
        "screen.json",
        "profile.json",
        "handoff.json",
        "result.json",
        "diagnosis.json",
        "opportunities.json",
        "failures.jsonl",
        "REPORT.md",
    }
    for folder, dirs, files in root.walk():
        if len(folder.relative_to(root).parts) >= 2:
            dirs.clear()
        else:
            dirs[:] = [d for d in dirs if not d.endswith(("-traces", "-cache"))]
        for name in names.intersection(files):
            path = folder / name
            if path.is_symlink() or not path.is_file() or path.stat().st_size > 1_048_576:
                continue
            yield str(path.relative_to(root)), path.read_text(errors="replace")


def history(root: Path, query: str) -> list[str]:
    """Find local summaries, never treating a text hit as validated evidence."""
    query = query.strip().casefold()
    if not query:
        raise ValueError("请输入算子、开关或实验关键词")
    return sorted(path for path, text in summaries(root) if query in text.casefold())
