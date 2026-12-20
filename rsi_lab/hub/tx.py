"""Rollback for single-writer Hub updates."""

from collections.abc import Callable, Mapping
from pathlib import Path
from tempfile import NamedTemporaryFile


def _snapshot(path: Path) -> bytes | None:
    try:
        return path.read_bytes()
    except FileNotFoundError:
        return None


def _restore(path: Path, original: bytes | None) -> None:
    if _snapshot(path) == original:
        return
    if original is None:
        path.unlink(missing_ok=True)
        return
    with NamedTemporaryFile(dir=path.parent, delete_on_close=False) as tmp:
        tmp.write(original)
        tmp.close()
        Path(tmp.name).replace(path)


def commit_json_writes(
    writes: Mapping[Path, object], *, writer: Callable[[Path, object], None]
) -> None:
    """Write in order. On failure, restore original bytes and note any unrestored paths."""
    before = {path: _snapshot(path) for path in writes}
    attempted: list[Path] = []
    try:
        for path, payload in writes.items():
            attempted.append(path)  # The writer can fail after replacing the file.
            writer(path, payload)
    except BaseException as error:
        for path in reversed(attempted):
            try:
                _restore(path, before[path])
            except BaseException as failure:
                error.add_note(f"未恢复 {path}（{failure}）")
        raise
