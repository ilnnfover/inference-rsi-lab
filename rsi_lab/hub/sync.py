"""Lightweight fast-forward CAS sync for the standalone Git state repository."""

import subprocess
import sys
from pathlib import Path


def _hub():
    return sys.modules["rsi_lab.hub"]


def is_standalone_state_repo(hub_root=None) -> bool:
    """Return True when hub_root is an independent Git state repository (hub/.git)."""
    hub = _hub()
    base = Path(hub_root) if hub_root else hub.HUB
    return (base / ".git").exists() and base.resolve() != hub.ROOT.resolve()


def state_registry_dir(hub_root=None) -> Path | None:
    """Return hub/registry inside a standalone state repo, or None otherwise."""
    hub = _hub()
    base = Path(hub_root) if hub_root else hub.HUB
    return (base / "registry") if is_standalone_state_repo(base) else None


def _git(repo: Path, *args: str) -> subprocess.CompletedProcess:
    return subprocess.run(
        ["git", "-C", str(repo), *args],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        check=False,
    )


def _git_checked(repo: Path, *args: str) -> str:
    proc = _git(repo, *args)
    if proc.returncode != 0:
        detail = (proc.stderr or proc.stdout).strip()
        raise ValueError(f"Git 命令失败 (git {' '.join(args)}): {detail}")
    return proc.stdout


def _is_non_fast_forward(stderr: str) -> bool:
    lower = (stderr or "").casefold()
    return any(
        token in lower
        for token in ("non-fast-forward", "fetch first", "rejected", "failed to push some refs")
    )


def sync_state(
    hub_root=None,
    *,
    fetch: bool = True,
    pull: bool = False,
    push: bool = False,
    message: str = "",
    paths: list[str] | None = None,
    validate_after_rebase=None,
    max_retries: int = 2,
) -> dict:
    """Fetch, pull, or fast-forward CAS push the standalone collaboration state repository."""
    if type(max_retries) is not int or max_retries < 0:
        raise ValueError("max_retries 必须为非负整数")
    hub = _hub()
    base = Path(hub_root) if hub_root else hub.HUB
    separate_state = is_standalone_state_repo(base)
    target_repo = base if separate_state else hub.ROOT

    if not push:
        if fetch:
            _git_checked(target_repo, "fetch", "origin")
        if pull:
            if _git_checked(target_repo, "status", "--porcelain").strip():
                raise ValueError("当前协作仓存在未提交改动，请先提交或暂存后再 --pull")
            _git_checked(target_repo, "pull", "--rebase")
        return {
            "hub_repo": str(target_repo),
            "separate_state": separate_state,
            "pushed": False,
        }

    if not separate_state:
        raise ValueError("--push 仅支持独立状态仓（hub/.git），代码仓请走正常分支与 PR 流程")

    branch = _git_checked(target_repo, "rev-parse", "--abbrev-ref", "HEAD").strip()
    if not branch or branch == "HEAD":
        raise ValueError("状态仓当前处于分离 HEAD 状态，无法执行 --push")

    if paths:
        _git_checked(target_repo, "add", "--", *paths)
    else:
        _git_checked(target_repo, "add", "-A")

    created_commit = False
    if _git(target_repo, "diff", "--cached", "--quiet").returncode != 0:
        commit_msg = message.strip() or "sync(state): update hub state"
        _git_checked(target_repo, "commit", "-m", commit_msg)
        created_commit = True

    attempts = 0
    last_err = ""
    for attempt in range(1, max_retries + 2):
        attempts = attempt
        if fetch or attempt > 1:
            _git_checked(target_repo, "fetch", "origin", branch)
            ahead_raw = _git_checked(target_repo, "rev-list", "--count", f"HEAD..origin/{branch}").strip()
            if int(ahead_raw or "0") > 0:
                rebase = _git(target_repo, "rebase", f"origin/{branch}")
                if rebase.returncode != 0:
                    _git(target_repo, "rebase", "--abort")
                    if created_commit:
                        _git(target_repo, "reset", "--hard", f"origin/{branch}")
                    raise ValueError(
                        "远端状态仓存在并发写入冲突，已中止推送并回滚本地未推送提交；请先执行 `python lab.py sync --pull` 排查"
                    )
                if validate_after_rebase is not None:
                    try:
                        validate_after_rebase()
                    except Exception:
                        if created_commit:
                            _git(target_repo, "reset", "--hard", f"origin/{branch}")
                        raise

        pushed = _git(target_repo, "push", "origin", branch)
        if pushed.returncode == 0:
            head_sha = _git_checked(target_repo, "rev-parse", "HEAD").strip()
            return {
                "hub_repo": str(target_repo),
                "separate_state": True,
                "pushed": True,
                "committed": created_commit,
                "branch": branch,
                "commit": head_sha,
                "attempts": attempts,
            }
        last_err = (pushed.stderr or pushed.stdout).strip()
        if not _is_non_fast_forward(last_err) or attempt > max_retries:
            raise ValueError(
                f"状态仓 fast-forward 推送失败（第 {attempt} 次，未强制覆盖）: {last_err}"
            )

    raise ValueError(f"状态仓 fast-forward 推送失败（共 {attempts} 次）: {last_err}")
