"""Publish reviewed code and evidence to separate GitHub repositories as drafts."""

import ast
import hashlib
import json
import re
import subprocess
import tempfile
from pathlib import Path

from rsi_lab.core import catalog
from rsi_lab import hub

HOST = "vLLM-HUST/vllm-ascend-hust"
BASE = "based/split-batch-baseline"


def github(repo, endpoint, **body):
    cmd = ["gh", "api", "--hostname", "github.com", f"repos/{repo}/{endpoint}"]
    if body:
        cmd.extend(["--method", "POST", "--input", "-"])
    return json.loads(subprocess.check_output(cmd, input=hub.canonical_bytes(body) if body else None))


def draft(api, repo, branch, base_ref, commit, files, title, body, expected_tree=None, *, commit_message=None):
    """Only create fresh refs from the target's own base, never push local Git objects."""
    base = api(f"commits/{base_ref}")
    if base["sha"] != commit:
        raise ValueError("目标分支已更新，请核对基线并重新验证")
    tree = api(
        "git/trees",
        base_tree=base["commit"]["tree"]["sha"],
        tree=[
            {"path": name, "mode": "100644", "type": "blob", "content": content}
            for name, content in files.items()
        ],
    )["sha"]
    if expected_tree and tree != expected_tree:
        raise ValueError("远端代码树与预览不一致")
    refs = api(f"git/matching-refs/heads/{branch}")
    ref = next((r for r in refs if r["ref"] == f"refs/heads/{branch}"), None)
    if ref:
        head = ref["object"]["sha"]
        existing = api(f"git/commits/{head}")
        if existing["tree"]["sha"] != tree or [p["sha"] for p in existing["parents"]] != [commit]:
            raise ValueError("已有同名分支，内容或父提交冲突")
        if commit_message and existing["message"].rstrip("\n") != commit_message:
            raise ValueError("已有同名分支的提交说明或签署身份与预览不一致")
    else:
        head = api("git/commits", message=commit_message or title, tree=tree, parents=[commit])["sha"]
        api("git/refs", ref=f"refs/heads/{branch}", sha=head)
    prs = api(f"pulls?state=all&base={base_ref}&head={repo.split('/')[0]}:{branch}")
    pr = (
        prs[0]
        if prs
        else api(
            "pulls",
            title=title,
            head=branch,
            base=base_ref,
            body=body,
            draft=True,
        )
    )
    if pr["head"]["sha"] != head or pr["base"]["ref"] != base_ref or pr["state"] != "open":
        raise ValueError("PR 回读不匹配")
    return {"url": pr["html_url"], "number": pr["number"], "head": head, "state": pr["state"]}


def host_api(endpoint, **body):
    return github(HOST, endpoint, **body)


def code_tree(engine, base, patch, flag, target):
    """Build from committed host objects in a disposable index. Ignore working copies."""
    with tempfile.TemporaryDirectory() as tmp:
        subprocess.run(["git", "clone", "-q", "--bare", "--shared", engine, tmp], check=True)

        def git(*args, data=None):
            return subprocess.check_output(["git", "-C", tmp, *args], input=data)

        git("read-tree", base)
        git("apply", "--cached", "-", data=patch)
        if git("diff", "--cached", "--binary", base) != patch:
            raise ValueError("应用后的宿主补丁与提交不一致")
        files = {}
        rows = iter(git("diff", "--cached", "--raw", "--no-renames", "-z", base).split(b"\0")[:-1])
        for row in rows:
            raw_name = next(rows)
            if row.split()[1] != b"100644" or row.split()[-1] not in (b"A", b"M"):
                raise ValueError("仅交付普通源码文件的新增与修改")
            name = raw_name.decode()
            if not re.fullmatch(r"(vllm_ascend|tests)/[\w./-]+\.py", name) or set(
                Path(name.lower()).parts
            ) & {"data", "datasets", "results", "evidence", "receipts", "runs", "traces"}:
                raise ValueError(f"宿主交付范围外的文件 {name}")
            files[name] = git("show", ":" + name).decode()
        tree = git("write-tree").decode().strip()

    config = ast.parse(files.get("vllm_ascend/ascend_config.py", ""))
    fields = [
        field
        for cls in config.body
        if isinstance(cls, ast.ClassDef) and cls.name == "AscendConfig"
        for field in cls.body
        if isinstance(field, ast.AnnAssign) and isinstance(field.target, ast.Name) and field.target.id == flag
    ]
    target_code = ast.parse(files.get("vllm_ascend/" + target, ""))
    reads_flag = any(
        isinstance(n, ast.Attribute) and isinstance(n.ctx, ast.Load) and n.attr == flag
        for n in ast.walk(target_code)
    )
    if (
        len(fields) != 1
        or ast.unparse(fields[0].annotation) != "bool"
        or not isinstance(fields[0].value, ast.Constant)
        or fields[0].value.value is not False
        or not reads_flag
    ):
        raise ValueError("缺少默认关闭的宿主开关或目标调用点")
    return tree, files


def prepare(engine, run, record):
    plan = json.loads((run / "plan.json").read_bytes())
    sid = plan.get("verification_of")
    if not sid or plan["environment"].get("local_parent") or record["verdict"] != "verified_faster":
        raise ValueError("宿主交付需要共享基线上的正式复验与逐卡归因")
    sub, task, passing, path = hub.promotion_evidence(sid, hub.HUB, allow_self=True, runs_dir=run.parent)
    pin = catalog.read("baseline")
    item = catalog.promotions().get(sid, {})
    flag = sub["flag"]
    level = record["provenance"]["verification"]
    if (
        pin["repository"] != f"https://github.com/{HOST}.git"
        or pin["branch"] != BASE
        or record["host_commits"] != {"vllm": pin["host"], "vllm-ascend": pin["development"]}
        or sub["base_commit"] != pin["development"]
        or sub["host_commit"] != pin["host"]
    ):
        raise ValueError("宿主仓库、分支或双宿主基线与复验不匹配")
    keys = ("submission_id", "task_id", "base_commit", "patch_sha256", "workload_sha256", "target", "phase")
    if (
        sub.get("schema_version", 0) < 3
        or sub["phase"] != record["workload"]["phase"]
        or task.get("promoted_submission") != sid
        or item.get("patch_only") is not True
        or item.get("flags") != [flag]
        or not re.fullmatch(r"qwen35_[a-zA-Z0-9_]+", flag)
        or any(item.get(k) != sub[k] for k in keys)
        or level != item.get("verification_level")
        or level != task.get("verification_level")
    ):
        raise ValueError("需要与当前提交、复验级别一致的晋升登记")
    if not any(
        v["verify_id"] in item["verifications"]
        and v["manifest_sha256"] == record["manifest_sha256"]
        and v["environment_sha256"] == record["provenance"]["environment_sha256"]
        and v["workload_sha256"] == record["workload_sha256"]
        and v["result_sha256"] == record["provenance"]["result_sha256"]
        and v["attribution_sha256"] == record["attribution"]["sha256"]
        for v in passing
    ):
        raise ValueError("本次复验与晋升证据不匹配")
    patch = path.read_bytes()
    sha = hashlib.sha256(patch).hexdigest()
    if not patch or sha != sub["patch_sha256"] or sha != record["provenance"]["patch_sha256"]:
        raise ValueError("宿主交付需要同一份已复验的非空补丁")
    tree, files = code_tree(engine, sub["base_commit"], patch, flag, sub["target"])
    proposal = {
        "repository": HOST,
        "base_ref": BASE,
        "base": sub["base_commit"],
        "tree": tree,
        "flag": flag,
        "target": sub["target"],
        "patch_sha256": sha,
        "manifest_sha256": record["manifest_sha256"],
        "title": f"[Perf][Ascend] Add opt-in {flag}",
        "body": (
            f"### What this PR does / why we need it?\nOpt-in {sub['phase']} candidate. "
            f"Patch SHA256 `{sha}`.\n\n"
            f"### Does this PR introduce _any_ user-facing change?\n"
            f"Set `additional_config.{flag}` to enable. Default off.\n\n"
            f"### How was this patch tested?\nIn-process ABBA ({level}), token comparison "
            f"and per-rank attribution. Manifest SHA256 `{record['manifest_sha256']}`. "
            "Service and MOD acceptance remain unassessed."
        ),
    }
    return proposal, patch, files


def host_message(flag, signoff):
    message = f"perf: add opt-in {flag} on Ascend"
    if signoff is None:
        return message
    match = re.fullmatch(r"[1-9][0-9]*\+([A-Za-z0-9](?:[A-Za-z0-9-]{0,37}[A-Za-z0-9])?)", signoff)
    if not match:
        raise ValueError("签署身份请填写 GitHub 数字 ID+用户名，勿输入个人邮箱")
    return f"{message}\n\nSigned-off-by: {match[1]} <{signoff}@users.noreply.github.com>"


def authenticated_signer():
    user = json.loads(subprocess.check_output(["gh", "api", "--hostname", "github.com", "user"]))
    return f"{user['id']}+{user['login']}"


def deliver(engine, run, record, cache, action, confirm, *, signoff=None):
    proposal, patch, files = prepare(engine, run, record)
    proposal["commit_message"] = host_message(proposal["flag"], signoff)
    sha = hub.canonical_sha256(proposal)
    preview = cache / "host" / sha / "candidate.patch"
    if action == "export":
        preview.parent.mkdir(parents=True, exist_ok=True)
        if not preview.exists():
            with preview.open("xb") as stream:
                stream.write(patch)
    if preview.is_symlink() or not preview.is_file() or preview.read_bytes() != patch:
        raise ValueError("宿主补丁预览缺失或被修改，请重新导出")
    info = dict(proposal, preview=str(preview), sha256=sha)
    if action == "pr":
        if confirm != sha:
            raise ValueError("公开代码需要确认交付预览 SHA256")
        if signoff is not None and authenticated_signer() != signoff:
            raise ValueError("签署身份与 GitHub 登录账号不一致")
        info["pr"] = draft(
            host_api,
            HOST,
            "work/rsi-" + proposal["patch_sha256"][:24],
            BASE,
            proposal["base"],
            files,
            proposal["title"],
            proposal["body"],
            proposal["tree"],
            commit_message=proposal["commit_message"],
        )
    return info


def link(engine, run, record, number):
    proposal, _, _ = prepare(engine, run, record)
    pr = host_api(f"pulls/{number}")
    head = pr["head"]["sha"]
    commit = host_api(f"git/commits/{head}")
    if (
        pr["number"] != number
        or pr["base"]["ref"] != BASE
        or (pr["state"] != "open" and not pr["merged"])
        or [p["sha"] for p in commit["parents"]] != [proposal["base"]]
        or commit["tree"]["sha"] != proposal["tree"]
    ):
        raise ValueError("宿主 PR 状态、分支、父提交或代码树不匹配")
    return {
        "url": f"https://github.com/{HOST}/pull/{number}",
        "base_ref": BASE,
        "head": head,
        "tree": proposal["tree"],
        "flag": proposal["flag"],
        "target": proposal["target"],
    }
