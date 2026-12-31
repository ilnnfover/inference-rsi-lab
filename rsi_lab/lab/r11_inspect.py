"""Read-only R11 discovery. A match is a lead, never authorization to load a MOD."""

import argparse
import base64
import datetime as dt
import json
import os
import re
import tempfile
import urllib.request
from pathlib import Path

from rsi_lab.core import r11
from rsi_lab.paths import ROOT
from rsi_lab.runs import history

REPO = "https://github.com/vLLM-HUST/vllm-hust-engine"
ALIASES = {
    "gdn": ("gated_delta", "betterscale", "microflow", "统一预处理"),
    "moe": ("专家", "expert", "topk"),
    "gate": ("门控", "shared-experts", "part2"),
}


def get(path):
    headers = {}
    if token := os.getenv("GH_TOKEN"):
        headers["Authorization"] = "Bearer " + token
    url = "https://api.github.com/repos/vLLM-HUST/vllm-hust-engine/" + path
    with urllib.request.urlopen(
        urllib.request.Request(url, headers=headers), timeout=20
    ) as response:
        return json.load(response)


def fetch():
    def read(name, ref):
        data = get(f"contents/mods/{name}?ref={ref}")
        return json.loads(base64.b64decode(data["content"]))

    sha = get("commits/main")["sha"]
    stack = read("active-stack-r11.json", r11.RELEASE)
    if stack["release"] != r11.RELEASE:
        raise ValueError("官方组合版本不符")
    rows = []
    for ref, group, entries in [
        (r11.RELEASE, "default", stack["enabled_mods"]),
        (sha, "registered", read("registry.json", sha)["entries"]),
    ]:
        for entry in entries:
            path = entry.get("manifest") or "registry.json"
            rows.append(
                dict(
                    kind=group,
                    id=entry["id"],
                    text=json.dumps(entry, ensure_ascii=False),
                    url=f"{REPO}/blob/{ref}/mods/{path.removeprefix('mods/')}",
                )
            )
    page = 1
    while True:
        pulls = get(f"pulls?state=open&per_page=100&page={page}")
        for pr in pulls:
            rows.append(
                dict(
                    kind="open_pr",
                    id=f"#{pr['number']} {pr['title']}",
                    text=pr["title"] + " " + (pr["body"] or ""),
                    url=pr["html_url"],
                )
            )
        if len(pulls) < 100:
            break
        page += 1
    return dict(commit=sha, fetched=dt.datetime.now(dt.UTC).isoformat(), items=rows)


def search(root, query, refresh, runtime=None):
    terms = (query.casefold(), *ALIASES.get(query.casefold(), ()))

    def match(text):
        text = text.casefold()
        return any(
            re.search(r"(?<![a-z0-9])" + re.escape(t) + r"(?![a-z0-9])", text)
            if t.isascii()
            else t in text
            for t in terms
        )

    cache = root / ".r11-catalog.json"
    warnings = []
    if refresh:
        try:
            data = fetch()
            root.mkdir(parents=True, exist_ok=True)
            with tempfile.TemporaryDirectory(dir=root) as tmp:
                path = Path(tmp) / "catalog"
                path.write_text(json.dumps(data))
                path.replace(cache)
        except (OSError, KeyError, ValueError, TypeError) as exc:
            warnings.append(f"刷新失败，官方查重不完整，尝试读取旧缓存。{exc}")
    catalog = r11._read(cache) if cache.is_file() else {}
    if not catalog:
        warnings.append("无官方缓存，请加 --refresh。未匹配不能排除重复。")
    lessons = (ROOT / "docs/baselines/lessons.md").read_text().splitlines()
    return dict(
        query=query,
        warnings=warnings,
        fetched=catalog.get("fetched"),
        commit=catalog.get("commit"),
        matches=[
            {k: v for k, v in row.items() if k != "text"}
            for row in catalog.get("items", [])
            if match(row["text"])
        ],
        workspace=runtime,
        history=sorted(
            {
                p
                for t in terms
                for p in history(root, t)
                if match((root / p).read_text(errors="replace"))
            }
        ),
        lessons=[line for line in lessons if match(line)],
    )


def main(argv):
    import lab

    parser = argparse.ArgumentParser(prog="lab.py r11 inspect")
    parser.add_argument("query", nargs="?")
    parser.add_argument("--target")
    parser.add_argument("--refresh", action="store_true")
    parser.add_argument("--workspace")
    args = parser.parse_args(argv)
    query = (args.target or args.query or "").strip()
    if not query or (args.query and args.target):
        parser.error("提供关键词或 --target 函数名")
    runtime = None
    if args.workspace or (lab.RUNS / ".profile-parent/current.json").exists():
        with lab.profile_parent(args.workspace) as parent:
            runtime = parent["r11"]
    return search(lab.RUNS, query, args.refresh, runtime)
