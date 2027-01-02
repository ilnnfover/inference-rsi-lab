"""Read-only R11 discovery. A match is a lead, never authorization to load a MOD."""

import argparse
import base64
import datetime as dt
import json
import math
import os
import re
import tempfile
import urllib.request
from pathlib import Path

from rsi_lab.core import r11
from rsi_lab.delivery import ops
from rsi_lab.paths import ROOT
from rsi_lab.runs import summaries

REPO = "https://github.com/vLLM-HUST/vllm-hust-engine"
ALIASES = {
    "gdn": ("gated_delta", "betterscale", "microflow", "统一预处理"),
    "moe": ("专家", "expert", "topk", "gmm", "grouped_matmul", "groupedmatmul", "swiglu"),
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


TOOLS = {
    "gate": ["examples/r11_gate/component.py", "tools/tp2/tp2_slices.py"],
    "gdn": ["python -m tools.operator_lab r11-gdn --help", "examples/r11_inputs/README.md"],
    "moe": ["tools/tp2/tp2_cpu.py", "tools/probes/moe_route.py（旧探针，需核对 R11 接口）"],
}


def nearby(path, text, rows, match):
    """One paired observation per report. Do not infer a speedup from a text hit."""
    try:
        data = json.loads(text)
        screen = data.get("screen") or data
        candidate = screen.get("candidate", {})
        mod = screen.get("mod") or candidate["runtime"]["mod"]["id"]
        if not isinstance(mod, str):
            return None
        points = []
        for kind in ("matched", "fallback"):
            ranks = screen.get(kind, {})
            by_rank = []
            for rank in ("0", "1"):
                by_rank.append(
                    {
                        (e["rows"], e["op"]): e["saved_us"]
                        for e in ranks.get(rank, [])
                        if type(e["rows"]) is int
                        and e["rows"] > 0
                        and isinstance(e["op"], str)
                        and type(e["saved_us"]) in (float, int)
                        and math.isfinite(e["saved_us"])
                    }
                )
            a, b = by_rank
            for n, op in a.keys() & b.keys():
                if match(mod) or match(op):
                    points.append((abs(n - rows), n, op, kind, [a[n, op], b[n, op]]))
        if points:
            distance, n, op, kind, saved = min(points)
            return dict(
                path=path,
                mod=mod,
                rows=n,
                distance=distance,
                op=op,
                kind=kind,
                saved_us_by_rank=saved,
                scenario=data.get("scenario")
                or screen.get("scenario")
                or candidate.get("scenario", "short"),
            )
    except (ValueError, TypeError, AttributeError, KeyError, OverflowError, RecursionError):
        return None


def search(root, query, refresh, runtime=None, rows=None):
    query = query.strip()
    if not query:
        raise ValueError("请输入算子、开关或实验关键词")
    key = query.casefold()
    group = next((k for k, aliases in ALIASES.items() if key in aliases), key)
    terms = (group, *ALIASES.get(group, ()))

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
    hits, similar = [], []
    for path, text in summaries(root):
        if match(text):
            hits.append(path)
            if rows and path.endswith(".json") and (point := nearby(path, text, rows, match)):
                similar.append(point)
    index = ops.catalog()
    if "warning" in index:
        warnings.append(index["warning"])
    similar.sort(key=lambda p: (p["distance"], p["path"]))
    return dict(
        query=query,
        warnings=warnings,
        fetched=catalog.get("fetched"),
        commit=catalog.get("commit"),
        rsi_ops=[
            dict(
                id=item["id"],
                tag=release["tag"],
                url=f"{index['repository']}/tree/{release['commit']}/mods/{item['module']}",
            )
            for release in index["releases"]
            for item in release["modules"]
            if match(" ".join((item["id"], item["keywords"], item["module"])))
        ],
        matches=[
            {k: v for k, v in row.items() if k != "text"}
            for row in catalog.get("items", [])
            if match(row["text"])
        ],
        workspace=runtime,
        history=sorted(hits),
        tools=TOOLS.get(group, []),
        similar=similar[:5],
        lessons=[line for line in lessons if match(line)],
    )


def main(argv):
    import lab

    parser = argparse.ArgumentParser(prog="lab.py r11 inspect")
    parser.add_argument("query", nargs="?")
    parser.add_argument("--target")
    parser.add_argument("--refresh", action="store_true")
    parser.add_argument("--workspace")
    parser.add_argument("--rows", type=int, help="按物理行数找双卡预筛线索，不作为复用判据")
    args = parser.parse_args(argv)
    if args.rows is not None and args.rows <= 0:
        parser.error("--rows 必须是正整数")
    query = (args.target or args.query or "").strip()
    if not query or (args.query and args.target):
        parser.error("提供关键词或 --target 函数名")
    runtime = None
    if args.workspace or (lab.RUNS / ".profile-parent/current.json").exists():
        with lab.profile_parent(args.workspace) as parent:
            runtime = parent["r11"]
    return search(lab.RUNS, query, args.refresh, runtime, args.rows)
