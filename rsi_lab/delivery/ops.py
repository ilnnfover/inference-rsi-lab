"""Offline references only. Never change the selected stack or reuse a screen."""

import json
import re

from rsi_lab.paths import ROOT

REPOSITORY = "https://github.com/vLLM-HUST/vllm-hust-rsi-ops"


def catalog():
    """Ignore incomplete snapshots as a unit, without blocking unrelated work."""
    try:
        data = json.loads((ROOT / "registry/rsi-ops.json").read_text())
        if data["repository"] != REPOSITORY or not isinstance(data["releases"], list):
            raise ValueError
        for release in data["releases"]:
            if not (
                re.fullmatch(r"[0-9a-f]{40}", release["commit"])
                and isinstance(release["tag"], str)
                and release["tag"]
                and isinstance(release["modules"], list)
            ):
                raise ValueError
            for item in release["modules"]:
                if not all(
                    isinstance(item[k], str) and item[k]
                    for k in ("id", "version", "module", "wheel", "keywords")
                ):
                    raise ValueError
                for key in ("tested_sha256", "release_sha256"):
                    if not re.fullmatch(r"[0-9a-f]{64}", item[key]):
                        raise ValueError
        return data
    except (OSError, ValueError, TypeError, KeyError, RecursionError):
        return dict(
            repository=REPOSITORY, releases=[], warning="RSI Ops 索引缺失或无效，请手工核对版本。"
        )


def destination(mod):
    result = {"repository": REPOSITORY, "references": []}
    if not mod:
        return result
    index = catalog()
    if "warning" in index:
        result["warning"] = index["warning"]
    for release in index["releases"]:
        for item in release["modules"]:
            if (mod["id"], mod["version"]) != (item["id"], item["version"]):
                continue
            kinds = [
                kind
                for kind in ("tested", "release")
                if mod["wheel_sha256"] == item[f"{kind}_sha256"]
            ]
            if kinds:
                result["references"].append(
                    dict(
                        tag=release["tag"],
                        commit=release["commit"],
                        module=item["module"],
                        wheel_matches=kinds,
                    )
                )
    return result
