"""Shared verification of local GDN inputs for Operator Lab and MOD delivery."""

import re

from rsi_lab.core import r11, r11_window
from rsi_lab.runs import digest

TIMED_CYCLES = 20  # Each cycle visits all six orders of the three replay graphs.
PROBE = "org.vllm-hust.rsi-r11-inputs"
GDN = "org.vllm-hust.rsi-r11-gdn"


def files(root):
    result = {}
    for rows in (24, 3):
        names = [f"rank{rank}-{rows}.safetensors" for rank in (0, 1)]
        for name in names:
            path = root / name
            if path.is_symlink() or not path.is_file():
                raise ValueError(f"缺少双卡输入 {name}")
            result[name] = digest(path)
    return result


def parent(runtime):
    return {
        key: value
        for key, value in runtime.items()
        if key not in ("mod", "environment_sha256", "plugins", "enabled")
    }


def validate(folder, root, runtime):
    if (runtime["mod"] or {}).get("id") != GDN or not runtime["enabled"] or runtime.get("verified"):
        raise ValueError("只支持官方 R11 开启 GDN 候选且无其他 MOD")
    data = r11._read(root / "inputs.json")
    source = r11.identity(root, capture_port=data["port"])
    if (
        source != data["runtime"]
        or not source["enabled"]
        or source["mod"]["id"] != PROBE
        or parent(source) != parent(runtime)
        or data["scenario"] != "short"
        or data["requests"] != r11_window.input_batches()
        or len(data["outputs"]) != 3
        or not all(re.fullmatch("[a-f0-9]{64}", h) for h in data["outputs"])
        or files(root) != data["files"]
    ):
        raise ValueError("R11 输入来源、宿主或摘要不匹配")
    env = r11._read(folder / "runtime-environment.json")
    before = r11._read(root / "runtime-environment.json")
    before.pop("VLLMHUST_ENGINE_LOCKS", None)  # Added only by the live launcher, as in identity().

    def base(env, mod):
        stable = r11.stable_env(env)
        stable.pop(mod["flag"])
        stable["VLLM_PLUGINS"] = [
            p for p in stable["VLLM_PLUGINS"].split(",") if p != mod["plugin"]
        ]
        return stable

    if base(before, source["mod"]) != base(env, runtime["mod"]):
        raise ValueError("采集和回放环境或卡序不一致")
    return data["files"], env
