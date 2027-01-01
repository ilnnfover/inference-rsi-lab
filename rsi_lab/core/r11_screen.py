"""Only inspect data packaged with the checked candidate. Never import its code."""

import json
import math
import re
from collections import deque
from zipfile import ZipFile

from rsi_lab.core import r11

KERNEL = "_gate_mul_kernel"
NATIVE = "aclnnMul_MulAiCore_Mul"


def rule_for(folder, runtime):
    mod = runtime["mod"]
    if not mod or mod["id"] == r11.GATE:
        return None  # historical gate windows keep their original evidence format
    with ZipFile(r11._read(folder / "r11.json")["wheel"]) as wheel:
        (name,) = [n for n in wheel.namelist() if n.count("/") == 1 and n.endswith("/screen.json")]
        rule = json.loads(wheel.read(name))
    native = rule["native"]
    if (
        rule["mod_id"] != mod["id"]
        or not isinstance(native, list)
        or not native
        or not all(isinstance(n, str) and n for n in [*native, rule["candidate"]])
        or len(set(native)) != len(native)
        or rule["candidate"] in native
        or not 1 <= rule["min_rows"] <= rule["max_rows"]
        or rule["shape"].count("{n}") != 1
        or (
            "native_input_shape" in rule
            and (
                not isinstance(rule["native_input_shape"], str)
                or "{n}" not in rule["native_input_shape"]
            )
        )
    ):
        raise ValueError("无效的候选预筛规则")
    return rule


def gate(row, previous):
    op = row["Op Name"]
    shape = re.fullmatch(r'"?(\d+),1;\1,2048"?', row["Input Shapes"])
    if op == KERNEL or (op == NATIVE and shape):
        n = int(row["Block Num"] if op == KERNEL else shape[1])
        if (
            not previous
            or not previous["Op Name"].startswith("aclnnSigmoid_")
            or previous["Input Shapes"].strip('"') != f"{n},1"
        ):
            raise ValueError("门控事件缺少同形状 sigmoid，无法归因")
        return n
    return None


class Events:
    """Match contiguous native chains on one stream, or a single replacement."""

    def __init__(self, rule):
        self.rule = rule
        self.native = rule["native"]
        self.pattern = re.compile(re.escape(rule["shape"]).replace(r"\{n\}", r"([1-9]\d*)"))
        self.recent = deque(maxlen=len(self.native) + 1)
        self.unknown = 0
        self.pending = None

    def observe(self, row, duration):
        if "successor" not in self.rule:
            return self._match(row, duration)
        result = None
        if self.pending:
            event, stream = self.pending
            if row["Op Name"] == self.rule["successor"] and row["Stream ID"] == stream:
                result = event
            elif event[1] == self.rule["candidate"]:
                raise ValueError("候选后继不匹配")
            else:
                self.unknown += 1
        event = self._match(row, duration)
        self.pending = (event, row["Stream ID"]) if event else None
        return result

    def _match(self, row, duration):
        self.recent.append(row)
        op = row["Op Name"]
        hit = op == self.rule["candidate"]
        if not hit and op != self.native[-1]:
            return
        size = 1 if hit else len(self.native)
        rows = list(self.recent)[-size:]
        if not hit and [r["Op Name"] for r in rows] != self.native:
            self.unknown += 1
            return
        if any(r.get("Stream ID") != row.get("Stream ID") for r in rows):
            raise ValueError("跨流计算段不可比较")
        if anchor := self.rule.get("anchor"):
            prev = self.recent[-size - 1] if len(self.recent) > size else None
            shape = (
                prev["Output Shapes"]
                if prev and prev["Op Name"] == anchor and prev["Stream ID"] == row["Stream ID"]
                else ""
            )
        else:
            shape = rows[0]["Input Shapes"]
        match = self.pattern.fullmatch(shape.strip('"'))
        if not match:
            if hit:
                raise ValueError("候选形状或前驱不匹配")
            self.unknown += 1
            return
        n = int(match[1])
        native_shape = self.rule.get("native_input_shape")
        if (
            not hit
            and native_shape
            and rows[0]["Input Shapes"].strip('"') != native_shape.replace("{n}", str(n))
        ):
            self.unknown += 1
            return
        if hit and not self.rule["min_rows"] <= n <= self.rule["max_rows"]:
            raise ValueError("候选越界命中")
        if size > 1:
            # Measure the elapsed interval, including gaps, not the sum of kernels.
            if not row.get("Stream ID"):
                raise ValueError("缺少流信息")
            start = float(rows[0]["Task Start Time(us)"])
            end = start
            for r in rows:
                t = float(r["Task Start Time(us)"])
                if not math.isfinite(t) or t < end:
                    raise ValueError("重叠或无序计算段")
                end = t + float(r["Task Duration(us)"])
            duration = end - start
        return n, op if hit else " + ".join(self.native), duration
