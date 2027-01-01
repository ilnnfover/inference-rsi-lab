"""Replay the #224 projection choices. Separate prediction and scoring invocations."""

import argparse
import csv
import hashlib
import json
import math
import statistics
import subprocess
import time
from pathlib import Path

from rsi_lab.core.r11_plan import allocate
from rsi_lab.lab.optimize import MODEL
from rsi_lab.lab.selection import REVIEWER, select


def questions(rows, phase):
    def size(name):
        return int(name.split("-")[0][1:])

    fit = [r for r in rows if r["split"] == "fit" and r["item"][0] == phase]
    tests = [r for r in rows if r["split"] == "other" and r["item"][0] == phase]
    result = []
    for row in sorted(tests, key=lambda r: hashlib.sha256(r["item"].encode()).hexdigest()):
        key = row["item"]
        near = min(
            (r for r in fit if r["item"][-2:] == key[-2:]),
            key=lambda r: (
                r["item"].split("-")[-2] != key.split("-")[-2],
                abs(math.log(size(r["item"]) / size(key))),
            ),
        )
        result.append(
            dict(
                case=key,
                native_us=float(row["native_us"]),
                neighbor=near["item"],
                estimated_net_us=round(float(near["gain_us"]) - float(near["noise_us"]), 5),
            )
        )
    return result


def score(rows, folder):
    actual = {r["item"]: r for r in rows if r["split"] == "other"}
    errors = []
    total = {k: [] for k in ("duration", "neighbor", "review", "pilot")}
    for phase in "DPM":
        cards = {str(i): c for i, c in enumerate(questions(rows, phase))}
        saved = json.loads((folder / f"{phase}.prediction").read_text())
        ids = saved["selected"]
        if (
            saved["cards"] != cards
            or len(ids) > 3
            or len(set(ids)) != len(ids)
            or set(ids) - cards.keys()
        ):
            raise ValueError("题面或决策不匹配")
        for field, method in (("native_us", "duration"), ("estimated_net_us", "neighbor")):
            total[method].extend(
                cards[i]["case"] for i in sorted(cards, key=lambda k: -cards[k][field])[:3]
            )
        total["review"].extend(cards[i]["case"] for i in ids)
        # Additional diagnostic with *more* evidence, excluded from the blind contest.
        targets, trials = {}, {}
        for card in cards.values():
            key = card["case"]
            r = actual[key]
            errors.append(abs(card["estimated_net_us"] - float(r["held_gain_us"])))
            targets[key] = [card["native_us"]] * 2
            trials[key] = dict(
                state="pilot",
                source="rank0",
                native_us=card["native_us"],
                gain_us=float(r["gain_us"]),
                noise_us=float(r["noise_us"]),
            )
        plan = allocate(targets, trials, budget=3, reserve=0, probe=1)
        total["pilot"].extend(x["target"] for x in plan["plan"])
    print("neighbor MAE (us)", round(statistics.mean(errors), 3))
    for method, keys in total.items():
        print(
            method,
            "hits/9",
            sum(int(actual[k]["held_success"]) for k in keys),
            "signed sum (us)",
            round(sum(float(actual[k]["held_gain_us"]) for k in keys), 3),
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trials", type=Path)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--predict", action="store_true", help="调用两个只读模型，写入全新目录")
    args = parser.parse_args()
    with args.trials.open(newline="") as source:
        records = list(csv.DictReader(source))
    if args.predict:
        args.folder.mkdir()
        for p in "DPM":
            inputs = questions(records, p)
            try:
                result = select(inputs, MODEL, REVIEWER, time.time() + 600, limit=3)
            except (ValueError, RuntimeError, OSError, subprocess.TimeoutExpired) as exc:
                result = dict(
                    cards={str(i): c for i, c in enumerate(inputs)}, selected=[], error=str(exc)
                )
            (args.folder / f"{p}.prediction").write_text(json.dumps(result, ensure_ascii=False))
    else:
        score(records, args.folder)
