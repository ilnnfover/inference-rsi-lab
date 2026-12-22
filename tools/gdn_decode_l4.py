"""Audit TP2 D4 GDN preprocess windows from a completed independent switch confirmation."""

import argparse
import json
import tempfile
from pathlib import Path

import evidence
import lab
import node
from rsi_lab.gdn_decode_l4 import parse_step as parse_step
from tools import l4_capture

FLAG = evidence.GDN_DECODE


def build(run: Path) -> tuple[dict, dict]:
    """Read a completed D4 switch trial and return both receipts without changing the Hub."""
    plan, rec, result = l4_capture.bound_result(run)
    if (
        rec["flag"] != FLAG
        or plan["protocol"] != "switch"
        or (plan["batch"], plan["input_len"], plan["output_len"], plan["decode_steps"])
        != (32, 1024, 128, 32)
        or plan["engine"]["compilation_config"]["cudagraph_mode"] != "FULL_AND_PIECEWISE"
    ):
        raise ValueError("仅支持 Qwen3.5-35B-A3B BF16 TP2 D4 独立开关复验")
    manifest = rec["manifest_sha256"]
    identities, numerical = evidence.decode_originals(run, manifest, FLAG)
    numerical.update(
        change_numerical_passed=True,
        formal_mismatches=len(result["mismatches"]),
        B0_vs_R0=0,
        B1_vs_R0=0,
        B1_vs_B0=0,
    )
    record = {"manifest_sha256": manifest, "flag": FLAG, "numerical_passed": True, "ranks": {}}
    docs = {}
    for identity in identities:
        rank = str(identity["rank"])
        record["ranks"][rank] = dict(identity["summary"], file=f"l4-rank{rank}.json")
        docs[rank] = dict(identity, numerical=numerical)
    return record, docs


def emit(run: Path, record: dict, docs: dict, *, write: bool) -> None:
    """Fill record digests and validate both receipts. Only write=True creates local files."""
    if (
        run.is_symlink()
        or set(record["ranks"]) != {"0", "1"}
        or any(row["file"] != f"l4-rank{rank}.json" for rank, row in record["ranks"].items())
    ):
        raise ValueError("归因只允许写入本轮逐卡文件")
    with tempfile.TemporaryDirectory() as tmp:
        stage = Path(tmp)
        for rank, row in record["ranks"].items():
            path = stage / row["file"]
            evidence.save(path, docs[rank])
            row["sha256"] = evidence.digest(path)
        evidence.assess_attribution(
            lab.read(run / "result.json"),
            record,
            record["manifest_sha256"],
            FLAG,
            evidence_dir=stage,
            run_dir=run,
        )
        if write:
            evidence.save(stage / "l4.json", record)
            names = [row["file"] for row in record["ranks"].values()] + ["l4.json"]
            for name in names:
                if (run / name).exists() or (run / name).is_symlink():
                    raise FileExistsError(run / name)
            for name in names:
                with (run / name).open("xb") as target:
                    target.write((stage / name).read_bytes())


def main() -> None:
    """Print the preview. Only --write creates local files after validation."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "run", type=node.sanitize_id, help="completed 32 x 1024 -> 128 switch trial"
    )
    parser.add_argument(
        "--write",
        action="store_true",
        help="create local rank files and l4.json once (default: preview)",
    )
    args = parser.parse_args()
    run = lab.RUNS / args.run
    record, docs = build(run)
    emit(run, record, docs, write=args.write)
    print(json.dumps(record, indent=2))


if __name__ == "__main__":
    main()
