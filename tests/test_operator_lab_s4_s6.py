"""S4-S6 tests: legacy subgraph adapters (T12), B4 fixed matrix planner (T16), rollback & compat (T19)."""

from __future__ import annotations

import csv
import io
import json
import math
import subprocess
import sys
import tempfile
import unittest
from contextlib import nullcontext, redirect_stdout
from pathlib import Path
from unittest.mock import patch

import lab
from rsi_lab.core.evidence import digest, save
from tools.matrix import pipeline_matrix as matrix
from tools.operator_lab import __main__ as cli
from tools.operator_lab import (
    analysis,
    artifacts,
    planner,
    registry,
    service,
)
from tools.operator_lab.dispatch import render as dispatch_render
from tools.replay import operator_replay, subgraph_replay

FIXTURES = Path(__file__).resolve().parent / "fixtures" / "operator_lab"
SUBGRAPH_KEYS = (
    "op",
    "phase",
    "rows",
    "lengths",
    "kv_lengths",
    "kernel",
    "state_rows",
    "paged",
    "compact_blocks",
    "width",
)


def _write_csv(path: Path, rows: list[dict[str, str]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = [
        "Step Id",
        "Device_id",
        "Model ID",
        "Stream ID",
        "Name",
        "Type",
        "Duration(us)",
        "Input Shapes",
        "Input Data Types",
        "Input Formats",
        "Input Strides",
        "Output Shapes",
        "Output Data Types",
        "Output Formats",
    ]
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k, "") for k in fields})


def _kernel_rows_for_step(
    *,
    rank: str,
    step_id: str,
    phase: str,
    rows_n: int,
    batch: int,
    kv_lengths: list[int],
    lengths: list[int],
    paged: bool,
    state_rows: int = 16,
    kv_blocks: int = 16,
    gdn_rows: int | None = None,
    attn_rows: int | None = None,
    rmsnorm_rows: int | None = None,
    rmsnorm_dtype: str = "DT_BF16",
    omit_gdn_state: bool = False,
    attn_kv_blocks_override: int | None = None,
) -> list[dict[str, str]]:
    """Generate aligned kernel_details.csv rows for all 5 legacy subgraph ops."""
    decode = phase == "decode"
    gn = rows_n if gdn_rows is None else gdn_rows
    an = rows_n if attn_rows is None else attn_rows
    rn = rows_n if rmsnorm_rows is None else rmsnorm_rows
    out: list[dict[str, str]] = []

    def add(count: int, **kw: str) -> None:
        base = {
            "Step Id": step_id,
            "Device_id": rank,
            "Model ID": "2135",
            "Stream ID": "1",
            "Name": kw["Type"],
            "Duration(us)": "5.0",
        }
        base.update(kw)
        for _ in range(count):
            out.append(dict(base))

    # 1. GDN (30 calls)
    if decode:
        gdn_name = "RecurrentGatedDeltaRule"
        shapes = [
            f"{gn},8,128",
            f"{gn},8,128",
            f"{gn},16,128",
            f"{gn},16",
            f"{state_rows},16,128,128",
            f"{gn + 1}",
            f"{gn}",
            f"{gn},16",
        ]
        dtypes = ["DT_BF16", "DT_BF16", "DT_BF16", "DT_BF16", "FLOAT", "INT32", "INT32", "FLOAT"]
        fmts = ["NCL", "NCL", "NCL", "ND", "NCHW", "ND", "ND", "ND"]
        out_shapes = f"{gn},16,128;{state_rows},16,128,128"
        out_dtypes = "DT_BF16;FLOAT"
    else:
        gdn_name = "ChunkGatedDeltaRule"
        st = batch if omit_gdn_state is False else 0
        shapes = [
            f"{gn},8,128",
            f"{gn},8,128",
            f"{gn},16,128",
            f"{gn},16",
            f"{st},16,128,128",
            f"{batch}",
            f"{gn},16",
        ]
        dtypes = ["DT_BF16", "DT_BF16", "DT_BF16", "DT_BF16", "DT_BF16", "INT32", "FLOAT"]
        fmts = ["NCL", "NCL", "NCL", "ND", "NCHW", "ND", "ND"]
        out_shapes = f"{gn},16,128;{st},16,128,128"
        out_dtypes = "DT_BF16;DT_BF16"
    if omit_gdn_state:
        shapes = shapes[:4]
        dtypes = dtypes[:4]
        fmts = fmts[:4]
    add(
        30,
        Type=gdn_name,
        **{
            "Input Shapes": ";".join(shapes),
            "Input Data Types": ";".join(dtypes),
            "Input Formats": ";".join(fmts),
            "Output Shapes": out_shapes,
            "Output Data Types": out_dtypes,
        },
    )

    # 2. MoE Router (40 calls)
    add(
        40,
        Type="MoeGatingTopK",
        **{
            "Input Shapes": f"{rows_n},256;",
            "Input Data Types": "FLOAT;DT_UNDEFINED",
            "Input Formats": "ND;NULL",
            "Output Shapes": f"{rows_n},8;{rows_n},8;{rows_n},256",
            "Output Data Types": "FLOAT;INT32;FLOAT",
        },
    )

    # 3. RMSNorm (80 calls)
    add(
        80,
        Type="AddRmsNormBias",
        **{
            "Input Shapes": f"{rn},2048;{rn},2048;2048;",
            "Input Data Types": f"{rmsnorm_dtype};{rmsnorm_dtype};{rmsnorm_dtype};DT_UNDEFINED",
            "Input Formats": "ND;ND;ND;NULL",
            "Output Shapes": f"{rn},2048;{rn},1;{rn},2048",
            "Output Data Types": "DT_BF16;FLOAT;DT_BF16",
        },
    )

    # 4. RoPE (10 calls) + 5. Attention / FIA (10 calls)
    add(
        10,
        Type="split_qkv_rmsnorm_mrope_kernel",
        **{
            "Input Shapes": f"{an},8,256",
            "Input Data Types": "DT_BF16",
            "Input Formats": "ND",
            "Output Shapes": f"{an},8,256",
            "Output Data Types": "DT_BF16",
        },
    )
    if paged:
        blocks = kv_blocks if attn_kv_blocks_override is None else attn_kv_blocks_override
        extra_shapes = [f"{blocks},128,256", f"{blocks},128,256"] + [""] * 11 + [f"{len(kv_lengths)},64"]
        fia_shapes = ";".join([f"{an},8,256"] + extra_shapes)
        fia_dtypes = ";".join(["DT_BF16"] * 3 + ["DT_UNDEFINED"] * 11 + ["INT32"])
        fia_fmts = ";".join(["ND"] * 3 + ["NULL"] * 11 + ["ND"])
    else:
        fia_shapes = f"{an},8,256;{an},1,256;{an},1,256"
        fia_dtypes = "DT_BF16;DT_BF16;DT_BF16"
        fia_fmts = "ND;ND;ND"
    add(
        10,
        Type="FusedInferAttentionScore",
        **{
            "Input Shapes": fia_shapes,
            "Input Data Types": fia_dtypes,
            "Input Formats": fia_fmts,
            "Output Shapes": f"{an},8,256;",
            "Output Data Types": "DT_BF16;FLOAT",
        },
    )
    return out


def _make_subgraph_profile(
    root: Path,
    name: str,
    *,
    phase: str,
    batch: int,
    lengths: list[int],
    kv_lengths: list[int],
    paged: bool = False,
    state_rows: int = 16,
    kv_blocks: int = 16,
    capture_sizes: list[int] | None = None,
    gdn_rows: int | None = None,
    attn_rows: int | None = None,
    rmsnorm_rows: int | None = None,
    rmsnorm_dtype: str = "DT_BF16",
    omit_gdn_state: bool = False,
    attn_kv_blocks_override: int | None = None,
    hardware_tag: str = "Ascend910B2",
) -> tuple[Path, dict]:
    prof = root / name
    prof.mkdir(parents=True, exist_ok=True)
    sizes = capture_sizes or [1, 2, 4, 8, 16, 32, 64, 128, 1024, 4096, 6144, 8192]
    actual = sum(lengths)
    engine = {
        "model": "qwen3.5-fixture",
        "dtype": "bfloat16",
        "tensor_parallel_size": 2,
        "enable_expert_parallel": False,
        "compilation_config": {
            "cudagraph_mode": "FULL_AND_PIECEWISE",
            "cudagraph_capture_sizes": sizes,
        },
    }
    plan = {
        "mode": "live",
        "phase": phase,
        "batch": batch,
        "profile_rounds": 1,
        "rounds": 7,
        "input_len": min(kv_lengths) if phase == "decode" else lengths[0],
        "output_len": 128 if phase == "decode" else 1,
        "decode_steps": 1 if phase == "decode" else None,
        "primary": "tpot_s" if phase == "decode" else "ttft_s",
        "blocks": 1,
        "noise_floor": 0.01,
        "baseline": {},
        "engine": engine,
        "environment": {
            "commit": "432430529560260f942b880c609c590fe2ba7752",
            "host_commit": "f18cf803c5f63625e2c71253ddaf8b0bad0bad1a",
            "model_files": {"config.json": "model-cfg-sha"},
            "runtime": {"extensions": {"vllm_ascend_C.so": "so-sha"}},
        },
        "node": {"hardware_tag": hardware_tag},
    }
    anchor = {
        "logical_step": "step-1",
        "phase": phase,
        "tokens": actual,
        "batch": batch,
        "kv_lengths": kv_lengths,
        "prompt_lengths": [min(kv_lengths) if phase == "decode" else 1024] * batch,
        "spec_tokens": 0,
        "graph": "FULL_AND_PIECEWISE",
        "request_hash": "req-1",
        "cohort_hash": "coh-1",
    }
    if phase == "prefill":
        anchor["prefill_chunks"] = [[str(i), n] for i, n in enumerate(lengths)]
    aligned = {
        "status": "anchored",
        "matched_steps": 1,
        "unmatched": {"0": [], "1": []},
        "excluded": [],
        "pairs": [
            {
                "logical_step": "step-1",
                "duration_us": 1000.0,
                "ranks": {
                    "0": {"step": "1", "anchor": dict(anchor, start_us=0.0, end_us=1000.0)},
                    "1": {"step": "1", "anchor": dict(anchor, start_us=0.0, end_us=1000.0)},
                },
            }
        ],
    }
    artifacts.save_json(prof / "plan.json", plan)
    artifacts.save_json(prof / "alignment.json", aligned)
    manifest = {
        "plan.json": digest(prof / "plan.json"),
        "alignment.json": digest(prof / "alignment.json"),
    }
    for r in ("0", "1"):
        rel = f"raw/dp0_pp0_tp{r}_dcp0_ep0_rank{r}_1_ascend_pt/ASCEND_PROFILER_OUTPUT/kernel_details.csv"
        krows = _kernel_rows_for_step(
            rank=r,
            step_id="1",
            phase=phase,
            rows_n=actual,
            batch=batch,
            kv_lengths=kv_lengths,
            lengths=lengths,
            paged=paged,
            state_rows=state_rows,
            kv_blocks=kv_blocks,
            gdn_rows=gdn_rows,
            attn_rows=attn_rows,
            rmsnorm_rows=rmsnorm_rows,
            rmsnorm_dtype=rmsnorm_dtype,
            omit_gdn_state=omit_gdn_state,
            attn_kv_blocks_override=attn_kv_blocks_override,
        )
        _write_csv(prof / rel, krows)
        manifest[rel] = digest(prof / rel)
    artifacts.save_json(prof / "inputs.json", manifest)
    return prof, engine


def _create_matrix_run(
    root: Path,
    name: str,
    *,
    phase: str = "decode",
    batch: int = 32,
    input_len: int = 1024,
    output_len: int = 128,
    decode_steps: int | None = 32,
    target: str = "ops/linear.py",
    method: str = "mm-allreduce",
    flag: str = "qwen35_mm_allreduce_fused",
    max_num_seqs: int = 1024,
    max_model_len: int = 8192,
    max_num_batched_tokens: int = 8192,
    context_id: str | None = "ctx-b4",
) -> tuple[Path, dict]:
    run = root / name
    run.mkdir(parents=True, exist_ok=True)
    plan = {
        "mode": "live",
        "phase": phase,
        "batch": batch,
        "input_len": input_len,
        "output_len": output_len,
        "decode_steps": decode_steps if phase == "decode" else None,
        "primary": "tpot_s" if phase == "decode" else "ttft_s",
        "rounds": 3,
        "blocks": 1,
        "noise_floor": 0.01,
        "devices": "0,1",
        "context_id": context_id,
        "engine": {
            "max_num_seqs": max_num_seqs,
            "max_model_len": max_model_len,
            "max_num_batched_tokens": max_num_batched_tokens,
            "dtype": "bfloat16",
            "tensor_parallel_size": 2,
        },
        "environment": {"commit": "base", "host_commit": "host"},
        "node": {"node_id": "n1", "agent_id": "a1", "hardware_tag": "Ascend910B2"},
    }
    save(run / "diagnosis.json", {"target": f"vllm_ascend/{target}", "method": method})
    save(run / "change.json", {"flag": flag, "action": "new", "numerical_passed": True})
    return run, plan


def _assert_case_matches_legacy(tc: unittest.TestCase, new_case: dict, legacy_case: dict) -> None:
    for key in SUBGRAPH_KEYS:
        tc.assertEqual(new_case.get(key), legacy_case.get(key), f"mismatch on field {key!r}")


class S4SubgraphAdapterTests(unittest.TestCase):
    def _patch_lab_env(self, engine: dict):
        return (
            patch.object(lab, "engine_config", return_value=engine),
            patch.object(lab.catalog, "switches", return_value={}),
        )

    def test_t12_prefill_all_five_ops_match_legacy_extract(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            prof, engine = _make_subgraph_profile(
                root,
                "prefill_prof",
                phase="prefill",
                batch=6,
                lengths=[1024] * 6,
                kv_lengths=[0] * 6,
                paged=False,
            )
            p1, p2 = self._patch_lab_env(engine)
            with p1, p2:
                for idx, op in enumerate(subgraph_replay.OPS):
                    legacy_case = subgraph_replay.extract(prof, [op], 1)["cases"][0]
                    out_dir = root / f"out_pre_{idx}_{op}"
                    res = service.build_experiment(op=op, profiles=[prof], out_root=out_dir, step=1)
                    self.assertEqual(res["status"], "built")
                    self.assertEqual(res["source_kind"], "synthetic")
                    self.assertTrue(res["replay_only"])
                    plan = artifacts.load_json(out_dir / "plan.json")
                    self.assertEqual(plan["backend"], "tp2_synthetic")
                    self.assertTrue(plan["replay_only"])
                    expected_adapter = "gdn_chunk" if op == "gdn" else op
                    self.assertEqual(plan["operator_id"], expected_adapter)
                    wls = artifacts.load_jsonl(out_dir / "workloads.jsonl")
                    self.assertEqual(len(wls), 1)
                    _assert_case_matches_legacy(self, wls[0]["legacy_case"], legacy_case)
                self.assertEqual(
                    subgraph_replay.extract(prof, ["gdn"], 1)["cases"][0]["kernel"],
                    "ChunkGatedDeltaRule",
                )

    def test_t12_decode_all_five_ops_paged_and_non_paged_attention(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            kv_paged = [128, 255, 256, 300]
            prof_paged, engine = _make_subgraph_profile(
                root,
                "decode_paged",
                phase="decode",
                batch=4,
                lengths=[1] * 4,
                kv_lengths=kv_paged,
                paged=True,
                state_rows=16,
                kv_blocks=16,
            )
            prof_non_paged, _ = _make_subgraph_profile(
                root,
                "decode_non_paged",
                phase="decode",
                batch=4,
                lengths=[1] * 4,
                kv_lengths=[0] * 4,
                paged=False,
                state_rows=16,
            )
            p1, p2 = self._patch_lab_env(engine)
            with p1, p2:
                for op in subgraph_replay.OPS:
                    legacy_case = subgraph_replay.extract(prof_paged, [op], 1)["cases"][0]
                    out_dir = root / f"out_dec_paged_{op}"
                    service.build_experiment(op=op, profiles=[prof_paged], out_root=out_dir, step=1)
                    wls = artifacts.load_jsonl(out_dir / "workloads.jsonl")
                    self.assertEqual(len(wls), 1)
                    _assert_case_matches_legacy(self, wls[0]["legacy_case"], legacy_case)
                    if op == "gdn":
                        self.assertEqual(wls[0]["operator_id"], "gdn_recurrent")
                        self.assertEqual(legacy_case["kernel"], "RecurrentGatedDeltaRule")
                        self.assertEqual(legacy_case["state_rows"], 16)
                    if op == "attention":
                        expected_blocks = sum(math.ceil((kv + 1) / 128) for kv in kv_paged)
                        self.assertTrue(legacy_case["paged"])
                        self.assertEqual(legacy_case["compact_blocks"], expected_blocks)
                    if op == "rope":
                        self.assertEqual(legacy_case["width"], 64)

                # Non-paged decode attention
                legacy_np = subgraph_replay.extract(prof_non_paged, ["attention"], 1)["cases"][0]
                out_np = root / "out_dec_non_paged_attn"
                service.build_experiment(op="attention", profiles=[prof_non_paged], out_root=out_np, step=1)
                wls_np = artifacts.load_jsonl(out_np / "workloads.jsonl")
                self.assertFalse(legacy_np["paged"])
                _assert_case_matches_legacy(self, wls_np[0]["legacy_case"], legacy_np)

    def test_t12_multi_op_build_and_cli_parser(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            prof, engine = _make_subgraph_profile(
                root,
                "decode_multi",
                phase="decode",
                batch=4,
                lengths=[1] * 4,
                kv_lengths=[128, 128, 128, 128],
                paged=True,
                state_rows=8,
                kv_blocks=16,
            )
            cand = root / "dummy_candidate.py"
            cand.write_text("def run(case, inputs):\n    return inputs\n", encoding="utf-8")
            cand_sha = digest(cand)

            p1, p2 = self._patch_lab_env(engine)
            with p1, p2:
                legacy_cases = subgraph_replay.extract(prof, ["gdn", "rmsnorm"], 1)["cases"]
                out_dir = root / "out_multi"
                buf = io.StringIO()
                with redirect_stdout(buf):
                    rc = cli.main(
                        [
                            "build",
                            "--op",
                            "gdn",
                            "rmsnorm",
                            "--profile",
                            str(prof),
                            "--step",
                            "1",
                            "--candidate",
                            str(cand),
                            "--out",
                            str(out_dir),
                        ]
                    )
                self.assertEqual(rc, 0, msg=buf.getvalue())
                result = json.loads(buf.getvalue())
                self.assertEqual(result["status"], "built")
                self.assertEqual(result["adapter_id"], "subgraph_bundle")
                self.assertEqual(result["adapter_ids"], ["gdn_recurrent", "rmsnorm"])
                self.assertEqual(result["cases"], 2)
                wls = artifacts.load_jsonl(out_dir / "workloads.jsonl")
                for wl, lc in zip(wls, legacy_cases, strict=True):
                    _assert_case_matches_legacy(self, wl["legacy_case"], lc)
                plan = artifacts.load_json(out_dir / "plan.json")
                self.assertEqual(plan["candidate_sha256"], cand_sha)

                # CLI parser shape check
                parsed = cli.build_parser().parse_args(
                    [
                        "build",
                        "--op",
                        "gdn",
                        "rmsnorm",
                        "--profile",
                        str(prof),
                        "--step",
                        "1",
                        "--candidate",
                        str(cand),
                        "--out",
                        str(root / "unused"),
                    ]
                )
                self.assertEqual(parsed.op, ["gdn", "rmsnorm"])
                self.assertEqual(parsed.step, 1)
                self.assertEqual(parsed.candidate, cand)

                # Duplicate --op rejected
                with self.assertRaisesRegex(ValueError, "重复"):
                    service.build_experiment(
                        op=["gdn", "gdn"], profiles=[prof], out_root=root / "dup"
                    )
                # Mixed synthetic + non-synthetic multi-op rejected
                with self.assertRaises(ValueError):
                    service.build_experiment(
                        op=["gdn", "gdn_decode_preprocess"],
                        profiles=[prof],
                        out_root=root / "mix",
                    )

    def test_t12_run_single_and_bundle_delegate_each_profile_with_frozen_candidate(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            candidate = root / "trusted.py"
            candidate.write_text("raise AssertionError('only a worker may import this file')\n")
            config = root / "config.json"
            config.write_text("{}")
            ext = root / "vllm_ascend" / "vllm_ascend_C.so"
            ext.parent.mkdir()
            ext.touch()
            profiles = []
            for batch in (4, 8):
                prof, engine = _make_subgraph_profile(
                    root, f"d{batch}", phase="decode", batch=batch, lengths=[1] * batch,
                    kv_lengths=[128] * batch, paged=True,
                )
                plan = lab.read(prof / "plan.json")
                plan["engine"]["model"] = engine["model"] = str(root)
                env = plan["environment"]
                env["model_files"]["config.json"] = digest(config)
                env["runtime"]["extensions"][ext.name] = digest(ext)
                artifacts.save_json(prof / "plan.json", plan)
                manifest = lab.read(prof / "inputs.json")
                manifest["plan.json"] = digest(prof / "plan.json")
                artifacts.save_json(prof / "inputs.json", manifest)
                profiles.append(prof)

            def git(source, cmd, *_):
                if cmd == "status":
                    return b""
                return env["commit" if source == root else "host_commit"].encode()

            def launch(folder, trial, *, worker, timeout_s):
                self.assertEqual(worker, subgraph_replay.WORKER)
                self.assertEqual(timeout_s, 50)
                self.assertEqual(trial.plan["scope"], "synthetic_subgraph")
                self.assertEqual(trial.plan["rounds"], 2)
                if trial.plan["candidate_sha256"]:
                    self.assertEqual(digest(folder / "candidate.py"), digest(candidate))
                else:
                    self.assertFalse((folder / "candidate.py").exists())
                rows = [dict(op=c["op"], validated=True, reference=[4, 4], candidate=[2, 2])
                        for c in trial.plan["cases"]]
                for rank in (0, 1):
                    save(folder / f"rank-{rank}.json", dict(rank=rank, results=rows))

            def run(*args):
                with redirect_stdout(io.StringIO()) as output:
                    self.assertEqual(cli.main(["run", str(out), *args]), 0)
                return json.loads(output.getvalue())

            p1, p2 = self._patch_lab_env(engine)
            with (
                p1, p2, patch.object(lab, "ENGINE", root), patch.object(lab, "RUNS", root / "runs"),
                patch.object(lab, "git", side_effect=git),
                patch.object(lab.node, "acquire_devices", return_value=nullcontext()) as lock,
                patch.object(operator_replay, "launch", side_effect=launch) as worker,
            ):
                for ops in (["gdn"], ["gdn", "rmsnorm"]):
                    out = root / "-".join(ops)
                    service.build_experiment(
                        op=ops, profiles=profiles, out_root=out, candidate_path=candidate, rounds=2, devices="2,3"
                    )
                    lock.reset_mock()
                    worker.reset_mock()
                    preview = run()
                    self.assertFalse(preview["will_execute"])
                    self.assertEqual(preview["devices"], "2,3")
                    with self.assertRaisesRegex(ValueError, "设备"):
                        service.run_experiment(out, devices="0,1", execute=True, candidate_path=candidate)
                    self.assertEqual([p["cases"][0]["rows"] for p in preview["plans"]], [4, 8])
                    with self.assertRaisesRegex(ValueError, "--candidate"):
                        service.run_experiment(out, execute=True)
                    with self.assertRaisesRegex(ValueError, "候选"):
                        service.run_experiment(out, execute=True, candidate_path=config)
                    lock.assert_not_called()
                    result = run("--execute", "--candidate", str(candidate), "--timeout", "50")
                    self.assertEqual(result["status"], "completed")
                    self.assertEqual(worker.call_args.args[1].plan["devices"], "2,3")
                    self.assertEqual(worker.call_count, 2)
                    self.assertEqual(lock.call_count, 2)
                    self.assertEqual(len(result["replays"]), 2)
                    for replay in result["replays"]:
                        self.assertTrue((Path(replay["folder"]) / "manifest.json").is_file())
                        self.assertEqual([r["op"] for r in replay["result"]["results"]], ops)
                out = root / "reference"
                service.build_experiment(op="gdn", profiles=profiles, out_root=out, rounds=2)
                with self.assertRaisesRegex(ValueError, "候选"):
                    service.run_experiment(out, execute=True, candidate_path=candidate)
                with self.assertRaisesRegex(ValueError, "留出"):
                    service.run_experiment(out, stage="heldout")
                baseline = run("--execute", "--timeout", "50")
                self.assertNotIn("candidate_us", baseline["replays"][0]["result"]["results"][0])
                # A stale second source must stop before launching even the first job.
                lock.reset_mock()
                (profiles[1] / "alignment.json").write_text("{}")
                with self.assertRaisesRegex(ValueError, "已变化"):
                    service.run_experiment(out, execute=True)
                lock.assert_not_called()

    def test_t12_negative_rejections(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            pre_prof, engine = _make_subgraph_profile(
                root,
                "pre_ok",
                phase="prefill",
                batch=2,
                lengths=[512, 512],
                kv_lengths=[0, 0],
            )
            dec_prof, _ = _make_subgraph_profile(
                root,
                "dec_ok",
                phase="decode",
                batch=4,
                lengths=[1] * 4,
                kv_lengths=[0] * 4,
            )
            bad_dim, _ = _make_subgraph_profile(
                root,
                "bad_dim",
                phase="decode",
                batch=4,
                lengths=[1] * 4,
                kv_lengths=[0] * 4,
                rmsnorm_rows=8,
            )
            bad_dtype, _ = _make_subgraph_profile(
                root,
                "bad_dtype",
                phase="decode",
                batch=4,
                lengths=[1] * 4,
                kv_lengths=[0] * 4,
                rmsnorm_dtype="FLOAT",
            )
            pad_gdn, _ = _make_subgraph_profile(
                root,
                "pad_gdn",
                phase="decode",
                batch=4,
                lengths=[1] * 4,
                kv_lengths=[0] * 4,
                capture_sizes=[8, 16, 32, 64],
                gdn_rows=8,
            )
            pad_attn, _ = _make_subgraph_profile(
                root,
                "pad_attn",
                phase="decode",
                batch=4,
                lengths=[1] * 4,
                kv_lengths=[0] * 4,
                capture_sizes=[8, 16, 32, 64],
                attn_rows=8,
            )
            miss_state, _ = _make_subgraph_profile(
                root,
                "miss_state",
                phase="decode",
                batch=4,
                lengths=[1] * 4,
                kv_lengths=[0] * 4,
                omit_gdn_state=True,
            )
            short_kv, _ = _make_subgraph_profile(
                root,
                "short_kv",
                phase="decode",
                batch=4,
                lengths=[1] * 4,
                kv_lengths=[200, 200, 200, 200],
                paged=True,
                attn_kv_blocks_override=2,
            )
            p1, p2 = self._patch_lab_env(engine)
            with p1, p2:
                # Wrong step (0 and out-of-bounds)
                for bad_step in (0, 2):
                    with self.assertRaises(ValueError, msg=f"step={bad_step}"):
                        service.build_experiment(
                            op="rmsnorm",
                            profiles=[dec_prof],
                            out_root=root / f"out_step_{bad_step}",
                            step=bad_step,
                        )
                # Wrong dimension & dtype
                with self.assertRaises(ValueError):
                    service.build_experiment(op="rmsnorm", profiles=[bad_dim], out_root=root / "o_dim")
                with self.assertRaises(ValueError):
                    service.build_experiment(op="rmsnorm", profiles=[bad_dtype], out_root=root / "o_dt")
                # Invalid padding on GDN and Attention
                with self.assertRaisesRegex(ValueError, "GDN"):
                    service.build_experiment(op="gdn", profiles=[pad_gdn], out_root=root / "o_pgdn")
                with self.assertRaisesRegex(ValueError, "Attention"):
                    service.build_experiment(op="attention", profiles=[pad_attn], out_root=root / "o_pattn")
                # Missing state on GDN
                with self.assertRaises((ValueError, IndexError)):
                    service.build_experiment(op="gdn", profiles=[miss_state], out_root=root / "o_mstate")
                # Insufficient paged KV blocks
                with self.assertRaisesRegex(ValueError, "KV 块数"):
                    service.build_experiment(op="attention", profiles=[short_kv], out_root=root / "o_kv")
                # Wrong phase: gdn_chunk on decode / gdn_recurrent on prefill
                with self.assertRaises(ValueError):
                    service.build_experiment(op="gdn_chunk", profiles=[dec_prof], out_root=root / "o_w1")
                with self.assertRaises(ValueError):
                    service.build_experiment(op="gdn_recurrent", profiles=[pre_prof], out_root=root / "o_w2")
                # Ambiguous 'gdn' across mixed prefill+decode profiles
                with self.assertRaises(ValueError):
                    service.build_experiment(op="gdn", profiles=[pre_prof, dec_prof], out_root=root / "o_mixp")

    def test_t12_poison_candidate_never_imported_or_executed(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            prof, engine = _make_subgraph_profile(
                root,
                "prof",
                phase="decode",
                batch=4,
                lengths=[1] * 4,
                kv_lengths=[0] * 4,
            )
            marker = root / "poison_executed.marker"
            poison = root / "poison_candidate.py"
            poison.write_text(
                f"from pathlib import Path\n"
                f"Path({str(marker)!r}).write_text('boom', encoding='utf-8')\n"
                f"raise RuntimeError('POISON CANDIDATE EXECUTED')\n",
                encoding="utf-8",
            )
            expected_sha = digest(poison)
            out_dir = root / "out_poison"
            p1, p2 = self._patch_lab_env(engine)
            with p1, p2:
                res = service.build_experiment(
                    op="rmsnorm",
                    profiles=[prof],
                    out_root=out_dir,
                    candidate_path=poison,
                )
            self.assertEqual(res["status"], "built")
            self.assertFalse(marker.exists(), "poison candidate must never be executed during build")
            plan = artifacts.load_json(out_dir / "plan.json")
            report = artifacts.load_json(out_dir / "build_report.json")
            self.assertEqual(plan["candidate_sha256"], expected_sha)
            self.assertEqual(report["diagnostics"]["candidate_sha256"], expected_sha)
            self.assertEqual(plan["variants"][1]["candidate_sha256"], expected_sha)

    def test_t12_gdn_decode_preprocess_never_replaces_gdn_recurrent(self):
        r_gdn = registry.resolve({"operator_id": "gdn", "phase": "decode"})
        self.assertEqual(r_gdn.status, "resolved")
        self.assertEqual(r_gdn.adapter_id, "gdn_recurrent")
        self.assertEqual(r_gdn.backend, "tp2_synthetic")

        r_rec = registry.resolve({"target": "ops/gdn.py", "method": "gdn-recurrent", "phase": "decode"})
        self.assertEqual(r_rec.status, "resolved")
        self.assertEqual(r_rec.adapter_id, "gdn_recurrent")

        r_pre = registry.resolve(
            {
                "target": "ops/gdn.py",
                "method": "pack-norm-gates",
                "flag": "qwen35_gdn_decode_preprocess",
                "phase": "decode",
            }
        )
        self.assertEqual(r_pre.status, "resolved")
        self.assertEqual(r_pre.adapter_id, "gdn_decode_preprocess")

        with self.assertRaises(registry.ConfigConflictError):
            registry.resolve(
                {
                    "operator_id": "gdn_recurrent",
                    "phase": "decode",
                    "flag": "qwen35_gdn_decode_preprocess",
                }
            )

    def test_t12_fit_replay_only_and_render_experiment_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            prof, engine = _make_subgraph_profile(
                root,
                "prof",
                phase="decode",
                batch=4,
                lengths=[1] * 4,
                kv_lengths=[0] * 4,
            )
            out_dir = root / "out_sub"
            p1, p2 = self._patch_lab_env(engine)
            with p1, p2:
                service.build_experiment(op="rmsnorm", profiles=[prof], out_root=out_dir)
            fit_res = analysis.fit_experiment(out_dir)
            self.assertEqual(fit_res["status"], "replay_only")
            self.assertIs(fit_res["export_allowed"], False)
            with self.assertRaises(ValueError):
                dispatch_render.render_policy(out_dir, mode="experiment")


class S4FixedMatrixPlannerTests(unittest.TestCase):
    def _signed_evidence(self, ctx: str, scenarios: dict, uncovered: list[str] | None = None) -> dict:
        ev = {
            "context_id": ctx,
            "scenarios": scenarios,
            "evidence_digest": planner.compute_evidence_digest(ctx, scenarios, uncovered),
        }
        if uncovered is not None:
            ev["uncovered_cases"] = uncovered
        return ev

    def test_t16_explicit_order_limit_and_rejections(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            run, plan = _create_matrix_run(root, "dec32", phase="decode", batch=32)

            sel = matrix.select(run, plan, cases=["D2", "D5", "D6"])
            self.assertEqual([w["case"] for w in sel["workloads"]], ["source", "D2", "D5", "D6"])
            self.assertEqual(sel["selection_source"], "explicit")

            # limit includes source
            sel_one = matrix.select(run, plan, limit=1)
            self.assertEqual([w["case"] for w in sel_one["workloads"]], ["source"])
            with self.assertRaises(ValueError):
                matrix.select(run, plan, limit=0)

            # duplicate explicit cases rejected
            with self.assertRaisesRegex(ValueError, "重复"):
                matrix.select(run, plan, cases=["D2", "D2"])

            # M1/M2 rejected
            for dyn in ("M1", "M2"):
                with self.assertRaises(ValueError):
                    matrix.select(run, plan, cases=[dyn])

            # Cross-phase rejected
            with self.assertRaises(ValueError):
                matrix.select(run, plan, cases=["P1"])

            # Over-capacity: skipped in auto mode without shrinking, rejected in explicit mode
            run_cap, plan_cap = _create_matrix_run(
                root,
                "dec_cap",
                phase="decode",
                batch=32,
                target="ops/linear.py",
                method="mm-allreduce",
                flag="qwen35_mm_allreduce_fused",
                max_num_seqs=128,
            )
            sel_auto = matrix.select(run_cap, plan_cap, limit=3)
            self.assertEqual([w["case"] for w in sel_auto["workloads"]], ["source", "D5"])
            self.assertIn("D6", sel_auto["skipped"])
            self.assertEqual(sel_auto["selection_source"], "keyword_fallback")
            with self.assertRaises(ValueError):
                matrix.select(run_cap, plan_cap, cases=["D6"])

    def test_t16_keyword_fallback_without_evidence_map(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            run, plan = _create_matrix_run(
                root,
                "dec_kw",
                phase="decode",
                batch=32,
                target="ops/linear.py",
                method="mm-allreduce",
                flag="qwen35_mm_allreduce_fused",
            )
            sel = matrix.select(run, plan, limit=3)
            self.assertEqual(sel["selection_source"], "keyword_fallback")
            self.assertEqual([w["case"] for w in sel["workloads"]], ["source", "D5", "D6"])

    def test_t16_evidence_priority_greedy_tiebreak_kv_diff_uncovered_and_determinism(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            run, plan = _create_matrix_run(
                root,
                "d4_src",
                phase="decode",
                batch=32,
                input_len=1024,
                context_id="ctx-b4",
            )
            # Priority tag on D2 beats huge weight on D3;
            # Greedy subtraction ensures shared case c_shared is counted only once;
            # Tie-break between D5 and D6 (both same prio=0, weight=500) picks D5 deterministically.
            scenarios = {
                "D4": [{"case_id": "c_src", "baseline_weight_us": 999.0, "priority_tags": []}],
                "D2": [
                    {"case_id": "c_prio", "baseline_weight_us": 1.0, "priority_tags": ["counterexample"]},
                    {"case_id": "c_shared", "baseline_weight_us": 400.0, "priority_tags": []},
                ],
                "D3": [
                    {"case_id": "c_shared", "baseline_weight_us": 400.0, "priority_tags": []},
                    {"case_id": "c_d3_only", "baseline_weight_us": 100.0, "priority_tags": []},
                ],
                "D5": [{"case_id": "c_d5", "baseline_weight_us": 500.0, "priority_tags": []}],
                "D6": [{"case_id": "c_d6", "baseline_weight_us": 500.0, "priority_tags": []}],
            }
            ev = self._signed_evidence("ctx-b4", scenarios, uncovered=["point_31", "point_33"])
            sel1 = matrix.select(run, plan, limit=4, evidence_map=ev)
            sel2 = matrix.select(run, plan, limit=4, evidence_map=ev)
            self.assertEqual(sel1, sel2)
            self.assertEqual(sel1["selection_source"], "evidence")
            # source (D4), then D2 (priority counterexample), then D5 (tie-break over D6 with weight 500 > D3's remaining 100), then D6 (weight 500 > D3's 100)
            self.assertEqual([w["case"] for w in sel1["workloads"]], ["source", "D2", "D5", "D6"])
            # Initial KV difference note for D5/D6 (512 vs source 1024)
            reason = sel1["workloads"][1]["reason"]
            self.assertIn("D5=512", reason)
            self.assertIn("D6=512", reason)
            self.assertIn("1024", reason)
            # Out-of-matrix points tracked in uncovered_cases
            self.assertIn("point_31", sel1["uncovered_cases"])
            self.assertIn("point_33", sel1["uncovered_cases"])
            self.assertIn("c_d3_only", sel1["uncovered_cases"])
            self.assertNotIn("c_prio", sel1["uncovered_cases"])
            self.assertNotIn("c_d5", sel1["uncovered_cases"])

            # Verify shared_graph_conflict and guard_boundary also trigger priority
            sc2 = {
                "D1": [{"case_id": "c_sg", "baseline_weight_us": 1.0, "priority_tags": ["shared_graph_conflict"]}],
                "D2": [{"case_id": "c_gb", "baseline_weight_us": 2.0, "priority_tags": ["guard_boundary"]}],
                "D3": [{"case_id": "c_heavy", "baseline_weight_us": 9999.0, "priority_tags": []}],
            }
            ev2 = self._signed_evidence("ctx-b4", sc2)
            sel_prio = matrix.select(run, plan, limit=3, evidence_map=ev2)
            self.assertEqual([w["case"] for w in sel_prio["workloads"]], ["source", "D2", "D1"])

            # Over-capacity scenario skipped in auto mode updates covered/uncovered strictly against selected
            run_cap, plan_cap = _create_matrix_run(
                root, "d4_cap", phase="decode", batch=32, input_len=1024, context_id="ctx-b4", max_num_seqs=128
            )
            sel_cap = matrix.select(run_cap, plan_cap, limit=4, evidence_map=ev)
            self.assertEqual([w["case"] for w in sel_cap["workloads"]], ["source", "D2", "D5", "D3"])
            self.assertIn("D6", sel_cap["skipped"])
            self.assertIn("c_d6", sel_cap["uncovered_cases"])

    def test_t16_unavailable_scenarios_do_not_consume_shared_coverage(self):
        with tempfile.TemporaryDirectory() as tmp:
            run, plan = _create_matrix_run(Path(tmp), "d4", max_num_seqs=128)
            shared = {"case_id": "shared", "baseline_weight_us": 1, "priority_tags": ["counterexample"]}
            ev = self._signed_evidence("ctx-b4", {
                "D6": [shared, {"case_id": "large", "baseline_weight_us": 1000}],
                "D2": [shared],
            })
            selected = matrix.select(run, plan, evidence_map=ev)
            self.assertEqual([w["case"] for w in selected["workloads"]], ["source", "D2"])
            self.assertIn("D6", selected["skipped"])
            self.assertEqual(selected["covered_cases"], ["shared"])
            self.assertEqual(selected["uncovered_cases"], ["large"])

    def test_t16_live_context_and_complete_evidence_digest_required(self):
        with tempfile.TemporaryDirectory() as tmp:
            run, plan = _create_matrix_run(Path(tmp), "d4")
            plan.pop("context_id")
            scenarios = {"D2": [{"case_id": "c", "baseline_weight_us": 10}]}
            ctx = planner.context_id_for_plan(plan)
            ev = self._signed_evidence(ctx, scenarios, ["gap"])
            self.assertEqual(matrix.select(run, plan, evidence_map=ev)["uncovered_cases"], ["gap"])
            for changed in (dict(ev, uncovered_cases=[]), dict(ev, uncovered_cases=["other"])):
                with self.assertRaisesRegex(ValueError, "摘要"):
                    matrix.select(run, plan, evidence_map=changed)
            with self.assertRaisesRegex(ValueError, "上下文"):
                matrix.select(run, plan, evidence_map=self._signed_evidence("other-engine", scenarios))
            ev.pop("evidence_digest")
            with self.assertRaisesRegex(ValueError, "摘要"):
                matrix.select(run, plan, evidence_map=ev)

    def test_t16_evidence_map_tamper_context_mismatch_and_dynamic_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            run, plan = _create_matrix_run(root, "d4_bad", phase="decode", batch=32, context_id="ctx-expected")
            scenarios = {
                "D2": [{"case_id": "c1", "baseline_weight_us": 10.0, "priority_tags": []}],
            }
            good_ev = self._signed_evidence("ctx-expected", scenarios)

            # Tampered evidence_digest
            tampered = dict(good_ev, evidence_digest="0" * 64)
            with self.assertRaisesRegex(ValueError, "摘要"):
                matrix.select(run, plan, limit=3, evidence_map=tampered)

            # Mismatched context_id
            wrong_ctx = self._signed_evidence("ctx-other", scenarios)
            with self.assertRaisesRegex(ValueError, "上下文"):
                matrix.select(run, plan, limit=3, evidence_map=wrong_ctx)

            # M1 inside evidence_map
            dyn_scenarios = {
                "M1": [{"case_id": "c_dyn", "baseline_weight_us": 50.0, "priority_tags": []}],
            }
            dyn_ev = self._signed_evidence("ctx-expected", dyn_scenarios)
            with self.assertRaisesRegex(ValueError, "M1|非固定"):
                matrix.select(run, plan, limit=3, evidence_map=dyn_ev)


class S4RollbackAndCompatibilityTests(unittest.TestCase):
    def test_t19_legacy_operator_replay_summarize_and_shadow(self):
        fixture = json.loads((FIXTURES / "legacy_operator_replay.json").read_text(encoding="utf-8"))
        summary = operator_replay.summarize(fixture["plan"], fixture["reports"])
        self.assertEqual(set(summary.keys()), {int(k) for k in fixture["expected_summary"]})
        for shape_str, expected in fixture["expected_summary"].items():
            got = summary[int(shape_str)]
            for key, val in expected.items():
                self.assertAlmostEqual(got[key], val, places=12)

        for idx, sc in enumerate(fixture["shadow_cases"]):
            cand_us = 100.0 * (1.0 - sc["operator_gain"])
            synth_results = {32: {"baseline_us": 100.0, "candidate_us": cand_us}}
            trace = {
                "submission_id": f"sub-{idx}",
                "workload_sha256": f"wl-{idx}",
                "binding_sha256": f"bd-{idx}",
                "phase": "decode",
                "steps": [{"rows": 32, "calls": 10}],
            }
            sub = {
                "submission_id": f"sub-{idx}",
                "workload_sha256": f"wl-{idx}",
                "binding_sha256": f"bd-{idx}",
                "workload": {"primary": "tpot_s"},
                "dev_result": {
                    "verdict": sc["dev_verdict"],
                    "primary": "tpot_s" if sc["primary_match"] else "ttft_s",
                    "gains": {"tpot_s": sc["dev_gain"]},
                    "mismatches_count": sc["mismatches_count"],
                },
            }
            rows = operator_replay.shadow([trace], [sub], synth_results)
            self.assertEqual(len(rows), 1)
            self.assertEqual(rows[0]["comparison"], sc["expected"], sc["name"])

    def test_t19_legacy_subgraph_replay_summarize(self):
        fixture = json.loads((FIXTURES / "legacy_subgraph_replay.json").read_text(encoding="utf-8"))
        out = subgraph_replay.summarize(fixture["plan"], fixture["reports"])
        self.assertEqual(out["scope"], "synthetic_subgraph")
        self.assertIsNone(out["acceptance_passed"])
        row = out["results"][0]
        self.assertEqual(row["reference_us"], fixture["expected_legacy_reference_us"])
        self.assertEqual(row["candidate_us"], fixture["expected_legacy_candidate_us"])
        self.assertAlmostEqual(
            row["speedup"],
            fixture["expected_legacy_reference_us"] / fixture["expected_legacy_candidate_us"],
            places=12,
        )

    def test_t19_operator_lab_demo_fit_audit_roundtrip(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "demo"
            created = service.create_demo(out)
            self.assertEqual(created["status"], "created")
            fitted = service.fit_experiment(out)
            self.assertEqual(fitted["status"], "fitted")
            audited = service.audit_experiment(out)
            self.assertEqual(audited["status"], "ok")
            self.assertEqual(audited["policy_sha256"], fitted["policy_sha256"])

    def test_t19_offline_operator_lab_modules_never_import_gpu_deps(self):
        repo = Path(__file__).resolve().parents[1]
        pkg_root = repo / "tools" / "operator_lab"
        modules: list[str] = []
        for path in sorted(pkg_root.rglob("*.py")):
            rel = path.relative_to(repo)
            if "workers" in rel.parts:
                continue
            parts = list(rel.with_suffix("").parts)
            if parts[-1] == "__init__":
                parts = parts[:-1]
            modules.append(".".join(parts))
        self.assertGreater(len(modules), 10)
        code = (
            "import importlib, sys\n"
            f"modules = {modules!r}\n"
            "for m in modules:\n"
            "    importlib.import_module(m)\n"
            "bad = [k for k in ('torch', 'torch_npu', 'vllm') if k in sys.modules]\n"
            "assert not bad, f'unexpected GPU imports: {bad}'\n"
        )
        proc = subprocess.run([sys.executable, "-c", code], cwd=repo, capture_output=True, text=True)
        self.assertEqual(proc.returncode, 0, msg=proc.stderr or proc.stdout)


if __name__ == "__main__":
    unittest.main()
