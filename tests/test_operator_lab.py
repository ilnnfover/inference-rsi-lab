"""Core CPU unit tests for tools.operator_lab (contracts, registry, stats, CLI)."""

from __future__ import annotations

import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from tools.operator_lab import artifacts, contracts, registry, stats
from tools.operator_lab.dispatch.selector import select_discovery
from tools.replay import subgraph_replay_worker as replay


def _make_pair_samples(
    *,
    batch_id: str,
    stage: str,
    case_id: str,
    variant_id: str,
    ref_arm: str,
    alt_arm: str,
    ref_r0: list[float],
    ref_r1: list[float],
    alt_r0: list[float],
    alt_r1: list[float],
    orders: list[str] | None = None,
    repeats: int = 1,
    numerical_status: str = "ok",
) -> list[dict]:
    n = len(ref_r0)
    orders = orders or [("AB" if i % 2 == 0 else "BA") for i in range(n)]
    out = []
    for i in range(n):
        for rank, rv, av in ((0, ref_r0[i], alt_r0[i]), (1, ref_r1[i], alt_r1[i])):
            for arm, val in ((ref_arm, rv), (alt_arm, av)):
                out.append(
                    {
                        "batch_id": batch_id,
                        "stage": stage,
                        "case_id": case_id,
                        "variant_id": variant_id,
                        "rank": rank,
                        "pair_id": i,
                        "arm": arm,
                        "order": orders[i],
                        "seed": 100 + i,
                        "repeats": repeats,
                        "elapsed_us": val * repeats,
                        "hit": arm == "candidate",
                        "numerical_status": numerical_status,
                        "source_sha256": "test-src",
                    }
                )
    return out


class OptimizedChecks(unittest.TestCase):
    def test_gdn_enforces_checks_without_asserts_under_optimized_python(self):
        import ast

        script = Path(__file__).resolve().parents[1] / "tools/operator_lab/adapters/gdn_decode_preprocess.py"
        tree = ast.parse(script.read_text(encoding="utf-8"), filename=str(script))
        asserts = [n.lineno for n in ast.walk(tree) if isinstance(n, ast.Assert)]
        self.assertEqual(asserts, [])
        cmd = [sys.executable, "-O", "-m", "tools.operator_lab", "--help"]
        proc = subprocess.run(cmd, cwd=Path(__file__).resolve().parents[1], capture_output=True, text=True)
        self.assertEqual(proc.returncode, 0, proc.stderr)

    def test_replay_rejects_unknown_op_and_wrong_block_count(self):
        case = dict(op="unknown", rows=1)
        with patch.object(replay, "torch", create=True):
            with self.assertRaisesRegex(ValueError, "unknown"):
                replay.inputs(case)
            with self.assertRaisesRegex(ValueError, "unknown"):
                replay.reference(case, {})
            case.update(op="attention", paged=True, lengths=[1], kv_lengths=[128], compact_blocks=1)
            with self.assertRaisesRegex(ValueError, "compact_blocks"):
                replay.inputs(case)

    def test_win_requires_metrics(self):
        context = dict(engine_commit="e", host_commit="h", model_type="m", hardware_tag="npu",
                       dtype="bf16", tp=2, ep=1, pcp=1)
        plan = dict(context=context, context_id=contracts.make_context_id(context),
                    operator_id="gdn", variants=[{"variant_id": "v1"}])
        key, route = contracts.make_route_key(runtime_mode="NONE", graph_key=None)
        case = dict(case_id="c1", context_id=plan["context_id"], operator_id="gdn",
                    route_key_id=key, route_key=route)
        win = dict(status="win", metrics=None, reason_codes=[], evidence_refs=[])
        with self.assertRaisesRegex(ValueError, "metrics"):
            select_discovery(plan, [case], {("c1", "v1"): win}, discovery_digest="demo")


class ContractsAndRegistryTests(unittest.TestCase):
    def test_t02_distinct_variant_ids_for_empty_patch_switches(self):
        empty_patch = "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
        a = contracts.make_variant_id(
            name="opt",
            code_sha256="c1",
            build_id="b1",
            abi="abi1",
            effective_switches={"qwen35_flag_a": True},
            patch_sha256=empty_patch,
        )
        b = contracts.make_variant_id(
            name="opt",
            code_sha256="c1",
            build_id="b1",
            abi="abi1",
            effective_switches={"qwen35_flag_b": True},
            patch_sha256=empty_patch,
        )
        self.assertNotEqual(a, b)

    def test_route_key_rejects_unknown_full_graph_key(self):
        with self.assertRaises(ValueError):
            contracts.make_route_key(runtime_mode="FULL", graph_key=None)
        with self.assertRaises(ValueError):
            contracts.make_route_key(runtime_mode="FULL", graph_key="unknown")

    def test_require_finite_rejects_nan_and_inf(self):
        with self.assertRaises(ValueError):
            contracts.require_finite_payload({"x": float("nan")})
        with self.assertRaises(ValueError):
            contracts.require_finite_payload([float("inf")])

    def test_registry_resolves_all_expected_adapters(self):
        # MM-AllReduce
        r = registry.resolve({"flag": "qwen35_mm_allreduce_fused", "target": "vllm_ascend/ops/linear.py", "phase": "decode"})
        self.assertEqual(r.status, "resolved")
        self.assertEqual(r.adapter_id, "mm_allreduce")
        self.assertEqual(r.backend, "tp2_hccl")

        # GDN decode preprocess via config flag and env alias
        for flag in ("qwen35_gdn_decode_preprocess", "VLLM_HUST_GDN_DECODE_PREPROCESS"):
            r = registry.resolve({"flag": flag, "target": "ops/gdn.py", "phase": "decode", "required_capabilities": ["dispatch"]})
            self.assertEqual(r.status, "resolved")
            self.assertEqual(r.adapter_id, "gdn_decode_preprocess")

        # GDN decode preprocess must NOT match prefill or sibling GDN ops
        r_pre = registry.resolve({"flag": "qwen35_gdn_decode_preprocess", "target": "ops/gdn.py", "phase": "prefill"})
        self.assertEqual(r_pre.status, "unsupported")
        self.assertIn("unsupported_phase", r_pre.reason_codes)

        for excl_flag in ("VLLM_HUST_D4_CONV_PACK", "VLLM_HUST_GDN_UNPACK_FUSED", "VLLM_HUST_GDN_MERGE_INPROJ", "VLLM_HUST_GDN_SPLIT_BA"):
            r_excl = registry.resolve({"flag": excl_flag, "target": "ops/gdn.py", "phase": "decode"})
            self.assertEqual(r_excl.status, "unsupported")

        # Legacy gdn split by phase
        self.assertEqual(registry.resolve({"operator_id": "gdn", "phase": "prefill"}).adapter_id, "gdn_chunk")
        self.assertEqual(registry.resolve({"operator_id": "gdn", "phase": "decode"}).adapter_id, "gdn_recurrent")
        self.assertEqual(registry.resolve({"operator_id": "gdn"}).status, "unsupported")

        # Legacy 4 other ops
        for op in ("moe_router", "rmsnorm", "rope", "attention"):
            self.assertEqual(registry.resolve({"operator_id": op, "phase": "decode"}).adapter_id, op)

        # Target-only on ops/gdn.py is ambiguous -> unsupported
        self.assertEqual(registry.resolve({"target": "ops/gdn.py", "phase": "decode"}).status, "unsupported")

    def test_registry_conflicts_raise_config_conflict_error(self):
        with self.assertRaises(registry.ConfigConflictError):
            registry.resolve({"operator_id": "gdn_decode_preprocess", "flag": "VLLM_HUST_D4_CONV_PACK"})
        with self.assertRaises(registry.ConfigConflictError):
            registry.resolve({"flag": "qwen35_mm_allreduce_fused", "target": "ops/gdn.py"})
        with self.assertRaises(registry.ConfigConflictError):
            registry.resolve({"operator_id": "rmsnorm", "target": "ops/linear.py"})


class StatsEngineTests(unittest.TestCase):
    def _aa(self, n: int = 8, jitter: float = 0.0) -> list[dict]:
        vals_a = [100.0] * n
        vals_b = [100.0 * (1.0 + (jitter if i % 2 == 0 else -jitter)) for i in range(n)]
        return _make_pair_samples(
            batch_id="b1", stage="discovery", case_id="c1", variant_id="__aa__",
            ref_arm="a0", alt_arm="a1", ref_r0=vals_a, ref_r1=vals_a, alt_r0=vals_b, alt_r1=vals_b,
        )

    def test_invalid_timing_preserves_fallback_and_candidate_outcomes(self):
        t = [100.0] * 8
        for arm in ("fallback", "candidate"):
            rows = _make_pair_samples(
                batch_id="b1", stage="discovery", case_id="c1", variant_id="v1",
                ref_arm="baseline", alt_arm=arm, ref_r0=t, ref_r1=t, alt_r0=t, alt_r1=t,
            )
            rows[0]["elapsed_us"] = None
            if arm == "fallback":
                self.assertIsNone(stats.evaluate_fallback_samples(rows))
            else:
                result = stats.evaluate_case_variant(rows, self._aa(), variant_id="v1")
                self.assertEqual(result["status"], "invalid")
                self.assertEqual(result["reason_codes"], ["invalid_timing:pair=0"])

    def test_t03_win_and_noise_and_order_and_single_rank_regression(self):
        # Clear win
        win_s = _make_pair_samples(
            batch_id="b1", stage="discovery", case_id="c1", variant_id="v1",
            ref_arm="baseline", alt_arm="candidate",
            ref_r0=[100.0] * 8, ref_r1=[99.0] * 8,
            alt_r0=[92.0] * 8, alt_r1=[91.0] * 8,
        )
        res = stats.evaluate_case_variant(win_s, self._aa(), variant_id="v1")
        self.assertEqual(res["status"], "win")
        self.assertAlmostEqual(res["metrics"]["median_gain"], 0.08, places=12)

        # High A/A noise swallows 8% gain
        res_noisy = stats.evaluate_case_variant(win_s, self._aa(jitter=0.10), variant_id="v1")
        self.assertEqual(res_noisy["status"], "inconclusive")
        self.assertIn("within_noise_band", res_noisy["reason_codes"])

        # AB positive, BA negative -> order conflict
        alt_r0 = [90.0 if i % 2 == 0 else 102.0 for i in range(8)]
        order_s = _make_pair_samples(
            batch_id="b1", stage="discovery", case_id="c1", variant_id="v1",
            ref_arm="baseline", alt_arm="candidate",
            ref_r0=[100.0] * 8, ref_r1=[99.0] * 8,
            alt_r0=alt_r0, alt_r1=[90.0] * 8,
        )
        res_order = stats.evaluate_case_variant(order_s, self._aa(), variant_id="v1")
        self.assertEqual(res_order["status"], "inconclusive")
        self.assertIn("order_effect_conflict", res_order["reason_codes"])

        # Single-rank regression even when slow-rank improves
        srank_s = _make_pair_samples(
            batch_id="b1", stage="discovery", case_id="c1", variant_id="v1",
            ref_arm="baseline", alt_arm="candidate",
            ref_r0=[100.0] * 8, ref_r1=[50.0] * 8,
            alt_r0=[90.0] * 8, alt_r1=[60.0] * 8,
        )
        res_sr = stats.evaluate_case_variant(srank_s, self._aa(), variant_id="v1")
        self.assertEqual(res_sr["status"], "regression")
        self.assertIn("single_rank_regression", res_sr["reason_codes"])

    def test_t03_min_abs_saved_us_and_repeats_cache_warning(self):
        # Small micro-kernel: 1.0 us -> 0.9 us is 10% relative gain, but only 0.1 us saved.
        small_s = _make_pair_samples(
            batch_id="b1", stage="discovery", case_id="c1", variant_id="v1",
            ref_arm="baseline", alt_arm="candidate",
            ref_r0=[1.0] * 8, ref_r1=[0.95] * 8,
            alt_r0=[0.9] * 8, alt_r1=[0.85] * 8,
            repeats=10,
        )
        res = stats.evaluate_case_variant(small_s, self._aa(), variant_id="v1", min_abs_saved_us=0.5)
        self.assertEqual(res["status"], "inconclusive")
        self.assertIn("below_min_abs_saved_us", res["reason_codes"])
        self.assertTrue(res["metrics"]["cache_hot_warning"])

    def test_t03_missing_aa_and_insufficient_rounds_and_numerical_fail(self):
        win_s = _make_pair_samples(
            batch_id="b1", stage="discovery", case_id="c1", variant_id="v1",
            ref_arm="baseline", alt_arm="candidate",
            ref_r0=[100.0] * 8, ref_r1=[99.0] * 8,
            alt_r0=[92.0] * 8, alt_r1=[91.0] * 8,
        )
        self.assertEqual(stats.evaluate_case_variant(win_s, [], variant_id="v1")["status"], "missing_evidence")
        self.assertEqual(stats.evaluate_case_variant(win_s[:8], self._aa(), variant_id="v1")["status"], "missing_evidence")
        bad_s = _make_pair_samples(
            batch_id="b1", stage="discovery", case_id="c1", variant_id="v1",
            ref_arm="baseline", alt_arm="candidate",
            ref_r0=[100.0] * 8, ref_r1=[99.0] * 8,
            alt_r0=[92.0] * 8, alt_r1=[91.0] * 8,
            numerical_status="failed",
        )
        self.assertEqual(stats.evaluate_case_variant(bad_s, self._aa(), variant_id="v1")["status"], "incorrect")

    def test_t01_duplicate_and_missing_rank_rejected_by_batch_loader(self):
        with tempfile.TemporaryDirectory() as tmp:
            bdir = Path(tmp) / "b1"
            s = _make_pair_samples(
                batch_id="b1", stage="discovery", case_id="c1", variant_id="v1",
                ref_arm="baseline", alt_arm="candidate",
                ref_r0=[100.0], ref_r1=[100.0], alt_r0=[90.0], alt_r1=[90.0],
            )
            r0 = [x for x in s if x["rank"] == 0]
            artifacts.save_jsonl(bdir / "samples" / "rank-0.jsonl", r0)

            def bind(files):
                manifest = artifacts.write_manifest(bdir, files)
                manifest["batch"] = {"batch_id": bdir.name, "stage": "discovery"}
                artifacts.save_json(bdir / "manifest.json", manifest)

            bind(["samples/rank-0.jsonl"])
            with self.assertRaisesRegex(ValueError, "rank-1"):
                stats.load_and_validate_batch_samples(bdir)

            # Duplicate key rejected
            artifacts.save_jsonl(bdir / "samples" / "rank-0.jsonl", r0 + [r0[0]])
            artifacts.save_jsonl(bdir / "samples" / "rank-1.jsonl", [x for x in s if x["rank"] == 1])
            bind(["samples/rank-0.jsonl", "samples/rank-1.jsonl"])
            with self.assertRaisesRegex(ValueError, "重复样本键"):
                stats.load_and_validate_batch_samples(bdir)

    def test_t09_cli_offline_zero_torch_import(self):
        repo = Path(__file__).resolve().parents[1]
        code = (
            "import sys; "
            "from tools.operator_lab import service, registry, stats, compat; "
            "assert 'torch' not in sys.modules and 'torch_npu' not in sys.modules and 'vllm' not in sys.modules"
        )
        proc = subprocess.run([sys.executable, "-c", code], cwd=repo, capture_output=True, text=True)
        self.assertEqual(proc.returncode, 0, msg=proc.stderr)
        # Ensure __main__ works via -m
        h = subprocess.run([sys.executable, "-m", "tools.operator_lab", "--help"], cwd=repo, capture_output=True, text=True)
        self.assertEqual(h.returncode, 0, msg=h.stderr)
        self.assertIn("demo", h.stdout)


if __name__ == "__main__":
    unittest.main()
