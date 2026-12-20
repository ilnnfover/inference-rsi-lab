"""Section 10.1 demo, dispatch policy, tamper audit, and mutation tests (T05-T08)."""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from tools.operator_lab import artifacts, service
from tools.operator_lab.dispatch.audit import load_policy_table_module


def _rewrite_batch_manifest(bdir: Path) -> None:
    manifest = artifacts.load_json(bdir / "manifest.json")
    updated = artifacts.write_manifest(bdir, sorted(manifest["files"].keys()), kind=manifest.get("kind", "operator_lab_batch"))
    if "batch" in manifest:
        updated["batch"] = manifest["batch"]
        artifacts.save_json(bdir / "manifest.json", updated)


class DemoAndDispatchTests(unittest.TestCase):
    def test_section_10_1_demo_end_to_end_cli(self):
        repo = Path(__file__).resolve().parents[1]
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "demo01"
            for args in (
                ["demo", "--out", str(root)],
                ["fit", str(root)],
                ["explain", str(root), "--case", "demo-5"],
                ["audit", str(root)],
                ["render", str(root), "--test-only"],
                ["audit", str(root)],
            ):
                proc = subprocess.run(
                    [sys.executable, "-m", "tools.operator_lab", *args],
                    cwd=repo,
                    capture_output=True,
                    text=True,
                )
                self.assertEqual(proc.returncode, 0, msg=f"args={args}\nstderr={proc.stderr}")

            policy = artifacts.load_json(root / "policy.json")
            self.assertTrue(policy["fixture_only"])
            self.assertIsNone(policy["acceptance_passed"])

            def _name(vid: str) -> str:
                if vid == "baseline":
                    return "baseline"
                return vid.split("-")[1]

            expected = {
                "demo-1": "v1",
                "demo-2": "baseline",
                "demo-3": "v2",
                "demo-4": "v2",
                "demo-5": "baseline",
                "demo-6": "baseline",
                "demo-7": "baseline",
                "demo-8": "baseline",
            }
            for cid, exp in expected.items():
                self.assertEqual(_name(policy["cases"][cid]["selected_variant"]), exp, cid)

            agg = policy["aggregate"]
            self.assertEqual(agg["hit_count"], 3)
            self.assertEqual(agg["total_production_cases"], 8)
            self.assertAlmostEqual(agg["weighted_local_gain"], 0.0275, places=12)

            # Check explain --case demo-5 reports both v1@demo-5 and v2@demo-8 conflicts with evidence refs
            exp5 = service.explain_case(root, "demo-5")
            conflict_pairs = {(_name(c["variant_id"]), c["case_id"], c["status"]) for c in exp5["conflicts"]}
            self.assertIn(("v1", "demo-5", "regression"), conflict_pairs)
            self.assertIn(("v2", "demo-8", "regression"), conflict_pairs)
            for c in exp5["conflicts"]:
                self.assertTrue(c["evidence_refs"])

            # Rendered whitelist table matches policy key by key and defaults unknown keys to baseline
            mod = load_policy_table_module(root / "exports" / "policy_table.py")
            self.assertTrue(mod.TEST_ONLY)
            for rk, route in policy["routes"].items():
                self.assertEqual(mod.select_variant(rk), route["selected_variant"])
            self.assertEqual(mod.select_variant("rk-unknown"), "baseline")

            # Experiment render must reject fixture_only demo
            with self.assertRaises(ValueError):
                service.render_policy(root, mode="experiment")

            # Idempotent repeated fit produces byte-identical policy.json
            before = (root / "policy.json").read_bytes()
            service.fit_experiment(root)
            self.assertEqual((root / "policy.json").read_bytes(), before)

    def test_mutation_delete_demo_3_forces_graph_4_fallback_and_probe(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "mut1"
            service.create_demo(root)
            bdir = root / "batches" / "batch-discovery"
            for rank in (0, 1):
                p = bdir / "samples" / f"rank-{rank}.jsonl"
                rows = [r for r in artifacts.load_jsonl(p) if r["case_id"] != "demo-3"]
                artifacts.save_jsonl(p, rows)
            _rewrite_batch_manifest(bdir)

            service.fit_experiment(root)
            policy = artifacts.load_json(root / "policy.json")
            self.assertEqual(policy["cases"]["demo-3"]["selected_variant"], "baseline")
            self.assertEqual(policy["cases"]["demo-4"]["selected_variant"], "baseline")
            probes = artifacts.load_json(root / "next_probes.json")["probes"]
            self.assertTrue(any(p["case_id"] == "demo-3" for p in probes))

    def test_mutation_heldout_v2_regression_never_switches_to_v1(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "mut2"
            info = service.create_demo(root)
            v1_id = info["variants"]["v1"]
            v2_id = info["variants"]["v2"]
            hdir = root / "batches" / "batch-heldout"
            for rank in (0, 1):
                p = hdir / "samples" / f"rank-{rank}.jsonl"
                rows = artifacts.load_jsonl(p)
                extra_v1 = []
                for r in rows:
                    if r["case_id"] == "demo-4" and r["variant_id"] == v2_id and r["arm"] == "candidate":
                        r["elapsed_us"] = 102.0 if rank == 0 else 101.0
                    # Inject tempting v1 held-out win to prove selector never re-picks runner-up.
                    if r["case_id"] in ("demo-3", "demo-4") and r["variant_id"] == v2_id:
                        clone = dict(r, variant_id=v1_id)
                        if clone["arm"] == "candidate":
                            clone["elapsed_us"] = 85.0 if rank == 0 else 84.0
                        extra_v1.append(clone)
                artifacts.save_jsonl(p, rows + extra_v1)
            _rewrite_batch_manifest(hdir)

            service.fit_experiment(root)
            policy = artifacts.load_json(root / "policy.json")
            self.assertEqual(policy["cases"]["demo-3"]["selected_variant"], "baseline")
            self.assertEqual(policy["cases"]["demo-4"]["selected_variant"], "baseline")
            rk4 = policy["cases"]["demo-4"]["route_key_id"]
            self.assertEqual(policy["routes"][rk4]["frozen_winner"], v2_id)
            self.assertEqual(policy["routes"][rk4]["reason"], "heldout_failed")

    def test_t06_unclosed_envelope_and_unresolved_alert_force_fallback(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "env"
            service.create_demo(root)
            plan = artifacts.load_json(root / "plan.json")
            rk1 = next(w["route_key_id"] for w in artifacts.load_jsonl(root / "workloads.jsonl") if w["case_id"] == "demo-1")
            plan["route_envelopes"][rk1]["class_coverage"]["logical_1_tail"] = "missing"
            artifacts.save_json(root / "plan.json", plan)
            service.fit_experiment(root)
            policy = artifacts.load_json(root / "policy.json")
            self.assertEqual(policy["cases"]["demo-1"]["selected_variant"], "baseline")
            self.assertEqual(policy["routes"][rk1]["reason"], "unsafe_or_incomplete")

    def test_t05_numerical_failure_blocks_policy(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "numfail"
            info = service.create_demo(root)
            v1_id = info["variants"]["v1"]
            bdir = root / "batches" / "batch-discovery"
            p0 = bdir / "samples" / "rank-0.jsonl"
            rows = artifacts.load_jsonl(p0)
            for r in rows:
                if r["case_id"] == "demo-1" and r["variant_id"] == v1_id and r["pair_id"] == 0 and r["arm"] == "candidate":
                    r["numerical_status"] = "failed"
                    break
            artifacts.save_jsonl(p0, rows)
            _rewrite_batch_manifest(bdir)

            service.fit_experiment(root)
            policy = artifacts.load_json(root / "policy.json")
            self.assertTrue(policy["global_blocked"])
            self.assertEqual(policy["aggregate"]["hit_count"], 0)

    def test_t07_audit_detects_tampering_and_unknown_variant(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "tamper"
            service.create_demo(root)
            service.fit_experiment(root)
            service.render_policy(root, mode="test-only")
            self.assertEqual(service.audit_experiment(root)["status"], "ok")

            # Tamper with exported table
            tp = root / "exports" / "policy_table.py"
            orig = tp.read_text(encoding="utf-8")
            tp.write_text(orig + "\n# tampered\n", encoding="utf-8")
            with self.assertRaises(ValueError):
                service.audit_experiment(root)
            tp.write_text(orig, encoding="utf-8")

            # Tamper with policy.json directly
            pol = artifacts.load_json(root / "policy.json")
            pol["cases"]["demo-2"]["selected_variant"] = "var-evil"
            artifacts.save_json(root / "policy.json", pol)
            with self.assertRaises(ValueError):
                service.audit_experiment(root)

    def test_t02_missing_production_timing_sets_overall_gain_none(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "miss"
            service.create_demo(root)
            # Remove fallback timing for demo-2 in held-out
            hdir = root / "batches" / "batch-heldout"
            for rank in (0, 1):
                p = hdir / "samples" / f"rank-{rank}.jsonl"
                rows = [r for r in artifacts.load_jsonl(p) if not (r["case_id"] == "demo-2" and r["variant_id"] == "baseline")]
                artifacts.save_jsonl(p, rows)
            _rewrite_batch_manifest(hdir)

            service.fit_experiment(root)
            agg = artifacts.load_json(root / "policy.json")["aggregate"]
            self.assertIsNone(agg["weighted_local_gain"])
            self.assertIn("demo-2", agg["missing_production_cases"])


if __name__ == "__main__":
    unittest.main()
