"""Section 10.1 demo, dispatch policy, tamper audit, and mutation tests (T05-T08)."""

from __future__ import annotations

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



    def test_pr124_p1_hit_numerical_seed_source_enforced(self):
        from tools.operator_lab import stats as op_stats

        def _mk(hit=True, nstat="ok", cand_seed_offset=0, rank1_src="src-1"):
            aa, cand = [], []
            for pid in range(8):
                order = "AB" if pid % 2 == 0 else "BA"
                for rk in (0, 1):
                    src = "src-1" if rk == 0 else rank1_src
                    for arm, val in (("a0", 100.0), ("a1", 100.0)):
                        aa.append({"batch_id": "b", "stage": "discovery", "case_id": "c1", "variant_id": "__aa__",
                                   "rank": rk, "pair_id": pid, "arm": arm, "order": order, "seed": pid,
                                   "repeats": 1, "elapsed_us": val, "hit": False, "numerical_status": "ok", "source_sha256": src})
                    cand.append({"batch_id": "b", "stage": "discovery", "case_id": "c1", "variant_id": "v1",
                                 "rank": rk, "pair_id": pid, "arm": "baseline", "order": order, "seed": pid,
                                 "repeats": 1, "elapsed_us": 100.0, "hit": False, "numerical_status": "ok", "source_sha256": src})
                    cand.append({"batch_id": "b", "stage": "discovery", "case_id": "c1", "variant_id": "v1",
                                 "rank": rk, "pair_id": pid, "arm": "candidate", "order": order, "seed": pid + cand_seed_offset,
                                 "repeats": 1, "elapsed_us": 90.0, "hit": hit, "numerical_status": nstat, "source_sha256": src})
            return cand, aa

        c, a = _mk(hit=False)
        self.assertEqual(op_stats.evaluate_case_variant(c, a, variant_id="v1")["status"], "inconclusive")
        c, a = _mk(nstat="skipped")
        self.assertEqual(op_stats.evaluate_case_variant(c, a, variant_id="v1")["status"], "invalid")
        c, a = _mk(cand_seed_offset=99)
        self.assertEqual(op_stats.evaluate_case_variant(c, a, variant_id="v1")["status"], "invalid")
        c, a = _mk(rank1_src="src-other")
        self.assertEqual(op_stats.evaluate_case_variant(c, a, variant_id="v1")["status"], "invalid")

    def test_pr124_p1_plan_provenance_tamper_blocks_experiment_render(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "prov"
            service.create_demo(root)
            plan = artifacts.load_json(root / "plan.json")
            plan["fixture_only"] = False
            plan["source_kind"] = "observed"
            artifacts.save_json(root / "plan.json", plan)
            service.fit_experiment(root)
            policy = artifacts.load_json(root / "policy.json")
            self.assertTrue(policy["provenance_conflict"])
            with self.assertRaises(ValueError):
                service.render_policy(root, mode="experiment")

    def test_pr124_p1_heldout_numerical_failure_triggers_global_block(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "hnum"
            info = service.create_demo(root)
            v1_id = info["variants"]["v1"]
            hdir = root / "batches" / "batch-heldout"
            p0 = hdir / "samples" / "rank-0.jsonl"
            rows = artifacts.load_jsonl(p0)
            for r in rows:
                if r["case_id"] == "demo-1" and r["variant_id"] == v1_id and r["pair_id"] == 0 and r["arm"] == "candidate":
                    r["numerical_status"] = "failed"
                    break
            artifacts.save_jsonl(p0, rows)
            _rewrite_batch_manifest(hdir)
            service.fit_experiment(root)
            policy = artifacts.load_json(root / "policy.json")
            self.assertTrue(policy["global_blocked"])
            self.assertEqual(policy["aggregate"]["hit_count"], 0)
            self.assertEqual(service.audit_experiment(root)["status"], "ok")

    def test_pr124_p1_audit_never_executes_policy_table_code(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "noexec"
            service.create_demo(root)
            service.fit_experiment(root)
            service.render_policy(root, mode="test-only")
            sentinel = root / "pwned.txt"
            tp = root / "exports" / "policy_table.py"
            tp.write_text(f"open({str(sentinel)!r}, 'w').write('bad')\n" + tp.read_text(encoding="utf-8"), encoding="utf-8")
            with self.assertRaises(ValueError):
                service.audit_experiment(root)
            self.assertFalse(sentinel.exists())

    def test_pr124_p2_missing_workload_row_blocks_route(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "dropwl"
            service.create_demo(root)
            wls = [w for w in artifacts.load_jsonl(root / "workloads.jsonl") if w["case_id"] != "demo-4"]
            artifacts.save_jsonl(root / "workloads.jsonl", wls)
            service.fit_experiment(root)
            policy = artifacts.load_json(root / "policy.json")
            self.assertEqual(policy["cases"]["demo-3"]["selected_variant"], "baseline")
            self.assertEqual(policy["cases"]["demo-4"]["selected_variant"], "baseline")
            probes = artifacts.load_json(root / "next_probes.json")["probes"]
            self.assertTrue(any(p["case_id"] == "demo-4" and p["reason"] == "missing_workload" for p in probes))

    def test_pr124_p2_single_fallback_pair_invalidates_overall_gain(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "fb1"
            service.create_demo(root)
            hdir = root / "batches" / "batch-heldout"
            for rank in (0, 1):
                p = hdir / "samples" / f"rank-{rank}.jsonl"
                kept = []
                for r in artifacts.load_jsonl(p):
                    if r["case_id"] == "demo-2" and r["variant_id"] == "baseline":
                        if r["pair_id"] != 0:
                            continue
                        if r["arm"] == "fallback":
                            r["elapsed_us"] = 10.0
                    kept.append(r)
                artifacts.save_jsonl(p, kept)
            _rewrite_batch_manifest(hdir)
            service.fit_experiment(root)
            agg = artifacts.load_json(root / "policy.json")["aggregate"]
            self.assertIsNone(agg["weighted_local_gain"])
            self.assertIn("demo-2", agg["missing_production_cases"])

    def test_pr124_p2_merge_all_five_missing_fields_in_probes(self):
        from tools.operator_lab.dispatch.selector import _build_next_probes

        wls = [{"case_id": "c1", "route_key_id": "rk1", "weight": 1.0, "estimated_ref_us": 10.0}]
        fields = ["a_stride", "b_stride", "packed_stride", "runtime_mode", "graph_key"]
        routes = {
            "rk1": {
                "required_cases": ["c1"],
                "reason": "unsafe_or_incomplete",
                "envelope_reasons": [f"missing_field:c1:{f}" for f in fields],
                "conflicts": [],
            }
        }
        probes = _build_next_probes(wls, routes, {})
        mf = next(p["missing_fields"] for p in probes if p["case_id"] == "c1" and p["reason"] == "missing_required_field")
        self.assertEqual(mf, sorted(fields))

    def test_pr124_r2_p1_workload_source_outside_plan_profiles_blocked(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "src_mismatch"
            service.create_demo(root)
            plan = artifacts.load_json(root / "plan.json")
            plan["fixture_only"] = False
            plan["source_kind"] = "observed"
            plan["profiles"] = [{"name": "prof-A", "inputs_sha256": "sha-A"}]
            artifacts.save_json(root / "plan.json", plan)

            wls = artifacts.load_jsonl(root / "workloads.jsonl")
            for w in wls:
                w["source_kind"] = "observed"
                w["occurrences"] = [{"profile": "prof-B", "inputs_sha256": "sha-B", "calls": 1}]
            artifacts.save_jsonl(root / "workloads.jsonl", wls)

            for bname in ("batch-discovery", "batch-heldout"):
                bdir = root / "batches" / bname
                for rank in (0, 1):
                    sp = bdir / "samples" / f"rank-{rank}.jsonl"
                    rows = artifacts.load_jsonl(sp)
                    for r in rows:
                        r["source_sha256"] = "sha-B"
                    artifacts.save_jsonl(sp, rows)
                _rewrite_batch_manifest(bdir)
                mp = bdir / "manifest.json"
                m = artifacts.load_json(mp)
                m["batch"]["fixture_only"] = False
                artifacts.save_json(mp, m)

            # Bind selection_sha256 & discovery_digest on forged non-fixture heldout batch so provenance check runs directly.
            from rsi_lab.core.evidence import digest as _digest
            from tools.operator_lab.dispatch.audit import _collect_stage_evals as _collect
            from tools.operator_lab.dispatch.selector import select_discovery as _sel_disc

            disc_evals, _, disc_dig, _ = _collect(plan, wls, root, "discovery")
            sel_obj = _sel_disc(plan, wls, disc_evals, discovery_digest=disc_dig)
            artifacts.save_json(root / "selection.json", sel_obj)
            sel_sha = _digest(root / "selection.json")
            hmp = root / "batches" / "batch-heldout" / "manifest.json"
            hm = artifacts.load_json(hmp)
            hm["batch"]["selection_sha256"] = sel_sha
            hm["batch"]["discovery_digest"] = disc_dig
            artifacts.save_json(hmp, hm)

            service.fit_experiment(root)
            policy = artifacts.load_json(root / "policy.json")
            self.assertTrue(policy["provenance_conflict"])
            for route in policy["routes"].values():
                self.assertEqual(route["selected_variant"], "baseline")
            with self.assertRaises(ValueError):
                service.render_policy(root, mode="experiment")

    def test_pr124_r2_p1_extra_unfrozen_required_case_forces_fallback(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "extra_req"
            service.create_demo(root)
            wls = artifacts.load_jsonl(root / "workloads.jsonl")
            demo1 = dict(next(w for w in wls if w["case_id"] == "demo-1"))
            demo_new = dict(demo1)
            demo_new["case_id"] = "demo-new"
            demo_new["required_for_dispatch"] = True
            wls.append(demo_new)
            artifacts.save_jsonl(root / "workloads.jsonl", wls)

            service.fit_experiment(root)
            policy = artifacts.load_json(root / "policy.json")
            rk1 = demo1["route_key_id"]
            self.assertFalse(policy["routes"][rk1]["envelope_closed"])
            self.assertIn("extra_required_workload:demo-new", policy["routes"][rk1]["envelope_reasons"])
            self.assertEqual(policy["routes"][rk1]["selected_variant"], "baseline")
            self.assertEqual(service.audit_experiment(root)["status"], "ok")

    def test_pr124_r2_p2_boundary_case_excluded_from_production_gain(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "boundary_role"
            service.create_demo(root)
            wls = artifacts.load_jsonl(root / "workloads.jsonl")
            for w in wls:
                if w["case_id"] == "demo-1":
                    w["role"] = "boundary"
                    w["weight"] = 100.0
                    w["required_for_dispatch"] = True
            artifacts.save_jsonl(root / "workloads.jsonl", wls)

            service.fit_experiment(root)
            policy = artifacts.load_json(root / "policy.json")
            agg = policy["aggregate"]
            self.assertEqual(agg["total_production_cases"], 7)
            # Remaining 7 cases (weight=1 each): demo-3 (9%) + demo-4 (5%), others 0% -> 14/700 = 0.02
            self.assertAlmostEqual(agg["weighted_local_gain"], 0.02, places=6)
            self.assertEqual(service.audit_experiment(root)["status"], "ok")

        # Verify boundary case still participates in route safety gating (vetoes unsafe variant).
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "boundary_veto"
            service.create_demo(root)
            wls = artifacts.load_jsonl(root / "workloads.jsonl")
            for w in wls:
                if w["case_id"] == "demo-1":
                    w["role"] = "boundary"
                    w["weight"] = 100.0
                    w["required_for_dispatch"] = True
            artifacts.save_jsonl(root / "workloads.jsonl", wls)
            ddir = root / "batches" / "batch-discovery"
            for rank in (0, 1):
                sp = ddir / "samples" / f"rank-{rank}.jsonl"
                rows = artifacts.load_jsonl(sp)
                for r in rows:
                    if r["case_id"] == "demo-1" and r["arm"] == "candidate":
                        r["numerical_status"] = "failed"
                artifacts.save_jsonl(sp, rows)
            _rewrite_batch_manifest(ddir)
            service.fit_experiment(root)
            policy = artifacts.load_json(root / "policy.json")
            self.assertTrue(policy["global_blocked"])
            for route in policy["routes"].values():
                self.assertEqual(route["selected_variant"], "baseline")


class EvidenceBindingTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        service.create_demo(self.root)

    def test_failed_control_arms_block_every_route(self):
        for stage, arm in (("discovery", "a0"), ("heldout", "a1"), ("heldout", "fallback")):
            with self.subTest(stage=stage, arm=arm):
                root = self.root / f"{stage}-{arm}"
                service.create_demo(root)
                batch = root / "batches" / f"batch-{stage}"
                path = batch / "samples/rank-0.jsonl"
                rows = artifacts.load_jsonl(path)
                next(r for r in rows if r["arm"] == arm)["numerical_status"] = "failed"
                artifacts.save_jsonl(path, rows)
                _rewrite_batch_manifest(batch)
                service.fit_experiment(root)
                policy = artifacts.load_json(root / "policy.json")
                self.assertTrue(policy["global_blocked"])
                self.assertEqual(policy["aggregate"]["hit_count"], 0)
                self.assertEqual(service.audit_experiment(root)["status"], "ok")

    def test_workload_identity_checked_before_selection(self):
        path = self.root / "workloads.jsonl"
        original = artifacts.load_jsonl(path)
        for key in ("route_key", "context_id", "operator_id", "case_id"):
            with self.subTest(key=key):
                value = original[1][key] if key in ("route_key", "case_id") else "other"
                artifacts.save_jsonl(path, [dict(original[0], **{key: value}), *original[1:]])
                with self.assertRaisesRegex(ValueError, key):
                    service.fit_experiment(self.root)
        self.assertFalse((self.root / "selection.json").exists())

    def test_closed_route_requires_frozen_case_set(self):
        plan = artifacts.load_json(self.root / "plan.json")
        rk = artifacts.load_jsonl(self.root / "workloads.jsonl")[0]["route_key_id"]
        del plan["route_envelopes"][rk]["required_cases"]
        artifacts.save_json(self.root / "plan.json", plan)
        service.fit_experiment(self.root)
        route = artifacts.load_json(self.root / "policy.json")["routes"][rk]
        self.assertFalse(route["envelope_closed"])
        self.assertEqual(route["selected_variant"], "baseline")

    def test_sample_batch_and_stage_match_manifest(self):
        batch = self.root / "batches/batch-discovery"
        path = batch / "samples/rank-1.jsonl"
        rows = artifacts.load_jsonl(path)
        for key, value in (("batch_id", "other"), ("stage", "heldout")):
            with self.subTest(key=key):
                artifacts.save_jsonl(path, [dict(rows[0], **{key: value}), *rows[1:]])
                _rewrite_batch_manifest(batch)
                with self.assertRaisesRegex(ValueError, "batch_id/stage"):
                    service.fit_experiment(self.root)

    def test_both_manifests_must_cover_consumed_rank_file(self):
        service.fit_experiment(self.root)
        batch = self.root / "batches/batch-discovery"
        sample = batch / "samples/rank-1.jsonl"
        for folder, check in ((self.root, service.audit_experiment), (batch, service.fit_experiment)):
            with self.subTest(folder=folder):
                path = folder / "manifest.json"
                manifest = artifacts.load_json(path)
                del manifest["files"][sample.relative_to(folder).as_posix()]
                artifacts.save_json(path, manifest)
                with self.assertRaisesRegex(ValueError, "未覆盖.*rank-1"):
                    check(self.root)

    def test_field_origins_must_match_observed_label_for_export(self):
        from tools.operator_lab.dispatch.audit import verify_experiment_provenance

        plan = {"source_kind": "observed", "profiles": [{"inputs_sha256": "A"}]}
        wl = {
            "case_id": "c",
            "source_kind": "observed",
            "occurrences": plan["profiles"],
            "field_origins": {"op_rows": "observed", "logical_tokens": "observed", "stride": "observed"},
        }
        for origin in ("observed", "derived", "synthetic", "unknown"):
            with self.subTest(origin=origin):
                wl["field_origins"]["stride"] = origin
                errors = verify_experiment_provenance(plan, [wl], [], require_experiment_eligible=True)
                self.assertEqual(errors, [] if origin == "observed" else ["field_not_observed:c:stride"])


if __name__ == "__main__":
    unittest.main()
