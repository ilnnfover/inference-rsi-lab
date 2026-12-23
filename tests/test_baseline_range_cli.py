"""Read-only CLI for comparing archived, physical operator coverage across phases."""

import io
import json
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

import catalog
import lab
from tests.test_baseline_coverage import event
from tools.quick_graphs import DEFAULT


class RangeCLI(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.enterContext(patch.object(lab, "RUNS", self.root))
        self.enterContext(patch.object(lab, "execute", side_effect=AssertionError))
        self.enterContext(patch.object(lab, "current_execution", side_effect=AssertionError))
        self.arm("before", False)
        self.arm("after", True)

    def arm(self, name, on):
        root = self.root / name
        root.mkdir()
        flags = ["qwen35_gdn_decode_preprocess", "qwen35_moe_decode_dispatch"]
        settings = catalog.switches(flags, on)
        environment = dict(
            registry_files=catalog.registry_snapshot(),
            registry=catalog.fingerprint(),
            model_files={
                "config.json": "5e4d7f74fec2f360eb9cfbfcd6ec0c4c76e684d3a11caaed259d9fd9bfbc7944"
            },
            runtime=dict(logical_to_physical={"0": "0", "1": "5"}),
            source="checkout",
        )
        pin = catalog.read("baseline")
        environment.update(commit=pin["development"], host_commit=pin["host"])
        plan = dict(
            scope="diagnostic",
            trace=True,
            variant="both" if on else "off",
            acceptance_passed=None,
            engine=lab.engine_config(),
            devices="0,1",
            environment=environment,
            settings=settings,
            patch_sha256=lab.digest(
                lab.ROOT / "hub/submissions/opt02-d1-moe-sparse-gmm/candidate.patch"
            ),
            cases=[["case", [1024], [2], 1]],
        )
        lab.save(root / "plan.json", plan)
        lab.save(
            root / "reservation.json",
            dict(
                name=name, status="complete", devices=environment["runtime"]["logical_to_physical"]
            ),
        )
        lab.save(root / "launch.json", dict(source="checkout"))
        lab.save(
            root / "scope.graph.json",
            dict(
                cudagraph_mode="FULL_AND_PIECEWISE",
                max_cudagraph_capture_size=512,
                cudagraph_capture_sizes=DEFAULT,
            ),
        )
        self.events(root, on)
        self.seal(root)

    @staticmethod
    def events(root, on):
        _, anchor, obs = event(1, 1, on, name="d")
        anchor.update(request_hash="d", cohort_hash="same", graph="FULL_AND_PIECEWISE")
        cap = dict(
            event="capture",
            descriptor=obs["graph"],
            graph_instance=1,
            calls=obs["calls"],
            layout=obs["gdn"],
            moe=obs["moe"],
        )
        replay = dict(
            event="replay",
            descriptor=obs["graph"],
            graph_instance=1,
            runtime_mode="FULL",
            logical_step="d",
            valid_tokens=1,
            selected=obs["selection"],
        )
        step = dict(cases=["case"], captures=1, anchor=anchor, observed=replay)
        pre = dict(
            cases=["case"],
            captures=1,
            anchor=dict(
                phase="prefill",
                tokens=1024,
                graph="FULL_AND_PIECEWISE",
                kv_lengths=[0],
                prompt_lengths=[1024],
                spec_tokens=0,
                batch=1,
                logical_step="p",
                request_hash="p",
                cohort_hash="same",
                prefill_chunks=[["rid", 1024]],
            ),
            observed=dict(
                event="direct",
                selected=dict(runtime_mode="NONE"),
                valid_tokens=1024,
                logical_step="p",
            ),
        )
        for rank in range(2):
            lab.save(root / f"graphs-{rank}.json", [cap])
            (root / f"events-{rank}.jsonl").write_text(
                json.dumps(pre) + "\n" + json.dumps(step) + "\n"
            )
        row = dict(
            case="case",
            repeat=0,
            lengths=[1024],
            counts=[2],
            prompt_sha256="a" * 64,
            requests=[dict(tokens=[11, 12])],
        )
        (root / "outputs.jsonl").write_text(json.dumps(row) + "\n")

    @staticmethod
    def seal(root):
        manifest = {
            p.name: lab.digest(p)
            for p in root.iterdir()
            if p.name not in {"manifest.json", "reservation.json"}
        }
        (root / "manifest.json").write_text(json.dumps(manifest))

    def cli(self, *extra):
        argv = ["lab.py", "baseline", "coverage", "before", "after", *extra]
        with patch.object(sys, "argv", argv), redirect_stdout(io.StringIO()) as f:
            lab.main()
        return json.loads(f.getvalue())

    def test_valid_diagnostics_never_create_an_approval(self):
        before = {p: lab.digest(p) for p in self.root.rglob("*") if p.is_file()}
        result = self.cli()
        self.assertEqual(result["moe"]["decode"]["sparse"], 1)
        self.assertEqual(result["mismatches"], [])
        self.assertIsNone(result["approval_sha256"])
        self.assertEqual(before, {p: lab.digest(p) for p in self.root.rglob("*") if p.is_file()})
        self.assertRaises(SystemExit, self.cli, "--approve", "a" * 64)

    def test_resealed_capture_for_different_graph_instance_fails(self):
        root = self.root / "after"
        p = root / "graphs-1.json"
        p.write_text(p.read_text().replace('"graph_instance": 1', '"graph_instance": 2'))
        self.seal(root)
        with self.assertRaises(ValueError):
            self.cli()

    def test_missing_rank_fails_even_if_manifest_was_changed(self):
        root = self.root / "after"
        (root / "events-1.jsonl").unlink()
        self.seal(root)
        with self.assertRaises(ValueError):
            self.cli()

    def test_token_mismatch_kept_even_when_graph_coverage_looks_complete(self):
        path = self.root / "after" / "outputs.jsonl"
        path.write_text(path.read_text().replace("[11, 12]", "[11, 13]"))
        with self.assertRaises(ValueError):
            self.cli()
        self.seal(path.parent)
        result = self.cli()
        self.assertEqual(result["mismatches"][0]["position"], 2)
        self.assertIsNone(result["approval_sha256"])

    def test_session_ids_may_change_but_cohort_and_progress_must_match(self):
        def change(run, cohorts):
            root = self.root / run
            for rank in (0, 1):
                path = root / f"events-{rank}.jsonl"
                steps = list(map(json.loads, path.read_text().splitlines()))
                for i, row in enumerate(steps):
                    key = f"{run}-{i}"
                    row["observed"]["logical_step"] = key
                    row["anchor"].update(logical_step=key, request_hash=key, cohort_hash=cohorts[i])
                path.write_text("".join(json.dumps(step) + "\n" for step in steps))
            self.seal(root)

        change("before", ["a", "a"])
        change("after", ["x", "x"])
        self.assertEqual(self.cli()["moe"]["decode"]["sparse"], 1)
        change("after", ["y", "x"])
        with self.assertRaises(ValueError):
            self.cli()

    def amend(self, name, filename, mutate):
        path = self.root / name / filename
        doc = json.loads(path.read_text())
        mutate(doc)
        path.write_text(json.dumps(doc))
        self.seal(path.parent)

    def test_compatible_plans_do_not_make_an_unsupported_model_legal(self):
        for name in ("before", "after"):
            self.amend(name, "plan.json", lambda d: d["engine"].update(enable_lora=True))
        self.assertRaises(ValueError, self.cli)

    def test_an_off_switch_cannot_explain_a_sparse_hit(self):
        def gdn(plan):
            plan["variant"] = "gdn"
            plan["settings"]["additional_config"]["qwen35_moe_decode_dispatch"] = False

        self.amend("after", "plan.json", gdn)
        self.assertRaises(ValueError, self.cli)

    def test_a_boolean_cannot_stand_for_an_integer_token(self):
        for name in ("before", "after"):
            self.amend(name, "outputs.jsonl", lambda d: d["requests"][0].update(tokens=[True, 12]))
        self.assertRaises(ValueError, self.cli)

    def test_prefill_cannot_be_counted_as_decode_by_relabelling_both_arms(self):
        for path in self.root.glob("*/events-*.jsonl"):
            pre, step = map(json.loads, path.read_text().splitlines())
            step["anchor"]["kv_lengths"] = [1023]
            path.write_text(json.dumps(pre) + "\n" + json.dumps(step) + "\n")
            self.seal(path.parent)
        self.assertRaises(ValueError, self.cli)

    def test_wrong_decode_offset_even_if_both_ranks_and_arms_match(self):
        for path in self.root.glob("*/events-*.jsonl"):
            pre, step = map(json.loads, path.read_text().splitlines())
            step["anchor"]["kv_lengths"] = [1080]
            path.write_text(json.dumps(pre) + "\n" + json.dumps(step) + "\n")
            self.seal(path.parent)
        self.assertRaises(ValueError, self.cli)

    def test_missing_graph_replay_is_not_a_direct_prefill(self):
        for path in self.root.glob("*/events-*.jsonl"):
            pre, step = map(json.loads, path.read_text().splitlines())
            pre["observed"]["selected"] = {"runtime_mode": "FULL"}
            path.write_text(json.dumps(pre) + "\n" + json.dumps(step) + "\n")
            self.seal(path.parent)
        self.assertRaises(ValueError, self.cli)

    def test_different_inputs_and_alias_are_rejected(self):
        self.amend("after", "outputs.jsonl", lambda d: d.update(prompt_sha256="b" * 64))
        self.assertRaises(ValueError, self.cli)
        self.amend("after", "outputs.jsonl", lambda d: d.update(prompt_sha256="a" * 64))

        def alias(plan):
            plan["settings"]["env"]["VLLM_HUST_GDN_DECODE_PREPROCESS"] = "1"

        self.amend("after", "plan.json", alias)
        self.assertRaises(ValueError, self.cli)
