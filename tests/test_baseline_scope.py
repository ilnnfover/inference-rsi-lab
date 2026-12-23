"""Read-only baseline previews over formal receipts in isolated checkouts."""

import hashlib
import unittest
from unittest.mock import patch

import catalog
import hub
import lab
from evidence import digest
from rsi_lab.lab.baseline_evidence import _dispatch_counts
from rsi_lab.lab.baseline_guard import check_selector
from tests import test_local_baseline


class OperatorScope(unittest.TestCase):
    def setUp(self):
        self.cli = test_local_baseline.LocalBaseline()
        self.addCleanup(self.cli.doCleanups)
        self.cli.setUp()

    def prepare(self, adjust):
        receipt = self.cli.receipt

        def revised(run, sub):
            file = receipt(run, sub)
            result = lab.read(file)
            for rank in result["ranks"].values():
                path = run / rank["file"]
                doc = lab.read(path)
                adjust(doc)
                hub._write_atomic(path, doc)
                rank.update(doc["summary"], sha256=digest(path))
            hub._write_atomic(file, result)
            return file

        with patch.object(self.cli, "receipt", side_effect=revised):
            self.cli.candidate()

    def blocked(self):
        report = self.cli.baseline(*self.cli.args)
        self.cli.launch.assert_not_called()
        self.assertIsNone(report["approval_sha256"])
        self.assertIsNone(report["reuse_run"])
        self.assertFalse(report["candidates"][0]["reusable"])
        return report["candidates"][0]

    def test_legacy_receipts_report_all_missing_observations_despite_drift(self):
        def old(doc):
            del doc["boundaries"]
            for arm in ("B0", "B1"):
                for step in doc[arm]["steps"]:
                    for key in (
                        "runtime_mode",
                        "graph_key",
                        "op_rows",
                        "tokens",
                        "unknown",
                        "layout",
                    ):
                        del step[key]

        self.prepare(old)
        with patch.object(lab, "current_execution", side_effect=ValueError("offline")):
            row = self.blocked()
        self.assertIn("offline", str(row["blockers"]))
        self.assertEqual(row["originals"]["ranks"]["0"]["B1"], 1)
        self.assertEqual(row["originals"]["ranks"]["1"]["fallback"], 0)
        self.assertEqual(row["originals"]["mismatches"], 0)
        for field in (
            "runtime_mode",
            "graph_key",
            "op_rows",
            "tokens",
            "unknown",
            "layout",
            "boundaries",
        ):
            self.assertIn(field, str(row["scope_gaps"]))

    def test_damaged_rank_cannot_be_reported_as_verified_during_drift(self):
        self.cli.candidate()
        (self.cli.run / "qwen35_gdn-original-1.json").write_text("{}")
        with patch.object(lab, "current_execution", side_effect=ValueError("offline")):
            row = self.blocked()
        self.assertNotIn("originals", row)
        self.assertIn("原件", str(row["blockers"]))

    def test_boundary_must_exercise_same_operator_layout(self):
        self.prepare(lambda doc: doc["boundaries"][0]["layout"].update(shape=[2, 8], stride=[8, 1]))
        self.assertIn("布局", str(self.blocked()["blockers"]))

    def test_contradictory_keys_for_one_boundary_are_not_proof(self):
        def conflicting(doc):
            doc["boundaries"].append(dict(doc["boundaries"][0], graph_key="other"))

        self.prepare(conflicting)
        self.assertIn("图键", str(self.blocked()["blockers"]))

    def _tensor(self, condition=None, fallback="return torch.nn.functional.silu(x)"):
        parent = """import torch
from vllm.config.compilation import CUDAGraphMode
from vllm.forward_context import get_forward_context
from vllm_ascend.ascend_config import get_ascend_config


def activation(x, attn_metadata):
    return torch.nn.functional.silu(x)
"""
        selection = """    if (
        get_ascend_config().qwen35_gdn
        and get_forward_context().cudagraph_runtime_mode == CUDAGraphMode.FULL
        and get_forward_context().batch_descriptor is not None
        and get_forward_context().batch_descriptor.uniform
        and attn_metadata is not None
        and attn_metadata.num_prefills == 0
        and attn_metadata.spec_sequence_masks is None
        and attn_metadata.num_actual_tokens == 1
        and x.device.type == "npu"
        and x.dtype == torch.bfloat16
        and x.shape == (1, 2048)
        and x.stride() == (2048, 1)
    ):
        return torch.ops._C_ascend.fused_activation(x)
"""
        if condition:
            selection = selection.replace(*condition)
        engine = self.cli.seed_engine
        (engine / "vllm_ascend/ops/gdn.py").write_text(parent)
        lab.git(engine, "commit", "-qam", "original tensor operator")
        self.cli.base_commit = lab.git(engine, "rev-parse", "HEAD").decode().strip()
        file = self.cli.registry / "baseline.json"
        pin = lab.read(file)
        pin.update(development=self.cli.base_commit, reference=self.cli.base_commit)
        hub._write_atomic(file, pin)
        make_run = self.cli._make_dev_run

        def operator(*args, **kwargs):
            body = parent.split("    return")[0] + selection + "    " + fallback + "\n"
            return make_run(*args[:5], body, **kwargs)

        def layout(doc):
            doc["summary"]["shape"] = [1, 2048]
            for step in doc["B0"]["steps"] + doc["B1"]["steps"] + doc["boundaries"]:
                step["layout"].update(shape=[step["op_rows"], 2048], stride=[2048, 1])

        with patch.object(self.cli, "_make_dev_run", side_effect=operator):
            self.prepare(layout)

    def test_operator_insertion_with_exact_decode_layout_preserves_original(self):
        self._tensor()
        plan = self.cli.baseline(*self.cli.args)
        self.assertIsNotNone(plan["approval_sha256"], plan["blockers"])
        self.assertEqual(plan["reuse_run"], "formal")
        current = self.cli.baseline(*self.cli.approve(self.cli.args))["current"]
        self.assertEqual(current["enabled"], ["gdn"])
        self.cli.launch.assert_not_called()

    def test_same_shape_prefill_must_not_enter_the_fast_path(self):
        self._tensor(("        and attn_metadata.num_prefills == 0\n", ""))
        self.assertIn("守卫", str(self.blocked()["blockers"]))

    def test_tensor_guard_cannot_change_fallback(self):
        self._tensor(fallback="return x")
        self.assertIn("回退", str(self.blocked()["blockers"]))

    def test_tensor_guard_requires_measured_stride(self):
        self._tensor(("x.stride() == (2048, 1)", "x.stride(-1) == 1"))
        self.assertIn("守卫", str(self.blocked()["blockers"]))

    def test_empty_patch_requires_single_upstream_owner_and_exact_source(self):
        self._tensor()
        plan = lab.read(self.cli.run / "plan.json")
        engine = self.cli.workspaces / plan["workspace"] / "engine"
        lab.git(engine, "commit", "-qam", "upstream fixed operator")
        sub, _ = hub.load_submission("gdn")
        sub.update(
            action="reuse",
            patch_sha256=hashlib.sha256(b"").hexdigest(),
            base_commit=lab.git(engine, "rev-parse", "HEAD").decode().strip(),
        )
        layout = dict(shape=[1, 2048], stride=[2048, 1], dtype="bfloat16")
        entry = dict(flags=[sub["flag"]], target=sub["target"])
        with patch.object(catalog, "read", return_value=[entry]):
            target = engine / "vllm_ascend" / sub["target"]
            self.assertEqual(check_selector(lab, sub, plan, layout), digest(target))
            entry["flags"].append("VLLM_HUST_ALIAS")
            with self.assertRaisesRegex(ValueError, "别名"):
                check_selector(lab, sub, plan, layout)
            entry["flags"].pop()
            lab.git(engine, "update-index", "--assume-unchanged", "vllm_ascend/ops/gdn.py")
            target.write_text(target.read_text().replace("num_prefills == 0", "True"))
            with self.assertRaisesRegex(ValueError, "实际源码"):
                check_selector(lab, sub, plan, layout)

    def test_dispatch_index_needs_exactly_one_matching_event_per_arm_step_and_layer(self):
        run = self.cli.runs
        file = run / "events.csv"
        header = "arm,rank,step,layer_ordinal_zero_based,dispatch_type\n"
        native = "B0,0,1,0,MoeInitRoutingV3\n"
        fused = "B1,0,1,0,_moe_decode_dispatch\n"

        def check(rows):
            file.write_text(header + rows)
            index = {"file": file.name, "sha256": digest(file)}
            _dispatch_counts(run, index, "0", 1, 1)
            return index

        original = check(native + fused)
        for invalid in (
            native,
            native * 2,
            fused + fused,
            native + fused.replace("B1,0", "B1,1"),
            native + fused.replace("1,0,_", "1,1,_"),
            native + native.replace("B0", "B1"),
        ):
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                check(invalid)
        with self.assertRaisesRegex(ValueError, "已变化"):
            _dispatch_counts(run, original, "0", 1, 1)

    def test_stricter_attribution_reader_preserves_historical_counts_only(self):
        self.cli.candidate()
        with patch.object(lab, "_attribution_verdict", side_effect=ValueError("missing raw")):
            row = self.blocked()
        self.assertFalse(row["originals"]["attribution_rechecked"])
        self.assertIn("missing raw", str(row["scope_gaps"]))
        self.assertNotIn("scope", row)

    def test_drift_cannot_hide_a_present_but_invalid_fallback(self):
        self.prepare(lambda doc: doc["boundaries"][0].update(hits=1, fallback=0))
        with (
            patch.object(lab, "current_execution", side_effect=ValueError("offline")),
            patch.object(lab, "checked_originals", side_effect=ValueError("drift")),
        ):
            row = self.blocked()
        self.assertIn("回退次数", str(row["scope_gaps"]))
