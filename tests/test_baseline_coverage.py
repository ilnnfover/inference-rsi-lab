"""Physical buckets, phase attribution and two real execution modes."""

import copy
import unittest

from rsi_lab.lab.baseline_coverage import compare_steps


def event(tokens, rows, active, phase="decode", name="x"):
    desc = dict(num_tokens=rows, num_reqs=rows, uniform=True, num_active_loras=0, has_lora=False)
    anchor = dict(
        phase=phase,
        tokens=tokens,
        batch=tokens,
        spec_tokens=0,
        logical_step=name,
        kv_lengths=[1024] * tokens,
        prompt_lengths=[1025 if phase == "prefill" else 1024] * tokens,
    )
    plan = dict(
        mode="replay",
        graph=desc,
        selection=dict(runtime_mode="FULL", descriptor=desc, dispatch_tokens=tokens),
        gdn=dict(
            op_rows=rows,
            runtime_mode="FULL",
            uniform=True,
            branch="fused" if active and rows <= 128 else "unfused",
        ),
        calls=30,
    )
    for k, n in (("a", 16), ("b", 16), ("mixed_qkv_non_spec", 4096)):
        plan["gdn"][k] = dict(shape=[rows, n], stride=[n, 1], dtype="bfloat16")
    group = active and rows == 1
    plan["moe"] = dict(
        calls=40,
        consistent=True,
        layout=dict(
            x=dict(shape=[rows, 2048], stride=[2048, 1], dtype="bfloat16"),
            ids=dict(shape=[rows, 8], stride=[8, 1], dtype="int32"),
            kind=2 if group else 1,
            groups=dict(
                shape=[256, 2] if group else [256], stride=[2, 1] if group else [1], dtype="int64"
            ),
        ),
    )
    return name, anchor, plan


class GraphCoverage(unittest.TestCase):
    def pair(self, seq):
        return [
            [event(n, r, on, phase, str(i)) for i, (n, r, phase) in enumerate(seq)]
            for on in (False, True)
        ]

    def test_shared_key_does_not_require_padding_to_fall_back(self):
        pair = self.pair([(i, 32, "decode") for i in range(25, 33)])
        result = compare_steps(*pair, [1, 2, 4, 8, 16, 24, 32, 40])
        self.assertEqual(result["decode_buckets"]["32"]["missing"], [])
        self.assertEqual(result["decode_buckets"]["32"]["fused"], 8)
        self.assertIsNone(result["approval_sha256"])

    def test_missing_class_and_prefill_do_not_close_a_decode_key(self):
        pair = self.pair([(32, 32, "decode"), (1, 1, "prefill")])
        result = compare_steps(*pair, [1, 2, 4, 8, 16, 24, 32, 40])
        self.assertEqual(result["decode_buckets"]["32"]["missing"], list(range(25, 32)))
        self.assertNotIn("1", result["decode_buckets"])
        self.assertEqual(result["moe"]["prefill"]["sparse"], 1)
        self.assertEqual(result["gdn_outside_decode"], 1)

    def test_unsupported_shape_must_really_fall_back(self):
        pair = self.pair([(129, 136, "decode")])
        result = compare_steps(*pair, [128, 136])
        self.assertEqual(result["decode_buckets"]["136"]["fallback"], 1)
        pair[1][0][2]["gdn"]["branch"] = "fused"
        with self.assertRaises(ValueError):
            compare_steps(*pair, [128, 136])

    def test_one_valid_and_two_physical_rows_never_count_as_single_row(self):
        pair = self.pair([(1, 2, "decode")])
        for arm in pair:
            arm[0][2]["selection"]["dispatch_tokens"] = 2
        result = compare_steps(*pair, [1, 2, 4])
        self.assertEqual(result["moe"]["decode"]["native"], 1)
        self.assertEqual(result["moe"]["decode"]["sparse"], 0)

    def test_reject_mismatched_step_and_invalid_layout(self):
        a, b = self.pair([(1, 1, "decode")])
        for field, value in [("calls", 29), ("selection", None), ("graph", {}), ("moe", {})]:
            damaged = copy.deepcopy(b)
            damaged[0][2][field] = value
            with self.subTest(field=field), self.assertRaises(ValueError):
                compare_steps(a, damaged, [1, 2])
        b[0][2]["moe"]["layout"]["x"]["stride"] = [1, 2048]
        with self.assertRaises(ValueError):
            compare_steps(a, b, [1, 2])

    def test_graph_padding_aliases_and_bad_counts_are_rejected(self):
        for obj in [{"num_tokens": True}, {"num_reqs": 2}, {"has_lora": True}]:
            a, b = self.pair([(1, 1, "decode")])
            b[0][2]["graph"].update(obj)
            with self.subTest(obj=obj), self.assertRaises(ValueError):
                compare_steps(a, b, [1, 2])
        a, b = self.pair([(1, 1, "decode")])
        b[0][2]["moe"]["calls"] = 40.0
        with self.assertRaises(ValueError):
            compare_steps(a, b, [1, 2])

    def test_no_coverage_for_partial_or_malformed_events(self):
        a, b = self.pair([(1, 1, "decode")])
        for bad in [[], [1, 1], [True, 2]]:
            with self.subTest(sizes=bad), self.assertRaises(ValueError):
                compare_steps(a, b, bad)
        with self.assertRaises(ValueError):
            compare_steps(a, [], [1])
        with self.assertRaises(ValueError):
            compare_steps([], [], [1])

    def test_graph_cannot_switch_branch_between_valid_classes(self):
        a, b = self.pair([(3, 4, "decode"), (4, 4, "decode")])
        b[1][2]["gdn"]["branch"] = "unfused"
        with self.assertRaises(ValueError):
            compare_steps(a, b, [1, 2, 4])

    def test_nominal_batch_is_not_a_step_denominator(self):
        a, b = self.pair([(8, 8, "decode")])
        for arm in (a, b):
            arm[0][1]["batch"] = 16
        with self.assertRaises(ValueError):
            compare_steps(a, b, [1, 2, 4, 8])

    def test_cross_phase_collision_is_visible(self):
        a, b = self.pair([(1, 1, "prefill"), (1, 1, "decode"), (2, 2, "mixed")])
        report = compare_steps(a, b, [1, 2, 4])
        self.assertEqual(report["replays"]["1"]["phases"], {"decode": 1, "prefill": 1})
        self.assertEqual(report["replays"]["2"]["phases"], {"mixed": 1})
        self.assertEqual(report["missing_decode_tokens"], list(range(2, 130)))
        self.assertEqual(report["replays"]["2"]["moe"], "native")
        self.assertEqual(report["replays"]["1"]["gdn"], "fused")

    def test_mixed_padding_policies_cannot_close_a_bucket(self):
        a, b = self.pair([(1, 1, "decode"), (3, 4, "decode")])
        for arm in (a, b):
            arm[1][2]["selection"]["dispatch_tokens"] = 4
        with self.assertRaises(ValueError):
            compare_steps(a, b, [1, 2, 4])

    def test_changed_non_full_selection_is_rejected(self):
        a, b = self.pair([(1, 1, "prefill")])
        for arm, mode in zip((a, b), ("NONE", "PIECEWISE"), strict=True):
            arm[0][2].update(mode="direct", selection=dict(runtime_mode=mode))
        with self.assertRaises(ValueError):
            compare_steps(a, b, [1, 2])
