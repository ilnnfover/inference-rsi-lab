"""Check MM-AllReduce dispatch without a device or a model checkpoint."""

import unittest

from tools import mmar_l4 as m


def events(fused, rows=8192):
    seq = ["MaskedFill", "hcom_allReduce_"]
    for i in range(40):
        seq.append("Mul" if i % 4 == 3 else "_layer_norm_fwd_1pass_kernel_npu")
        if i in fused:
            seq += ["MatmulAllReduceMc2AicpuKernel", "MatmulAllReduce"]
        else:
            seq += ["MatMulV3", "hcom_allReduce_"]
        seq += ["Add", "AddRmsNormBias", "Add", "hcom_allReduce_", "Add"]
    return [
        {
            "Type": v,
            "Step Id": "1",
            "Device_id": "0",
            "Model ID": "9",
            "Stream ID": "2",
            "Start Time(us)": str(i * 3),
            "Duration(us)": "1.5",
            "Task ID": str(i),
            "Input Shapes": f'"{rows},2048;2048,2048"',
            "Output Shapes": f'"{rows},2048"',
            "Input Data Types": "DT_BF16;DT_BF16",
            "Output Data Types": "DT_BF16",
            "Input Formats": "ND;ND",
            "Output Formats": "ND",
        }
        for i, v in enumerate(seq)
    ]


class MmarWindows(unittest.TestCase):
    def test_only_output_projections(self):
        off = m.parse_step(events([]), "B0", 8192)
        on = m.parse_step(events(range(40)), "B1", 8192)
        self.assertEqual((off["native"], off["hits"], off["allreduce"]), (40, 0, 81))
        self.assertEqual((on["hits"], on["fallback"], on["allreduce"]), (40, 0, 41))
        self.assertEqual((on["expected"], on["fusion_us"]), (40, 60))

    def test_partial_fallback_and_padding(self):
        on = m.parse_step(events(range(39), 40), "B1", 40)
        self.assertEqual((on["expected"], on["fallback"], on["hits"]), (40, 1, 39))
        with self.assertRaises(ValueError):
            m.parse_step(events(range(40), 40), "B1", 34)
        with self.assertRaises(ValueError):
            m.parse_step(events([0]), "B0", 8192)

    def test_unknown_paths(self):
        for index, key, bad in [
            (3, "Type", "Cast"),
            (4, "Type", "MatMulV2"),
            (2, "Type", "TensorMove"),
            (4, "Input Formats", "ND;FRACTAL_NZ"),
            (4, "Input Data Types", "FLOAT;DT_BF16"),
            (4, "Output Shapes", '"8191,2048"'),
            (4, "Stream ID", "4"),
            (5, "Type", "TransData"),
            (8, "Type", "Unknown"),
            (1, "Type", "AllGather"),
            (1, "Step Id", "2"),
            (3, "Device_id", "1"),
            (4, "Duration(us)", "nan"),
        ]:
            rows = events(range(40))
            rows[index][key] = bad
            with self.subTest(index=index, key=key), self.assertRaises(ValueError):
                m.parse_step(rows, "B1", 8192)
        with self.assertRaises(ValueError):
            m.parse_step(events([])[:-7], "B0", 8192)

    def test_wrong_rank_or_unanchored_is_fatal(self):
        rows = events([])
        for rank, steps in [("1", ["1"]), ("0", ["2"]), ("0", ["1", "2"])]:
            with self.assertRaises(ValueError):
                m.group_steps(rows, rank, steps)
        with self.assertRaises(ValueError):
            m.group_steps(rows + [dict(rows[4], **{"Step Id": ""})], "0", ["1"])

    def test_native_reduction_belongs_to_window(self):
        for index, key, bad in [
            (4, "Model ID", "203"),
            (4, "Start Time(us)", "9"),
            (4, "Duration(us)", "-1"),
            (3, "Input Shapes", '"8192,2048;2048,2048;1"'),
            (3, "Output Data Types", "DT_FP16"),
            (3, "Output Formats", "FRACTAL_NZ"),
        ]:
            rows = events([])
            rows[index][key] = bad
            with self.subTest(index=index, key=key), self.assertRaises(ValueError):
                m.parse_step(rows, "B0", 8192)

    def test_trace_cannot_return_to_a_finished_step(self):
        first = events([])
        second = [dict(r, **{"Step Id": "2"}) for r in first]
        self.assertEqual(list(m.group_steps(first + second, "0", ["1", "2"])), ["1", "2"])
        with self.assertRaises(ValueError):
            m.group_steps(first[:-1] + second + first[-1:], "0", ["1", "2"])
