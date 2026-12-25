import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

from tools.probes import startup_probe
from tools.tp2 import tp2_cost, tp2_slices


class LayoutProbe(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.log = Path(tmp.name) / "log"

    def test_variants(self):
        shards = SimpleNamespace(root=self.log.parent)
        conditions = list(startup_probe.variants({}, 0, shards, "tp2-order"))
        self.assertEqual([n for n, *_ in conditions], [
            "start", "fill", "reuse-key-1", "reuse-offset-1", "reuse-offset-2", "reuse-key-2", "end",
        ])
        self.assertEqual(conditions[0][2], conditions[-1][2])
        for name, _, config in conditions[2:-1]:
            self.assertEqual(config["model_weights"], str(shards.root))
            self.assertEqual("offset" in name, "OffsetWorker" in config["worker_cls"])
        with self.assertRaises(ValueError):
            list(startup_probe.variants({}, 0, None, "tp2-order"))

    def test_order_requires_each_rank(self):
        line = "RSI TP2 order rank=0 offset=1 tensors=613\n"
        self.log.write_text(line)
        with self.assertRaises(ValueError):
            tp2_cost.order(self.log, True)
        self.log.write_text(line + line.replace("rank=0", "rank=1"))
        self.assertEqual(tp2_cost.order(self.log, True), {"0": 613, "1": 613})
        with self.assertRaises(ValueError):
            tp2_cost.order(self.log, False)

    def test_paired_costs_and_bounds(self):
        names = ["start", "fill", "reuse-key-1", "reuse-offset-1", "reuse-offset-2", "reuse-key-2", "end"]
        times = [100, 130, 90, 89, 88, 91, 102]
        arms = [{"variant": n, "process_s": t, "status": "complete", "load_model_s": t - 80, "tensors": {"0": 3, "1": 3}}
                for n, t in zip(names, times, strict=True)]
        summary = {"card_minutes": 21, "arms": arms}
        workloads = [{"phase": "decode", "primary": "tpot_s", "noise_floor": 0.01}]
        arms[-1]["workloads"] = [{"phase": "decode", "primary": "tpot_s", "ratio": 1.002}]
        result = tp2_cost.report(summary, workloads)
        self.assertEqual(result["paired_load_model_saved_s"], [1, 3])
        self.assertEqual(result["key"]["mean"]["break_even_starts"], 4)
        self.assertEqual(result["key"]["conservative"]["break_even_starts"], 5)
        self.assertIsNone(tp2_cost.projection(100, 120, 101)["break_even_starts"])
        arms[-1]["workloads"][0]["ratio"] = 0.982
        drifted = tp2_cost.report(summary, workloads)
        self.assertEqual(drifted["key"]["incomparable"], ["reference_drift"])
        self.assertIsNone(drifted["key"]["mean"])
        arms[-1]["workloads"][0]["ratio"] = 1
        arms[-1]["process_s"] = 120
        self.assertIsNone(tp2_cost.report(summary, workloads)["key"]["conservative"])
        arms[3]["tensors"]["0"] = 2
        with self.assertRaises(ValueError):
            tp2_cost.report(summary, workloads)
        arms.pop()
        with self.assertRaises(ValueError):
            tp2_cost.report(summary, workloads)

    def test_model_slices_reject_same_shape_different_content_and_aliases(self):
        ranks = {str(r): {k: {"shape": [2], "sha256": f"{k}-{r}", "aliases": []} for k in tp2_slices.NAMES}
                 for r in (0, 1)}
        lines = [tp2_slices.MARKER + json.dumps({"rank": r, "samples": v}) for r, v in ranks.items()]
        self.log.write_text("\n".join(lines))
        expected = {"ranks": ranks}
        self.assertFalse(tp2_slices.compare(expected, self.log)["differences"])
        ranks["0"][tp2_slices.QKV]["sha256"] = "other"
        ranks["1"][tp2_slices.BA]["aliases"] = ["extra"]
        self.assertEqual(len(tp2_slices.compare(expected, self.log)["differences"]), 2)
        self.log.write_text(lines[0])
        with self.assertRaises(ValueError):
            tp2_slices.compare(expected, self.log)
