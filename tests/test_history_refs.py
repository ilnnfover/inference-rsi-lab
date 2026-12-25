import json
from pathlib import Path
import shutil
import tempfile
import unittest
from unittest.mock import patch

from rsi_lab.agent import analyst
from rsi_lab.core.evidence import save
from rsi_lab import hub
from rsi_lab.agent import history
from rsi_lab.agent import progress
from tools.matrix import matrix_discover


DATA = Path(__file__).resolve().parent / "fixtures" / "hub"
GATE = "opp-decode-moe-router-fp32"
SYNC = "insight-delivery-index-sync-a2e2b55"
PREFIX = "coder-user-hust-lss-auto-88767b8df-nljjg-r-"


class HistoryRefs(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.base = hub.ensure_layout(self.root / "hub")
        self.enterContext(patch.object(analyst, "ROOT", self.root))
        self.enterContext(patch.object(hub, "HUB", self.base))

    def refs(self, phase="decode", profile=None, **query):
        refs = analyst._history_refs(dict(phase=phase, **query), profile or {}, self.base)
        self.assertLessEqual(len(refs), 3)
        for item in refs:
            self.assertEqual(set(item), {"source", "excerpt"})
            self.assertLessEqual(len(item["excerpt"]), 240)
        return {item["source"]: item["excerpt"] for item in refs}

    def copy_submission(self, sid):
        sub, path = hub.load_submission(sid, DATA)
        folder = self.base / "submissions" / sid
        folder.mkdir()
        shutil.copy(path, folder)
        save(folder / "submission.json", sub)
        tid = sub["task_id"]
        shutil.copy(DATA / "tasks" / f"{tid}.json", self.base / "tasks")
        if sid == "gdn-prefill-v2-srv-a":
            shutil.copy(DATA / "verifications" / f"{sid}__v-{sid}.json", self.base / "verifications")
        return sub

    def test_switch_diversity_preserves_specific_counterexamples_and_fills_limit(self):
        def row(key, flag, rank):
            return (20, rank, key, False, "verifications/" + key, "text",
                    ("base", "host", key, flag, "device", "workload"), history._family(flag))

        rows = [row("3", "qwen35_aiv", 3), row("2", "VLLM_HUST_AIV", 3),
                row("1", "qwen35_aiv", 3), row("4", "qwen35_aiv", 5)]
        hub.add_note("other", kind="insight", phase="decode", title="other", body="GMM", hub_root=self.base)
        with patch.object(history, "_measurements", return_value=rows):
            self.assertEqual(list(self.refs()), ["verifications/4", "verifications/3", "notes/other"])

    def test_two_shipped_gmm_failures_surface_as_development_only(self):
        for short in ("swap", "slots"):
            name = f"deadend-decode-gmm-{short}-replay"
            shutil.copy(DATA / "notes" / (name + ".json"), self.base / "notes")
        refs = self.refs(ops=["GMM"], target="ops/fused_moe/routed_experts.py")
        self.assertEqual(len(refs), 2)
        for text in refs.values():
            self.assertIn("仅开发预筛", text)
            self.assertIn("重试", text)
            self.assertIn("未测端到端", text)
        self.assertFalse(self.refs("prefill", ops=["GMM"]))

    def test_real_router_note_in_opportunity_and_task_prompts(self):
        opp = hub.get_opportunity(GATE, DATA)
        profile = {"raw": "raw", "ranks": {
            rank: {"top": [{"op_type": op} for op in ops]}
            for rank, ops in opp["evidence"]["top_ops"].items()
        }}
        for nid in (SYNC, "bottleneck-long-kv-fia-scaling", "bottleneck-decode-gmm-kv-scaling",
                    "deadend-gdn-merge-inproj-low-roi"):
            shutil.copy(DATA / "notes" / f"{nid}.json", self.base / "notes")
        direct = self.refs(**opp, profile=profile)
        excerpt = direct["notes/" + SYNC]
        self.assertIn("gate_fp32", excerpt)
        self.assertIn("within_noise", excerpt)
        self.assertIn(GATE, excerpt)
        save(self.base / "opportunities" / f"{GATE}.json", opp)
        save(self.base / "tasks/linked.json", dict(task_id="linked", phase="decode",
                                                   opportunity_id=GATE, workload=opp["workload"]))
        plan = {"phase": "decode", "task_id": "linked", "environment": {"commit": "abc"}}
        save(self.root / "profile.json", profile)
        save(self.root / "plan.json", plan)
        analyst.prepare(self.root, self.root)
        analyst.prepare_discovery(self.root, self.root)
        snapshots = progress.history_refs(self.root)["notes/" + SYNC]
        self.assertEqual(len(snapshots), 2)
        for snapshot in snapshots:
            self.assertIn({"source": "notes/" + SYNC, "excerpt": excerpt},
                          json.loads((self.root / snapshot).read_text()))
        with patch.object(matrix_discover, "check_engine"), \
                patch.object(matrix_discover, "ask", side_effect=StopIteration) as ask, \
                self.assertRaises(StopIteration):
            matrix_discover.case_candidates("test", self.root, "D1", {"workload": {}, "projection": None},
                                            self.root, plan, 1, [])
        self.assertIn(excerpt, ask.call_args.args[-1])
        self.assertEqual(ask.call_count, 1)

    def test_alias_method_switch_and_hotspot_fallback(self):
        hub.add_note("alias", phase="both", kind="insight", title="GDN",
                     body="背景。" * 110 + "gdn_split_fusion 有 token 分歧。" + "其他。" * 110)
        for i in range(4):
            hub.add_note(f"other{i}", phase="decode", kind="insight", title="GMM",
                         body="另一个算子", target="ops/gdn.py")
        profile = {"ranks": {"0": {"top": [{"op_type": "GroupedMatmul"}]}}}
        for query in ({"method": "unpack-rearrange"}, {"flag": "VLLM_HUST_GDN_UNPACK_FUSED"},
                      {"ops": ["gdn-unpack"]}):
            rows = self.refs(profile=profile, target="vllm_ascend/ops/gdn.py", **query)
            self.assertEqual(next(iter(rows)), "notes/alias")
            self.assertIn("gdn_split_fusion 有 token 分歧。", rows["notes/alias"])
        self.assertEqual(len(self.refs(task_id="gone", profile=profile)), 3)

    def test_long_note_and_empty_history(self):
        self.assertFalse(self.refs(task_id="unknown"))
        self.assertFalse(analyst._history_refs({}, {}, self.base))
        hub.add_note("long", phase="both", kind="insight", title="summary",
                     body="长" * 700 + " VLLM_HUST_EXAMPLE within_noise " + "尾" * 600)
        hub.add_note("other", phase="prefill", kind="insight", title="example", body="prefill")
        long, = self.refs(flag="qwen35_example").values()
        self.assertIn("VLLM_HUST_EXAMPLE within_noise", long)
        self.assertFalse(self.refs(flag="qwen35_exam"))

    def test_multi_phase_note_selects_the_right_conclusion(self):
        hub.add_note("mixed", phase="both", kind="insight", title="qwen35_example",
                     body="Prefill qwen35_example TTFT review_signal。Decode qwen35_example。TPOT within_noise。")
        decode, = self.refs(flag="qwen35_example").values()
        self.assertIn("TPOT within_noise", decode)
        self.assertNotIn("TTFT", decode)
        prefill, = self.refs("prefill", flag="qwen35_example").values()
        self.assertIn("TTFT review_signal", prefill)
        self.assertNotIn("TPOT", prefill)

    def test_mm_allreduce_is_phase_specific_and_bound_to_the_main_metric(self):
        for suffix in ("decode-mmar-01", "prefill-comm-01"):
            self.copy_submission(PREFIX + suffix)
        for phase, suffix, expected in (
            ("prefill", "prefill-comm-01", "ttft_s review_signal gain=2.19% noise=1.98%"),
            ("decode", "decode-mmar-01", "tpot_s within_noise gain=-2.24% noise=4.48%"),
        ):
            for query in ({"flag": "qwen35_mm_allreduce_fused"}, {"ops": ["MM-AllReduce"]}):
                refs = self.refs(phase, **query)
                self.assertEqual(list(refs), ["submissions/" + PREFIX + suffix])
                text = next(iter(refs.values()))
                self.assertIn(f"开发初筛 {phase} batch=32 in=1024", text)
                self.assertIn(expected, text)
                self.assertIn("base=43243052", text)
                self.assertNotIn("None", text)
        self.assertFalse(self.refs(target="ops/linear.py", method="different"))

    def test_pre_verify_quick_and_invalid_binding(self):
        sub = self.copy_submission(PREFIX + "hccl-aiv-dec-02")
        sid = sub["submission_id"]
        self.assertFalse(self.refs(task_id=sub["task_id"]))
        ev = sub["evidence_digests"]
        binding = {name: ev["files"][name] for name in hub.CANDIDATE_FILES}
        binding["patch_sha256"] = sub["patch_sha256"]
        ev["quick_screening"] = dict(trial="trial-test", manifest_sha256="f" * 64,
                                     candidate_sha256=hub.canonical_sha256(binding), primary="tpot_s",
                                     noise_floor=sub["workload"]["noise_floor"], gain_vs_R0=0.035,
                                     cases=1, fast_start=False, acceptance_passed=None)
        sub["binding_sha256"] = hub.submission_binding_sha256(sub)
        path = self.base / "submissions" / sid / "submission.json"
        hub._write_atomic(path, sub)
        text = self.refs(task_id=sub["task_id"])["submissions/" + sid]
        self.assertIn("Quick 预筛", text)
        self.assertIn("gain_vs_R0=+3.50%", text)
        self.assertIn("noise_floor=", text)
        self.assertNotIn("noise=", text)
        ev["quick_screening"]["gain_vs_R0"] = 0.9
        hub._write_atomic(path, sub)
        self.assertFalse(self.refs(task_id=sub["task_id"]))

    def test_discovery_after_diagnosis_and_counterexample_per_patch(self):
        self.copy_submission(PREFIX + "gdn-prefill-01")
        self.copy_submission("gdn-prefill-v2-srv-a")
        nid = "deadend-gdn-prefill-ssm-stride2-r02"
        shutil.copy(DATA / "notes" / f"{nid}.json", self.base / "notes")
        folder = next((DATA / "counterexamples").glob(f"*/{nid}.json")).parent
        shutil.copytree(folder, self.base / "counterexamples" / folder.name)
        save(self.root / "plan.json", {"phase": "prefill"})
        save(self.root / "profile.json", {"raw": "raw"})
        save(self.root / "change.json", {"flag": "qwen35_gdn_prefill_fused"})
        save(self.root / "diagnosis.json", {"method": "gdn-prefill-fused-stride-aware"})
        prompt = analyst.prepare_discovery(self.root, self.root).read_text()
        self.assertIn("数值反例 patch=76783d25", prompt)
        self.assertIn("读写错槽", prompt)
        self.assertIn("patch=6386b374", prompt)
        self.assertEqual(prompt.count("L4=verified_faster"), 1)
        self.assertEqual(len(progress.history_refs(self.root)), 2)
        self.assertEqual(json.loads((self.root / "plan.json").read_text()), {"phase": "prefill"})

    def test_failed_token_check_without_primary_and_missing_noise(self):
        sub = self.copy_submission(PREFIX + "decode-mmar-01")
        path = self.base / "submissions" / sub["submission_id"] / "submission.json"
        result = sub["dev_result"]
        result["noise"] = {}
        sub["binding_sha256"] = hub.submission_binding_sha256(sub)
        hub._write_atomic(path, sub)
        text, = self.refs(task_id=sub["task_id"]).values()
        self.assertNotIn("noise=", text)
        result.update(verdict="reject_tokens", primary=None, mismatches_count=4)
        sub["binding_sha256"] = hub.submission_binding_sha256(sub)
        hub._write_atomic(path, sub)
        text, = self.refs(task_id=sub["task_id"]).values()
        self.assertIn("reject_tokens mismatches=4", text)
        self.assertNotIn("gain=", text)

    def test_verification_and_l4_checked_before_replacing_screen(self):
        sub = self.copy_submission("gdn-prefill-v2-srv-a")
        query = dict(phase="prefill", task_id=sub["task_id"])
        path, = (self.base / "verifications").glob("*.json")
        v = json.loads(path.read_text())
        key = "verifications/" + path.stem
        text = self.refs(**query)[key]
        self.assertIn("独立正式复验", text)
        self.assertIn("L4=verified_faster", text)
        self.assertIn("gain=3.46%", text)
        own = dict(v, independent=False, verifier=sub["author"])
        own["binding_sha256"] = hub.verification_binding_sha256(own)
        hub._write_atomic(path, own)
        self.assertIn("自验", self.refs(**query)[key])
        self.assertNotIn("独立正式复验", self.refs(**query)[key])
        v["attribution_verdict"] = "not_activated"
        hub._write_atomic(path, v)
        self.assertEqual(list(self.refs(**query)), ["submissions/" + sub["submission_id"]])
        v["attribution_binding_sha256"] = hub.attribution_binding_sha256(v)
        hub._write_atomic(path, v)
        failure = self.refs(**query)[key]
        self.assertIn("L4=not_activated", failure)
        self.assertNotIn("gain=", failure)
        v["gains"]["ttft_s"] = 1
        hub._write_atomic(path, v)
        self.assertNotIn(key, self.refs(**query))
        v["workload"]["batch"] += 1
        v["workload_sha256"] = hub.workload_sha256(v["workload"])
        v["binding_sha256"] = hub.verification_binding_sha256(v)
        hub._write_atomic(path, v)
        self.assertNotIn(key, self.refs(**query))
