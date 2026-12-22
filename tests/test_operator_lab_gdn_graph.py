"""TP2 fixtures exercise graph provenance via the same build and selection paths as the CLI."""

import json
import sys
import tempfile
import unittest
from contextlib import nullcontext
from copy import deepcopy
from dataclasses import dataclass
from importlib import import_module
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import catalog
import lab
from evidence import digest
from tests.test_capture import step
from tests.test_operator_lab_gdn import _bind, _bind_gdn, _metadata
from tests.test_operator_lab_s2 import _make_profile
from tools import quick_graphs
from tools.operator_lab import artifacts, runner, service
from tools.operator_lab.dispatch.selector import select_discovery
from tools.operator_lab.replay_inputs import gdn_build_digest


def _descriptor(rows, lora=False):
    return dict(
        num_tokens=rows, num_reqs=rows, uniform=True, has_lora=lora, num_active_loras=int(lora)
    )


def _bind_anchors(prof, alignment):
    ranks = {}
    for rank in ("0", "1"):
        references = [pair["ranks"][rank] for pair in alignment["pairs"]]
        for ref in references:
            ref["anchor"].pop("start_us", None)
            ref["anchor"].pop("end_us", None)
        ranks[rank] = {ref["step"]: ref["anchor"] for ref in references}
        _bind(prof, f"raw/anchors-{rank}.json", ranks[rank])
    _bind(prof, "raw/step_map.json", dict(ranks=ranks, evidence="scheduler", clock_aligned=False))
    _bind(
        prof, "alignment.json", dict(alignment, mapping_sha256=digest(prof / "raw/step_map.json"))
    )


def _bind_launch(prof, plan):
    env = plan["environment"]
    pin = dict(development=env["commit"], host=env["host_commit"])
    row = dict(
        target="ops/gdn.py",
        method="pack-norm-gates",
        flags=["qwen35_gdn_decode_preprocess", "VLLM_HUST_GDN_DECODE_PREPROCESS"],
    )
    snapshot = {"baseline.json": json.dumps(pin), "upstream.json": json.dumps([row])}
    env.update(
        runtime=dict(pin=pin),
        source="/clean",
        registry_files=snapshot,
        registry=catalog.fingerprint(snapshot),
    )
    plan.update(devices="0,1", gdn_meta=True)
    _bind(prof, "plan.json", plan)
    _bind(prof, "profile.settings.json", plan["baseline"])
    _bind(
        prof,
        "profile.command.json",
        dict(
            cmd=["bash", "/repo/launch.sh", str(prof), "profile"],
            devices=plan["devices"],
            exit_code=0,
            source_kind="clean",
            source=env["source"],
            commit=env["commit"],
        ),
    )


def _graph_profile(root, name, valid, *, rows=4, lora=False, chain="baseline"):
    prof = _make_profile(root, name, batch=valid, op_rows=rows, chain=chain)
    plan = lab.read(prof / "plan.json")
    plan["engine"].update(model="/models/Qwen3.5-35B-A3B", max_num_seqs=1024, enable_lora=lora)
    plan["environment"]["model_files"] = {
        "config.json": "5e4d7f74fec2f360eb9cfbfcd6ec0c4c76e684d3a11caaed259d9fd9bfbc7944",
    }
    plan["engine"]["compilation_config"] = {"cudagraph_mode": "FULL_AND_PIECEWISE"}
    plan["baseline"]["additional_config"] = {"qwen35_gdn_decode_preprocess": False}
    _bind_launch(prof, plan)
    _bind_anchors(prof, lab.read(prof / "alignment.json"))
    _bind(
        prof,
        "profile.graph.json",
        dict(
            cudagraph_mode="FULL_AND_PIECEWISE",
            cudagraph_capture_sizes=quick_graphs.DEFAULT,
            max_cudagraph_capture_size=512,
        ),
    )
    layout = _metadata(0)["records"][0]
    layout["op_rows"] = rows
    if chain == "fused":
        layout["branch"] = "fused"
    for key in ("mixed_qkv_non_spec", "a", "b"):
        layout[key]["shape"][0] = rows
    desc = _descriptor(rows, lora)
    capture = dict(event="capture", graph_instance=1, descriptor=desc, layout=layout, calls=1)
    dispatch_map = []
    for n in range(1, 129):
        bucket = next(size for size in quick_graphs.DEFAULT if size >= n)
        dispatch_map.append(
            dict(dispatch_tokens=n, runtime_mode="FULL", descriptor=_descriptor(bucket, lora))
        )
    replay = dict(
        logical_step="step-1",
        valid_tokens=valid,
        event="replay",
        runtime_mode="FULL",
        descriptor=desc,
        graph_instance=1,
        selected=dispatch_map[valid - 1],
    )
    for rank in (0, 1):
        _bind(
            prof,
            f"raw/gdn-meta-{rank}.json",
            dict(
                schema_version=2,
                rank=rank,
                valid_tokens={"step-1": valid},
                dispatch_map=dispatch_map,
                captures=[capture],
                events=[replay],
                tail=[],
            ),
        )
    return prof


def _alter_chain(prof, *, duplicate=False):
    manifest = lab.read(prof / "inputs.json")
    for name in manifest:
        if not name.endswith("/kernel_details.csv"):
            continue
        path = prof / name
        data = path.read_bytes()
        changed = data.replace(b"ConcatD", b"UnknownMid")
        if duplicate:
            changed = data + b"".join(changed.splitlines(keepends=True)[1:10])
        path.write_bytes(changed)
        manifest[name] = digest(path)
    artifacts.save_json(prof / "inputs.json", manifest)


def _update_meta(prof, transform):
    for rank in (0, 1):
        name = f"raw/gdn-meta-{rank}.json"
        meta = lab.read(prof / name)
        transform(meta)
        _bind(prof, name, meta)


class GraphKeys(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))

    def build(self, profiles, *, derive=False, name="exp"):
        out = self.root / name
        service.build_experiment(
            op="gdn_decode_preprocess", profiles=profiles, out_root=out, allow_derived_layout=derive
        )
        return lab.read(out / "plan.json"), artifacts.load_jsonl(out / "workloads.jsonl")

    def test_same_graph_padding_cases_share_key_and_require_all_wins(self):
        profiles = [_graph_profile(self.root, f"p{n}", n) for n in (3, 4)]
        plan, cases = self.build(profiles)
        self.assertEqual({c["logical_tokens"] for c in cases}, {3, 4})
        self.assertEqual({c["padding_class"] for c in cases}, {"padding", "full"})
        self.assertEqual({c["field_origins"]["graph_key"] for c in cases}, {"observed"})
        self.assertEqual(plan["source_kind"], "observed")
        (key,) = {c["route_key_id"] for c in cases}
        envelope = plan["route_envelopes"][key]
        self.assertTrue(envelope["envelope_closed"])
        self.assertEqual(envelope["class_coverage"]["valid_2_padding"], "proven_unreachable")
        variant = plan["variants"][1]["variant_id"]
        wins = {
            (case["case_id"], variant): dict(
                status="win",
                metrics=dict(margin=0.1, abs_saved_us=1),
                evidence_refs=[],
                reason_codes=[],
            )
            for case in cases
        }
        for group, expected in ((cases, variant), (cases[:1], "baseline")):
            result = select_discovery(plan, group, wins, discovery_digest="discovery")
            self.assertEqual(result["decisions"][key]["frozen_winner"], expected)
        partial, _ = self.build(profiles[:1], name="partial")
        env = partial["route_envelopes"][key]
        self.assertFalse(env["envelope_closed"])
        self.assertEqual(env["class_coverage"]["valid_4_full"], "missing")

    def test_different_descriptor_same_rows_and_legacy_unknown_never_share_observed_key(self):
        a = _graph_profile(self.root, "a", 4)
        b = _graph_profile(self.root, "b", 4, lora=True)
        _, cases = self.build([a, b])
        self.assertEqual(len({c["route_key_id"] for c in cases}), 2)
        legacy = _make_profile(self.root, "old")
        _bind_gdn(legacy)
        plan, (old,) = self.build([legacy], name="legacy")
        self.assertEqual(old["field_origins"]["graph_key"], "unknown")
        self.assertIsNone(old["route_key"]["graph_key"])
        self.assertFalse(plan["route_envelopes"][old["route_key_id"]]["envelope_closed"])

    def test_unknown_chain_blocks_whole_case_in_either_profile_order(self):
        legal = _graph_profile(self.root, "legal", 1, rows=1)
        unknown = _graph_profile(self.root, "unknown", 1, rows=1)
        _alter_chain(unknown)
        for index, paths in enumerate(([legal, unknown], [unknown, legal])):
            plan, (row,) = self.build(paths, name=f"order-{index}")
            self.assertEqual(plan["source_kind"], "unknown")
            self.assertEqual(row["source_kind"], "unknown")
            self.assertIn("branch", row["missing_required_fields"])
            self.assertFalse(plan["route_envelopes"][row["route_key_id"]]["envelope_closed"])

    def test_count_all_step_calls_before_grouping_by_chain(self):
        prof = _graph_profile(self.root, "mixed", 1, rows=1)
        _alter_chain(prof, duplicate=True)
        with self.assertRaisesRegex(ValueError, "GDN.*调用"):
            self.build([prof])
        _update_meta(prof, lambda meta: meta["captures"][0].update(calls=2))
        plan, (row,) = self.build([prof], name="matched")
        self.assertEqual(plan["source_kind"], "unknown")
        self.assertEqual(sum(occ["calls"] for occ in row["occurrences"]), 2)
        self.assertEqual(row["weight"], 2)

    def test_speculative_token_cannot_impersonate_a_two_request_step(self):
        prof = _graph_profile(self.root, "spec", 2, rows=2)
        plan = lab.read(prof / "plan.json")
        plan.update(batch=1)
        aligned = lab.read(prof / "alignment.json")
        for rank in aligned["pairs"][0]["ranks"].values():
            rank["anchor"].update(
                batch=1,
                kv_lengths=[1024],
                prompt_lengths=[1024],
                spec_tokens=1,
                spec_tokens_by_request=[1],
            )
        _bind_anchors(prof, aligned)
        for config in (None, {"num_speculative_tokens": 1}):
            plan["engine"]["speculative_config"] = config
            _bind(prof, "plan.json", plan)
            with self.subTest(config=config), self.assertRaisesRegex(ValueError, "GDN"):
                self.build([prof], name=f"spec-{bool(config)}")

    def test_mismatched_plan_or_model_identity_cannot_close(self):
        prof = _graph_profile(self.root, "mode", 1, rows=1)
        original = lab.read(prof / "plan.json")
        for field, value in (
            ("compilation_config", {"cudagraph_mode": "NONE"}),
            ("dtype", "float16"),
            ("enable_expert_parallel", True),
            ("data_parallel_size", 2),
            ("speculative_config", {"num_speculative_tokens": 1}),
        ):
            plan = deepcopy(original)
            plan["engine"][field] = value
            _bind(prof, "plan.json", plan)
            with self.subTest(field=field), self.assertRaisesRegex(ValueError, "GDN"):
                self.build([prof], name=f"invalid-{field}")
        original["environment"]["model_files"]["config.json"] = "f" * 64
        _bind(prof, "plan.json", original)
        with self.assertRaisesRegex(ValueError, "GDN"):
            self.build([prof], name="foreign")

    def test_lora_lookup_cannot_prove_reachability(self):
        prof = _graph_profile(self.root, "lora", 4, lora=True)
        plan, (row,) = self.build([prof])
        self.assertEqual(row["source_kind"], "unknown")
        self.assertIn("dispatch_map", row["missing_required_fields"])
        env = plan["route_envelopes"][row["route_key_id"]]
        self.assertFalse(env["envelope_closed"])
        self.assertNotIn("proven_unreachable", env["class_coverage"].values())
        _update_meta(prof, lambda meta: meta["dispatch_map"][2].update(descriptor=_descriptor(4)))
        with self.assertRaisesRegex(ValueError, "GDN"):
            self.build([prof], name="split")

    def test_impossible_replay_event_or_overlapping_pitch_is_rejected(self):
        for issue in ("direct", "stale", "pitch"):

            def change(meta):
                if issue == "direct":
                    meta["events"][0].update(
                        records=[
                            dict(
                                meta["captures"][0]["layout"],
                                logical_step="step-1",
                                branch="fused",
                                runtime_mode="NONE",
                            )
                        ]
                    )
                if issue == "stale":
                    other = deepcopy(meta["captures"][0])
                    other["graph_instance"] = 2
                    other["layout"]["branch"] = "fused"
                    meta["captures"].append(other)
                if issue == "pitch":
                    meta["captures"][0]["layout"]["a"]["stride"] = [1, 1]

            prof = _graph_profile(self.root, issue, 1, rows=1)
            _update_meta(prof, change)
            with self.subTest(issue=issue), self.assertRaisesRegex(ValueError, "GDN"):
                self.build([prof], name=f"{issue}-invalid")

    def test_latest_capture_is_valid_but_missing_layout_remains_unknown(self):
        def recapture(meta):
            old = meta["captures"][0]
            new = dict(deepcopy(old), graph_instance=2)
            old["layout"]["branch"] = "fused"
            meta["captures"].append(new)
            meta["events"][0]["graph_instance"] = 2

        prof = _graph_profile(self.root, "recapture", 1, rows=1)
        _update_meta(prof, recapture)
        plan, (row,) = self.build([prof])
        self.assertTrue(plan["route_envelopes"][row["route_key_id"]]["envelope_closed"])
        self.assertEqual(row["occurrences"][0]["graph_instance"], 2)
        _update_meta(prof, lambda meta: meta["captures"][1].update(layout=None, calls=0))
        plan, (row,) = self.build([prof], name="no-layout")
        self.assertEqual(row["source_kind"], "unknown")
        self.assertIn("packed_stride", row["missing_required_fields"])
        self.assertFalse(plan["route_envelopes"][row["route_key_id"]]["envelope_closed"])

    def test_only_original_aligned_local_steps_are_accepted(self):
        for name in ("raw/anchors-1.json", "raw/step_map.json"):
            for rebind in (False, True):
                prof = _graph_profile(self.root, f"bad-{Path(name).stem}-{rebind}", 1, rows=1)
                data = lab.read(prof / name)
                anchor = data["ranks"]["1"]["1"] if "ranks" in data else data["1"]
                anchor["logical_step"] = "another"
                if rebind:
                    _bind(prof, name, data)
                else:
                    artifacts.save_json(prof / name, data)
                with self.subTest(name=name, rebind=rebind), self.assertRaises(ValueError):
                    self.build([prof], name=f"exp-{prof.name}")
        prof = _graph_profile(self.root, "local", 1, rows=1)
        alignment = lab.read(prof / "alignment.json")
        alignment["pairs"][0]["ranks"]["1"]["step"] = "7"
        _bind(prof, "alignment.json", alignment)
        with self.assertRaisesRegex(ValueError, "GDN"):
            self.build([prof])

    def test_fusion_requires_an_actual_enabled_switch(self):
        prof = _graph_profile(self.root, "fused", 1, rows=1, chain="fused")
        plan = lab.read(prof / "plan.json")
        with self.assertRaisesRegex(ValueError, "GDN"):
            self.build([prof], name="off")
        for field, value in (("additional_config", True), ("env", "1")):
            selected = deepcopy(plan)
            key = next(iter(selected["baseline"][field]))
            selected["baseline"][field][key] = value
            _bind_launch(prof, selected)
            built, _ = self.build([prof], name=field)
            self.assertEqual(built["source_kind"], "observed")
        _bind(prof, "profile.settings.json", plan["baseline"])
        with self.assertRaisesRegex(ValueError, "GDN"):
            self.build([prof], name="swapped")

    def test_launch_and_version_must_match_the_original_registry(self):
        prof = _graph_profile(self.root, "launch", 1, rows=1)
        plan = lab.read(prof / "plan.json")
        env = plan["environment"]
        env["runtime"]["pin"]["host"] = "unrelated"
        _bind(prof, "plan.json", plan)
        with self.assertRaisesRegex(ValueError, "GDN"):
            self.build([prof], name="wrong-pin")
        _bind_launch(prof, plan)
        command = lab.read(prof / "profile.command.json")
        _bind(prof, "profile.command.json", dict(command, commit="another"))
        with self.assertRaisesRegex(ValueError, "GDN"):
            self.build([prof], name="wrong-launch")

    def test_rebinding_report_cannot_hide_missing_evidence_or_a_probe(self):
        prof = _graph_profile(self.root, "verified", 1, rows=1)
        for edit in ("erase", "probe"):
            plan, rows = self.build([prof], name=edit)
            out = self.root / edit
            self.assertEqual(runner.preview_batch(out, devices="0,1")["status"], "preview")
            if edit == "erase":
                rows[0]["occurrences"][0].pop("descriptor")
            else:
                plan["probe"] = {"round": 1}
            artifacts.save_json(out / "plan.json", plan)
            artifacts.save_jsonl(out / "workloads.jsonl", rows)
            report = lab.read(out / "build_report.json")
            report["gdn_inputs_sha256"] = gdn_build_digest(plan, rows)
            artifacts.save_json(out / "build_report.json", report)
            with self.subTest(edit=edit), self.assertRaisesRegex(ValueError, "GDN"):
                runner.preview_batch(out, devices="0,1")
            self.assertFalse((out / "attempts").exists())

    def test_edited_observed_inputs_cannot_run_or_preview(self):
        profiles = [_graph_profile(self.root, f"p{n}", n) for n in (3, 4)]
        for issue in ("erase", "padding", "flip", "original"):
            subset = profiles[1:] if issue == "flip" else profiles
            plan, rows = self.build(subset, name=issue)
            out = self.root / issue
            if issue == "erase":
                rows[0]["occurrences"][0].pop("descriptor")
            elif issue == "padding":
                row = next(r for r in rows if r["logical_tokens"] == 3)
                row.update(logical_tokens=4, observed_logical_tokens=[4], padding_class="full")
            elif issue == "flip":
                env = next(iter(plan["route_envelopes"].values()))
                env["envelope_closed"] = True
                env["class_coverage"]["valid_3_padding"] = "proven_unreachable"
            elif issue == "original":
                with (profiles[0] / "raw/anchors-1.json").open("a") as handle:
                    handle.write(" ")
            artifacts.save_json(out / "plan.json", plan)
            artifacts.save_jsonl(out / "workloads.jsonl", rows)
            for execute in (False, True):
                with (
                    self.subTest(issue=issue, execute=execute),
                    patch.object(
                        runner, "launch_dual_rank", side_effect=AssertionError("worker started")
                    ),
                    self.assertRaises(ValueError),
                ):
                    runner.run_batch(
                        out,
                        execute=execute,
                        worker_override=Path(__file__),
                        env_override={},
                        acquire_lock=False,
                        use_env_wrapper=False,
                    )
                self.assertFalse((out / "attempts").exists())

    def test_legacy_layout_cannot_claim_replay_by_adding_a_descriptor(self):
        prof = _make_profile(self.root, "legacy", batch=31)
        _bind_gdn(prof)
        for rank in (0, 1):
            meta = _metadata(rank)
            meta["records"][0].update(
                logical_step="step-1", event="replay", descriptor=_descriptor(32)
            )
            _bind(prof, f"raw/gdn-meta-{rank}.json", meta)
        with self.assertRaisesRegex(ValueError, "GDN"):
            self.build([prof])

    def test_derived_layout_without_metadata_cannot_make_a_graph_key(self):
        prof = _make_profile(self.root, "old")
        plan, (old,) = self.build([prof], derive=True)
        self.assertIsNone(old["route_key"]["graph_key"])
        self.assertEqual(plan["source_kind"], "derived")

    def test_conflicting_graph_capture_replay_or_rank_identity_rejected(self):
        for error in ("capture", "instance", "selection", "rank", "tamper", "map", "calls"):
            with self.subTest(error=error):
                prof = _graph_profile(self.root, error, 3)
                for rank in (0, 1):
                    name = f"raw/gdn-meta-{rank}.json"
                    meta = lab.read(prof / name)
                    event = meta["events"][0]
                    if error == "capture":
                        event["event"] = "capture"
                    elif error == "instance":
                        event["graph_instance"] = 2
                    elif error == "selection":
                        event["selected"]["descriptor"]["num_tokens"] = 8
                    elif error == "rank" and rank == 1:
                        event["logical_step"] = "step-2"
                    elif error == "map":
                        meta["dispatch_map"][3]["descriptor"] = _descriptor(8)
                    elif error == "calls":
                        meta["captures"][0]["calls"] = 2
                    if error == "tamper":
                        with (prof / name).open("a") as handle:
                            handle.write(" ")
                    else:
                        _bind(prof, name, meta)
                with self.assertRaisesRegex(ValueError, "GDN|gdn-meta"):
                    self.build([prof], name=error + "-exp")
                self.assertFalse((self.root / (error + "-exp")).exists())

    def test_missing_replay_never_inherits_an_unrelated_capture(self):
        prof = _graph_profile(self.root, "unknown", 4)
        for rank in (0, 1):
            name = f"raw/gdn-meta-{rank}.json"
            _bind(prof, name, dict(lab.read(prof / name), events=[]))
        plan, (row,) = self.build([prof])
        self.assertEqual(row["source_kind"], "unknown")
        self.assertIn("graph_key", row["missing_required_fields"])
        self.assertIn("packed_stride", row["missing_required_fields"])
        self.assertFalse(plan["route_envelopes"][row["route_key_id"]]["envelope_closed"])


@dataclass(frozen=True)
class Descriptor:
    num_tokens: int
    num_reqs: int
    uniform: bool = True
    has_lora: bool = False
    num_active_loras: int = 0


class Entry:
    def __init__(self):
        self.aclgraph = object()


class GraphWorker(unittest.TestCase):
    def fake_modules(self):
        mode = SimpleNamespace(name="FULL")
        ctx = SimpleNamespace(cudagraph_runtime_mode=mode, batch_descriptor=Descriptor(4, 4))
        gdn = SimpleNamespace(
            DeviceOperator=type(
                "Device", (), {"fused_gdn_gating": staticmethod(lambda *args: None)}
            ),
            get_forward_context=lambda: ctx,
            _rearrange_mixed_qkv=lambda *args: None,
            fused_gdn_decode_preprocess=lambda *args: None,
        )

        class Wrapper:
            runtime_mode = mode

            def __init__(self):
                self.concrete_aclgraph_entries = {}

            def __call__(self):
                desc = ctx.batch_descriptor
                if desc not in self.concrete_aclgraph_entries:

                    def tensor(width):
                        return SimpleNamespace(
                            shape=(4, width), dtype="torch.bfloat16", stride=lambda: (width, 1)
                        )

                    self.concrete_aclgraph_entries[desc] = Entry()
                    gdn._rearrange_mixed_qkv(None, tensor(4096))
                    gdn.DeviceOperator.fused_gdn_gating(None, tensor(16), tensor(16), None)
                    return "capture"
                return "replay"

        def dispatch(num_tokens, **kwargs):
            n = next(size for size in quick_graphs.DEFAULT if size >= num_tokens)
            return mode, Descriptor(n, n)

        class Worker:
            def __init__(self):
                self.rank = 0
                self.profiler_config = SimpleNamespace(torch_profiler_dir=str(self_root / "raw"))
                self.vllm_config = SimpleNamespace(
                    compilation_config=SimpleNamespace(cudagraph_mode="FULL")
                )
                self.model_runner = SimpleNamespace(
                    model=Wrapper(),
                    cudagraph_dispatcher=SimpleNamespace(dispatch=dispatch),
                    _pad_for_sequence_parallelism=lambda n: n,
                )

            def compile_or_warm_up_model(self):
                return self.model_runner.model()

            def profile(self, *args):
                pass

            def execute_model(self, output):
                dispatcher = self.model_runner.cudagraph_dispatcher
                _, ctx.batch_descriptor = dispatcher.dispatch(
                    num_tokens=output.total_num_scheduled_tokens
                )
                return self.model_runner.model()

        self_root = self.root
        return {
            "torch_npu": SimpleNamespace(npu=SimpleNamespace(synchronize=lambda: None)),
            "torch.autograd.profiler": SimpleNamespace(record_function=lambda _: nullcontext()),
            "vllm_ascend.worker.worker": SimpleNamespace(NPUWorker=Worker),
            "vllm_ascend.ops": SimpleNamespace(gdn=gdn),
        }

    def test_real_worker_boundary_no_python_reentry_or_extra_graph(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        plan = dict(phase="decode", batch=4, input_len=8, decode_steps=1, gdn_meta=True)
        artifacts.save_json(self.root / "plan.json", plan)
        with patch.dict(sys.modules, self.fake_modules()):
            worker = import_module("step_worker").StepWorker()
            model = worker.model_runner.model
            original = type(model).__call__
            self.assertEqual(worker.compile_or_warm_up_model(), "capture")
            worker.profile(True)
            for n in (4, 3):
                output = step(8, n, 8)
                output.scheduled_new_reqs = [
                    step(8, 1, 8, rid=str(i)).scheduled_new_reqs[0] for i in range(n)
                ]
                output.num_scheduled_tokens = {str(i): 1 for i in range(n)}
                self.assertEqual(worker.execute_model(output), "replay")
            worker.profile(False)
            self.assertIs(type(model).__call__, original)
            self.assertEqual(len(model.concrete_aclgraph_entries), 1)
        meta = lab.read(self.root / "raw/gdn-meta-0.json")
        self.assertEqual(meta["schema_version"], 2)
        self.assertEqual(meta["captures"][0]["calls"], 1)
        (event,) = meta["events"]
        (tail,) = meta["tail"]
        self.assertEqual((event["valid_tokens"], tail["valid_tokens"]), (4, 3))
        self.assertEqual(event["descriptor"], _descriptor(4))
        self.assertEqual(event["event"], "replay")
        self.assertEqual(event["graph_instance"], tail["graph_instance"])
        self.assertEqual(len(meta["valid_tokens"]), 1)
