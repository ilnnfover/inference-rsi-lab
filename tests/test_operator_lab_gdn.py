"""CPU contracts for profile-only GDN metadata and F/V operator trials."""

import io
import json
import sys
import tempfile
import unittest
from contextlib import nullcontext, redirect_stderr, redirect_stdout
from importlib import import_module
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import lab
from evidence import digest
from tests.test_capture import step
from tests.test_operator_lab_s2 import _make_profile
from tools.operator_lab import artifacts, service, sources
from tools.operator_lab.__main__ import main


def _metadata(rank, stride=32):
    def tensor(width, pitch):
        return {"shape": [32, width], "stride": [pitch, 1], "dtype": "bfloat16"}

    return {
        "schema_version": 1, "rank": rank, "valid_tokens": {"step-1": 31},
        "replay_descriptor": "unknown",
        "records": [{
            "logical_step": None, "runtime_mode": "FULL", "uniform": True,
            "branch": "unfused", "op_rows": 32,
            "mixed_qkv_non_spec": tensor(4096, 4096), "a": tensor(16, stride), "b": tensor(16, stride),
        }],
    }


def _bind(prof, name, data):
    manifest = lab.read(prof / "inputs.json")
    artifacts.save_json(prof / name, data)
    artifacts.save_json(prof / "inputs.json", {**manifest, name: digest(prof / name)})


def _bind_gdn(prof, pitch=32, *, branch="unfused", direct=False):
    plan = lab.read(prof / "plan.json")
    _bind(prof, "plan.json", dict(plan, gdn_meta=True))
    for rank in (0, 1):
        meta = _metadata(rank, pitch)
        meta["valid_tokens"]["step-1"] = plan["batch"]
        record = meta["records"][0]
        record["branch"] = branch
        if direct:
            record.update(logical_step="step-1", runtime_mode="NONE")
        _bind(prof, f"raw/gdn-meta-{rank}.json", meta)


class GdnCapture(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))

    def profile(self, name, pitch):
        prof = _make_profile(self.root, name, batch=31)
        _bind_gdn(prof, pitch)
        return prof

    def test_same_shape_different_rank_chains_rejected_without_metadata(self):
        prof = _make_profile(self.root, "mixed")
        fused = _make_profile(self.root, "fused", chain="fused")
        manifest = lab.read(prof / "inputs.json")
        path = next(p for p in manifest if "_tp1_" in p and p.endswith("kernel_details.csv"))
        (prof / path).write_bytes((fused / path).read_bytes())
        manifest[path] = digest(prof / path)
        artifacts.save_json(prof / "inputs.json", manifest)
        out = self.root / "exp"
        with self.assertRaisesRegex(ValueError, "双卡 GDN.*执行链"):
            service.build_experiment(op="gdn_decode_preprocess", profiles=[prof], out_root=out)
        self.assertFalse(out.exists())

    def test_known_chain_must_match_selected_branch_before_build(self):
        for chain, branch, direct in (("baseline", "fused", False), ("fused", "unfused", True)):
            with self.subTest(chain=chain):
                prof = _make_profile(self.root, chain, chain=chain)
                out = self.root / f"exp-{chain}"
                _bind_gdn(prof, branch=branch, direct=direct)
                with self.assertRaisesRegex(ValueError, "GDN.*分支"):
                    service.build_experiment(op="gdn_decode_preprocess", profiles=[prof], out_root=out)
                self.assertFalse(out.exists())
                expected = "fused" if chain == "fused" else "unfused"
                _bind_gdn(prof, branch=expected, direct=direct)
                service.build_experiment(op="gdn_decode_preprocess", profiles=[prof], out_root=out)
                row, = artifacts.load_jsonl(out / "workloads.jsonl")
                self.assertEqual(row["occurrences"][0]["branch"], expected)

    def test_same_rows_different_strides_stay_separate_and_graph_replay_is_unknown(self):
        profiles = [self.profile("p", 32), self.profile("q", 48)]
        out = self.root / "exp"
        service.build_experiment(op="gdn_decode_preprocess", profiles=profiles, out_root=out)
        workloads = artifacts.load_jsonl(out / "workloads.jsonl")
        self.assertEqual(len({w["case_id"] for w in workloads}), 2)
        for w in workloads:
            profile = w["occurrences"][0]["profile"]
            self.assertEqual(w["a_stride"], [{"p": 32, "q": 48}[profile], 1])
            self.assertEqual(w["observed_logical_tokens"], [31])
            self.assertEqual(w["field_origins"]["packed_stride"], "observed")
            self.assertEqual(w["field_origins"]["runtime_mode"], "unknown")
            self.assertEqual(w["field_origins"]["graph_key"], "unknown")
        plan = lab.read(out / "plan.json")
        self.assertFalse(any(r["envelope_closed"] for r in plan["route_envelopes"].values()))
        for p in plan["profiles"]:
            self.assertIn("raw/gdn-meta-1.json", p["sources"])

    def test_direct_step_takes_precedence_over_capture(self):
        prof = self.profile("direct", 32)
        for rank in (0, 1):
            meta = _metadata(rank)
            direct = dict(_metadata(rank, 48)["records"][0], logical_step="step-1", runtime_mode="NONE")
            meta["records"].append(direct)
            _bind(prof, f"raw/gdn-meta-{rank}.json", meta)
        out = self.root / "exp"
        service.build_experiment(op="gdn_decode_preprocess", profiles=[prof], out_root=out)
        row, = artifacts.load_jsonl(out / "workloads.jsonl")
        self.assertEqual(row["a_stride"], [48, 1])
        self.assertEqual(row["runtime_mode"], "NONE")
        self.assertEqual(row["field_origins"]["runtime_mode"], "observed")

    def test_missing_conflicting_or_modified_rank_fails(self):
        name = "raw/gdn-meta-1.json"
        for error in ("missing", "conflict", "tamper"):
            with self.subTest(error=error):
                p = self.profile(error, 32)
                if error == "missing":
                    manifest = lab.read(p / "inputs.json")
                    del manifest[name]
                    artifacts.save_json(p / "inputs.json", manifest)
                elif error == "conflict":
                    _bind(p, name, _metadata(1, 64))
                else:
                    artifacts.save_json(p / name, _metadata(1, 64))
                with self.assertRaisesRegex(ValueError, "GDN|gdn-meta"):
                    sources.load_profiles([p])

    def test_both_ranks_with_invalid_shape_stride_or_ambiguous_layout_are_rejected(self):
        for error in ("invalid", "ambiguous", "unmatched", "dtype", "valid_tokens"):
            prof = self.profile(error, 32)
            for rank in (0, 1):
                meta = _metadata(rank)
                row = meta["records"][0]
                if error == "invalid":
                    row["a"]["stride"] = [True, 1]
                elif error == "ambiguous":
                    meta["records"].extend(_metadata(rank, 64)["records"])
                elif error == "unmatched":
                    row["op_rows"] = 16
                elif error == "dtype":
                    row["b"]["dtype"] = "float32"
                else:
                    meta["valid_tokens"]["step-1"] = 32
                _bind(prof, f"raw/gdn-meta-{rank}.json", meta)
            with self.subTest(error=error), self.assertRaisesRegex(ValueError, "GDN"):
                service.build_experiment(op="gdn_decode_preprocess", profiles=[prof], out_root=prof / "exp")

    def test_capture_before_profile_and_plain_worker_without_probes(self):
        def tensor(width, stride):
            return SimpleNamespace(shape=(32, width), dtype="torch.bfloat16", stride=lambda: (stride, 1))

        def split(layer, packed):
            pass

        device = type("Device", (), {"fused_gdn_gating": staticmethod(lambda *args: None)})
        ctx = SimpleNamespace(cudagraph_runtime_mode=SimpleNamespace(name="FULL"),
                              batch_descriptor=SimpleNamespace(uniform=True))
        gdn = SimpleNamespace(_rearrange_mixed_qkv=split, DeviceOperator=device,
                              fused_gdn_decode_preprocess=lambda *args: None, get_forward_context=lambda: ctx)

        class Worker:
            def compile_or_warm_up_model(self):
                self.probed = gdn._rearrange_mixed_qkv is not split
                gdn._rearrange_mixed_qkv(None, None)
                gdn._rearrange_mixed_qkv(None, tensor(4096, 4096))
                gdn.DeviceOperator.fused_gdn_gating(None, tensor(16, 32), tensor(16, 32), None)

            def profile(self, *args):
                pass

            def execute_model(self, out):
                if mode == "step":
                    ctx.cudagraph_runtime_mode.name = "NONE"
                    gdn.fused_gdn_decode_preprocess(tensor(4096, 4096), tensor(16, 48), tensor(16, 48))

        fake = {
            "torch_npu": SimpleNamespace(npu=SimpleNamespace(synchronize=lambda: None)),
            "torch.autograd.profiler": SimpleNamespace(record_function=lambda _: nullcontext()),
            "vllm_ascend.worker.worker": SimpleNamespace(NPUWorker=Worker),
            "vllm_ascend.ops": SimpleNamespace(gdn=gdn),
            "vllm_ascend.ops.gdn": gdn,
        }
        for mode in ("plain", "capture", "step"):
            with patch.dict(sys.modules, fake):
                self.run_worker(mode, import_module("step_worker").StepWorker())
                self.assertIs(gdn._rearrange_mixed_qkv, split)
                self.assertIs(gdn.DeviceOperator, device)

    def run_worker(self, mode, worker):
        enabled = mode != "plain"
        root = self.root / mode
        plan = {"phase": "decode", "batch": 1, "input_len": 8, "decode_steps": 1}
        artifacts.save_json(root / "plan.json", dict(plan, gdn_meta=enabled))
        worker.profiler_config = SimpleNamespace(torch_profiler_dir=str(root / "raw"))
        worker.vllm_config = SimpleNamespace(compilation_config=SimpleNamespace(cudagraph_mode="FULL"))
        worker.rank = 0
        worker.compile_or_warm_up_model()
        self.assertEqual(worker.probed, enabled)
        worker.profile(True)
        worker.execute_model(step(8, 1, 8))
        path = root / "raw/gdn-meta-0.json"
        self.assertFalse(path.exists())
        worker.profile(False)
        self.assertEqual(path.exists(), enabled)
        if enabled:
            key = lab.read(root / "raw/anchors-0.json")["1"]["logical_step"]
            expected = dict(_metadata(0), valid_tokens={key: 1})
            if mode == "step":
                direct = dict(_metadata(0, 48)["records"][0], branch="fused", logical_step=key, runtime_mode="NONE")
                expected["records"].append(direct)
            self.assertEqual(lab.read(path), expected)


# Both subprocesses run the production worker. A deterministic clock charges R=30, F=10,
# and the cost written in each trial patch, independent of host scheduling.
_CPU_TORCH = """
import time
import weakref
from contextlib import nullcontext
from types import SimpleNamespace as NS

now = 0
time.perf_counter = lambda: now / 1e6
class Graph:
    def __enter__(self):
        npu.active = self
        self.start = now
    def __exit__(self, *args):
        self.us = now - self.start
        npu.active = None
    def replay(self):
        global now
        if self.input() is None:
            raise RuntimeError("released graph input")
        now += self.us

npu = NS(set_device=lambda rank: None, synchronize=lambda: None,
         NPUGraph=Graph, graph=lambda g: g, active=None)
ops = NS(_C_ascend=NS())
inference_mode = nullcontext
manual_seed = lambda seed: None
bfloat16, float32 = "bf16", "float32"

class Tensor:
    dtype, shape = bfloat16, ()
    value = 1
    def __init__(self, pitch=1):
        self.pitch = pitch
        self.shape = (32, pitch)
    def __getitem__(self, key):
        self.shape = (32, key[1].stop)
        return self
    def stride(self, dim=None):
        return (self.pitch, 1) if dim is None else 1
    def split(self, *args, **kwargs):
        return (Tensor(), Tensor(), Tensor())
    def view(self, *args):
        return self
    squeeze = contiguous = view
    def mul_(self, n):
        self.value *= n
    def copy_(self, src):
        self.value = src.value
    def clone(self):
        t = Tensor(self.pitch)
        t.value = self.value
        return t

def randn(shape, **kwargs):
    return Tensor(shape[1] if isinstance(shape, tuple) else 1)

def equal(a, b):
    return a.value == b.value

def isfinite(t):
    return NS(all=lambda: NS(item=lambda: t.value == t.value))

def check(a, b, **kwargs):
    if not equal(a, b):
        raise ValueError("mismatch")

testing = NS(assert_close=check)

def result(us, packed=None):
    global now
    if npu.active:
        npu.active.input = weakref.ref(packed)
    now += us
    return tuple(Tensor() for _ in range(5))
"""
_TRITON = "vllm_ascend/ops/triton/"
_TRIAL = _TRITON + "gdn_decode_preprocess_trial.py"
_FUSED = """
import torch
def fused_gdn_decode_preprocess_supported(k, v):
    return True
def fused_gdn_decode_preprocess(packed, a, b, a_log, dt_bias, key_heads):
    return torch.result(10, packed)
"""


class GdnTrial(unittest.TestCase):
    def setUp(self):
        from tests.hub_fixture import init_git_repo

        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.repo = self.root / "base"
        self.commit = init_git_repo(self.repo, {
            "torch.py": _CPU_TORCH, "torch_npu.py": "", "vllm_ascend/__init__.py": "",
            "vllm/third_party/flash_linear_attention/ops/l2norm.py": "def l2norm_fwd(x): return x\n",
            _TRITON + "triton_utils.py": "def init_device_properties_triton(): pass\n",
            _TRITON + "fused_gdn_gating.py":
                "import torch\ndef fused_gdn_gating_patch(*args): return torch.result(30)[:2]\n",
            _TRITON + "gdn_decode_preprocess.py": _FUSED,
        })
        self.prof = _make_profile(self.root, "profile")
        self.set_commit(self.commit)
        env = self.root / "env.sh"
        env.touch()
        self.enterContext(patch.dict(lab.NODE_CFG, runtime_env=str(env), workspaces_dir=str(self.root / "ws"),
                                     locks_dir=str(self.root / "locks"), va_base=str(self.repo)))
        self.enterContext(patch.object(lab, "HOST", self.repo))
        self.enterContext(patch.object(lab, "ENGINE", self.repo))
        pin = {"repository": str(self.repo), "reference": self.commit}
        self.enterContext(patch.object(lab.catalog, "read", return_value=pin))
        self.runtime = dict(node=lab.node.identity(lab.NODE_CFG), logical_to_physical={"0": "0", "1": "1"},
                            versions={"torch": "cpu"}, extensions={"kernel": "fake"})
        self.enterContext(patch.object(lab, "doctor", return_value=self.runtime))

    def set_commit(self, commit):
        plan = lab.read(self.prof / "plan.json")
        plan["environment"].update(commit=commit, host_commit=commit)
        _bind(self.prof, "plan.json", plan)

    def cli(self, *argv, expected=0):
        with redirect_stdout(io.StringIO()) as out, redirect_stderr(io.StringIO()) as err:
            rc = main(list(map(str, argv)))
        self.assertEqual(rc, expected, err.getvalue())
        return json.loads(err.getvalue() if rc else out.getvalue())

    def build(self, name, cost=7, *, repeats=20, change="", graph=False, derive=False):
        code = _FUSED[_FUSED.index("def fused_gdn_decode_preprocess("):]
        code = code.replace("fused_", "trial_").replace("return ", change + "return ")
        code = code.replace("(10, packed)", f"({cost}, packed)")
        entry = self.repo / _TRIAL
        entry.write_text("import torch\n" + code)
        lab.git(self.repo, "add", "-N", _TRIAL)
        candidate = self.root / f"{name}.patch"
        candidate.write_bytes(lab.git(self.repo, "diff", "--binary", "HEAD"))
        lab.git(self.repo, "reset", "-q", "--", _TRIAL)
        entry.unlink()
        root = self.root / name
        self.cli("build", "--op", "gdn_decode_preprocess", "--profile", self.prof, "--out", root,
                 "--gdn-trial", "--patch", candidate, "--repeats", repeats, *([] if graph else ["--no-graph"]),
                 *(["--allow-derived-layout"] if derive else []))
        return root

    def run_stage(self, root, stage="discovery"):
        try:
            return service.run_experiment(root, stage=stage, execute=True)
        except RuntimeError as exc:
            logs = [p.read_text() for p in (root / "attempts").glob("*/*.log")]
            raise RuntimeError(str(exc) + str(logs)) from exc

    def test_two_patches_time_f_against_distinct_entries_and_renamed_control(self):
        for name, us in (("v1", 7), ("v2", 8), ("renamed", 10)):
            root = self.build(name, us)
            plan = lab.read(root / "plan.json")
            baseline, candidate = plan["variants"]
            self.assertEqual((baseline["role"], candidate["role"]), ("F", "V"))
            self.assertEqual(baseline["engine_commit"], self.commit)
            self.assertEqual(candidate["patch_sha256"], digest(root / "candidate.patch"))
            batch = Path(self.run_stage(root)["batch_dir"])
            for rank in (0, 1):
                for row in artifacts.load_jsonl(batch / f"samples/rank-{rank}.jsonl"):
                    hit = row["arm"] == "candidate"
                    self.assertIs(row["hit"], hit)
                    self.assertAlmostEqual(row["elapsed_us"] / row["repeats"], us if hit else 10)
            service.fit_experiment(root)
            decisions = lab.read(root / "selection.json")["decisions"]
            if name == "renamed":
                self.assertNotIn('"win"', json.dumps(decisions))
                self.assertEqual(self.cli("compare", root)["discovery"][0]["status"], "inconclusive")
        self.assertFalse((self.repo / _TRIAL).exists())

    def test_graph_keeps_inputs_live_and_cannot_mix_with_eager(self):
        graph = self.build("graph", graph=True)
        self.run_stage(graph)
        row = self.cli("compare", graph)["discovery"][0]
        self.assertAlmostEqual(row["gain"], 0.3)
        eager = self.build("eager")
        self.run_stage(eager)
        self.cli("compare", graph, eager, expected=1)

    def test_legacy_gdn_still_measures_reference_against_fused(self):
        root = self.root / "legacy"
        service.build_experiment(op="gdn_decode_preprocess", profiles=[self.prof], out_root=root, use_graph=False)
        batch = Path(self.run_stage(root)["batch_dir"])
        for row in artifacts.load_jsonl(batch / "samples/rank-0.jsonl"):
            self.assertAlmostEqual(row["elapsed_us"], 10 if row["arm"] == "candidate" else 30)
        self.cli("compare", root, expected=1)

    def test_patch_cannot_change_the_fused_baseline(self):
        fused = self.repo / _TRITON / "gdn_decode_preprocess.py"
        fused.write_text(_FUSED.replace("result(10", "result(15"))
        root = self.build("changed-f")
        fused.write_text(_FUSED)
        with self.assertRaisesRegex(ValueError, "只能新增"):
            self.run_stage(root)
        self.assertFalse((root / "batches").exists())

    def test_trial_requires_patch_and_rejects_non_gdn(self):
        for op in ("mm_allreduce", "gdn_decode_preprocess"):
            self.cli("build", "--op", op, "--profile", self.prof, "--out", self.root / op,
                     "--gdn-trial", expected=1)
            self.assertFalse((self.root / op).exists())
        root = self.build("valid")
        self.cli("build", "--op", "mm_allreduce", "--profile", self.prof, "--out", self.root / "wrong-op",
                 "--gdn-trial", "--patch", root / "candidate.patch", expected=1)

    def test_numerical_failure_or_mutation_stops_before_publication(self):
        for name, change in (("bad", "return ()\n    "), ("mutate", "dt_bias.value = 0\n    "),
                             ("nan", "out = torch.result(7)\n    out[0].value = float('nan')\n    return out\n    ")):
            root = self.build(name, change=change)
            with self.assertRaises(RuntimeError):
                self.run_stage(root)
            self.assertFalse((root / "batches").exists())
            self.assertTrue(list((root / "attempts").glob("*/*.numerical")))

    def test_compare_reports_layout_sources_and_missing_fields(self):
        for source in ("unknown", "derived", "capture", "step"):
            with self.subTest(source=source):
                if source in ("capture", "step"):
                    _bind_gdn(self.prof, direct=source == "step")
                root = self.build(source, derive=source == "derived")
                self.run_stage(root)
                row, = self.cli("compare", root)["discovery"]
                self.assertEqual(row.get("layout_sources"), [source])
                self.assertEqual(row["profiles"], ["profile"])
                self.assertEqual("packed_stride" in row["missing_required_fields"], source == "unknown")
                self.assertEqual(row["status"], "win")

    def test_compare_read_only_recomputes_discovery_and_separates_fallback(self):
        first, second = self.build("a", 8), self.build("b", 7)
        self.run_stage(first)
        self.run_stage(second)
        service.fit_experiment(second)
        self.run_stage(second, "heldout")
        service.fit_experiment(second)
        before = lab.evidence_files(self.root)
        report = self.cli("compare", first, second)
        self.assertEqual(lab.evidence_files(self.root), before)
        self.assertEqual([round(r["v_us"]) for r in report["discovery"]], [7, 8])
        self.assertEqual([r["status"] for r in report["discovery"]], ["win", "win"])
        self.assertTrue(all(r["dual_rank_hit"] for r in report["discovery"]))
        self.assertEqual(report["heldout"][0]["status"], "fallback")
        self.assertEqual(report["heldout"][0]["layout_sources"], ["unknown"])
        self.assertIsNone(report["heldout"][0]["v_us"])
        self.assertIsNone(report["acceptance_passed"])
        (first / "candidate.patch").write_bytes(b"changed")
        self.cli("compare", first, second, expected=1)

    def test_compare_rejects_different_devices_or_workloads(self):
        root = self.build("d4")
        self.run_stage(root)
        with patch.dict(self.runtime["logical_to_physical"], {"0": "2", "1": "3"}):
            different = self.build("other-devices")
            self.run_stage(different)
        self.cli("compare", root, different, expected=1)
        self.prof = _make_profile(self.root, "d2-profile", batch=8, op_rows=8)
        self.set_commit(self.commit)
        d2 = self.build("d2")
        self.run_stage(d2)
        self.cli("compare", root, d2, expected=1)

    def test_compare_rejects_missing_tampered_and_incompatible_batches(self):
        root = self.build("base-exp")
        self.cli("compare", root, expected=1)
        batch = Path(self.run_stage(root)["batch_dir"])
        cold = self.build("cold", repeats=1)
        self.run_stage(cold)
        self.cli("compare", root, cold, expected=1)
        self.runtime["versions"]["torch"] = "different"
        other = self.build("env")
        self.run_stage(other)
        self.cli("compare", root, other, expected=1)
        self.runtime["versions"]["torch"] = "cpu"
        lab.git(self.repo, "commit", "--allow-empty", "-qm", "new F version")
        self.set_commit(lab.git(self.repo, "rev-parse", "HEAD").decode().strip())
        changed = self.build("other-f")
        self.run_stage(changed)
        self.cli("compare", root, changed, expected=1)
        (batch / "samples/rank-1.jsonl").write_text("")
        self.cli("compare", root, expected=1)
