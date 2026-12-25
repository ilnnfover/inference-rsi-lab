"""Opt-in, single-patch Fast Quick on one reviewed TP2 loading path."""

from contextlib import contextmanager
from pathlib import Path

import lab
from tools.tp2 import tp2_pipeline

# Review the actual patch, not just its paths or feature flag. This revision
# inspects the final linear layout and changes forward dispatch. It does not
# replace the pre-layout parameters, loader or rank partitioning. A different
# patch (including the BF16 NZ weight conversion) needs its own review.
REVIEWED = {
    ("qwen35_mm_allreduce_fused", "bb7e3cee2af589189224c6a1336c61555bc2f542db38b7afba61e865da431d5a",
     "432430529560260f942b880c609c590fe2ba7752", "f18cf803c5f63625e2c71253ddaf8b0bad0bad1a"),
}


def compatible(sub, baseline, switches):
    flag = sub["flag"]
    key = (flag, sub["patch_sha256"], sub["base_commit"], sub["host_commit"])
    return key in REVIEWED and switches == {
        **baseline, "additional_config": {**baseline["additional_config"], flag: True},
    }


def select(root, common, subs):
    """Bind a local audit before patching. Ineligible jobs keep both original loaders."""
    sub = subs[0]
    config = {}
    common["tp2_shards"] = config
    if not compatible(sub, common["baseline"], lab.catalog.switches(sub["flag"], True)):
        config["fallback"] = "unreviewed_patch_or_switch"
        return None
    engine = common["engine"]
    if (engine.get("worker_cls") or engine.get("model_weights") or engine.get("load_format", "auto") != "auto"
            or engine.get("enable_expert_parallel") or engine.get("dtype") != "bfloat16"
            or engine.get("tensor_parallel_size") != 2 or engine.get("enforce_eager")):
        config["fallback"] = "unsupported_engine"
        return None
    workloads = [lab.hub.canonical_workload(s["workload"]) for s in subs]
    env = lab.snapshot(common)
    root = Path(root).resolve()
    inputs = {
        "audit": (root, ["summary.json", "probe.json", "native/plan.json", "native/rank-0.json", "native/rank-1.json"]),
        "scripts": (Path(__file__).parent, [*tp2_pipeline.SCRIPTS, "tp2_quick.py"]),
        "model": (Path(engine["model"]), ["model.safetensors.index.json"]),
    }
    try:
        digests = {key: {f: lab.digest(base / f) for f in files} for key, (base, files) in inputs.items()}
        records = tp2_pipeline.reference(root, engine, common["devices"], env, workloads)
    except (OSError, KeyError, TypeError, ValueError) as exc:
        config.update(fallback="invalid_native_reference", reason=str(exc))
        return None
    try:
        runtime = tp2_pipeline.cpu_runtime()
    except (OSError, ImportError, ValueError) as exc:
        config.update(fallback="cpu_runtime_unavailable", reason=str(exc))
        return None
    config.update(reference=root.name, digests=digests, cpu_runtime=runtime)
    common["engine"] = dict(engine, worker_cls="tools.tp2.tp2_ready.PreparedWorker")
    return Pair(engine, records, inputs, digests, env)


class Pair(tp2_pipeline.Pipeline):
    def __init__(self, engine, records, inputs, digests, env):
        super().__init__(engine, records, workers=8)
        self.inputs = inputs
        self.digests = digests
        self.env = env

    def check(self, trial):
        if trial.plan["environment"] != dict(self.env, source=str(trial.engine)):
            raise ValueError("TP2 校准后引擎环境发生变化")
        for key, (base, _) in self.inputs.items():
            lab.validate_files(base, self.digests[key])

    @contextmanager
    def launch(self, trial, arm):
        self.check(trial)
        with tp2_pipeline.memory_sample() as memory, self.arm(trial.folder, quick_arm=arm):
            yield
        self.check(trial)
        self.results["parallel" if arm == "R0" else "again"]["cgroup_memory"] = memory
