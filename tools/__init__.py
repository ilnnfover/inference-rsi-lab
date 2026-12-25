"""Domain-organized tooling subpackages (probes, quick, tp2, matrix, replay, operator_lab)."""

import importlib
import sys

_COMPAT_MODULES = {
    "cache_audit": "tools.probes.cache_audit",
    "cache_probe": "tools.probes.cache_probe",
    "early_spawn": "tools.probes.early_spawn",
    "exit_trace": "tools.probes.exit_trace",
    "exit_worker": "tools.probes.exit_worker",
    "fit_moe_rates": "tools.matrix.fit_moe_rates",
    "gdn_prefill_l4": "tools.matrix.gdn_prefill_l4",
    "hbm_probe": "tools.probes.hbm_probe",
    "hbm_recovery": "tools.probes.hbm_recovery",
    "import_probe": "tools.probes.import_probe",
    "import_workers": "tools.probes.import_workers",
    "l4_capture": "tools.matrix.l4_capture",
    "matrix_discover": "tools.matrix.matrix_discover",
    "matrix_report": "tools.matrix.matrix_report",
    "matrix_runner": "tools.matrix.matrix_runner",
    "mmar_worker": "tools.replay.mmar_worker",
    "operator_replay": "tools.replay.operator_replay",
    "pipeline_matrix": "tools.matrix.pipeline_matrix",
    "profile_matrix": "tools.matrix.profile_matrix",
    "quick_batches": "tools.quick.quick_batches",
    "quick_graph_worker": "tools.quick.quick_graph_worker",
    "quick_graphs": "tools.quick.quick_graphs",
    "quick_history": "tools.quick.quick_history",
    "quick_requests": "tools.quick.quick_requests",
    "quick_submissions": "tools.quick.quick_submissions",
    "quick_value": "tools.quick.quick_value",
    "region_report": "tools.quick.region_report",
    "region_screen": "tools.quick.region_screen",
    "spawn_entry": "tools.probes.spawn_entry",
    "spawn_probe": "tools.probes.spawn_probe",
    "startup": "tools.probes.startup",
    "startup_probe": "tools.probes.startup_probe",
    "storage_probe": "tools.probes.storage_probe",
    "subgraph_replay": "tools.replay.subgraph_replay",
    "subgraph_replay_worker": "tools.replay.subgraph_replay_worker",
    "subgraph_worker": "tools.replay.subgraph_worker",
    "subgraphs": "tools.replay.subgraphs",
    "tp2_cache": "tools.tp2.tp2_cache",
    "tp2_cost": "tools.tp2.tp2_cost",
    "tp2_cpu": "tools.tp2.tp2_cpu",
    "tp2_export": "tools.tp2.tp2_export",
    "tp2_native": "tools.tp2.tp2_native",
    "tp2_order": "tools.tp2.tp2_order",
    "tp2_pack": "tools.tp2.tp2_pack",
    "tp2_pipeline": "tools.tp2.tp2_pipeline",
    "tp2_quick": "tools.tp2.tp2_quick",
    "tp2_ready": "tools.tp2.tp2_ready",
    "tp2_slices": "tools.tp2.tp2_slices",
}


def __getattr__(name: str):
    target = _COMPAT_MODULES.get(name)
    if target is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    module = importlib.import_module(target)
    sys.modules.setdefault(f"{__name__}.{name}", module)
    globals()[name] = module
    return module
