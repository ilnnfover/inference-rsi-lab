"""Shape dispatch selector, read-only table renderer, and offline auditor."""

from .audit import audit_experiment
from .render import render_policy
from .selector import compute_aggregate_metrics, evaluate_envelope, select_discovery, verify_heldout

__all__ = [
    "audit_experiment",
    "compute_aggregate_metrics",
    "evaluate_envelope",
    "render_policy",
    "select_discovery",
    "verify_heldout",
]
