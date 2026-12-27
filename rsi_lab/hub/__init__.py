"""Git-synced collaboration hub for multi-server, multi-agent R&D (Modes A/B/C)."""

import json
import os
from pathlib import Path

from rsi_lab.core import catalog, node
from rsi_lab.core.evidence import MIN_CONFIRM_BLOCKS as MIN_CONFIRM_BLOCKS
from rsi_lab.core.evidence import SCREEN_BLOCKS as SCREEN_BLOCKS
from rsi_lab.core.evidence import assess_attribution as assess_attribution
from rsi_lab.core.evidence import confirmation_signal as confirmation_signal
from rsi_lab.core.evidence import digest as digest
from rsi_lab.core.evidence import positive as positive
from rsi_lab.core.evidence import save as save
from rsi_lab.core.evidence import schedule as schedule
from rsi_lab.core.evidence import validate_files as validate_files
from rsi_lab.hub import reports as hub_reports
from rsi_lab.hub import views as hub_views  # noqa: F401
from rsi_lab.hub.claims import _new_claim_id as _new_claim_id
from rsi_lab.hub.claims import check_competing_approach as check_competing_approach
from rsi_lab.hub.claims import check_task_owner as check_task_owner
from rsi_lab.hub.claims import claim_task as claim_task
from rsi_lab.hub.claims import create_task as create_task
from rsi_lab.hub.claims import update_claim as update_claim
from rsi_lab.hub.opportunities import _check_duplicate as _check_duplicate
from rsi_lab.hub.opportunities import _extract_run_evidence as _extract_run_evidence
from rsi_lab.hub.opportunities import add_note as add_note
from rsi_lab.hub.opportunities import add_review as add_review
from rsi_lab.hub.opportunities import board as board
from rsi_lab.hub.opportunities import claim_opportunity as claim_opportunity
from rsi_lab.hub.opportunities import create_opportunity as create_opportunity
from rsi_lab.hub.opportunities import dismiss_opportunity as dismiss_opportunity
from rsi_lab.hub.opportunities import explore as explore
from rsi_lab.hub.opportunities import publish_opportunities_batch as publish_opportunities_batch
from rsi_lab.hub.promotion import _measured as _measured
from rsi_lab.hub.promotion import _register_phase as _register_phase
from rsi_lab.hub.promotion import _repeated_noise as _repeated_noise
from rsi_lab.hub.promotion import _screening as _screening
from rsi_lab.hub.promotion import evaluate_submission as evaluate_submission
from rsi_lab.hub.promotion import promote_submission as promote_submission
from rsi_lab.hub.promotion import promotion_evidence as promotion_evidence
from rsi_lab.hub.promotion import verification_status as verification_status
from rsi_lab.hub.records import CANDIDATE_FILES as CANDIDATE_FILES
from rsi_lab.hub.records import OPP_PRIORITIES as OPP_PRIORITIES
from rsi_lab.hub.records import SUBMISSION_DOCUMENTS as SUBMISSION_DOCUMENTS
from rsi_lab.hub.records import WORKLOAD_KEYS as WORKLOAD_KEYS
from rsi_lab.hub.records import _build_workload as _build_workload
from rsi_lab.hub.records import _failed as _failed
from rsi_lab.hub.records import (
    _iter_json,
    _read_json,
    check_phase,
    is_claim_expired,
)
from rsi_lab.hub.records import _normalize_identity as _normalize_identity
from rsi_lab.hub.records import _opportunity_key as _opportunity_key
from rsi_lab.hub.records import _parse_ts as _parse_ts
from rsi_lab.hub.records import _preferred_opportunities as _preferred_opportunities
from rsi_lab.hub.records import _validate_quick_screening as _validate_quick_screening
from rsi_lab.hub.records import _write_atomic as _write_atomic
from rsi_lab.hub.records import assert_workload_matches as assert_workload_matches
from rsi_lab.hub.records import canonical_bytes as canonical_bytes
from rsi_lab.hub.records import canonical_sha256 as canonical_sha256
from rsi_lab.hub.records import canonical_workload as canonical_workload
from rsi_lab.hub.records import classify_result as classify_result
from rsi_lab.hub.records import collect_evidence_digests as collect_evidence_digests
from rsi_lab.hub.records import confirmation as confirmation
from rsi_lab.hub.records import development_verdict as development_verdict
from rsi_lab.hub.records import quick_e2e_floor as quick_e2e_floor
from rsi_lab.hub.records import scenario as scenario
from rsi_lab.hub.records import validate_review_record as validate_review_record
from rsi_lab.hub.records import validate_serving_smoke as validate_serving_smoke
from rsi_lab.hub.records import validate_submission_change as validate_submission_change
from rsi_lab.hub.records import validate_verification_record as validate_verification_record
from rsi_lab.hub.records import verification_scope as verification_scope
from rsi_lab.hub.records import workload_sha256 as workload_sha256
from rsi_lab.hub.submissions import _counterexamples as _counterexamples
from rsi_lab.hub.submissions import _patch_scope as _patch_scope
from rsi_lab.hub.submissions import attach_attribution as attach_attribution
from rsi_lab.hub.submissions import attach_serving_smoke as attach_serving_smoke
from rsi_lab.hub.submissions import available_verification_path as available_verification_path
from rsi_lab.hub.submissions import compare_task as compare_task
from rsi_lab.hub.submissions import load_submission as load_submission
from rsi_lab.hub.submissions import publish_submission as publish_submission
from rsi_lab.hub.submissions import record_counterexample as record_counterexample
from rsi_lab.hub.submissions import record_verification as record_verification
from rsi_lab.hub.sync import is_standalone_state_repo as is_standalone_state_repo
from rsi_lab.hub.sync import require_clean_state_repo as require_clean_state_repo
from rsi_lab.hub.sync import state_registry_dir as state_registry_dir
from rsi_lab.hub.sync import sync_state as sync_state
from rsi_lab.hub.views import _verification_decision as _verification_decision
from rsi_lab.hub.views import confirmation_budget as confirmation_budget
from rsi_lab.hub.views import inactive_reason as inactive_reason
from rsi_lab.hub.views import latest_submissions as latest_submissions
from rsi_lab.paths import ROOT


def resolve_hub_root(cfg=None):
    """Resolve the collaboration hub directory (external state repo or default ./hub)."""
    env_dir = os.environ.get("RSI_HUB_DIR", "").strip()
    if env_dir:
        return Path(env_dir).expanduser().resolve()
    configured = (cfg or node.load_config()).get("hub_dir", "")
    if configured:
        return Path(configured).expanduser().resolve()
    return ROOT / "hub"


def git_root(hub_root=None):
    """Return the Git repository root enclosing hub_root (supports standalone state repo)."""
    base = Path(hub_root) if hub_root else HUB
    if (base / ".git").exists():
        return base
    return base.parent


HUB = resolve_hub_root()
catalog.register_state_registry(state_registry_dir)
TASK_MODES = ("solo", "competitive")
TASK_STATUSES = ("open", "active", "promoted", "closed")
CLAIM_STATUSES = ("active", "submitted", "released", "abandoned", "transferred")
NOTE_KINDS = ("bottleneck", "insight", "dead_end", "technique", "handoff", "decision")
OPP_STATUSES = ("open", "claimed", "dismissed", "completed")
REVIEW_VERDICTS = ("approve", "request_changes", "comment")
SUBDIRS = ("opportunities", "tasks", "claims", "submissions", "verifications", "reviews", "notes")


def ensure_layout(hub_root=None):
    base = Path(hub_root) if hub_root else HUB
    for sub in SUBDIRS:
        (base / sub).mkdir(parents=True, exist_ok=True)
    return base


def check_baseline(item):
    pin = catalog.read("baseline")
    if item["baseline_commit"] != pin["development"] or item["host_commit"] != pin["host"]:
        raise ValueError("任务或机会基线不一致，请选择对应版本的工作区")


def get_task(task_id, hub_root=None):
    base = Path(hub_root) if hub_root else HUB
    tid = node.sanitize_id(task_id, "task_id")
    path = base / "tasks" / f"{tid}.json"
    if not path.is_file():
        raise ValueError(f"未找到任务: {tid}")
    task = _read_json(path)
    check_phase(task["phase"], task["workload"]["phase"], "任务 Workload")
    return task


def list_tasks(hub_root=None, *, status=None, mode=None, phase=None):
    base = Path(hub_root) if hub_root else HUB
    items = [data for data, _ in _iter_json(base / "tasks")]
    if status:
        items = [t for t in items if t["status"] == status]
    if mode:
        items = [t for t in items if t["mode"] == mode]
    if phase:
        items = [t for t in items if t["phase"] in (phase, "both")]
    return items


def list_claims(task_id=None, hub_root=None, *, active_only=False, include_expired=False):
    base = Path(hub_root) if hub_root else HUB
    items = [data for data, _ in _iter_json(base / "claims")]
    if task_id:
        items = [c for c in items if c["task_id"] == task_id]
    if active_only:
        items = [
            c
            for c in items
            if c["status"] == "active" and (include_expired or not is_claim_expired(c))
        ]
    return items


def get_task_lock(task_id, hub_root=None):
    base = Path(hub_root) if hub_root else HUB
    path = base / "locks" / f"{node.sanitize_id(task_id, 'task_id')}.json"
    return _read_json(path) if path.is_file() else None


def active_verifications(base):
    return {v["submission_id"]: v for v, _ in _iter_json(base / "verification_claims")
            if not is_claim_expired(v)}


def list_submissions(task_id=None, hub_root=None):
    base = Path(hub_root) if hub_root else HUB
    root = base / "submissions"
    if not root.is_dir():
        return []
    out = []
    for sub in sorted(root.iterdir()):
        meta_path = sub / "submission.json"
        if sub.is_dir() and meta_path.is_file():
            meta = _read_json(meta_path)
            if task_id is None or meta["task_id"] == task_id:
                out.append(meta)
    return out


def list_verifications(submission_id=None, task_id=None, hub_root=None):
    base = Path(hub_root) if hub_root else HUB
    items = [data for data, _ in _iter_json(base / "verifications")]
    if submission_id:
        items = [v for v in items if v["submission_id"] == submission_id]
    if task_id:
        items = [v for v in items if v["task_id"] == task_id]
    return items


def get_opportunity(opportunity_id, hub_root=None):
    base = Path(hub_root) if hub_root else HUB
    oid = node.sanitize_id(opportunity_id, "opportunity_id")
    path = base / "opportunities" / f"{oid}.json"
    if not path.is_file():
        raise ValueError(f"未找到优化机会: {oid}")
    return _opportunity_record(_read_json(path))


def _opportunity_record(record: dict) -> dict:
    # Older snapshots kept only the last claimant, even after release.
    record.pop("claimed_by", None)
    return record


def list_opportunities(
    hub_root=None,
    *,
    status=None,
    phase=None,
    priority=None,
    target=None,
    op=None,
    query=None,
):
    base = Path(hub_root) if hub_root else HUB
    items = [_opportunity_record(data) for data, _ in _iter_json(base / "opportunities")]
    if status:
        items = [x for x in items if x["status"] == status]
    if phase:
        items = [x for x in items if x["phase"] in (phase, "both")]
    if priority:
        items = [x for x in items if x["priority"] == priority]
    if target:
        t = target.casefold()
        items = [x for x in items if t in x.get("target", "").casefold()]
    if op:
        needle = op.casefold()
        items = [x for x in items if any(needle in o.casefold() for o in x.get("ops", []))]
    if query:
        q = query.casefold()
        items = [x for x in items if q in json.dumps(x, ensure_ascii=False).casefold()]
    rank = {"high": 0, "medium": 1, "low": 2}
    items.sort(key=lambda x: (rank.get(x["priority"], 9), x["created_at"]))
    return items


def list_reviews(submission_id=None, task_id=None, hub_root=None):
    base = Path(hub_root) if hub_root else HUB
    items = [data for data, _ in _iter_json(base / "reviews")]
    if submission_id:
        items = [r for r in items if r["submission_id"] == submission_id]
    if task_id:
        items = [r for r in items if r["task_id"] == task_id]
    return items


def list_notes(hub_root=None, *, kind=None, phase=None, target=None, query=None):
    base = Path(hub_root) if hub_root else HUB
    items = [data for data, _ in _iter_json(base / "notes")]
    if kind:
        items = [n for n in items if n["kind"] == kind]
    if phase:
        items = [n for n in items if n["phase"] in (phase, "both")]
    if target:
        t = target.casefold()
        items = [n for n in items if t in n.get("target", "").casefold()]
    if query:
        q = query.casefold()
        items = [n for n in items if q in json.dumps(n, ensure_ascii=False).casefold()]
    return items


def refresh_existing_report(submission_id: str, base: Path) -> dict | None:
    """Refresh an existing report after a verification, attribution or review."""
    sid = node.sanitize_id(submission_id, "submission_id")
    folder = base / "submissions" / sid
    if not (folder / "report.json").is_file():
        return None
    sub, _ = load_submission(sid, base)
    return hub_reports.refresh(
        folder, sub, list_verifications(sid, hub_root=base), list_reviews(sid, hub_root=base)
    )


def _assessment(sub, records, task, base, runs_dir):
    try:
        # Pending candidates already influence the queue, even before a first verification.
        checked, _ = load_submission(sub["submission_id"], base)
        return evaluate_submission(checked, records, task, hub_root=base, runs_dir=runs_dir)
    except (ValueError, KeyError, TypeError, OSError, OverflowError):
        return {"stage": "inspect", "gains": [], "signals": [], "confirmed": [], "screening": None,
                "failures": ["invalid_evidence"], "instabilities": []}


class _HubSnapshot:
    """Load and index the records shared by one board or capability report."""

    def __init__(self, base, *, runs_dir=None):
        self.base = base
        self.runs_dir = runs_dir
        self.opportunities = list_opportunities(base)
        self.tasks = list_tasks(base)
        self.notes = list_notes(base)
        self.submissions = list_submissions(hub_root=base)
        self.verifications = list_verifications(hub_root=base)
        self.tasks_by_id = {t["task_id"]: t for t in self.tasks}
        self.verifications_by_sub = {}
        for record in self.verifications:
            self.verifications_by_sub.setdefault(record["submission_id"], []).append(record)

    def assess(self, sub):
        task = self.tasks_by_id.get(sub["task_id"], {})
        records = self.verifications_by_sub.get(sub["submission_id"], [])
        return _assessment(sub, records, task, self.base, self.runs_dir)


_REGION_ALERTS_PROVIDER = None


def register_region_alerts(provider) -> None:
    """Register the quick region-alert reader without introducing a hub -> tools dependency."""
    global _REGION_ALERTS_PROVIDER
    _REGION_ALERTS_PROVIDER = provider


def _region_alerts(runs_dir, subs):
    if _REGION_ALERTS_PROVIDER is not None:
        return _REGION_ALERTS_PROVIDER(runs_dir, subs)
    runs = Path(runs_dir or node.load_config()["runs_dir"])
    if subs and (runs / ".regions").is_dir():
        raise ValueError("区域预筛记录存在，请通过 Lab 入口查询或先注册区域告警读取函数")
    return {}
