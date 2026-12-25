"""Git-synced collaboration hub for multi-server, multi-agent R&D (Modes A/B/C)."""

import hashlib as hashlib
import json
import math as math
import os
import statistics as statistics
import subprocess as subprocess
import sys
import uuid as uuid
from contextlib import contextmanager as contextmanager
from pathlib import Path
from types import MethodType as _MethodType

from rsi_lab.core import catalog, node
# Keep the existing hub imports available to callers as implementations move out.
from rsi_lab.core.evidence import (
    MIN_CONFIRM_BLOCKS as MIN_CONFIRM_BLOCKS,
    SCREEN_BLOCKS as SCREEN_BLOCKS,
    assess_attribution as assess_attribution,
    confirmation_signal as confirmation_signal,
    digest as digest,
    positive as positive,
    save as save,
    schedule as schedule,
    validate_files as validate_files,
)
from rsi_lab.hub import capabilities as hub_capabilities
from rsi_lab.hub import claims as _claims
from rsi_lab.hub import opportunities as _opportunities
from rsi_lab.hub import promotion as _promotion
from rsi_lab.hub import reports as hub_reports
from rsi_lab.hub import submissions as _submissions
from rsi_lab.hub import views as hub_views  # noqa: F401  # facade attribute for hub.opportunities
from rsi_lab.hub.capabilities import (
    _local_attribution as _local_attribution,
    _local_result as _local_result,
)
from rsi_lab.hub.records import (
    CANDIDATE_FILES as CANDIDATE_FILES,
    OPP_PRIORITIES as OPP_PRIORITIES,
    SUBMISSION_DOCUMENTS as SUBMISSION_DOCUMENTS,
    TIMED_SUBMISSION_VERSION as TIMED_SUBMISSION_VERSION,
    TIMED_VERIFICATION_VERSION as TIMED_VERIFICATION_VERSION,
    WORKLOAD_KEYS as WORKLOAD_KEYS,
    _build_workload as _build_workload,
    _failed as _failed,
    _inline_sha256 as _inline_sha256,
    _iter_json,
    _normalize_identity as _normalize_identity,
    _opportunity_key as _opportunity_key,
    _parse_ts as _parse_ts,
    _preferred_opportunities as _preferred_opportunities,
    _read_json,
    _validate_quick_screening as _validate_quick_screening,
    _validate_submission_documents as _validate_submission_documents,
    _write_atomic as _write_atomic,
    assert_workload_matches as assert_workload_matches,
    attribution_binding_sha256 as attribution_binding_sha256,
    canonical_bytes as canonical_bytes,
    canonical_sha256 as canonical_sha256,
    canonical_workload as canonical_workload,
    check_phase,
    collect_evidence_digests as collect_evidence_digests,
    confirmation as confirmation,
    development_verdict as development_verdict,
    is_claim_expired,
    quick_e2e_floor as quick_e2e_floor,
    review_binding_sha256 as review_binding_sha256,
    scenario as scenario,
    submission_binding_sha256 as submission_binding_sha256,
    validate_review_record as validate_review_record,
    validate_submission_change as validate_submission_change,
    validate_verification_record as validate_verification_record,
    verification_binding_sha256 as verification_binding_sha256,
    workload_sha256 as workload_sha256,
)
from rsi_lab.hub.tx import commit_json_writes as commit_json_writes
from rsi_lab.hub.views import (
    _verification_decision as _verification_decision,
    confirmation_budget as confirmation_budget,
    inactive_reason as inactive_reason,
    latest_submissions as latest_submissions,
)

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
TASK_MODES = ("solo", "competitive")
TASK_STATUSES = ("open", "active", "promoted", "closed")
CLAIM_STATUSES = ("active", "submitted", "released", "abandoned", "transferred")
NOTE_KINDS = ("bottleneck", "insight", "dead_end", "technique", "handoff", "decision")
OPP_STATUSES = ("open", "claimed", "dismissed", "completed")
REVIEW_VERDICTS = ("approve", "request_changes", "comment")
SUBDIRS = ("opportunities", "tasks", "claims", "locks", "submissions", "verifications", "reviews", "notes")
DEFAULT_LEASE_HOURS = _claims.DEFAULT_LEASE_HOURS
dt = _claims.dt

# Bind the live facade so local_parent and patched readers/writers apply on every call.
_hub = sys.modules[__name__]
create_task = _MethodType(_claims.create_task, _hub)
detect_claim_conflicts = _MethodType(_claims.detect_claim_conflicts, _hub)
ensure_no_claim_conflict = _MethodType(_claims.ensure_no_claim_conflict, _hub)
check_task_owner = _MethodType(_claims.check_task_owner, _hub)
_git_atomic_commit_push = _claims._git_atomic_commit_push
verification_lease = _MethodType(_claims.verification_lease, _hub)
_new_claim_id = _MethodType(_claims._new_claim_id, _hub)
claim_task = _MethodType(_claims.claim_task, _hub)
atomic_claim_git = _MethodType(_claims.atomic_claim_git, _hub)
transfer_claim = _MethodType(_claims.transfer_claim, _hub)
atomic_transfer_git = _MethodType(_claims.atomic_transfer_git, _hub)
renew_claim = _MethodType(_claims.renew_claim, _hub)
update_claim = _MethodType(_claims.update_claim, _hub)

publish_submission = _MethodType(_submissions.publish_submission, _hub)
load_submission = _MethodType(_submissions.load_submission, _hub)
available_verification_path = _MethodType(_submissions.available_verification_path, _hub)
record_verification = _MethodType(_submissions.record_verification, _hub)
attach_attribution = _MethodType(_submissions.attach_attribution, _hub)
compare_task = _MethodType(_submissions.compare_task, _hub)
_patch_scope = _submissions._patch_scope
record_counterexample = _MethodType(_submissions.record_counterexample, _hub)
_counterexamples = _MethodType(_submissions._counterexamples, _hub)

_measured = _MethodType(_promotion._measured, _hub)
_repeated_noise = _promotion._repeated_noise
evaluate_submission = _MethodType(_promotion.evaluate_submission, _hub)
promotion_evidence = _MethodType(_promotion.promotion_evidence, _hub)
_register_phase = _MethodType(_promotion._register_phase, _hub)
promote_submission = _MethodType(_promotion.promote_submission, _hub)
_screening = _promotion._screening
verification_status = _MethodType(_promotion.verification_status, _hub)

_extract_run_evidence = _MethodType(_opportunities._extract_run_evidence, _hub)
_check_duplicate = _MethodType(_opportunities._check_duplicate, _hub)
create_opportunity = _MethodType(_opportunities.create_opportunity, _hub)
publish_opportunities_batch = _MethodType(_opportunities.publish_opportunities_batch, _hub)
claim_opportunity = _MethodType(_opportunities.claim_opportunity, _hub)
atomic_claim_opportunity_git = _MethodType(_opportunities.atomic_claim_opportunity_git, _hub)
dismiss_opportunity = _MethodType(_opportunities.dismiss_opportunity, _hub)
add_review = _MethodType(_opportunities.add_review, _hub)
add_note = _MethodType(_opportunities.add_note, _hub)
board = _MethodType(_opportunities.board, _hub)
explore = _MethodType(_opportunities.explore, _hub)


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
    return _read_json(path)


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
    items = [data for data, _ in _iter_json(base / "opportunities")]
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


def _assessment(sub, records, task, base):
    try:
        # Pending candidates already influence the queue, even before a first verification.
        checked, _ = load_submission(sub["submission_id"], base)
        return evaluate_submission(checked, records, task, hub_root=base)
    except (ValueError, KeyError, TypeError, OSError, OverflowError):
        return {"stage": "inspect", "gains": [], "signals": [], "confirmed": [], "screening": None,
                "failures": ["invalid_evidence"]}


class _HubSnapshot:
    """Load and index the records shared by one board or capability report."""

    def __init__(self, base):
        self.base = base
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
        return _assessment(sub, records, task, self.base)


def agent_capability_profiles(hub_root=None, *, model=None, agent=None, runs_dir=None):
    """Group local experiments and shared contributions by their recorded identities."""
    base = Path(hub_root) if hub_root else HUB
    return hub_capabilities.build_profiles(
        _HubSnapshot(base), list_reviews(hub_root=base), model=model, agent=agent, runs_dir=runs_dir
    )


register_coding_receipts = hub_capabilities.register_coding_receipts
_REGION_ALERTS_PROVIDER = None


def register_region_alerts(provider) -> None:
    """Register the quick region-alert reader without introducing a hub -> tools dependency."""
    global _REGION_ALERTS_PROVIDER
    _REGION_ALERTS_PROVIDER = provider


def _region_alerts(runs_dir, subs):
    if not (Path(runs_dir) / ".regions").is_dir() or _REGION_ALERTS_PROVIDER is None:
        return {}
    return _REGION_ALERTS_PROVIDER(runs_dir, subs)
