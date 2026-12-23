"""Select workspaces and materialize local or shared baselines."""

import hashlib
import os
import re
import shutil
import subprocess
import tempfile
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from types import ModuleType

import catalog
import hub
import node
import profile_reuse
from evidence import check_measurement_arms


def _combination(lab, ids, hub_root, *, local_only=False):
    if not ids or len(set(ids)) != len(ids):
        raise ValueError("需要至少一个提交，且不得重复")
    pin = catalog.read("baseline")
    local = catalog.promotions()
    parts, patches, used = [], [], set()
    workload = None
    for sid in ids:
        item = local.get(sid, {})
        allow_self = local_only and len(ids) == 1
        sub, task, passed, path = hub.promotion_evidence(sid, hub_root, allow_self=allow_self, runs_dir=lab.RUNS)
        independent = [v for v in passed if v["independent"]]
        passed = independent or [v for v in passed if v["verifier"]["node_id"] == lab.NODE_CFG["node_id"]]
        flag = sub["flag"]
        if (task.get("promoted_submission") != sid or not item.get("patch_only")
                or item.get("submission_id") != sid or item.get("workload_sha256") != sub["workload_sha256"]
                or item.get("patch_sha256") != sub["patch_sha256"] or item["flags"] != [flag]
                or sub["base_commit"] != pin["development"] or sub["host_commit"] != pin["host"]
                or not any(v["verify_id"] in item["verifications"] for v in passed)):
            raise ValueError(f"{sid} 未晋升或基线、复验证据不匹配")
        workload = _combined_workload(workload, sub, passed)
        upstream = next((x for x in catalog.read("upstream") if flag in x["flags"]), None)
        owner = upstream or item
        if owner["id"] in used or owner["id"] in pin["enabled"]:
            raise ValueError(f"重复或已启用开关 {flag}")
        used.add(owner["id"])
        parts.append({"id": sid, "flag": flag, "owner": owner["id"], "patch_sha256": sub["patch_sha256"]})
        patches.append(path)
    return parts, patches, workload


def _combined_workload(workload, sub, passed):
    if workload is not None and hub.scenario(workload) != hub.scenario(sub["workload"]):
        raise ValueError("组合必须使用相同 Workload 场景")
    workload = workload or hub.confirmation(sub["workload"])
    for key in ("blocks", "rounds", "noise_floor"):
        workload[key] = max(
            workload[key], sub["workload"][key], *(v["workload"][key] for v in passed)
        )
    return workload


def _apply_combination(lab, engine, parts, patches):
    for part, path in zip(parts, patches):
        data = path.read_bytes()
        if hashlib.sha256(data).hexdigest() != part["patch_sha256"]:
            raise ValueError("组合补丁已变化")
        if data:
            subprocess.run(["git", "-C", engine, "apply", "--index", "-"], input=data, check=True)
    config = (engine / "vllm_ascend/ascend_config.py").read_text()
    for part in parts:
        flag = part["flag"]
        if flag.startswith("qwen35_") and not re.search(
            rf"^\s*{re.escape(flag)}:\s*bool\s*=\s*False\b", config, re.MULTILINE
        ):
            raise ValueError(f"缺少默认关闭的开关 {flag}")
    return lab.git(engine, "diff", "--binary", "HEAD")


def _single_proof(lab, run, plan, part, hub_root):
    sid = part["id"]
    _, _, passing, _ = hub.promotion_evidence(sid, hub_root, runs_dir=lab.RUNS)
    registered = catalog.promotions()[sid]["verifications"]
    return _original(lab, run, plan, part, passing, registered)


def _original(lab, run, plan, part, passing, registered):
    matches = [v for v in passing if v["verify_id"] == v["run_id"] == run.name and v["independent"]]
    if len(matches) != 1 or run.name not in registered or run.is_symlink():
        raise ValueError("只允许复用已晋升的独立复验原件")
    rec, = matches
    saved, manifest = bound_verification(lab, run, plan, part, rec)
    current = current_execution(lab, plan)
    if not profile_reuse.same_execution(plan, current):
        raise ValueError("复验环境、设备或模型已变化")
    check_measurement_arms(run, plan, lab.read(run / "arms.json"), manifest)
    return saved


def bound_verification(lab: ModuleType, run: Path, plan: dict, part: dict, rec: dict) -> tuple[dict, dict]:
    """Check an independent ticket's archived bindings only. No current execution check."""
    if (run.is_symlink() or (run / "manifest.json").is_symlink()
            or rec["verify_id"] != run.name or rec["run_id"] != run.name
            or rec["independent"] is not True):
        raise ValueError("需要原始独立复验票")
    manifest = lab.read(run / "manifest.json")
    path = run / "attribution.json"
    expected = dict(
        flag=part["flag"], environment_sha256=hub.canonical_sha256(plan["environment"]),
        attribution_sha256=lab.digest(path), manifest_sha256=lab.digest(run / "manifest.json"),
        evidence_digests=hub.collect_evidence_digests(run, manifest), workload_sha256=hub.workload_sha256(plan),
        verifier=plan["node"], devices=plan["devices"], patch_sha256=part["patch_sha256"],
    )
    if (path.is_symlink() or any(rec[k] != v for k, v in expected.items())
            or part["patch_sha256"] != manifest["candidate.patch"]
            or lab.read(run / "change.json")["numerical_passed"] is not True):
        raise ValueError("复验或归因与晋升记录不一致")
    return lab.read(path)["evidence"], manifest


def current_execution(lab: ModuleType, plan: dict) -> dict:
    """Snapshot current read-only execution settings, raising on unresolved dependencies."""
    return dict(
        plan,
        environment=lab.snapshot(plan),
        engine=lab.engine_config(),
        profile_runtime=profile_reuse.runtime_settings(lab.NODE_CFG),
        node=node.identity(lab.NODE_CFG),
    )


def _single_reuse(lab, part, wl, devices, hub_root):
    registered = catalog.promotions()[part["id"]]["verifications"]
    for v in reversed(hub.list_verifications(part["id"], hub_root=hub_root)):
        if (not v["independent"] or v["verify_id"] not in registered or v["devices"] != devices
                or v["workload_sha256"] != hub.workload_sha256(wl)
                or v["verifier"]["node_id"] != lab.NODE_CFG["node_id"]):
            continue
        run = lab.RUNS / node.sanitize_id(v["run_id"], "run")
        if not (run / "attribution.json").is_file():
            continue
        try:
            _baseline_inputs(lab, run, [], hub_root, local_only=True)
        except (OSError, KeyError, ValueError, TypeError, subprocess.CalledProcessError) as exc:
            raise ValueError(f"不能复用 {run.name}，请检查原件或显式 --remeasure 重测：{exc}") from exc
        return {"reuse_run": run.name, "engine_starts": 0, "manifest_sha256": v["manifest_sha256"],
                "next": "advance-baseline", "acceptance_passed": None}
    return None


def combine(
    lab: ModuleType,
    ids: list[str],
    run_name: str,
    devices: str | None = None,
    *,
    hub_root: Path | None = None,
    remeasure: bool = False,
) -> dict:
    """Reuse one valid original or run a new combination. Never use for a read-only preview."""
    parts, patches, wl = lab._combination(ids, hub_root, local_only=True)
    run = lab.RUNS / node.sanitize_id(run_name, "run")
    devices = devices or os.environ.get("ASCEND_RT_VISIBLE_DEVICES", "0,1")
    if len(parts) == 1 and not remeasure:
        reuse = _single_reuse(lab, parts[0], wl, devices, hub_root)
        if reuse:
            return reuse
    lab._create_run(run)
    flags = [p["flag"] for p in parts]
    plan = dict(
        wl,
        mode="live",
        combination=parts,
        engine=lab.engine_config(),
        node=node.identity(lab.NODE_CFG),
        devices=devices,
        profile_rounds=1 if wl["phase"] == "decode" else 5,
        baseline=catalog.switches(),
        order=lab.schedule(wl["blocks"]),
    )
    with tempfile.TemporaryDirectory() as root:
        engine = node.prepare_workspace("combo", catalog.read("baseline"),
                                        cfg=dict(lab.NODE_CFG, workspaces_dir=root), seed_repo=lab.ENGINE)
        lab.save(run / "inventory.json", catalog.audit(engine, lab.HOST))
        plan["profile_runtime"] = profile_reuse.runtime_settings(lab.NODE_CFG)
        plan["environment"] = lab.snapshot(plan, engine=engine, host=lab.HOST)
        lab.save(run / "plan.json", plan)
        patch = lab._apply_combination(engine, parts, patches)
        (run / "candidate.patch").write_bytes(patch)
        lab.save(run / "diagnosis.json", {"submissions": ids})
        lab.save(run / "change.json", {"flags": flags})
        lab.save(run / "review.json", {"combination": parts})
        lab.save(
            run / "arms.json",
            {"reference": plan["baseline"], "B0": catalog.switches(flags), "B1": catalog.switches(flags, True)},
        )
        return lab._measure_candidate(run, plan, engine, patch)


def _baseline_inputs(lab, run, evidence, hub_root, *, local_only):
    result = lab.validate_result(run)
    plan = lab.read(run / "plan.json")
    sid = plan.get("verification_of")
    ids = [sid] if sid else [p["id"] for p in plan.get("combination", [])]
    parts, _, wl = lab._combination(ids, hub_root, local_only=local_only)
    flags = [p["flag"] for p in parts]
    arms = _checked_arms(lab, run, result, plan, wl, flags)
    saved = None
    if sid:
        saved = _single_proof(lab, run, plan, parts[0], hub_root)
        if not evidence:
            evidence = [run / "attribution.json"]
    elif plan["combination"] != parts or plan["environment"]["registry"] != catalog.fingerprint():
        raise ValueError("组合未通过验证或基线已变化")
    records = _baseline_attributions(lab, run, result, flags, evidence, saved)
    return parts, arms, records


def _checked_arms(lab, run, result, plan, wl, flags):
    arms = lab.read(run / "arms.json")
    if (hub.workload_sha256(plan) != hub.workload_sha256(wl)
            or plan["baseline"] != catalog.switches()
            or plan["order"] != lab.schedule(plan["blocks"], plan.get("protocol", "legacy"))
            or arms != {
                "reference": catalog.switches(),
                "B0": catalog.switches(flags),
                "B1": catalog.switches(flags, True),
            }
            or not lab.confirmation_signal(result, plan["blocks"])):
        raise ValueError("组合未通过验证或基线已变化")
    return arms


def checked_originals(lab: ModuleType, run: Path, ids: list[str], files: list[Path]) -> dict:
    """Read and verify an existing run only. Never start combine or grant promotion.

    One pending independent submission can be audited before isolated registration.
    Actual materialization still requires the full promotion and advancement checks.
    """
    plan = lab.read(run / "plan.json")
    sid = plan.get("verification_of")
    if run.is_symlink() or (run / "manifest.json").is_symlink():
        raise ValueError("原件不接受符号链接")
    if sid and ids != [sid]:
        raise ValueError("复验原件提交不匹配")
    if not sid or sid in catalog.promotions():
        parts, _, records = _baseline_inputs(lab, run, files, hub.HUB, local_only=False)
        if [p["id"] for p in parts] != ids:
            raise ValueError("组合原件与审批候选不一致")
        return records
    sub, task, passing, _ = hub.promotion_evidence(sid, hub.HUB, runs_dir=lab.RUNS)
    if task.get("promoted_submission") or files:
        raise ValueError("晋升登记不完整或未使用原始归因")
    hub.check_baseline(task)
    result = lab.validate_result(run)
    flags = [sub["flag"]]
    _checked_arms(lab, run, result, plan, _combined_workload(None, sub, passing), flags)
    saved = _original(lab, run, plan, sub, passing, [v["verify_id"] for v in passing])
    return _baseline_attributions(lab, run, result, flags, [run / "attribution.json"], saved)


def _baseline_attributions(lab, run, result, flags, evidence, saved):
    records = {}
    for file in evidence:
        record = lab.read(file)
        if saved is not None:
            if file == run / "attribution.json":
                record = record["evidence"]
            if record != saved or len(evidence) != 1:
                raise ValueError("需要独立复验原始归因")
        flag = record["flag"]
        if flag not in flags or lab._attribution_verdict(run, file, result, record, flag) != "verified_faster":
            raise ValueError(f"组合归因未通过 {flag}")
        records[flag] = record
    if set(records) != set(flags):
        raise ValueError("需要每个开关的组合双卡归因")
    return records


def advance_baseline(lab, run, workspace, evidence, *, confirm=False, share=None, hub_root=None):
    if not confirm:
        raise ValueError("需人工确认 --confirm")
    parts, arms, records = _baseline_inputs(lab, run, evidence, hub_root, local_only=share is None)
    plan = lab.read(run / "plan.json")
    recipe = {
        "version": share,
        "parent": catalog.read("baseline").get("version"),
        "base_commit": plan["environment"]["commit"],
        "host": plan["environment"]["host_commit"],
        "parts": parts,
        "run": run.name,
        "manifest": lab.digest(run / "manifest.json"),
        "patch_sha256": lab.digest(run / "candidate.patch"),
        "switches_sha256": hub.canonical_sha256(arms["B1"]),
        "attribution_sha256": hub.canonical_sha256(records),
    }
    return lab._materialize(workspace, [recipe], hub_root, publish=share, evidence=records)


def _version_path(version, hub_root):
    return Path(hub_root or hub.HUB) / "baselines" / (node.sanitize_id(version, "version") + ".json")


def _read_version(lab, version, hub_root=None):
    data = lab.read(lab._version_path(version, hub_root))
    checksum = data.pop("sha256")
    if data["version"] != version or checksum != hub.canonical_sha256(data):
        raise ValueError("共享基线清单校验失败")
    return data


def checkout_baseline(lab, version, workspace, hub_root=None):
    chain, seen = [], set()
    while version is not None:
        if version in seen:
            raise ValueError("基线版本循环引用")
        seen.add(version)
        entry = lab._read_version(version, hub_root)
        chain.append(entry)
        version = entry["parent"]
    return lab._materialize(workspace, list(reversed(chain)), hub_root)


def _install_layer(lab, engine, entry, overlay, hub_root):
    pin = catalog.read("baseline")
    if (entry["parent"] != pin.get("version") or entry["base_commit"] != pin["development"]
            or entry["host"] != pin["host"]):
        raise ValueError("共享基线父版本或宿主不匹配")
    parts, patches, _ = lab._combination(
        [p["id"] for p in entry["parts"]], hub_root, local_only=entry["version"] is None
    )
    if parts != entry["parts"]:
        raise ValueError("组合提交与共享基线不一致")
    patch = lab._apply_combination(engine, parts, patches)
    if hashlib.sha256(patch).hexdigest() != entry["patch_sha256"]:
        raise ValueError("重建的组合与实测补丁不同")
    # Stable author, timestamp, parent, tree and message give every node the same commit ID.
    env = dict(os.environ)
    for role in ("AUTHOR", "COMMITTER"):
        env.update({f"GIT_{role}_NAME": "RSI Lab", f"GIT_{role}_EMAIL": "lab@localhost",
                    f"GIT_{role}_DATE": "2000-01-01T00:00:00Z"})
    tree = lab.git(engine, "write-tree").decode().strip()
    commit = subprocess.check_output(
        ["git", "-C", engine, "commit-tree", tree, "-p", pin["development"],
         "-m", f"RSI baseline {entry['version']} {entry['manifest']}"], env=env, text=True).strip()
    if entry.get("development", commit) != commit or entry.get("tree", tree) != tree:
        raise ValueError("重建的基线源码与共享版本不一致")
    lab.git(engine, "update-ref", "HEAD", commit, pin["development"])
    entry.update(development=commit, tree=tree)
    pin.update(development=commit, version=entry["version"])
    overlay.mkdir()
    local, upstream = catalog.read("local"), catalog.read("upstream")
    for part in parts:
        pin["enabled"].append(part["owner"])
        if not any(x["id"] == part["owner"] for x in upstream):
            next(x for x in local if x["id"] == part["owner"])["patch_only"] = False
        else:
            local = [x for x in local if part["flag"] not in x["flags"]]
            keys = next(x for x in upstream if x["id"] == part["owner"])["flags"]
            keys.insert(0, keys.pop(keys.index(part["flag"])))
    for name, data in (("baseline", pin), ("local", local), ("upstream", upstream),
                       ("rejected", catalog.read("rejected"))):
        lab.save(overlay / f"{name}.json", data)
    catalog.REGISTRY = overlay
    catalog.audit(engine, lab.HOST)
    if hub.canonical_sha256(catalog.switches()) != entry["switches_sha256"]:
        raise ValueError("新基线开关与实测组合不一致")
    return pin


def _materialize(lab, workspace, chain, hub_root, *, publish=None, evidence=None):
    original = catalog.REGISTRY
    pin = catalog.read("baseline")
    if publish is not None:
        path = lab._version_path(publish, hub_root)
        if path.exists():
            raise ValueError(f"共享版本已存在 {publish}")
        if original.parent.name == ".git" and not pin.get("version"):
            raise ValueError("本机私有基线不能作为共享父版本")
    dest = node.workspace_engine(workspace, lab.NODE_CFG).parent
    dest.mkdir(parents=True, exist_ok=False)
    try:
        with node.new_checkout(dest, pin, cfg=lab.NODE_CFG, seed_repo=lab.ENGINE) as checkout:
            engine = checkout.engine
            for index, entry in enumerate(chain):
                name = "registry" if index == len(chain) - 1 else f"registry-{index}"
                pin = lab._install_layer(engine, entry, engine / ".git" / name, hub_root)
            source = {"source": chain[-1], "evidence": evidence}
            if approval := lab.NODE_CFG.get("baseline_approval"):
                source["local_approval_sha256"] = approval
            lab.save(dest / "baseline-source.json", source)
            if publish:
                path.parent.mkdir(parents=True, exist_ok=True)
                lab.save(path, dict(chain[-1], sha256=hub.canonical_sha256(chain[-1])))
            checkout.keep = True
            return {
                "workspace": workspace,
                "version": pin["version"],
                "development": pin["development"],
                "enabled": pin["enabled"],
            }
    finally:
        catalog.REGISTRY = original


def check_private_directory(path: Path) -> None:
    """Reject links that could redirect reads or writes outside a private tree."""
    if path.resolve() != path.absolute() or any(p.is_symlink() for p in path.rglob("*")):
        raise ValueError("私有目录不接受符号链接")


@contextmanager
def local_parent(lab: ModuleType, workspace: str) -> Iterator[None]:
    """Scope all task and submission state to a verified private parent, for one CLI invocation."""
    previous = lab.ENGINE, lab.NODE_CFG, catalog.REGISTRY, hub.HUB
    try:
        engine = node.workspace_engine(workspace, lab.NODE_CFG)
        overlay = engine / ".git/registry"
        check_private_directory(overlay)
        if not (overlay / "baseline.json").is_file() or not (engine.parent / "baseline-source.json").is_file():
            raise ValueError("local 需要 advance-baseline 创建的本机父工作区")
        pin = lab.read(overlay / "baseline.json")
        source = lab.read(engine.parent / "baseline-source.json")["source"]
        if (pin.get("version") is not None or source["version"] is not None
                or pin["development"] != source["development"] or pin["host"] != source["host"]
                or lab.git(engine, "rev-parse", "HEAD").decode().strip() != pin["development"]
                or lab.git(lab.HOST, "rev-parse", "HEAD").decode().strip() != pin["host"]):
            raise ValueError("本机父工作区与来源提交或宿主不一致")
        lab.ENGINE = engine
        catalog.REGISTRY = overlay
        if hub.canonical_sha256(catalog.switches()) != source["switches_sha256"]:
            raise ValueError("本机父工作区的开关与实测不一致")
        lab.NODE_CFG = dict(lab.NODE_CFG, local_parent=workspace)
        hub.HUB = lab.RUNS.resolve() / ".local-hubs" / workspace / pin["development"]
        check_private_directory(hub.HUB)
        yield
    finally:
        lab.ENGINE, lab.NODE_CFG, catalog.REGISTRY, hub.HUB = previous


def _select_workspace(lab, workspace, *, preview_stack=None):
    if lab.NODE_CFG.get("local_parent") and workspace != lab.NODE_CFG["local_parent"]:
        raise ValueError("不能切换到其他父工作区")
    lab.ENGINE = node.workspace_engine(workspace, lab.NODE_CFG)
    overlay = lab.ENGINE / ".git/registry"
    if not overlay.is_dir():
        return
    pin = lab.read(overlay / "baseline.json")
    if pin.get("version"):
        recipe = lab._read_version(pin["version"])
        if recipe["development"] != pin["development"]:
            raise ValueError("工作区版本与共享清单不匹配")
        # Include newer promotions made on this version without changing enabled switches.
        local = lab.read(overlay / "local.json")
        merged = {item["id"]: item for item in local}
        for item in catalog.read("local"):
            if item.get("base_commit") == pin["development"] and item.get("patch_only"):
                merged[item["id"]] = item
        if list(merged.values()) != local:
            if preview_stack is not None:
                # Evaluate the same registry that execution would materialize,
                # without refreshing the caller's saved workspace during preview.
                temp = Path(preview_stack.enter_context(tempfile.TemporaryDirectory()))
                for path in overlay.glob("*.json"):
                    shutil.copyfile(path, temp / path.name)
                overlay = temp
            hub._write_atomic(overlay / "local.json", list(merged.values()))
    catalog.REGISTRY = overlay
    if pin.get("version") and hub.canonical_sha256(catalog.switches()) != recipe["switches_sha256"]:
        raise ValueError("工作区开关与共享基线不一致")
