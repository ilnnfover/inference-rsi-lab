"""Select workspaces and materialize local or shared baselines."""

import hashlib
import os
import shutil
import subprocess
import sys
import tempfile
from contextlib import ExitStack, contextmanager
from pathlib import Path

from rsi_lab import hub
from rsi_lab.core import catalog, node, profile_reuse, service_review
from rsi_lab.core.evidence import check_measurement_arms


def _lab():
    return sys.modules['lab']


def _combination(ids, hub_root, *, local_only=False):
    lab = _lab()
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
        if workload is not None and hub.scenario(workload) != hub.scenario(sub["workload"]):
            raise ValueError("组合必须使用相同 Workload 场景")
        # Freeze a single conservative protocol for this new experiment.
        workload = workload or hub.confirmation(sub["workload"])
        for key in ("blocks", "rounds", "noise_floor"):
            workload[key] = max(workload[key], sub["workload"][key], *(v["workload"][key] for v in passed))
        upstream = next((x for x in catalog.read("upstream") if flag in x["flags"]), None)
        owner = upstream or item
        if owner["id"] in used or owner["id"] in pin["enabled"]:
            raise ValueError(f"重复或已启用开关 {flag}")
        used.add(owner["id"])
        parts.append({"id": sid, "flag": flag, "owner": owner["id"], "patch_sha256": sub["patch_sha256"]})
        patches.append(path)
    return parts, patches, workload


def _apply_combination(engine, parts, patches):
    lab = _lab()
    patched_flags = []
    for part, path in zip(parts, patches, strict=True):
        data = path.read_bytes()
        if hashlib.sha256(data).hexdigest() != part["patch_sha256"]:
            raise ValueError("组合补丁已变化")
        if data:
            subprocess.run(["git", "-C", engine, "apply", "--index", "-"], input=data, check=True)
            patched_flags.append(part["flag"])
    for flag in patched_flags:
        catalog.require_default_off_env_switch(engine, flag, f"缺少默认关闭的开关 {flag}")
    return lab.git(engine, "diff", "--binary", "HEAD")


def _single_proof(lab, run, plan, part, hub_root, devices, trial_pair, local_only):
    sid = part["id"]
    _, _, passing, _ = hub.promotion_evidence(sid, hub_root, runs_dir=lab.RUNS)
    registered = catalog.promotions()[sid]["verifications"]
    matches = [v for v in passing if v["verify_id"] == v["run_id"] == run.name and v["independent"]]
    if len(matches) != 1 or run.name not in registered or run.is_symlink():
        raise ValueError("只允许复用已晋升的独立复验原件")
    rec, = matches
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
    current = dict(plan, devices=devices or os.environ.get("ASCEND_RT_VISIBLE_DEVICES", "0,1"),
                   environment=lab.snapshot(plan), engine=lab.engine_config(),
                   profile_runtime=profile_reuse.runtime_settings(lab.NODE_CFG), node=node.identity(lab.NODE_CFG))
    saved = lab.read(path)["evidence"]
    if "local_capture_sha256" in saved:
        if not local_only or trial_pair is not None:
            raise ValueError("换卡归因仅支持本机独立试用")
        trial_pair = profile_reuse.local_l4_pair(
            run, plan, rec, lab.read(run / "arms.json"), saved["local_capture_sha256"], current
        )
    if not profile_reuse.same_execution(plan, current, trial_pair=trial_pair):
        raise ValueError("复验环境、设备或模型已变化")
    check_measurement_arms(run, plan, lab.read(run / "arms.json"), manifest)
    return saved


def _single_reuse(lab, part, wl, devices, hub_root):
    registered = catalog.promotions()[part["id"]]["verifications"]
    failure = None
    for v in reversed(hub.list_verifications(part["id"], hub_root)):
        if (not v["independent"] or v["verify_id"] not in registered
                or v["workload_sha256"] != hub.workload_sha256(wl)):
            continue
        run = lab.RUNS / node.sanitize_id(v["run_id"], "run")
        if not (run / "attribution.json").is_file():
            continue
        try:
            _baseline_inputs(lab, run, [], hub_root, local_only=True, devices=devices)
        except (OSError, KeyError, ValueError, TypeError, subprocess.CalledProcessError) as exc:
            if failure is None:
                failure = (run.name, exc)
            continue
        return {"reuse_run": run.name, "engine_starts": 0, "manifest_sha256": v["manifest_sha256"],
                "next": "advance-baseline", "acceptance_passed": None}
    if failure is not None:
        name, exc = failure
        raise ValueError(f"不能复用 {name}，请检查原件或显式 --remeasure 重测：{exc}") from exc
    return None


def combine(ids, run_name, devices=None, *, hub_root=None, remeasure=False):
    lab = _lab()
    parts, patches, wl = lab._combination(ids, hub_root, local_only=True)
    run = lab.RUNS / node.sanitize_id(run_name, "run")
    devices = devices or os.environ.get("ASCEND_RT_VISIBLE_DEVICES", "0,1")
    if len(parts) == 1 and not remeasure:
        reuse = _single_reuse(lab, parts[0], wl, devices, hub_root)
        if reuse:
            return reuse
    lab._create_run(run)
    flags = [p["flag"] for p in parts]
    plan = dict(wl, mode="live", combination=parts, engine=lab.engine_config(), node=node.identity(lab.NODE_CFG),
                devices=devices,
                baseline=catalog.switches(), order=lab.schedule(wl["blocks"]))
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


def _baseline_inputs(lab, run, evidence, hub_root, *, local_only, devices=None, trial_pair=None):
    result = lab.validate_result(run)
    plan = lab.read(run / "plan.json")
    sid = plan.get("verification_of")
    ids = [sid] if sid else [p["id"] for p in plan.get("combination", [])]
    parts, _, wl = lab._combination(ids, hub_root, local_only=local_only)
    flags = [p["flag"] for p in parts]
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
    saved = None
    if sid:
        saved = _single_proof(lab, run, plan, parts[0], hub_root, devices, trial_pair, local_only)
        if not evidence:
            evidence = [run / "attribution.json"]
    elif plan["combination"] != parts or plan["environment"]["registry"] != catalog.fingerprint():
        raise ValueError("组合未通过验证或基线已变化")
    records = _baseline_attributions(lab, run, result, flags, evidence, saved)
    return parts, arms, records


def _baseline_attributions(lab, run, result, flags, evidence, saved):
    records = {}
    for file in evidence:
        record = lab.read(file)
        if saved is not None:
            if file == run / "attribution.json":
                record = record["evidence"]
            elif "local_capture_sha256" in saved and "local_capture_sha256" not in record:
                record = dict(record, local_capture_sha256=saved["local_capture_sha256"])
            if record != saved or len(evidence) != 1:
                raise ValueError("需要独立复验原始归因")
        flag = record["flag"]
        if flag not in flags or lab._attribution_verdict(run, file, result, record, flag) != "verified_faster":
            raise ValueError(f"组合归因未通过 {flag}")
        records[flag] = record
    if set(records) != set(flags):
        raise ValueError("需要每个开关的组合双卡归因")
    return records


def _service_physical_pair(service):
    devices = service.get("devices")
    if not isinstance(devices, dict) or len(devices) != 2:
        raise ValueError("服务计划缺少双卡物理映射")
    order = service.get("device_order")
    if order is not None:
        ranks = order.split(",") if isinstance(order, str) else list(order)
        if len(ranks) != 2 or len(set(ranks)) != 2 or any(r not in devices for r in ranks):
            raise ValueError("服务计划设备顺序与映射不符")
        cards = [devices[r] for r in ranks]
    else:
        cards = list(devices.values())
    if len(set(cards)) != 2 or not all(isinstance(d, str) and d.isdecimal() for d in cards):
        raise ValueError("服务计划双卡物理映射无效")
    return cards


def _trial_service(lab, run, directory):
    """Bind a reviewed, switch-only service experiment to its independent ABBA proof."""
    plan = lab.read(run / "plan.json")
    arms = lab.read(run / "arms.json")
    service = lab.read(directory / "plan.json")
    report = lab.read(directory / "report.json")
    result = service_review.review(service, report)
    candidate = result["candidate"]
    runtime = plan["environment"]["runtime"]
    physical = _service_physical_pair(service)
    if (not plan.get("verification_of") or plan.get("protocol") != "switch"
            or service["verify_id"] != run.name or service["formal_plan_sha256"] != lab.digest(run / "plan.json")
            or service["arms"] != {"R0": arms["B0"], candidate: arms["B1"], "R1": arms["B0"]}
            or service["parent"] != runtime["pin"] or service["extensions"] != runtime["extensions"]
            or service["identity"]["hardware_tag"] != plan["node"]["hardware_tag"]
            or service["device_map_checked"] is not True or not result["trial_performance"]):
        raise ValueError("试用需同一单开关的复验、服务对照与达标的主指标")
    for index, arm in enumerate(service["order"]):
        root = directory / node.sanitize_id(arm, "服务臂")
        greedy = lab.read(root / "greedy-match.json")
        status = lab.read(root / "status.json")
        if (greedy["all_equal"] is not True or greedy["n"] != 16 or greedy["mismatches"]
                or status["drained"] is not True or status["session_gone"] is not True):
            raise ValueError("服务输出不一致或未完成排空")
        if index:
            expected = dict.fromkeys(service["order"][:index], [])
            for task in ("mmlu", "text-gate", "image-gate"):
                if lab.read(root / f"{task}-delta.json")["changed_lanes"] != expected:
                    raise ValueError(f"{task} 服务短测分歧")
    return dict(service_plan_sha256=lab.digest(directory / "plan.json"),
                service_report_sha256=lab.digest(directory / "report.json"),
                physical=physical, diagnosis=result["diagnosis"],
                acceptance_passed=None)


def advance_baseline(run, workspace, evidence, *, confirm=False, share=None, hub_root=None, trial_service=None):
    lab = _lab()
    if not confirm:
        raise ValueError("需人工确认 --confirm")
    if trial_service is not None and share is not None:
        raise ValueError("试用基线仅限本机，不可共享")
    trial = _trial_service(lab, run, trial_service) if trial_service is not None else None
    parts, arms, records = _baseline_inputs(lab, run, evidence, hub_root, local_only=share is None,
                                          trial_pair=trial["physical"] if trial else None)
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
    if trial:
        recipe["trial"] = trial
    return lab._materialize(workspace, [recipe], hub_root, publish=share, evidence=records)


def _version_path(version, hub_root):
    return Path(hub_root or hub.HUB) / "baselines" / (node.sanitize_id(version, "version") + ".json")


def _read_version(version, hub_root=None):
    lab = _lab()
    data = lab.read(lab._version_path(version, hub_root))
    checksum = data.pop("sha256")
    if data["version"] != version or checksum != hub.canonical_sha256(data):
        raise ValueError("共享基线清单校验失败")
    return data


def checkout_baseline(version, workspace, hub_root=None):
    lab = _lab()
    chain, seen = [], set()
    while version is not None:
        if version in seen:
            raise ValueError("基线版本循环引用")
        seen.add(version)
        entry = lab._read_version(version, hub_root)
        chain.append(entry)
        version = entry["parent"]
    return lab._materialize(workspace, list(reversed(chain)), hub_root)


def _install_layer(engine, entry, overlay, hub_root):
    lab = _lab()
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


def _materialize(workspace, chain, hub_root, *, publish=None, evidence=None):
    lab = _lab()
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
            lab.save(dest / "baseline-source.json", {"source": chain[-1], "evidence": evidence})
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


@contextmanager
def local_parent(workspace):
    """Scope all task and submission state to a verified private parent, for one CLI invocation."""
    lab = _lab()
    previous = lab.ENGINE, lab.NODE_CFG, catalog.REGISTRY, hub.HUB
    try:
        engine = node.workspace_engine(workspace, lab.NODE_CFG)
        overlay = engine / ".git/registry"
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
        hub.HUB = lab.RUNS / ".local-hubs" / workspace / pin["development"]
        yield
    finally:
        lab.ENGINE, lab.NODE_CFG, catalog.REGISTRY, hub.HUB = previous


def _select_workspace(workspace, *, preview_stack=None):
    lab = _lab()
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


def parent_info(workspace, pin, baseline, source=None):
    info = dict(workspace=workspace, version=pin.get("version"), enabled=pin["enabled"],
                engine_commit=pin["development"], host_commit=pin["host"],
                switches_sha256=hub.canonical_sha256(baseline))
    if source is not None:
        info["source"] = source
    return info


def captured_parent(record, parent):
    """Match the measured version independent of how it was selected."""
    saved = record.get("parent")
    if saved is None and parent["source"] == "initial":
        return None  # Legacy C0 captures had no explicit parent.
    if not isinstance(saved, dict) or dict(parent, source=saved.get("source")) != saved:
        raise ValueError("原矩阵或采集未绑定当前父版本，请重新采集")
    return saved


def _bind_profile_workspace(workspace, stack):
    lab = _lab()
    engine = node.workspace_engine(workspace, lab.NODE_CFG)
    if not (engine / ".git").is_dir() or engine.is_symlink():
        raise ValueError(f"工作区不存在或缺少引擎仓库: {workspace}")
    stack.enter_context(node.workspace_guard(engine, lab.NODE_CFG))
    # Use the same read-only registry for preview and execution.
    lab._select_workspace(workspace, preview_stack=stack)
    pin = catalog.read("baseline")
    source = engine.parent / "baseline-source.json"
    if not pin.get("version") and ((engine / ".git/registry").exists() or source.exists()):
        stack.enter_context(local_parent(workspace))
    elif (lab.git(engine, "rev-parse", "HEAD").decode().strip() != pin["development"]
          or lab.git(lab.HOST, "rev-parse", "HEAD").decode().strip() != pin["host"]):
        raise ValueError("工作区源码或宿主与基线提交不一致")
    if any(lab.git(repo, "status", "--porcelain").strip() for repo in (engine, lab.HOST)):
        raise ValueError("请使用干净的父工作区与宿主")
    # The same recipe can reproduce the same commit under a recycled name.
    stat = (source if source.is_file() else engine).stat()
    return dict(path=str(engine), checkout=[stat.st_dev, engine.stat().st_ino, stat.st_ino, stat.st_ctime_ns],
                source_sha256=lab.digest(source) if source.is_file() else None)


@contextmanager
def profile_parent(workspace, *, select=False, resume=None, discover=False):
    """Resolve one local diagnostic parent before tasks, caches or device leases."""
    lab = _lab()
    path = lab.RUNS / ".profile-parent/current.json"
    saved = None
    source = "explicit"
    if workspace is None:
        workspace = lab.NODE_CFG.get("local_parent")
    if (workspace is None or discover) and os.path.lexists(path.parent):
        if path.parent.is_symlink() or not path.is_file() or path.is_symlink():
            raise ValueError("本机默认父版本记录丢失或无效，请重新选择工作区")
        try:
            saved = lab.read(path)
        except ValueError as exc:
            raise ValueError("本机默认父版本记录损坏，请重新选择工作区") from exc
        if not isinstance(saved, dict) or not isinstance(saved.get("workspace"), str):
            raise ValueError("本机默认父版本记录损坏，请重新选择工作区")
        if workspace is not None and workspace != saved["workspace"]:
            raise ValueError("选题只能使用本机当前父版本，请单独运行对照")
        workspace, source = saved["workspace"], "default" if workspace is None else "explicit"
    if workspace is None:
        workspace, source = resume, "resume" if resume else "initial"
    previous = lab.ENGINE, catalog.REGISTRY
    try:
        with ExitStack() as stack:
            checkout = _bind_profile_workspace(workspace, stack) if workspace is not None else {}
            parent = parent_info(workspace, catalog.read("baseline"), catalog.switches())
            if select or saved is not None:
                record = dict(parent, **checkout)
                if select:
                    hub._write_atomic(path, record)
                elif saved != record:
                    raise ValueError("本机默认父工作区或来源已变化，请重新核验并选择")
            yield dict(parent, source=source)
    finally:
        lab.ENGINE, catalog.REGISTRY = previous
