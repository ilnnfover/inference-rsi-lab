"""Read Split-Batch history and prepare public, in-process research records."""

import hashlib
import json
import re
import subprocess
import sys
import tarfile
import tempfile
from pathlib import Path

from rsi_lab import hub
from rsi_lab.core import catalog, node
from rsi_lab.core.evidence import (
    assess_attribution,
    digest,
    positive_archive_metrics,
    rank_hit,
    save,
    schedule,
)
from rsi_lab.delivery import delivery, split_checks
from rsi_lab.paths import ROOT

CONFIG = json.loads((ROOT / "registry/evidence.json").read_text())
UPSTREAM = json.loads((ROOT / "registry/upstream.json").read_text())
REPO = CONFIG["repository"]
BRANCH = CONFIG["branch"]
URL = f"https://github.com/{REPO}"
HISTORY = "docs/optimization-history"
CACHE = ROOT / ".evidence"


def git(root, *args):
    return subprocess.check_output(["git", "-C", root, *args], text=True).strip()


def checkout(config, *, sync=False):
    if not config.get("evidence_dir"):
        raise ValueError("请配置 RSI_EVIDENCE_DIR 或 node.local.json 的 evidence_dir")
    root = Path(config["evidence_dir"]).expanduser().resolve()
    if sync and not root.exists():
        subprocess.run(
            ["git", "clone", "--branch", BRANCH, "--single-branch", URL + ".git", root], check=True
        )
    if not (root / ".git").exists():
        raise ValueError("缺少 Split-Batch 克隆，请先执行 evidence sync")
    origin = git(root, "remote", "get-url", "origin").removesuffix(".git")
    if origin not in (URL, f"git@github.com:{REPO}"):
        raise ValueError("Split-Batch origin 不匹配")
    if sync:
        if git(root, "branch", "--show-current") != BRANCH or git(root, "status", "--porcelain"):
            raise ValueError("同步需要干净的 Split-Batch main 工作区")
        git(root, "fetch", "origin", f"refs/heads/{BRANCH}:refs/remotes/origin/{BRANCH}")
        git(root, "merge", "--ff-only", f"origin/{BRANCH}")
    # Never interpret edits in the user's working tree as published evidence.
    return root, git(root, "rev-parse", "--verify", f"refs/remotes/origin/{BRANCH}")


def _passed(evidence, key, guard=None):
    if guard not in (None, "passed", True):
        return False
    block = evidence.get(key)
    return block.get("passed") if isinstance(block, dict) else None


def lookup(root, commit, key=None, *, phase=None, target=None, query=None):
    def read(path):
        return json.loads(git(root, "show", f"{commit}:{path}"))

    delivery = read("DELIVERY_INDEX.json")
    ops = {op["id"]: op for op in delivery["operators"]}
    items = []
    for entry in UPSTREAM:
        name = CONFIG["operator_mapping"].get(entry["id"])
        if not name or (key and key not in (entry["id"], name, *entry["flags"])):
            continue
        op = ops.get(name)
        path = f"ops/{name}/evidence.json"
        if (
            not op
            or op["evidence"] != path
            or not any(op["gate_env"] == f"{flag}=1" for flag in entry["flags"])
        ):
            raise ValueError(f"交付索引与算子门控不匹配 {name}")
        if phase and entry["phase"] not in (phase, "both"):
            continue
        if target and target.casefold() not in entry["target"].casefold():
            continue
        evidence = read(path)
        if evidence.get("operator_name", name) != name:
            raise ValueError(f"交付证据算子不匹配 {name}")
        env = evidence.get("environment", {})
        guard = op.get("l3_numerical_guard")
        item = {
            "id": entry["id"],
            "operator": name,
            "flags": entry["flags"],
            "target": entry["target"],
            "serving_status": op["serving_status"],
            "l3_numerical_guard": guard,
            "numerical_passed": _passed(evidence, "l3_numerical_guard", guard),
            "activation_passed": _passed(evidence, "l4_attribution"),
            "environment": {
                k: env.get(k) for k in ("device", "model", "dtype", "vllm_version", "vllm_ascend_version")
            },
            "shape_facts": evidence.get("shape_facts"),
            "source": f"{URL}/blob/{commit}/{path}",
        }
        if not query or query.casefold() in json.dumps(item, ensure_ascii=False).casefold():
            items.append(item)

    history = []
    for path in git(root, "ls-tree", "--name-only", commit, HISTORY + "/").splitlines():
        if not path.endswith(".json"):
            continue
        row = read(path)
        summary = {
            k: row.get(k)
            for k in (
                "schema",
                "environment",
                "provenance",
                "attribution",
                "archive_uri",
                "acceptance_passed",
                "candidate",
                "operator",
                "scope",
                "status",
                "host_commits",
                "workload",
                "workload_sha256",
                "decision",
                "verdict",
                "performance_verdict",
                "manifest_sha256",
                "measurement",
                "host_pr",
            )
            if k in row
        }
        link = row.get("host_pr") or {}
        aliases = (Path(path).stem, row.get("candidate"), row.get("operator"), link.get("flag"))
        registered = any(item["operator"] == row.get("operator") for item in items)
        if key and key not in aliases and not registered:
            continue
        if phase and (row.get("workload") or {}).get("phase") not in (None, phase):
            continue
        if target and target.casefold() not in link.get("target", "").casefold() and not registered:
            continue
        summary["source"] = f"{URL}/blob/{commit}/{path}"
        if not query or query.casefold() in json.dumps(summary, ensure_ascii=False).casefold() or registered:
            history.append(summary)
    return {"repository": REPO, "commit": commit, "operators": items, "history": history}


def _positive_measurement(measurement, workload):
    requests = 2 * workload["blocks"] * workload["rounds"] * workload["batch"]
    return (
        isinstance(measurement, dict)
        and measurement.get("verdict") == "review_signal"
        and "stopped_at" in measurement and measurement["stopped_at"] is None
        and type(measurement.get("token_mismatches")) is int and measurement["token_mismatches"] == 0
        and type(measurement.get("requests")) is int and measurement["requests"] == requests
        and positive_archive_metrics(measurement.get("metrics"), workload)
    )


def _complete_attribution(proof, source, manifest):
    if not isinstance(proof, dict) or proof.get("verdict") != "verified_faster" or proof.get("hit") is not True:
        return False
    ranks = proof.get("ranks")
    if not isinstance(ranks, dict) or ranks.keys() != {"0", "1"}:
        return False
    try:
        if not all(rank_hit(rank) for rank in ranks.values()):
            return False
    except ValueError:
        return False
    # A summary lacks the original rank files. Ambiguous pairs require fresh measurements.
    left, right = ranks["0"], ranks["1"]
    if left["sha256"] == right["sha256"] or left["shape"] != right["shape"]:
        return False
    digests = [manifest, proof.get("sha256"), left["sha256"], right["sha256"]]
    digests.extend(source.get(k) for k in ("agent_sha256", "environment_sha256", "result_sha256"))
    return all(isinstance(h, str) and re.fullmatch("[0-9a-f]{64}", h) for h in digests)


def _positive_archive(row, workload, arms_sha):
    """Only a bound, independent single-switch result can replace a planned confirmation."""
    source = row.get("provenance")
    if not isinstance(source, dict):
        return False
    manifest = row.get("manifest_sha256")
    return (
        row.get("schema") == "rsi-research/v2" and row.get("status") == "measured"
        and row.get("scope") == "in_process_diagnostic" and row.get("acceptance_passed", False) is None
        and row.get("verdict") == "verified_faster"
        and source.get("verification") == "independent" and source.get("arms_sha256") == arms_sha
        and source.get("patch_sha256") == hashlib.sha256(b"").hexdigest()
        and row.get("workload_sha256") == hub.workload_sha256(workload)
        and row.get("archive_uri") == "urn:sha256:" + str(manifest)
        and _positive_measurement(row.get("measurement") or {}, workload)
        and _complete_attribution(row.get("attribution") or {}, source, manifest)
    )


def reusable_history(config, flag, workload, engine, *, data=None):
    """Read only origin/main. A missing measurement or a conflicting result never waives a run."""
    if not config.get("evidence_dir"):
        return None
    pin = catalog.read("baseline")
    owner = next((item for item in catalog.read("upstream") if flag in item["flags"]), None)
    if not owner or owner["id"] in pin["enabled"] or owner["id"] not in CONFIG["operator_mapping"]:
        return None
    if data is None:
        data = lookup(*checkout(config), flag, phase=workload["phase"])
    if len(data["operators"]) != 1 or owner["phase"] not in (workload["phase"], "both"):
        return None
    op, = data["operators"]
    if op["id"] != owner["id"] or flag not in op["flags"]:
        return None
    return _matching_history(config, flag, workload, engine, data, op, pin)


def _history_environment(config, engine):
    model = Path(engine["model"])
    files = {name: digest(model / name) for name in ("config.json", "tokenizer.json", "chat_template.jinja")}
    return dict(hardware=config["hardware_tag"], tp=engine["tensor_parallel_size"], dtype=engine["dtype"],
                configured_graph=engine["compilation_config"]["cudagraph_mode"],
                engine_sha256=hub.canonical_sha256(engine), model_files_sha256=hub.canonical_sha256(files))


def _matching_history(config, flag, workload, engine, data, op, pin):
    if op["numerical_passed"] is not True or op["activation_passed"] is not True:
        return None
    hosts = {"vllm": pin["host"], "vllm-ascend": pin["development"]}
    rows = [r for r in data["history"] if r.get("operator") == op["operator"]
            and r.get("host_commits") == hosts and r.get("workload") == workload]
    if not rows:
        return None
    expected = _history_environment(config, engine)
    arms = {"reference": catalog.switches(), "B0": catalog.switches(flag), "B1": catalog.switches(flag, True)}
    arms_sha = hashlib.sha256((json.dumps(arms, ensure_ascii=False, indent=2) + "\n").encode()).hexdigest()
    matching = [r for r in rows if r.get("environment") == expected]
    if not matching or not all(_positive_archive(r, workload, arms_sha) for r in matching):
        return None
    return {"commit": data["commit"], "operator": op["operator"], "source": matching[0]["source"],
            "manifest_sha256": matching[0]["manifest_sha256"], "scope": "historical_research",
            "acceptance_passed": None}


def attribution(run, result, flag, rank_dir):
    path = run / "attribution.json"
    if path.is_symlink():
        raise ValueError("归因文件不接受符号链接")
    if not path.exists():
        return None
    saved = json.loads(path.read_bytes())
    record = saved["evidence"]
    base = (rank_dir or run).resolve()
    files = set()
    for rank in record["ranks"].values():
        file = (base / rank["file"]).resolve(strict=True)
        if not file.is_relative_to(base) or not file.is_file():
            raise ValueError("逐卡文件超出归因目录")
        files.add((file.stat().st_dev, file.stat().st_ino))
    if len(files) != 2:
        raise ValueError("需要两个独立的逐卡文件")
    verdict, hit = assess_attribution(
        result, record, digest(run / "manifest.json"), flag, evidence_dir=base, run_dir=run,
        saved_verdict=saved["verdict"]
    )
    if verdict != saved["verdict"]:
        raise ValueError("归因复算不一致")
    ranks = {}
    for key, rank in record["ranks"].items():
        ranks[key] = {k: rank[k] for k in ("shape", "expected", "B0", "B1", "fallback", "sha256")}
        if rank["B1"]:
            ranks[key]["duration_us"] = float(rank["duration_us"])
    return {"verdict": verdict, "hit": hit, "ranks": ranks, "sha256": digest(path)}


def verification_kind(plan, manifest_sha, proof):
    sid = plan.get("verification_of")
    if not sid:
        return "local"
    submission, _ = hub.load_submission(sid)
    matches = [v for v in hub.list_verifications(sid) if v["manifest_sha256"] == manifest_sha]
    if len(matches) != 1 or matches[0].get("schema_version", 0) < 3:
        raise ValueError("缺少唯一的复验绑定记录")
    record = matches[0]
    hub.validate_verification_record(record, submission)
    if record.get("attribution_sha256") != (proof and proof["sha256"]):
        raise ValueError("复验归因摘要不匹配")
    return "independent" if record["independent"] else "self"


def research_record(run, validate_result, rank_dir=None):
    """Allowlist derived values only. Never copy arbitrary notes, filenames, IDs or engine settings."""

    def read(name):
        return json.loads((run / name).read_bytes())

    if run.is_symlink() or (run / "manifest.json").is_symlink():
        raise ValueError("实验目录不接受符号链接")
    plan = read("plan.json")
    if plan.get("mode") != "live" or plan.get("combination"):
        raise ValueError("仅归档实机单项实验")
    workload = hub.canonical_workload(plan)
    order = schedule(workload["blocks"], plan.get("protocol", "legacy"))
    manifest = read("manifest.json")
    required = {"plan.json", "result.json", "candidate.patch", "arms.json", "change.json", "review.json"}
    if not required.issubset(manifest) or plan.get("order") != order:
        raise ValueError("实验清单或测量顺序不完整")
    result = validate_result(run)
    last = order.index(result["stopped_at"]) + 1 if "stopped_at" in result else len(order)
    if any(f"{arm}.jsonl" not in manifest for arm in order[:last]):
        raise ValueError("逐臂测量缺少清单绑定")
    change, arms = read("change.json"), read("arms.json")
    flag = change["flag"]
    if (
        read("review.json")["flag"] != flag
        or change["numerical_passed"] is not True
        or bool((run / "candidate.patch").stat().st_size) == (change["action"] == "reuse")
        or plan.get("submission_patch_sha256", manifest["candidate.patch"]) != manifest["candidate.patch"]
    ):
        raise ValueError("补丁、数值检查或开关不一致")
    group, off, on = (
        ("env", "0", "1") if flag.startswith("VLLM_HUST_") else ("additional_config", False, True)
    )
    expected = arms["B0"]
    reference = arms["reference"]
    if (
        reference != plan["baseline"]
        or reference[group].get(flag, off) != off
        or expected != {**reference, group: {**reference[group], flag: off}}
        or arms["B1"] != {**expected, group: {**expected[group], flag: on}}
    ):
        raise ValueError("测量未隔离单个开关")
    env = plan["environment"]
    hosts = {"vllm": env["host_commit"], "vllm-ascend": env["commit"]}
    if not all(re.fullmatch("[0-9a-f]{40}", v) for v in hosts.values()):
        raise ValueError("需要双宿主完整提交")
    op = next((CONFIG["operator_mapping"].get(x["id"]) for x in UPSTREAM if flag in x["flags"]), None)
    sha = digest(run / "manifest.json")
    proof = attribution(run, result, flag, rank_dir)
    engine = plan.get("engine", {})
    hardware = plan.get("node", {}).get("hardware_tag", "")
    graph = (engine.get("compilation_config") or {}).get("cudagraph_mode")
    # Split-Batch reserves top-level patch_sha256 for an actual checked-in patch.
    return {
        "schema": "rsi-research/v2",
        "candidate": op or "experimental-" + hub.canonical_sha256(flag)[:16],
        "operator": op,
        "scope": "in_process_diagnostic",
        "status": "measured",
        "verdict": proof["verdict"] if proof else result["verdict"],
        "acceptance_passed": None,
        "host_commits": hosts,
        "environment": {
            "hardware": hardware if hardware in ("Ascend910B2", "910B2", "Ascend910B", "910B") else None,
            "dtype": engine.get("dtype") if engine.get("dtype") in ("bfloat16", "float16") else None,
            "tp": engine.get("tensor_parallel_size")
            if type(engine.get("tensor_parallel_size")) is int
            else None,
            "configured_graph": graph
            if graph in ("NONE", "FULL", "PIECEWISE", "FULL_AND_PIECEWISE", "FULL_DECODE_ONLY")
            else None,
            "model_files_sha256": hub.canonical_sha256(env["model_files"])
            if env.get("model_files")
            else None,
            "engine_sha256": hub.canonical_sha256(engine),
        },
        "archive_uri": "urn:sha256:" + sha,
        "manifest_sha256": sha,
        "workload": workload,
        "workload_sha256": hub.workload_sha256(workload),
        "provenance": {
            "agent_sha256": hub.canonical_sha256(plan.get("node", {})),
            "environment_sha256": hub.canonical_sha256(env),
            "patch_sha256": manifest["candidate.patch"],
            "result_sha256": manifest["result.json"],
            "arms_sha256": manifest["arms.json"],
            "verification": verification_kind(plan, sha, proof),
        },
        "measurement": {
            "verdict": result["verdict"],
            "stopped_at": result.get("stopped_at"),
            "requests": result["requests"],
            "token_mismatches": len(result["mismatches"]),
            # Keep names and values separate under the target's benchmark data policy.
            "metrics": [
                {
                    "name": name,
                    "median_b1_over_b0": result["median"][name],
                    "gain": gain,
                    "noise": result["noise"][name],
                }
                for name, gain in sorted(result.get("gains", {}).items())
            ],
            "sign_test_p": result.get("sign_test_p"),
        },
        "attribution": proof,
    }


def render_index(root, commit, path, payload, *, check=None):
    """Generate the exact target index without modifying a checkout or running unreviewed scripts."""
    with tempfile.TemporaryDirectory() as tmp:
        stage = Path(tmp)
        with tempfile.TemporaryFile() as out:
            subprocess.run(["git", "-C", root, "archive", commit], stdout=out, check=True)
            out.seek(0)
            with tarfile.open(fileobj=out) as archive:
                archive.extractall(stage, filter="data")
        script = stage / "tools/operator_tools/experiment_index.py"
        if digest(script) != CONFIG["index_script_sha256"]:
            raise ValueError("目标索引工具发生变化，先复核版本")
        dest = stage / path
        if dest.exists() and dest.read_bytes() != payload:
            raise ValueError("目标研发记录存在冲突")
        dest.write_bytes(payload)
        for args in (["--write"], []):
            subprocess.run([sys.executable, "-I", "-B", script, *args], check=True, cwd=stage)
        index = (stage / "INDEX.md").read_text()
        if check:
            check(stage)
            if dest.read_bytes() != payload or (stage / "INDEX.md").read_text() != index:
                raise ValueError("验收期间证据或索引发生变化")
        return index


def api(endpoint, **body):
    return delivery.github(REPO, endpoint, **body)


def publish(commit, path, payload, index, sha):
    return delivery.draft(
        api,
        REPO,
        f"openbitfun/rsi-{sha[:24]}",
        BRANCH,
        commit,
        {path: payload.decode(), "INDEX.md": index},
        f"Archive in-process diagnostic {sha[:12]}",
        "仅归档进程内单项研发结果。服务与 MOD 验收状态保持不变。",
    )


def archive(
    root,
    commit,
    run,
    validate_result,
    action,
    *,
    rank_dir=None,
    confirm=None,
    host_pr=None,
    engine=None,
    venv=None,
    serving_run=None,
):
    record = research_record(run, validate_result, rank_dir)
    if host_pr is not None:
        if host_pr <= 0:
            raise ValueError("需要正整数宿主 PR 编号")
        record["host_pr"] = delivery.link(engine, run, record, host_pr)
        record["candidate"] = record["operator"] or record["host_pr"]["flag"]
    op = record["operator"]
    if op:
        lookup(root, commit, op)
    payload = (json.dumps(record, indent=2, ensure_ascii=False, allow_nan=False) + "\n").encode()
    sha = hashlib.sha256(payload).hexdigest()
    path = f"{HISTORY}/rsi-{record['candidate']}-{sha[:24]}.json"
    folder = CACHE / sha
    preview = folder / Path(path).name
    receipt = folder / "receipt.json"
    info = {
        "repository": REPO,
        "base": commit,
        "path": path,
        "sha256": sha,
        "run": run.name,
        "manifest_sha256": record["manifest_sha256"],
        "preview": str(preview),
    }
    if action in ("export", "accept"):
        folder.mkdir(parents=True, exist_ok=True)
        if not preview.exists():
            with preview.open("xb") as stream:
                stream.write(payload)
    if preview.is_symlink() or not preview.is_file() or preview.read_bytes() != payload:
        raise ValueError("预览缺失或已更改，请先导出并核对")
    checks = folder / "checks.json"

    def accept(stage):
        if split_checks.suite_hash(root, commit) != CONFIG["acceptance_suite_sha256"]:
            raise ValueError("Split-Batch 检查代码或规范已变化，请复核后更新登记指纹")
        info["checks"] = split_checks.validate(stage, venv, record, serving_run)

    if action == "accept":
        hub._write_atomic(checks, {"status": "pending"})
    index = render_index(root, commit, path, payload, check=accept if action == "accept" else None)
    # Mirror the target's pinned organization policy for new JSON and generated index lines.
    measured = re.compile(r"(?:ttft|tpot|throughput|latency|tokens/s|实测|吞吐|延迟).{0,60}\d", re.I)
    if measured.search(payload.decode()) or measured.search(index):
        raise ValueError("公开摘要违反 Split-Batch 基准数据政策")
    binding = {
        "base": commit,
        "path": path,
        "sha256": sha,
        "suite": CONFIG["acceptance_suite_sha256"],
        "index_sha256": hashlib.sha256(index.encode()).hexdigest(),
    }
    if action == "accept":
        verified = {"binding": binding, "checks": info["checks"]}
        hub._write_atomic(checks, dict(verified, sha256=hub.canonical_sha256(verified)))
        info["checks_path"] = str(checks)
    if receipt.exists():
        previous = json.loads(receipt.read_bytes())
        if any(previous.get(k) != info[k] for k in ("repository", "path", "sha256", "manifest_sha256")):
            raise ValueError("归档回执不匹配")
        info["pr"] = previous["pr"]
    if git(root, "ls-tree", "--name-only", commit, "--", path):
        info["archived"] = f"{URL}/blob/{commit}/{path}"
    elif action == "pr":
        if confirm != sha:
            raise ValueError("公开发布需要确认预览的 SHA256")
        if "pr" not in info:
            result = json.loads(checks.read_bytes()) if checks.is_file() and not checks.is_symlink() else {}
            expected = result.pop("sha256", None)
            required = {" ".join(command) for command in split_checks.CHECKS}
            if (
                expected != hub.canonical_sha256(result)
                or result.get("binding") != binding
                or set(result.get("checks", {}).get("repository_checks", {})) != required
            ):
                raise ValueError("需要先对当前预览和目标版本运行 evidence accept")
            info["pr"] = publish(commit, path, payload, index, sha)
            save(receipt, info)
    return info


def _pull(api_call, number, branch):
    if number < 1:
        raise ValueError("需要正整数 PR 编号")
    pr = api_call(f"pulls/{number}")
    if pr["number"] != number or pr["base"]["ref"] != branch:
        raise ValueError("PR 编号或目标分支不匹配")
    return {
        "number": number,
        "head": pr["head"]["sha"],
        "state": "merged" if pr["merged"] else pr["state"],
        "draft": pr["draft"],
    }


def _evidence_pull(number, host, candidate, manifests):
    """Match the exact reviewed research payload, even before the PR is merged."""
    import base64

    pr = _pull(api, number, BRANCH)
    files = api(f"pulls/{number}/files")
    paths = [f["filename"] for f in files if f["filename"].startswith(HISTORY + "/rsi-")]
    if len(paths) != 1 or not re.fullmatch(r"rsi-[\w.-]+\.json", paths[0].removeprefix(HISTORY + "/")):
        raise ValueError("证据 PR 缺少唯一的研发记录")
    path = paths[0]
    blob = api(f"contents/{path}?ref={pr['head']}")
    payload = base64.b64decode(blob["content"])
    row = json.loads(payload)
    sha = hashlib.sha256(payload).hexdigest()
    if (
        path != f"{HISTORY}/rsi-{row['candidate']}-{sha[:24]}.json"
        or row.get("schema") != "rsi-research/v2"
        or row.get("scope") != "in_process_diagnostic"
        or row.get("acceptance_passed") is not None
        or row["manifest_sha256"] not in manifests
        or row["provenance"]["patch_sha256"] != candidate["patch_sha256"]
        or row["host_pr"]["head"] != host["head"]
        or row["host_pr"]["tree"] != host["tree"]
        or row["host_pr"]["flag"] != candidate["flag"]
        or row["host_pr"]["url"] != f"https://github.com/{delivery.HOST}/pull/{host['number']}"
    ):
        raise ValueError("证据 PR 与复验或宿主 PR 不匹配")
    # Only the original machine can attest to having reviewed this exact local payload.
    preview = CACHE / sha / Path(path).name
    checked = preview.is_file() and not preview.is_symlink() and preview.read_bytes() == payload
    return dict(pr, path=path, sha256=sha, matches_local_preview=checked)


def _registrations(root, commit, patch_sha, manifests):
    """Find proposed operators by provenance before adding an upstream flag mapping."""
    entries = json.loads(git(root, "show", f"{commit}:DELIVERY_INDEX.json"))
    rows = []
    for item in entries["operators"]:
        name = item["id"]
        path = item["evidence"]
        if not re.fullmatch(r"[a-zA-Z0-9_-]+", name) or path != f"ops/{name}/evidence.json":
            raise ValueError(f"算子证据路径无效 {name}")
        proof = json.loads(git(root, "show", f"{commit}:{path}"))
        source = proof.get("research_source") or {}
        if (source.get("patch_sha256") == patch_sha and source.get("manifest_sha256") in manifests
                and proof.get("operator_name") == name):
            rows.append({"operator": name, "gate_env": item["gate_env"],
                         "serving_status": item["serving_status"], "source": f"{URL}/blob/{commit}/{path}"})
    return rows


def delivery_status(config, engine, submission_id, host_pr=None, evidence_pr=None):
    """Keep historical measurements, today's gate and the two remotes distinct."""
    sub, patch = hub.load_submission(submission_id)
    task = hub.get_task(sub["task_id"])
    records = hub.list_verifications(submission_id)
    result = hub.evaluate_submission(sub, records, task, allow_self=True)
    manifests = {v["manifest_sha256"] for v in result["confirmed"]}
    pin = catalog.read("baseline")
    entry = catalog.promotions().get(submission_id)
    status = {
        "submission_id": submission_id,
        "patch_sha256": sub["patch_sha256"],
        "stage": result["stage"],
        "failures": result["failures"],
        "confirmed_manifests": sorted(manifests),
        "promoted": bool(entry and task.get("promoted_submission") == submission_id),
        "patch_only": entry and entry["patch_only"],
        "baseline": pin["development"],
        "enabled": any(i["id"] in pin["enabled"] and sub["flag"] in i["flags"] for i in catalog.inventory()),
        "host_pr": None,
        "evidence_pr": None,
        "split_batch": None,
        "acceptance_passed": None,
    }
    if evidence_pr is not None and host_pr is None:
        raise ValueError("回查证据 PR 需要同时指定 --host-pr")
    if host_pr is not None:
        host = _pull(delivery.host_api, host_pr, delivery.BASE)
        tree, _ = delivery.code_tree(engine, sub["base_commit"], patch.read_bytes(), sub["flag"], sub["target"])
        commit = delivery.host_api(f"git/commits/{host['head']}")
        if commit["tree"]["sha"] != tree or [p["sha"] for p in commit["parents"]] != [sub["base_commit"]]:
            raise ValueError("宿主 PR 代码树或父提交不匹配")
        status["host_pr"] = dict(host, tree=tree)
        if evidence_pr is not None:
            status["evidence_pr"] = _evidence_pull(evidence_pr, status["host_pr"], sub, manifests)
    if config.get("evidence_dir"):
        root, commit = checkout(config)
        info = lookup(root, commit, sub["flag"])
        archived = []
        for item in info["history"]:
            if item.get("manifest_sha256") not in manifests:
                continue
            linked = item.get("host_pr") or {}
            if host_pr is not None and linked.get("head") != status["host_pr"]["head"]:
                continue
            archived.append(item["source"])
        evidence = status["evidence_pr"]
        if evidence:
            path = evidence["path"]
            present = git(root, "ls-tree", "--name-only", commit, "--", path)
            evidence["in_snapshot"] = bool(present) and hashlib.sha256(
                git(root, "show", f"{commit}:{path}").encode()
            ).hexdigest() == evidence["sha256"]
        status["split_batch"] = {
            "commit": commit,
            "archived": archived,
            "mapped_operators": info["operators"],
            "registrations": _registrations(root, commit, sub["patch_sha256"], manifests) if manifests else [],
        }
    status["next_actions"] = _delivery_actions(status)
    return status


def _delivery_actions(status):
    if status["failures"] or status["stage"] == "inspect":
        return ["inspect_failures"]
    if not status["promoted"]:
        return [status["stage"]]
    actions = []
    for name in ("host_pr", "evidence_pr"):
        pr = status[name]
        if not pr:
            actions.append(f"check_{name}")
        elif pr["state"] != "merged":
            actions.append(f"review_{name}" if pr["state"] == "open" else f"inspect_closed_{name}")
    snapshot = status["split_batch"]
    if not snapshot or not snapshot["archived"]:
        actions.append("sync_and_check_archive")
    if snapshot and not snapshot["registrations"]:
        actions.append("check_operator_registration")
    if snapshot and snapshot["registrations"] and not snapshot["mapped_operators"]:
        actions.append("review_operator_mapping")
    if status["patch_only"] and status["host_pr"] and status["host_pr"]["state"] == "merged":
        actions.append("review_baseline")
    return actions


def operator_handoff(engine, run, validate_result, operator, number, rank_dir=None):
    """Produce inputs for an operator owner, without publishing or assigning service labels."""
    if not re.fullmatch(r"[a-z][a-z0-9_]{0,63}", operator):
        raise ValueError("需要小写算子 ID")
    record = research_record(run, validate_result, rank_dir)
    if record["operator"] not in (None, operator):
        raise ValueError("算子与已登记映射不匹配")
    link = delivery.link(engine, run, record, number)
    bundle = {
        "proposed_operator": operator,
        "host_pr": link,
        "research": record,
        "research_source": {
            "patch_sha256": record["provenance"]["patch_sha256"],
            "manifest_sha256": record["manifest_sha256"],
            "host_head": link["head"],
        },
        "required_files": [f"ops/{operator}/{name}" for name in
                           ("README.md", "REPORT.md", "bench_l0.py", "evidence.json", "checksum.sha256")],
        "review": ["DELIVERY_INDEX.json", "service_route", "registry/upstream.json", "registry/evidence.json"],
        "unassessed_by_lab": ["operator_microbenchmark", "operator_service", "combination", "mod"],
    }
    path = CACHE / "handoff" / hub.canonical_sha256(bundle) / "handoff.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.exists():
        save(path, bundle)
    if path.is_symlink() or json.loads(path.read_bytes()) != bundle:
        raise ValueError("交接材料已改变")
    return {"preview": str(path), "sha256": digest(path), "operator": operator}


def add_parser(sub):
    audit = sub.add_parser("delivery", help="回查双仓库交付与准备本机交接").add_subparsers(
        dest="action", required=True
    )
    status = audit.add_parser("status", help="按提交编号核对，传入 PR 编号时只读访问 GitHub")
    status.add_argument("submission_id")
    status.add_argument("--r11", action="store_true", help="按 R11 工作区查看本地研究材料")
    status.add_argument("--host-pr", type=int)
    status.add_argument("--evidence-pr", type=int)
    handoff = audit.add_parser("handoff", help="根据正式复验和宿主 PR 生成本机建档材料")
    handoff.add_argument("run")
    handoff.add_argument("--rank-dir", type=Path)
    handoff.add_argument("--host-pr", type=int)
    handoff.add_argument("--operator")
    handoff.add_argument("--r11", action="store_true", help="按 R11 工作区生成本地研究交接")

    for action in (status, handoff):
        action.add_argument("--screen", nargs=3, metavar=("CONTROL", "OFF_RUN", "ON_RUN"),
                            help="R11 对照工作区及两份真实采集目录")

    commands = sub.add_parser("evidence", help="Split-Batch 研发证据").add_subparsers(
        dest="action", required=True
    )
    commands.add_parser("sync", help="同步本机证据仓库")
    query = commands.add_parser("lookup", help="查询算子或历史记录")
    query.add_argument("key", nargs="?")
    query.add_argument("--case", help="按固定 P/D 场景检查是否可复用，仅用于研发")
    host = sub.add_parser("host", help="向 vllm-ascend-hust 交付已晋升补丁").add_subparsers(
        dest="action", required=True
    )
    for group in (commands, host):
        actions = ("export", "check", "accept", "pr") if group is commands else ("export", "check", "pr")
        for action in actions:
            parser = group.add_parser(action)
            parser.add_argument("run", help="本机实验编号，宿主交付使用已晋升的正式复验")
            parser.add_argument("--rank-dir", type=Path, help="逐卡文件基目录，默认实验目录")
            if group is commands:
                parser.add_argument("--host-pr", type=int, help="联网核对并关联宿主 PR 编号")
            else:
                parser.add_argument("--signoff", help="明确以当前 GitHub 数字 ID+用户名的公开 noreply 地址签署提交")
            if action == "accept":
                parser.add_argument("--venv", type=Path, required=True, help="Split-Batch 独立测试虚拟环境")
                parser.add_argument("--serving-run", type=Path, help="可选，复核已有的正式服务采集目录")
            if action == "pr":
                parser.add_argument("--confirm-public-sha256", required=True, help="确认向公开仓库发布预览")


def dispatch(args, config, runs, validate_result, engine):
    confirm = getattr(args, "confirm_public_sha256", None)
    if args.cmd == "delivery":
        if getattr(args, "r11", False):
            from rsi_lab.core import r11

            if any(getattr(args, key, None) for key in ("host_pr", "operator", "rank_dir", "evidence_pr")):
                raise ValueError("R11 研究记录不能关联宿主交付")
            workspace = args.submission_id if args.action == "status" else args.run
            folder = node.workspace_engine(workspace, config).parent
            runtime = r11.identity(folder)
            component = r11.component_evidence(runtime)
            status = dict(workspace=workspace, runtime=runtime, status="research", promoted=False,
                          component_evidence=component,
                          report="examples/r11_gate/README.md", plan=str(folder / "launch-command.json"),
                          next_step="复核 48 行回退，服务收益与质量仍需配对验证" if component
                          else "没有相同配置的组件记录，请核对安装包与启动计划")
            if getattr(args, "screen", None):
                from rsi_lab.core.r11_trace import screen

                control, before, after = args.screen
                status["screen"] = screen(node.workspace_engine(control, config).parent, folder, before, after)
            if args.action == "handoff":
                status.update(source="examples/r11_gate/rsi_gate", config=str(folder / "r11.json"),
                              activation="--plugin 与 --wheel 指定安装，--enable 显式启用",
                              rollback="移除 --enable，用新输出目录重新启动并捕图")
            return status
        if getattr(args, "screen", None):
            raise ValueError("--screen 仅用于 R11 研究交付")
        if args.action == "handoff" and (not args.host_pr or not args.operator):
            raise ValueError("宿主交接需要 --host-pr 和 --operator")
        if config.get("local_parent"):
            raise ValueError("私有基线不能关联公开交付")
        if args.action == "status":
            return delivery_status(config, engine, args.submission_id, args.host_pr, args.evidence_pr)
        run = runs / node.sanitize_id(args.run)
        return operator_handoff(engine, run, validate_result, args.operator, args.host_pr, args.rank_dir)
    if args.cmd == "host":
        run = runs / node.sanitize_id(args.run)
        record = research_record(run, validate_result, args.rank_dir)
        return delivery.deliver(engine, run, record, CACHE, args.action, confirm, signoff=args.signoff)
    if config.get("local_parent") and getattr(args, "host_pr", None) is not None:
        raise ValueError("本机父工作区不关联公开宿主 PR")
    root, commit = checkout(config, sync=args.action == "sync")
    if args.action in ("sync", "lookup"):
        return lookup(root, commit, getattr(args, "key", None))
    return archive(
        root,
        commit,
        runs / node.sanitize_id(args.run),
        validate_result,
        args.action,
        rank_dir=args.rank_dir,
        confirm=confirm,
        host_pr=args.host_pr,
        venv=getattr(args, "venv", None),
        serving_run=getattr(args, "serving_run", None),
        engine=engine,
    )
