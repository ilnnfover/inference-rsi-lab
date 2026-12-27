"""独立复核 #194 和 #201，见 docs/rsi-replay.md。只在临时目录运行固定版本。"""

import argparse
import datetime as dt
import hashlib
import io
import json
import math
import os
import re
import subprocess
import sys
import tarfile
import tempfile
import time
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "tests/fixtures/rsi"
VERSIONS = {
    "194": ("81ef1cb0b6594fda85fb12a4f0543f989d33eb20", "3e59a14b6dc768a8ea4a9bf78c7be5eddae17350"),
    "201": ("ad9a29b0c4592e2fda961da4d775954f66be4193", "81ef1cb0b6594fda85fb12a4f0543f989d33eb20"),
}
WALL_S = 30


def require(valid, reason):
    if not valid:
        raise ValueError(reason)


def nonempty(value):
    return isinstance(value, str) and bool(value.strip())


def validate(row, data):
    """Validate the frozen input and return identifiers used to keep related cases together."""
    name = row["id"]
    require(row["issue"] in VERSIONS and row["sample"] in ("history", "control")
            and row["group"] in ("dev", "holdout") and type(row["trigger"]) is bool
            and type(row["seen"]) is bool, f"{name} invalid label")
    require(all(nonempty(row[k]) for k in ("family", "problem", "source_version", "reason"))
            and isinstance(row["sources"], list) and row["sources"]
            and all(nonempty(s) for s in row["sources"]), f"{name} missing source")
    cutoff = row["cutoff_utc"]
    if row["sample"] == "history":
        cutoff = dt.datetime.fromisoformat(cutoff)
        require(cutoff.tzinfo, f"{name} missing cutoff zone")
    require(isinstance(data, dict) and nonempty(data.get("task")), f"{name} missing task")
    plan = data.get("plan")
    require(isinstance(plan, dict) and plan.get("phase") in ("prefill", "decode")
            and plan.get("mode") == "live" and plan.get("primary") in ("tpot_s", "ttft_s")
            and all(type(plan.get(k)) is int and plan[k] > 0
                    for k in ("batch", "input_len", "output_len", "rounds", "blocks")),
            f"{name} incomplete input")
    if row["group"] == "holdout":
        scenario = (plan["phase"], plan["batch"], plan["input_len"], plan["output_len"])
        require(not row["seen"] and row["sample"] == "history"
                and scenario != ("decode", 8, 4115, 64), f"{name} regression in holdout")
    if row["issue"] == "194":
        require(data.keys() <= {"task", "plan", "diagnosis", "profile", "change", "pool"}
                and isinstance(data.get("pool"), dict) and data["pool"]
                and isinstance(data.get("diagnosis"), dict)
                and nonempty(data["diagnosis"].get("target")), f"{name} incomplete history")
        for path, item in data["pool"].items():
            require(not Path(path).is_absolute() and ".." not in Path(path).parts
                    and (nonempty(item) if path.endswith(".patch") else isinstance(item, dict)),
                    f"{name} invalid history item")
            if row["sample"] == "history" and isinstance(item, dict):
                for k in ("created_at", "updated_at", "submitted_at", "verified_at"):
                    if k in item:
                        require(dt.datetime.fromisoformat(item[k]) <= cutoff, f"{name} future record")
        sources = {k.removesuffix(".json") for k in data["pool"]
                   if re.fullmatch(r"(?:notes|verifications)/[^/]+\.json", k)}
        sources.update(k.removesuffix("/submission.json") for k in data["pool"]
                       if re.fullmatch(r"submissions/[^/]+/submission\.json", k))
        require(all(isinstance(row[k], list) and set(row[k]) <= sources for k in ("required", "context"))
                and (not row["trigger"] or row["required"]), f"{name} bad reference labels")
        # run_query may override diagnosis.target with change.target.
        targets = [data["diagnosis"]["target"]]
        if "change" in data:
            require(isinstance(data["change"], dict), f"{name} invalid change")
            if target := data["change"].get("target"):
                require(nonempty(target), f"{name} invalid target")
                targets.append(target)
        return {target.strip().removeprefix("vllm_ascend/") for target in targets}
    require(data.keys() == {"task", "plan", "tests", "attempts"}
            and isinstance(data["tests"], list) and 1 <= len(data["tests"]) <= 2
            and isinstance(data["attempts"], list) and all(map(nonempty, data["attempts"]))
            and len(data["attempts"]) == len(data["tests"]), f"{name} incomplete feedback")
    names = set()
    for record in data["tests"]:
        require(isinstance(record, dict)
                and record.keys() == {"passed", "timed_out", "output_tail", "returncode", "elapsed_s"}
                and type(record["passed"]) is bool and type(record["timed_out"]) is bool
                and nonempty(record["output_tail"]) and type(record["elapsed_s"]) in (int, float)
                and math.isfinite(record["elapsed_s"]) and record["elapsed_s"] >= 0
                and (record["returncode"] is None if record["timed_out"]
                     else type(record["returncode"]) is int)
                and record["passed"] == (record["returncode"] == 0),
                f"{name} incomplete test")
        names.update(re.findall(r"\btest_\w+", record["output_tail"]))
    success = data["tests"][-1]["passed"]
    require(not any(test["passed"] for test in data["tests"][:-1])
            and type(row["prompts"]) is int and row["prompts"] == len(data["tests"]) + int(not success)
            and row["status"] == ("ready_for_quick" if success else "next_prompt_only")
            and row["handoff_stage"] == (3 if row["trigger"] else None)
            and (not row["trigger"] or (row["prompts"] == 3 and type(row["handoff_stage"]) is int
                 and isinstance(row["signature"], list) and len(row["signature"]) == 2
                 and all(map(nonempty, row["signature"])))),
            f"{name} conflicting labels")
    return names


def cases(extra: Path | None = None) -> list:
    """Load public regressions first. Reject reuse before passing any input to either version."""
    result, ids, sources, groups = [], set(), set(), {}
    for folder in [DATA] + ([extra] if extra else []):
        labels = json.loads((folder / "labels.json").read_bytes())
        require(isinstance(labels, dict) and labels.keys() == {"schema_version", "cases"}
                and type(labels["schema_version"]) is int and labels["schema_version"] == 1
                and isinstance(labels["cases"], list) and labels["cases"], "invalid labels or version")
        for row in labels["cases"]:
            name = row["id"]
            require(re.fullmatch(r"[\w-]+", name) and name not in ids, "invalid or duplicate id")
            path = folder / "inputs" / f"{name}.json"
            require(path.resolve().is_relative_to(folder.resolve()), f"{name} escaped input")
            raw = path.read_bytes()
            require(hashlib.sha256(raw).hexdigest() == row["sha256"], f"{name} input digest")
            data = json.loads(raw)
            keys = validate(row, data)
            require(folder != DATA or row["group"] == "dev", f"{name} public holdout")
            canonical = hashlib.sha256(json.dumps(data, sort_keys=True).encode()).hexdigest()
            lineage = {s.strip().casefold() for s in row["sources"]} | {canonical}
            require(sources.isdisjoint(lineage), f"{name} source overlap")
            for key in keys | {row["family"]}:
                require(groups.setdefault(key.strip().casefold(), row["group"]) == row["group"],
                        f"{name} group overlap")
            ids.add(name)
            sources.update(lineage)
            result.append((row, raw))
    return result


def child(data):
    """Replay only this input. The two temporary test doubles never dispatch models or commands."""
    work = Path.cwd()
    require(os.getenv("TMPDIR") == str(work) and os.getenv("RSI_HUB_DIR") == str(work / "pool")
            and not (work / "registry").exists(), "expected a fresh temporary archive")
    sys.path.insert(0, str(work))  # Import the extracted rsi_lab, never the reviewer's workspace.
    from rsi_lab.agent import coding

    def offline(event, args):
        if event in ("subprocess.Popen", "os.system", "socket.connect", "socket.getaddrinfo"):
            raise RuntimeError("offline replay only")

    sys.addaudithook(offline)

    def save(path, value):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(value if isinstance(value, str) else json.dumps(
            value, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")

    run = work / "runs/sample"
    for field in ("plan", "diagnosis", "profile", "change"):
        if field in data:
            save(run / f"{field}.json", data[field])
    for rel, value in data.get("pool", {}).items():
        path = (work / "pool" / rel).resolve()
        require(path.is_relative_to(work / "pool"), "invalid history path")
        save(path, value)
    for name in ("local", "rejected", "upstream"):
        save(work / "registry" / f"{name}.json", [])
    save(work / "request.txt", data["task"])
    (work / "rules").mkdir()

    def command(stage, *args):
        return coding.command([run.name, stage, "--prompt", "request.txt", *args], run.parent,
                              {"node_id": "offline", "agent_id": "reader"}, work / "rules")

    if "pool" in data:
        return command("design", "--preview")
    prompts, passed = [], []

    class EndOfInput(Exception):
        pass

    def invoke(folder, stage, prompt, study, timeout):
        require((folder / "prompt.md").read_bytes() == prompt, "prompt archive mismatch")
        prompts.append({"stage": stage, "text": prompt.decode()})
        if len(prompts) > len(data["attempts"]):
            raise EndOfInput
        reply = {"answer": data["attempts"][len(prompts) - 1], "decisions": []}
        save(folder / "reply.json", reply)
        return reply

    def test(cmd, cwd, timeout):
        result = data["tests"][len(passed)]
        passed.append(result["passed"])
        return result.copy()

    with patch.object(coding, "_invoke", invoke), patch.object(coding, "_run_test_cmd", test):
        try:
            status = command("code", "--max-iters", "3", "--test-cmd", "read-record")["loop"]["status"]
        except EndOfInput:
            status = "next_prompt_only"
    return {"prompts": prompts, "test_passed": passed, "status": status}


def git(*args):
    return subprocess.check_output(
        ["git", *args], cwd=ROOT, timeout=WALL_S, stderr=subprocess.PIPE,
        env={"PATH": os.defpath, "GIT_ALLOW_PROTOCOL": "file", "GIT_NO_LAZY_FETCH": "1",
             "GIT_NO_REPLACE_OBJECTS": "1"},
    )


def archives(issue: str) -> tuple[bytes, bytes]:
    old, new = VERSIONS[issue]
    require(git("rev-parse", new + "^1").decode().strip() == old, "version mismatch")
    changed = git("diff", "--name-only", old, new, "--", "rsi_lab").decode().splitlines()
    module = "history" if issue == "194" else "feedback_loop"
    require(changed == ["rsi_lab/agent/coding.py", f"rsi_lab/agent/{module}.py"], "unexpected diff")
    return tuple(git("archive", "--format=tar", rev, "rsi_lab/") for rev in (old, new))


def run_arm(tree: bytes, raw: bytes) -> dict:
    start = time.monotonic()
    with tempfile.TemporaryDirectory() as folder:
        env = {"HOME": folder, "TMPDIR": folder, "PATH": os.defpath, "LC_ALL": "C.UTF-8",
               "RSI_HUB_DIR": f"{folder}/pool", "RSI_NODE_CONFIG": f"{folder}/isolated.json"}
        with tarfile.open(fileobj=io.BytesIO(tree)) as archive:
            archive.extractall(folder, filter="data")
        try:
            proc = subprocess.run(
                [sys.executable, "-I", "-B", "-S", __file__, "--child"],
                cwd=folder, env=env, input=raw, capture_output=True, check=False,
                timeout=max(0.01, WALL_S - time.monotonic() + start),
            )
            result = ({"error": proc.stderr.decode(errors="replace").replace(folder, "<temp>")
                       .replace(str(ROOT), "<repo>")[-800:]} if proc.returncode
                      else {"output": json.loads(proc.stdout)})
        except subprocess.TimeoutExpired:
            result = {"error": "timeout"}
    result["wall_s"] = time.monotonic() - start
    if result["wall_s"] > WALL_S:
        result["error"] = "timeout"
    return result


def retrieval(row, outputs, problems):
    required = set(row["required"])
    allowed = required | set(row["context"])
    refs = []
    for output in outputs:
        history = output["history_refs"]
        ids = {ref["source"] for ref in history}
        if (len(ids) != len(history) or len(ids) > 3 or any(len(r["excerpt"]) > 240 for r in history)
                or json.loads(output["prompt"].splitlines()[-1]) != history):
            problems.append("reference contract")
        refs.append(ids)
    before, after = refs
    lost = sorted((before - after) & required)
    added = sorted((after - before) - allowed)
    if lost or added:
        problems.append("lost or inapplicable source")
    return dict(hits=[len(r & required) for r in refs], denominator=len(required),
                misses=[sorted(required - r) for r in refs], lost=lost,
                added_inapplicable=added, recovered=sorted((after - before) & required))


def feedback(row, data, outputs, problems):
    target = row["handoff_stage"]
    hits, false_triggers, exclusions, gaps = [], [], [], []
    expected = [test["passed"] for test in data["tests"]]
    for output in outputs:
        prompts = output["prompts"]
        if (len(prompts) != row["prompts"] or output["test_passed"] != expected
                or output["status"] != row["status"]):
            problems.append("loop contract")
        hit = false = excluded = gap = 0
        for i, prompt in enumerate(prompts, 1):
            body = prompt["text"].removeprefix(data["task"]).partition("\n\n本轮任务信息")[0]
            if prompt["stage"] != f"code{i}" or len(body) > 3000:
                problems.append("feedback stage or budget")
            if i == 1:
                continue
            tail = data["tests"][i - 2]["output_tail"]
            notice, marker, quoted = body.partition("\n```text\n")
            # At the feedback limit the handoff keeps the exact suffix, prefixed by an ellipsis.
            room = 3000 - len(notice) - len(marker) - len("\n```")
            if i == target and "尝试与来源" in notice and len(tail) > room > 1:
                tail = "…" + tail[-(room - 1):]
            if not marker or quoted != tail + "\n```":
                problems.append("latest evidence lost")
            # A quoted attempt is not the feedback loop's own diagnosis.
            diagnosis = notice.partition("- 尝试与来源")[0]
            excluded += int(any(x in diagnosis for x in ("排除", "已证伪", "根因确定", "已修复")))
            triggered = any(x in notice for x in ("连续失败", "尝试与来源", "/answer.txt"))
            if i != target:
                false += int(triggered)
                continue
            gap = int(triggered and "根因未知" in diagnosis)
            sources = {}
            for attempt_no, answer in enumerate(data["attempts"], 1):
                excerpt = " ".join(answer.strip()[:80].split())
                sources.setdefault(excerpt, []).append(f"code{attempt_no}/answer.txt")
            hit = int(gap and all(word in diagnosis for word in row["signature"])
                      and json.dumps(sources, ensure_ascii=False) in notice)
            if triggered and not hit:
                problems.append("unsupported handoff")
        hits.append(hit)
        gaps.append(gap)
        false_triggers.append(false)
        exclusions.append(excluded)
    if any(false_triggers + exclusions) or hits[1] < hits[0]:
        problems.append("spurious handoff, exclusion or lost handoff")
    for i, (a, b) in enumerate(zip(outputs[0]["prompts"], outputs[1]["prompts"], strict=False), 1):
        if i != target and a != b:
            problems.append("nontrigger prompt changed")
    return dict(hits=hits, denominator=int(bool(target)), gaps=gaps, false_triggers=false_triggers,
                negative_opportunities=row["prompts"] - 1 - int(bool(target)), exclusions=exclusions)


def score(row, data, old, new) -> dict:
    same = old == new
    problems = [] if same or row["trigger"] else ["nontrigger changed"]
    metrics = (retrieval(row, (old, new), problems) if row["issue"] == "194"
               else feedback(row, data, (old, new), problems))
    if row["sample"] == "control" and metrics["hits"][1] != metrics["denominator"]:
        problems.append("missed control")
    return dict(**metrics, same_output=same, problems=problems)


def summarize(rows, issue):
    scored = [r for r in rows if "hits" in r]
    summary = dict(n=len(rows), scored=len(scored), triggers=sum(r["trigger"] for r in rows),
                   denominator=sum(r["denominator"] for r in scored))
    for key in (("hits",) if issue == "194" else ("hits", "false_triggers", "exclusions", "gaps")):
        summary[key] = [sum(r[key][i] for r in scored) for i in range(2)]
    if issue == "194":
        summary["misses"] = [summary["denominator"] - n for n in summary["hits"]]
        summary["added_inapplicable"] = sum(len(r["added_inapplicable"]) for r in scored)
    else:
        summary["negative_opportunities"] = sum(r["negative_opportunities"] for r in scored)
    return summary


def compare(samples) -> dict:
    """Keep paired outputs, including the first error and every skipped case for that issue."""
    report = {}
    for issue, versions in VERSIONS.items():
        results = {}
        reason = ""
        items = [(row, raw) for row, raw in samples if row["issue"] == issue]
        for index, (row, raw) in enumerate(items):
            name = row["id"]
            group = "control" if row["sample"] == "control" else row["group"]
            result = dict(group=group, trigger=row["trigger"], sha256=row["sha256"], status="UNRUN")
            results[name] = result
            if reason:
                continue
            try:
                if index == 0:
                    trees = archives(issue)
                # Alternate arm order without changing which side each score refers to.
                for i in (index % 2, 1 - index % 2):
                    result[("old", "new")[i]] = run_arm(trees[i], raw)
                errors = [result[k]["error"] for k in ("old", "new") if "error" in result[k]]
                if errors:
                    result["problems"] = errors
                else:
                    result.update(score(row, json.loads(raw), result["old"]["output"],
                                        result["new"]["output"]))
                result["status"] = "FAIL" if result["problems"] else "checked"
            except (ValueError, KeyError, TypeError, IndexError, OSError, tarfile.TarError,
                    subprocess.SubprocessError) as exc:
                result.update(status="INVALID", problems=[f"{type(exc).__name__} {exc}"])
            if result["problems"]:
                reason = f"{name} {result['problems'][0]}"
        groups = {key: summarize([r for r in results.values() if r["group"] == key], issue)
                  for key in ("dev", "holdout", "control")}
        if reason:
            decision = "STOP"
        else:
            holdout = groups["holdout"]
            old, new = holdout["hits"]
            if not 0 < holdout["triggers"] < holdout["n"]:
                decision, reason = "INCONCLUSIVE", "need unseen trigger and nontrigger cases"
            elif new <= old:
                decision, reason = "INCONCLUSIVE", "no additional required hit on unseen inputs"
            else:
                decision, reason = "CONTINUE", "additional hit on unseen inputs, offline only"
        report[issue] = dict(versions=versions, cases=results, **groups, decision=decision,
                             reason=reason, false_abandonment=None, repeat_attempts=None,
                             first_fix_round=None, task_cost=None)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--extra", type=Path, help="独立复核者追加的样例目录，保留全部公开回归")
    args = parser.parse_args()
    try:
        report = compare(cases(args.extra))
    except (ValueError, LookupError, TypeError, OSError) as exc:
        parser.error(f"INVALID {exc}")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    if any(item["decision"] == "STOP" for item in report.values()):
        raise SystemExit(2)


if __name__ == "__main__":
    if sys.argv[1:] == ["--child"]:
        print(json.dumps(child(json.load(sys.stdin)), ensure_ascii=False))
    else:
        main()
