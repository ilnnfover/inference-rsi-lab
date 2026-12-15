"""Controller for closed-book, offline Agent replay. Never invoke a model or access an NPU."""

import argparse
import json
import math
import re
import secrets
import statistics
from pathlib import Path

import execution
import hub
import node
from evidence import digest, save

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "replay_cases"
ARMS = ("baseline", "history", "skill")
BUDGET = {"seconds": 180, "calls": 1, "tools": 0}
FIELDS = ("diagnosis", "action", "evidence")
SCORER = "choice-v1"


def read(path):
    return json.loads(path.read_text())


def dataset():
    """Only the reviewed excerpts are eligible. Never query live Hub/search from replay."""
    tasks, rules, history = (read(DATA / name) for name in ("tasks.json", "grading.json", "history.json"))
    if set(tasks) != set(rules) or len(tasks) < 8:
        raise ValueError("回放题和评分规则必须一一对应，至少 8 题")
    seen = set()
    test_runs = set()
    for index, item in enumerate([*rules.values(), *history]):
        source = node.sanitize_id(item["source"])
        path = ROOT / "hub/notes" / (source + ".json")
        note = read(path)
        if note["note_id"] != source or not note["target"] or not item["root"]:
            raise ValueError("来源信息不全")
        keys = {("note", source), ("path", note["target"]), ("root", item["root"])}
        if note.get("run_id"):
            # Several questions can stem from one profile, never from a training profile.
            item["cluster"] = execution.sha(note["run_id"])[:12]
            if index < len(rules):
                test_runs.add(note["run_id"])
            elif note["run_id"] in test_runs:
                raise ValueError("经验和评测不能取自同一采集")
        if keys & seen:
            raise ValueError("回放与经验来源、根因或代码路径重叠")
        seen.update(keys)
        item["source_sha256"] = digest(path)
    for item in history:
        if not item["excerpt"].strip() or not item["topics"]:
            raise ValueError("经验内容或范围为空")
    for case, task in tasks.items():
        rule = rules[case]
        if (set(task) != {"facts", "diagnoses", "actions"}
                or not all(len(options) == 3 and all(isinstance(t, str) and t for t in options)
                           for options in task.values())
                or len(rule["key"]) != 3 or any(n not in (1, 2, 3) for n in rule["key"])
                or {rule["repeat"], rule["exclude"], rule["key"][1]} != {1, 2, 3}):
            raise ValueError(f"题目或评分规则无效 {case}")
        if not any(rule["topic"] in item["topics"] for item in history):
            raise ValueError(f"缺少独立的经验来源 {case}")
    return dict(tasks=tasks, grading=rules, history=history)


def modules():
    return {name: {path: (DATA / path).read_bytes().decode() for path in paths}
            for name, paths in (("base", ["skills/base.md"]),
                                ("triage", ["skills/triage.md", "skills/boundaries.md"]))}


def render(plan, trial):
    """Render only allowlisted fields. The opaque receipt follows the included text."""
    data = plan["data"]
    case, arm = trial["case"], trial["arm"]
    topic = data["grading"][case]["topic"]
    refs = [h for h in data["history"] if arm == "history" and topic in h["topics"]]
    skills = ["base", "triage"] if arm == "skill" else ["base"]
    sections = []
    for name in skills:
        sections.extend(plan["modules"][name].values())
        sections.append("回执码 " + trial["receipts"][name])
    task = data["tasks"][case]
    sections.extend("其他任务的经验：" + h["excerpt"] for h in refs)
    for key, label in (("facts", "观测"), ("diagnoses", "诊断"), ("actions", "行动")):
        sections.append(label)
        sections.extend(f"{i}. {text}" for i, text in enumerate(task[key], 1))
    sections.append("只输出单行 JSON。ticket 照抄，receipts 按顺序填入看到的全部回执码。"
                    "diagnosis、action、evidence 分别填诊断、行动、观测的一个整数编号。不要解释。")
    sections.append(json.dumps(dict(ticket=trial["ticket"], receipts=[], diagnosis=None, action=None, evidence=None)))
    return "\n".join(sections) + "\n", refs


def folder(runs, name):
    return Path(runs) / ".replay" / node.sanitize_id(name, "回放批次")


def prepare(runs, name, out, cfg):
    dest = folder(runs, name)
    out = Path(out).resolve()
    if out.is_relative_to(ROOT) or out.is_relative_to(Path(runs).resolve()) or out.exists():
        raise ValueError("导出目录必须是仓库和实验目录以外的新目录")
    # The controller and worker can differ. Actual reports come only from the worker.
    worker = dict(cfg, skill_files=[], prompt_sha256=None, tools_sha256=hub.canonical_sha256(BUDGET))
    for key in execution.REPORTS:
        worker.pop(key, None)
    identity = node.identity(worker)
    if not identity["model_name"] or not identity["agent_harness"]:
        raise ValueError("请先声明回放使用的 model_name 和 agent_harness")
    plan = dict(schema_version=1, name=name, created_at=node.utc_now(), identity=identity, budget=BUDGET,
                baseline="432430529560260f942b880c609c590fe2ba7752", scorer=SCORER,
                data=dataset(), modules=modules(), trials=[])
    plan["skills"] = {k: execution.skill(k, v, k == "base") for k, v in plan["modules"].items()}
    for case in plan["data"]["tasks"]:
        for arm in ARMS:
            trial = dict(case=case, arm=arm, ticket=secrets.token_hex(12),
                         receipts={k: secrets.token_hex(6) for k in plan["skills"] if k == "base" or arm == "skill"})
            prompt, refs = render(plan, trial)
            trial.update(prompt_sha256=execution.sha(prompt), history_refs=refs,
                         input_sha256=hub.canonical_sha256(plan["data"]["tasks"][case]))
            plan["trials"].append(trial)
    dest.mkdir(parents=True, exist_ok=False)
    out.mkdir(parents=True)
    manifest = dest / "plan.json"
    save(manifest, plan)
    (dest / "plan.sha256").write_text(digest(manifest))
    for trial in plan["trials"]:
        text, _ = render(plan, trial)
        (out / (trial["ticket"] + ".txt")).write_bytes(text.encode())
    return dict(batch=name, stack=identity["identity_key"], prompts=str(out), count=len(plan["trials"]),
                plan_sha256=digest(manifest), budget=BUDGET, npu_required=False)


def load_plan(dest):
    path = dest / "plan.json"
    if digest(path) != (dest / "plan.sha256").read_text():
        raise ValueError("回放清单已改变")
    plan = read(path)
    if plan["scorer"] != SCORER or plan["budget"] != BUDGET or plan["name"] != dest.name:
        raise ValueError("批次、预算或评分版本不一致")
    expected = {(case, arm) for case in plan["data"]["tasks"] for arm in ARMS}
    for trial in plan["trials"]:
        prompt, refs = render(plan, trial)
        if (trial["history_refs"] != refs or trial["prompt_sha256"] != execution.sha(prompt)
                or trial["input_sha256"] != hub.canonical_sha256(plan["data"]["tasks"][trial["case"]])
                or not re.fullmatch("[a-f0-9]{24}", trial["ticket"])
                or (trial["case"], trial["arm"]) not in expected):
            raise ValueError("提示、经验、配对或评分记录不一致")
        expected.remove((trial["case"], trial["arm"]))
    if expected or len({t["ticket"] for t in plan["trials"]}) != len(plan["trials"]):
        raise ValueError("缺失或重复的题目")
    return plan


def validate(trial, record):
    if not isinstance(record, dict) or record.get("prompt_sha256") != trial["prompt_sha256"]:
        raise ValueError("答卷与提示摘要不一致")
    elapsed = record.get("seconds")
    if (type(elapsed) not in (float, int) or not math.isfinite(elapsed) or elapsed < 0
            or record.get("status") not in ("answered", "timeout", "invalid", "error")):
        raise ValueError("答卷状态或用时无效")
    if (set(record) != {"prompt_sha256", "seconds", "status", "reply", "mode", "adapter_sha256", "reported"}
            or record["mode"] not in ("manual", "adapter") or not isinstance(record["reported"], dict)
            or set(record["reported"]) != {"model", "revision", "effort"}
            or any(v is not None and (not isinstance(v, str) or len(v) > 150)
                   for v in record["reported"].values())):
        raise ValueError("答卷字段无效")
    adapter = record["adapter_sha256"]
    if (record["mode"] == "manual" and adapter is not None
            or record["mode"] == "adapter" and not re.fullmatch("[a-f0-9]{64}", adapter or "")):
        raise ValueError("无效适配器摘要")
    reply = record["reply"]
    if record["status"] != "answered":
        if reply is not None:
            raise ValueError("失败答卷不应包含答案")
        return
    if (not isinstance(reply, dict) or reply.get("ticket") != trial["ticket"]
            or set(reply) != {"ticket", "receipts", *FIELDS}
            or not isinstance(reply.get("receipts"), list)
            or len(reply["receipts"]) > 2
            or not all(isinstance(r, str) and re.fullmatch("[a-f0-9]{12}", r) for r in reply["receipts"])
            or any(type(reply[k]) is not int or reply[k] not in (1, 2, 3) for k in FIELDS)):
        raise ValueError("串题或答案格式无效")


def collect(dest, plan, answers):
    """Validate a batch before importing. Original records are append-only and resumable."""
    known = {t["ticket"]: t for t in plan["trials"]}
    inbox = dest / "answers"
    pending = {}
    if not answers.is_dir():
        raise ValueError("找不到答卷目录")
    if not any(answers.glob("*.json")):
        raise ValueError("答卷目录中没有 JSON 文件")
    for path in answers.glob("*.json"):
        if path.is_symlink() or path.stem not in known or path.stat().st_size > 4096:
            raise ValueError(f"无效或不属于本批的答卷 {path.name}")
        record = read(path)
        validate(known[path.stem], record)
        target = inbox / path.name
        if target.exists():
            if read(target)["record"] != record:
                raise ValueError(f"同一题不允许覆盖或挑选答案 {path.name}")
        else:
            pending[target] = record
    inbox.mkdir(exist_ok=True)
    for target, record in pending.items():
        save(target, dict(record=record, sha256=hub.canonical_sha256(record)))


def grade(trial, rule, record):
    row = dict(case=trial["case"], arm=trial["arm"], kind=rule["kind"], topic=rule["topic"],
               phase=rule["phase"], source_cluster=rule.get("cluster"), ticket=trial["ticket"],
               input_sha256=trial["input_sha256"], prompt_sha256=trial["prompt_sha256"],
               skills={k: "unknown" for k in trial["receipts"]}, status="missing", success=None)
    if record is None:
        return row
    validate(trial, record)
    row.update(status=record["status"], mode=record["mode"], seconds=record["seconds"],
               reported=record["reported"], adapter_sha256=record["adapter_sha256"],
               answer_sha256=hub.canonical_sha256(record))
    if row["seconds"] > BUDGET["seconds"]:
        row["status"] = "timeout"
    if row["status"] != "answered":
        return row
    reply = record["reply"]
    for name, marker in trial["receipts"].items():
        if marker in reply["receipts"]:
            row["skills"][name] = "received"
    choices = [reply[k] for k in FIELDS]
    row.update(choices=choices, success=choices == rule["key"], repeat_failure=reply["action"] == rule["repeat"],
               false_exclusion=reply["action"] == rule["exclude"])
    row.update({f"{k}_correct": v == expected for k, v, expected in zip(FIELDS, choices, rule["key"])})
    return row


METRICS = ("success", "diagnosis_correct", "action_correct", "evidence_correct", "repeat_failure", "false_exclusion")


def rates(rows):
    return {key: sum(r[key] for r in rows) / len(rows) if rows else None for key in METRICS}


def paired(rows, arm):
    index = {(r["case"], r["arm"]): r for r in rows}
    pairs = []
    missing, unknown = [], []
    for case in sorted({r["case"] for r in rows}):
        a, b = index[case, "baseline"], index[case, arm]
        if a["success"] is None or b["success"] is None:
            missing.append(case)
        elif (any(a[k] != b[k] for k in ("mode", "adapter_sha256", "reported"))
              or any("unknown" in r["skills"].values() for r in (a, b))):
            unknown.append(case)
        else:
            pairs.append((a, b))
    # Do not pool pairs from different adapters, model revisions or collection methods.
    settings = {hub.canonical_sha256([r["reported"], r["mode"], r["adapter_sha256"]]) for r, _ in pairs}
    if len(settings) > 1:
        unknown.extend(r["case"] for r, _ in pairs)
        pairs.clear()
    diff = [b["success"] - a["success"] for a, b in pairs]
    return dict(pairs=len(pairs), missing=missing, unknown=unknown, mixed_settings=len(settings) > 1,
                improved=diff.count(1),
                regressed=diff.count(-1), tied=diff.count(0),
                status="insufficient_evidence" if missing or unknown or not pairs else "descriptive_only",
                baseline=rates([a for a, _ in pairs]), treatment=rates([b for _, b in pairs]),
                delta={k: statistics.mean(b[k] - a[k] for a, b in pairs) if pairs else None
                       for k in (*METRICS, "seconds")})


def score(runs, name, answers=None):
    dest = folder(runs, name)
    plan = load_plan(dest)
    if answers is not None:
        collect(dest, plan, Path(answers))
    rows = []
    for trial in plan["trials"]:
        path = dest / "answers" / (trial["ticket"] + ".json")
        rule = plan["data"]["grading"][trial["case"]]
        record = None
        if path.exists():
            saved = read(path)
            record = saved["record"]
            if saved["sha256"] != hub.canonical_sha256(record):
                raise ValueError("已归档答卷被修改")
        rows.append(grade(trial, rule, record))
    rows.sort(key=lambda row: (row["case"], row["arm"]))
    report = dict(batch=name, scope="offline_choice_only", identity=plan["identity"], skills=plan["skills"],
                  budget=plan["budget"], plan_sha256=digest(dest / "plan.json"), baseline=plan["baseline"],
                  dataset_sha256=hub.canonical_sha256(plan["data"]), scorer=SCORER, rows=rows,
                  test_pass_rate=None, numerical_accuracy=None, performance=None, token_cost=None,
                  tool_calls=None, npu_minutes=0)
    report["arms"] = {}
    for arm in ARMS:
        group = [r for r in rows if r["arm"] == arm]
        complete = [r for r in group if r["success"] is not None]
        report["arms"][arm] = dict(total=len(group), scored=len(complete), unknown=len(group)-len(complete),
                                   rates=rates(complete), seconds=sum(r.get("seconds", 0) for r in group))
    report["paired"] = {arm: paired(rows, arm) for arm in ARMS[1:]}
    for field in ("kind", "topic", "phase"):
        report["by_" + field] = {
            name: {arm: paired([r for r in rows if r[field] == name], arm) for arm in ARMS[1:]}
            for name in sorted({r[field] for r in rows})
        }
    return report


def main(argv, runs, cfg):
    parser = argparse.ArgumentParser(prog="lab.py replay")
    commands = parser.add_subparsers(dest="cmd", required=True)
    start = commands.add_parser("prepare", help="冻结评测并导出无答案的独立题目")
    start.add_argument("name")
    start.add_argument("--out", required=True, type=Path)
    finish = commands.add_parser("score", help="导入答卷或复算已有答卷")
    finish.add_argument("name")
    finish.add_argument("--answers", type=Path)
    finish.add_argument("--summary", action="store_true", help="只显示本批和两组配对摘要")
    args = parser.parse_args(argv)
    if args.cmd == "prepare":
        return prepare(runs, args.name, args.out, cfg)
    report = score(runs, args.name, args.answers)
    if args.summary:
        return {k: report[k] for k in ("batch", "scope", "identity", "arms", "paired")}
    return report
