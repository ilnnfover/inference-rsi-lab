import json
import os
import subprocess
from types import SimpleNamespace

import pytest

from rsi_lab.lab import optimize as opt
from tests.test_r11_plan import trace


@pytest.fixture
def job(tmp_path, monkeypatch):
    profile = trace(tmp_path)
    for rank in profile["ranks"].values():
        rank["gate"] = []
    out = tmp_path / "runs" / "day"
    monkeypatch.setattr(opt.lab, "RUNS", out.parent)
    monkeypatch.setattr(opt, "snapshot", lambda args: ("base", "0,1", profile, None))
    monkeypatch.setattr(opt.node, "inspect_locks", lambda path: {})
    monkeypatch.setattr(opt.subprocess, "check_output", lambda *a, **kw: "feature\n")
    args = [profile["run"], "--out", str(out), "--execute", "--duration", "1h"]

    def reply(prompt, seconds, execute, devices, model):
        assert devices == "0,1"
        assert "r11 inspect" in prompt and "rsi_ops" in prompt
        assert "vllm-hust-rsi-ops" in prompt and "禁止自动发布" in prompt
        assert "停止条件" in prompt and "源码对照" in prompt
        if "已安排独立写作" in prompt:
            assert "不写完整成稿" in prompt and "完整 evidence.md" not in prompt
        else:
            assert (
                "结论先行" in prompt
                and "编号章节" in prompt
                and "docs/experiment-guide.md" in prompt
            )
        assert execute and 0 < seconds <= 2700
        folder = sorted(out.glob("round-*"))[-1]
        (folder / "evidence.md").write_text("example")
        if "001" in folder.name:
            return json.dumps(
                dict(state="pilot", summary="probe", native_us=4, gain_us=2, noise_us=1)
            )
        return json.dumps(dict(state="done", summary="confirmed"))

    monkeypatch.setattr(
        opt,
        "choose",
        lambda plan, *a: dict(
            selected=["0"],
            cards={"0": plan["plan"][0]},
            reason="verified",
            proposals={"0": "idea"},
            independent={"0": "test"},
        ),
    )
    monkeypatch.setattr(opt, "invoke", reply)
    return SimpleNamespace(
        out=out,
        args=args,
        profile=profile,
        run=lambda *extra: opt.main(args + list(extra)),
        state=lambda: json.loads((out / "state.json").read_text()),
    )


def test_preview_and_review(job):
    assert opt.main(job.args[:1])["plan"][0]["target"] == "mat"
    assert opt.main(job.args[:1] + ["--review"])["selection"]["selected"] == ["0"]
    assert not job.out.exists()


def test_no_dev_on_veto(job, monkeypatch):
    monkeypatch.setattr(opt, "choose", lambda *a: dict(selected=[], reason="insufficient"))
    assert job.run()["status"] == "veto"
    assert not job.state()["rounds"]


def test_resume(job):
    assert job.run()["status"] == "exhausted"
    state = job.state()
    assert [r["action"] for r in state["rounds"]] == ["probe", "confirm"]
    report = (job.out / "REPORT.md").read_text()
    assert "confirmed" in report and "2 轮 · 1 个方向" in report
    assert "4 | 2 | 1 | 超过波动" in report and "执行秒数" in report
    assert "round-001/evidence.md" in report and "round-002/selection.json" in report
    assert "round-001" not in report.split("## 逐轮对照")[0]
    assert job.run("--resume")["rounds"] == 2
    assert job.state()["deadline"] == state["deadline"]
    with pytest.raises(FileExistsError):
        job.run()
    job.profile["physical"] = [3, 4]
    with pytest.raises(ValueError, match="恢复"):
        job.run("--resume")


def test_busy_and_expiry(job, monkeypatch):
    monkeypatch.setattr(opt.node, "inspect_locks", lambda path: {"1": {}})
    assert job.run("--card-minutes", "10")["status"] == "busy"
    assert job.state()["deadline"] - opt.time.time() <= 300
    now = job.state()["deadline"]
    monkeypatch.setattr(opt.time, "time", lambda: now)
    assert job.run("--card-minutes", "10", "--resume")["status"] == "budget"


def test_no_fake_success(job, monkeypatch):
    monkeypatch.setattr(opt, "invoke", lambda *a, **kw: '{"state":"done","summary":"no evidence"}')
    assert job.run()["status"] == "error"
    assert len(job.state()["rounds"]) == 2 and not job.state()["trials"]


def test_interrupted(job, monkeypatch):
    def stop(*args, **kwargs):
        raise KeyboardInterrupt

    with monkeypatch.context() as mp:
        mp.setattr(opt, "invoke", stop)
        with pytest.raises(KeyboardInterrupt):
            job.run()
    assert job.run("--resume")["rounds"] == 2
    assert job.state()["rounds"][0]["state"] == "interrupted"


def test_cli_timeout(tmp_path, monkeypatch):
    tool = tmp_path / "codebuddy"
    tool.write_text("#!/bin/sh\nsleep 30\n")
    tool.chmod(0o700)
    monkeypatch.setenv("PATH", str(tmp_path) + ":" + os.environ["PATH"])
    with pytest.raises(subprocess.TimeoutExpired):
        opt.invoke("timeout", 0.1, execute=False)


def test_model_review_resume(job, monkeypatch):
    calls = []

    def fake(prompt, seconds, execute, model, **kwargs):
        calls.append((model, execute))
        if execute:
            folder = job.out / "round-001"
            (folder / "evidence.md").write_text("checked")
            (folder / "op.py").write_text("x = 2")
            (folder / "private.bin").write_text("secret")
            return '{"state":"done","summary":"negative"}'
        assert str(job.out) not in prompt
        assert "x = 2" in prompt and "secret" not in prompt
        if len(calls) == 2:
            return "bad result"
        return '{"verdict":"pass","summary":"confirmed"}'

    monkeypatch.setattr(opt, "invoke", fake)
    review = ("--review-model", "glm-5.3-flash")
    assert job.run(*review)["status"] == "review_pending"
    assert not job.state()["trials"]
    with pytest.raises(ValueError, match="恢复"):
        job.run("--resume")
    assert job.run(*review, "--resume")["status"] == "exhausted"
    assert calls == [(opt.MODEL, True), ("glm-5.3-flash", False), ("glm-5.3-flash", False)]
    assert job.state()["trials"]["mat"]["state"] == "done"


@pytest.mark.parametrize("verdict,count", [("revise", 2), ("blocked", 1)])
def test_reviewer_stops(job, monkeypatch, verdict, count):
    def fake(prompt, seconds, execute, model, **kwargs):
        if not execute:
            return json.dumps(dict(verdict=verdict, summary="fix precision"))
        assert model == "deepseek-v4-pro"
        folder = sorted(job.out.glob("round-*"))[-1]
        if folder.name == "round-002":
            assert "fix precision" in prompt
        (folder / "evidence.md").write_text("results")
        return '{"state":"done","summary":"done"}'

    monkeypatch.setattr(opt, "invoke", fake)
    result = job.run("--model", "deepseek-v4-pro", "--review-model", "glm-5.3-flash")
    assert result["status"] == "blocked" and result["rounds"] == count
    assert not job.state()["trials"]


def test_strict_review_and_no_shell(tmp_path, monkeypatch):
    (tmp_path / "evidence.md").write_text("example")

    def fake(prompt, seconds, execute, model):
        assert not execute and model == "glm-5.3-flash"
        return 'I ran Bash\n{"verdict":"pass","summary":"ok"}'

    monkeypatch.setattr(opt, "invoke", fake)
    with pytest.raises(ValueError):
        opt.review_round(tmp_path, {}, "glm-5.3-flash", opt.time.time() + 60)


def test_blocked_without_evidence(job, monkeypatch):
    monkeypatch.setattr(
        opt, "invoke", lambda *a, **kw: '{"state":"blocked","summary":"permission denied"}'
    )
    assert job.run("--review-model", "glm-5.3-flash")["status"] == "blocked"
    assert not job.state()["trials"]


def test_bad_selection_stops_before_development(job, monkeypatch):
    def bad(*args):
        raise ValueError("invalid review")

    monkeypatch.setattr(opt, "choose", bad)
    assert opt.main(job.args[:1] + ["--review"])["status"] == "selection_pending"
    assert job.run()["status"] == "selection_pending"
    assert job.state()["rounds"] == []


def test_import_pilots_and_resume(job, monkeypatch):
    profile_id = opt.main(job.args[:1])["profile_id"]
    path = job.out.parent.parent / "history.json"
    trial = dict(state="pilot", source="local note", native_us=10, gain_us=3, noise_us=1)

    def save(key):
        path.write_text(json.dumps(dict(profile_id=key, trials={"mat": trial})))

    extra = ("--history", str(path))
    path.write_text(json.dumps(dict(profile_id=profile_id)))
    with pytest.raises(ValueError, match="窗口"):
        job.run(*extra)
    save("wrong")
    with pytest.raises(ValueError, match="窗口"):
        job.run(*extra)
    assert not job.out.exists()
    save(profile_id)
    preview = opt.main(job.args[:1] + list(extra))["plan"][0]
    assert preview["action"] == "confirm" and preview["net_exposure_us"] == 2.6

    def reply(prompt, *args, **kwargs):
        assert "local note" in prompt
        (job.out / "round-001" / "evidence.md").write_text("confirm")
        return json.dumps(dict(state="done", summary="ok"))

    monkeypatch.setattr(opt, "invoke", reply)
    assert job.run(*extra)["rounds"] == 1
    assert job.state()["rounds"][0]["action"] == "confirm"
    exported = job.out / "history.json"
    assert not opt.main(job.args[:1] + ["--history", str(exported)])["plan"]
    assert job.run(*extra, "--resume")["rounds"] == 1
    trial["gain_us"] = 1
    save(profile_id)
    with pytest.raises(ValueError, match="恢复"):
        job.run(*extra, "--resume")
    assert not opt.main(job.args[:1] + list(extra))["plan"]


def test_pilot_cannot_be_displaced_or_leak_path(monkeypatch):
    from rsi_lab.lab import selection

    monkeypatch.setattr(selection, "select", lambda items, *args: items)
    queue = [dict(action="confirm", source="private", target="a"), dict(action="probe", target="b")]
    assert opt.choose({"plan": queue}, SimpleNamespace(model="m", review_model="r"), 42) == [
        dict(action="confirm", target="a")
    ]


def test_multiple_imported_pilots_get_distinct_reviews(job, monkeypatch):
    job.profile["runtime"]["mod"] = {"id": "gate"}
    for rank in job.profile["ranks"].values():
        rank["gate"] = [dict(op="gate", rows=8, count=1, median_us=5)]
    profile_id = opt.main(job.args[:1])["profile_id"]
    path = job.out.parent.parent / "history.json"
    trial = dict(state="pilot", source="prior", native_us=10, gain_us=3, noise_us=1)
    path.write_text(
        json.dumps(
            dict(profile_id=profile_id, trials={"mat": dict(trial, cost=20), "gate@8": trial})
        )
    )
    calls = []

    def reply(prompt, *args, **kwargs):
        folder = sorted(job.out.glob("round-*"))[-1]
        calls.append(json.loads((folder / "selection.json").read_text())["cards"]["0"]["target"])
        (folder / "evidence.md").write_text("independent")
        return json.dumps(dict(state="done", summary="confirmed"))

    monkeypatch.setattr(opt, "invoke", reply)
    assert job.run("--history", str(path))["status"] == "exhausted"
    assert calls == ["gate@8", "mat"]


def test_review_time_consumes_imported_budget(job, monkeypatch):
    path = job.out.parent.parent / "history.json"
    trial = dict(state="pilot", source="prior", native_us=10, gain_us=3, noise_us=1, cost=10)
    path.write_text(
        json.dumps(dict(profile_id=opt.main(job.args[:1])["profile_id"], trials={"mat": trial}))
    )
    select = opt.choose

    def slow(*args):
        deadline = job.state()["deadline"]
        monkeypatch.setattr(opt.time, "time", lambda: deadline - 200)
        return select(*args)

    monkeypatch.setattr(opt, "choose", slow)
    assert job.run("--history", str(path))["status"] == "budget"
    assert not job.state()["rounds"]


@pytest.mark.parametrize("gain", [1, 2])
def test_no_review_for_noise(job, monkeypatch, gain):
    def invoke(prompt, seconds, execute, **kwargs):
        assert execute
        (job.out / "round-001/evidence.md").write_text("below noise")
        return json.dumps(
            dict(state="pilot", native_us=10, gain_us=gain, noise_us=2, summary="low")
        )

    monkeypatch.setattr(opt, "invoke", invoke)
    assert job.run("--review-model", "glm-5.3-flash")["status"] == "exhausted"
    assert job.state()["trials"]["mat"]["gain_us"] == gain
    assert job.state()["rounds"][0]["review"] == "未超过噪声，跳过审查"


def test_review_expiry_is_terminal(job, monkeypatch):
    now = [opt.time.time()]
    monkeypatch.setattr(opt.time, "time", lambda: now[0])

    def invoke(prompt, seconds, execute, **kwargs):
        if execute:
            (job.out / "round-001/evidence.md").write_text("done")
            return '{"state":"done","summary":"done"}'
        now[0] += 3601
        raise subprocess.TimeoutExpired("review", seconds)

    monkeypatch.setattr(opt, "invoke", invoke)
    args = ("--review-model", "glm-5.3-flash")
    assert job.run(*args)["status"] == "budget"
    monkeypatch.setattr(opt, "invoke", lambda *a, **kw: pytest.fail("expired"))
    assert job.run(*args, "--resume")["status"] == "budget"
    assert not job.state()["trials"]


def test_error_does_not_reset_revision_limit(job, monkeypatch):
    def invoke(prompt, seconds, execute, **kwargs):
        if not execute:
            return '{"verdict":"revise","summary":"fix"}'
        folder = sorted(job.out.glob("round-*"))[-1]
        if folder.name == "round-002":
            return "invalid"
        (folder / "evidence.md").write_text("test")
        return '{"state":"done","summary":"done"}'

    monkeypatch.setattr(opt, "invoke", invoke)
    result = job.run("--review-model", "glm-5.3-flash")
    assert result["status"] == "blocked" and result["rounds"] == 3
    assert not job.state()["trials"]


def test_report_reading_and_pending_results(job):
    job.run()
    state = job.state()
    row = state["rounds"][0]
    row.update(target="x|y", gain_us=1)
    state["rounds"] = [dict(row, dir=f"round-{i:03}", target=str(i)) for i in range(1, 5)]
    state["rounds"].append(dict(row, dir="round-005", state="unreviewed", gain_us=2.345))
    report = opt.render(state)
    assert report.split("## 各方向最新结论")[0].count("/evidence.md)") == 3
    assert "到期未审结" in report and "2.345" not in report
    assert "未超过波动" in report and r"x\|y" in report
    assert "不代表验收通过" in report
    state["rounds"] = []
    assert "暂无实验轮次" in opt.render(state)


def test_findings_flow_to_report_only(job, monkeypatch):
    original = opt.invoke

    def reply(*args, **kwargs):
        result = json.loads(original(*args, **kwargs))
        if result["state"] == "done":
            result["finding"] = dict(
                result="confirmed", correct=True, metric="tpot", gain_pct=4.8, noise_pct=1.2
            )
        return json.dumps(result)

    monkeypatch.setattr(opt, "invoke", reply)
    job.run()
    state = job.state()
    assert "finding" not in json.loads((job.out / "history.json").read_text())["trials"]["mat"]
    report = (job.out / "REPORT.md").read_text()
    assert "复验通过（自报） | 通过 | 后续每词元耗时 | 4.8% | 1.2%" in report
    for i, status in enumerate(["failed", "error", "blocked"], 3):
        state["rounds"].append(dict(dir=f"round-{i:03}", target=status, state=status))
    picks = opt.render(state).split("## 各方向最新结论")[0]
    assert picks.index("round-002") < picks.index("round-003") < picks.index("round-005")
    state["rounds"][-1]["target"] = "mat"
    assert "复验通过" not in opt.render(state)


@pytest.mark.parametrize(
    "state,result,gain,expected",
    [
        ("done", "low_gain", 1, "低收益终止"),
        ("failed", "regression", -2, "性能退化"),
        ("blocked", "incorrect", 0, "正确性失败"),
        ("done", "confirmed", 1, "未分类"),
        ("done", "confirmed", True, "未分类"),
        ("done", "confirmed", float("nan"), "未分类"),
        ("done", "confirmed", None, "未分类"),
    ],
)
def test_finding_boundaries(job, state, result, gain, expected):
    job.run()
    saved = job.state()
    row = saved["rounds"][-1]
    row.update(
        state=state,
        finding=dict(result=result, gain_pct=gain, metric="chain", noise_pct=1, correct=True),
    )
    assert expected in opt.render(saved)
    assert "复验通过" not in opt.render(saved)


def test_pending_finding_never_promoted(job):
    job.run()
    saved = job.state()
    row = saved["rounds"][-1]
    row.update(
        candidate={"state": "done"},
        summary="claimed 9.87%",
        finding=dict(result="confirmed", metric="kernel", gain_pct=9.87, noise_pct=1, correct=True),
    )
    for status in ["revise", "reviewing", "blocked", "unreviewed"]:
        row["state"] = status
        report = opt.render(saved)
        assert "9.87" not in report and "复验通过" not in report
    row.update(state="done", action="probe")
    assert "复验通过" not in opt.render(saved)


def test_article_and_private_checklist():
    from rsi_lab.lab.learning import QUESTIONS, checklist, coverage
    from rsi_lab.paths import ROOT

    guide = (ROOT / "docs/experiment-guide.md").read_text()
    policy = (ROOT / "docs/reporting.md").read_text()
    first, *sections = guide.split("\n## ")
    assert "> **实验结论**" in first and "实验环境" in first
    assert [part.split(".", 1)[0] for part in sections] == list("1234567")
    assert "```mermaid" in sections[0] and "```python" in sections[2]
    assert "**保持关闭**" in sections[-1] and "尚未验证" in sections[-1]
    assert set(QUESTIONS) == set(range(1, 11))
    assert all(f"Q{n} " in checklist() for n in QUESTIONS)
    assert not any(label in guide for label in ("### Q", "回答：", "依据：", "缺口：", "```json"))
    refs, reply = [json.loads(part.split("```")[0]) for part in policy.split("```json\n")[1:]]
    assert set(coverage(guide, refs["refs"])) == {"Q7", "Q10"}
    assert opt.finding(reply, "confirm") == reply["finding"]


def test_gate_example_uses_archived_pairs():
    from statistics import median

    from rsi_lab.paths import ROOT

    docs = (ROOT / "docs/experiment-guide.md").read_text()
    gate = ROOT / "examples/r11_gate"
    evidence = json.loads((gate / "evidence.json").read_text())
    table = docs.split("### 4.2")[1].split("## 5.")[0].replace("**", "").replace("−", "-")
    for group, n, label in [
        ("on", 8, "8"),
        ("on", 24, "24"),
        ("on", 32, "32"),
        ("fallback_recheck", 48, "48（回退，第一轮）"),
        ("fallback_recheck", 48, "48（回退，第二轮）"),
    ]:
        gains = []
        for card in sorted(evidence[group], key=lambda c: c["shard"]):
            pairs = [sample["ab"] for sample in card["results"] if sample["n"] == n]
            ab = pairs[1 if "第二轮" in label else 0]
            assert len(ab) == 8
            gains.append(median(1 - b / a for a, b in ab))
        assert f"| {label} | {gains[0]:+.2%} | {gains[1]:+.2%} |" in table
    screen = json.loads((gate / "screen.json").read_text())
    for rank in ("0", "1"):
        op = next(x for x in screen["matched"][rank] if x["rows"] == 24)
        native, measured = op["native_us"], op["median_us"]
        assert (
            f"| Rank {rank} | {native:.2f} μs | {measured:.2f} μs | **{1 - measured / native:.2%}** |"
            in docs
        )
    assert screen["schedule_changed"] and screen["service_gain"] is None


def test_quote_locations_ignore_form_and_placeholders():
    from rsi_lab.lab.learning import coverage

    phrase = "先后顺序改变后，差异也随之反转。"
    refs = {"Q2": phrase, "Q7": "这段文字从未出现过", "Q8": "待补待补待补待补"}
    assert coverage(phrase, refs) == {"Q2": 1}
    assert coverage(f"# 自选标题\n\n正文。{phrase}", refs) == {"Q2": 3}
    assert coverage(f"{phrase}\n{phrase}", refs) == {}
    assert coverage(f"# {phrase}\n```\n{phrase}\n```\n待补待补待补待补", refs) == {}
    assert coverage(phrase, None) == {}
    assert coverage(phrase, {"Q11": phrase, "Q1": []}) == {}


def test_free_prose_roundtrip(job, monkeypatch):
    from rsi_lab.lab.learning import checklist

    phrase = "回退时仍然执行原生乘法，差异出现在整段计时里。"

    def reply(prompt, *args, **kwargs):
        if kwargs["execute"]:
            assert "原样使用以下标题" not in prompt
            assert checklist() not in prompt
            (job.out / "round-001" / "evidence.md").write_text(phrase)
            return json.dumps(dict(state="done", summary="先查上下游", refs={"Q1": phrase}))
        assert checklist() in prompt
        return json.dumps(dict(verdict="pass", summary="范围明确", refs={"Q8": phrase}))

    monkeypatch.setattr(opt, "invoke", reply)
    args = ("--review-model", "glm")
    job.run(*args)
    report = (job.out / "REPORT.md").read_text()
    assert "round-001/evidence.md" in report and "先查上下游" in report
    assert all(word not in report for word in ("Q1", "分层阅读", "十问", phrase))
    assert "coverage" not in (job.out / "history.json").read_text()
    row = job.state()["rounds"][0]
    assert row["coverage"] == {"Q1": 1}
    assert row["review_coverage"] == {"Q8": 1}
    job.run(*args, "--resume")
    assert (job.out / "REPORT.md").read_text() == report
    legacy = job.state()
    legacy["rounds"][0]["coverage"] = {"1": "待核"}
    assert opt.render(legacy) == report


def article_session(job, monkeypatch, verdicts):
    calls = []
    original = opt.invoke

    def reply(prompt, seconds, execute, model, **kwargs):
        if execute:
            result = json.loads(original(prompt, seconds, execute, kwargs["devices"], model))
            if result["state"] == "done":
                folder = job.out / "round-002"
                (folder / "op.py").write_text("def run(): return 42")
                (folder / "raw.bin").write_text("RAW_SECRET")
                (folder / "evidence.md").write_text("复验原始记录，耗时降低 4.8%，波动 1.2%。")
                result["finding"] = dict(
                    result="confirmed", correct=True, metric="chain", gain_pct=4.8, noise_pct=1.2
                )
            return json.dumps(result)
        if "cwd" not in kwargs:
            return '{"verdict":"pass","summary":"实验核对通过"}'
        assert 0 < seconds <= 600 and not list(kwargs["cwd"].iterdir())
        assert "devices" not in kwargs
        assert "RAW_SECRET" not in prompt and str(job.out) not in prompt
        assert "复验原始记录" in prompt and "def run()" in prompt
        if "独立技术写作" in prompt:
            calls.append("write")
            assert model == opt.MODEL
            if calls.count("write") > 1:
                assert ("解释回退" in prompt or "请精简" in prompt) and "第 1 稿" in prompt
            return f"# 测量报告\n第 {calls.count('write')} 稿。局部耗时下降 4.8%。[实验原件](evidence.md)"
        assert "独立审稿" in prompt and model == "glm" and "Q10" in prompt
        calls.append("review")
        verdict = verdicts.pop(0)
        if verdict == "timeout":
            raise subprocess.TimeoutExpired("review", seconds)
        if verdict == "interrupt":
            raise KeyboardInterrupt
        return json.dumps({"verdict": verdict, "summary": "解释回退"})

    monkeypatch.setattr(opt, "invoke", reply)
    return calls


def test_auto_article_rewrite(job, monkeypatch):
    calls = article_session(job, monkeypatch, ["revise", "pass"])
    result = job.run("--review-model", "glm")
    assert calls == ["write", "review", "write", "review"]
    assert result["articles"] == {"round-002": "approved"}
    folder = job.out / "round-002"
    assert "第 2 稿" in (folder / "article.md").read_text()
    assert (folder / "evidence.md").read_text().startswith("复验原始记录")
    assert "round-002/article.md" in (job.out / "REPORT.md").read_text()
    assert "article" not in json.loads((job.out / "history.json").read_text())["trials"]["mat"]
    assert job.run("--review-model", "glm", "--resume")["rounds"] == 2
    assert len(calls) == 4


@pytest.mark.parametrize("verdicts", [["blocked"], ["revise", "revise"]])
def test_manual_review_never_published(job, monkeypatch, verdicts):
    calls = article_session(job, monkeypatch, list(verdicts))
    result = job.run("--review-model", "glm")
    assert len(calls) == len(verdicts) * 2
    assert result["articles"] == {"round-002": "manual"}
    assert (job.out / "round-002/article-draft.md").exists()
    assert not (job.out / "round-002/article.md").exists()
    assert "round-002/article.md" not in (job.out / "REPORT.md").read_text()
    assert job.state()["trials"]["mat"]["state"] == "done"


@pytest.mark.parametrize("cause", ["timeout", "interrupt"])
def test_articles_only_resume(job, monkeypatch, cause):
    calls = article_session(job, monkeypatch, [cause, "pass"])
    if cause == "interrupt":
        with pytest.raises(KeyboardInterrupt):
            job.run("--review-model", "glm")
    else:
        job.run("--review-model", "glm")
    assert calls == ["write", "review"]
    state = job.state()
    assert state["rounds"][-1]["article"]["status"] == "draft"
    assert state["status"] == "exhausted"
    history = job.out / "history.json"
    before = history.stat().st_mtime_ns
    monkeypatch.setattr(opt, "snapshot", lambda *a: pytest.fail("no devices"))
    monkeypatch.setattr(opt, "drive", lambda *a: pytest.fail("no replay"))
    args = [str(job.out), "--articles-only", "--review-model", "glm"]
    for _ in range(2):
        assert opt.main(args)["articles"] == {"round-002": "approved"}
    assert calls == ["write", "review", "review"]
    assert history.stat().st_mtime_ns == before
    assert job.state()["deadline"] == state["deadline"]


@pytest.mark.parametrize("name", ["article-draft.md", "evidence.md", "op.py"])
def test_changed_materials_stop_article(job, monkeypatch, name):
    calls = article_session(job, monkeypatch, ["timeout"])
    job.run("--review-model", "glm")
    (job.out / "round-002" / name).write_text("changed")
    opt.main([str(job.out), "--articles-only", "--review-model", "glm"])
    assert calls == ["write", "review"]
    assert not (job.out / "round-002/article.md").exists()


def test_article_controls(job, monkeypatch):
    calls = article_session(job, monkeypatch, [])
    job.run("--review-model", "glm", "--article-minutes", "0")
    assert not calls and "article" not in job.state()["rounds"][-1]
    with pytest.raises(SystemExit):
        opt.main([str(job.out), "--articles-only", "--execute"])
    assert opt.articles.eligible(dict(state="failed", finding={"result": "incorrect"}))
    assert not opt.articles.eligible(dict(state="pilot"))
    assert not opt.articles.eligible(dict(state="blocked", finding={"result": "incorrect"}))
    assert not opt.articles.eligible(dict(state="unreviewed"))
    assert not opt.articles.eligible(dict(state="done", action="probe"))


def test_article_writer_timeout_only_retries_text(job, monkeypatch):
    calls = article_session(job, monkeypatch, ["pass"])
    previous = opt.invoke

    def timeout(prompt, seconds, **kwargs):
        if "独立技术写作" in prompt:
            raise subprocess.TimeoutExpired("writer", seconds)
        return previous(prompt, seconds, **kwargs)

    monkeypatch.setattr(opt, "invoke", timeout)
    assert job.run("--review-model", "glm")["articles"] == {"round-002": "queued"}
    assert not calls and job.state()["trials"]["mat"]["state"] == "done"
    monkeypatch.setattr(opt, "invoke", previous)
    opt.main([str(job.out), "--articles-only", "--review-model", "glm"])
    assert calls == ["write", "review"]


def test_articles_only_does_not_overwrite_existing_report(job, monkeypatch):
    calls = article_session(job, monkeypatch, ["pass"])
    job.run("--review-model", "glm", "--article-minutes", "0")
    final = job.out / "round-002/article.md"
    final.write_text("human")
    opt.main([str(job.out), "--articles-only", "--review-model", "glm"])
    assert final.read_text() == "human" and not calls


def test_late_approval_does_not_publish(job, monkeypatch):
    calls = article_session(job, monkeypatch, ["pass"])
    job.run("--review-model", "glm", "--article-minutes", "0")
    previous = opt.invoke
    now = [100.0]
    monkeypatch.setattr(opt.time, "time", lambda: now[0])

    def late(prompt, seconds, **kwargs):
        reply = previous(prompt, seconds, **kwargs)
        if "独立审稿" in prompt:
            now[0] += 61
        return reply

    monkeypatch.setattr(opt, "invoke", late)
    result = opt.main(
        [str(job.out), "--articles-only", "--review-model", "glm", "--article-minutes", "1"]
    )
    assert result["articles"] == {"round-002": "draft"}
    assert calls == ["write", "review"]
    assert not (job.out / "round-002/article.md").exists()


def test_article_timing_checks():
    rows = [
        dict(
            name="链", target_pct=10, protocol="16 次回放", raw=[[10, 12], [9, 10]], fallback=False
        ),
        dict(name="门控", protocol="64 次回放", raw=[[5, 6], [6, 6]], fallback=True),
        dict(name="恢复", protocol="20 次回放", raw=[[3, 3.1], [3.2, 3.3]], fallback=True),
    ]
    checks = opt.articles.timing_checks("```timing\n" + json.dumps(rows) + "\n```")
    assert checks["fallback_count"] == checks["slower_count"] == 2
    assert checks["worst"]["name"] == "门控"
    assert checks["worst"]["protocol"] == "64 次回放"
    assert checks["above_both_ranges"] == ["恢复"]
    assert checks["timings"][0]["reduction_pct"] == pytest.approx(150 / 11)
    assert checks["timings"][0]["required_serial_share_pct"] == pytest.approx(200 / 3)
    assert opt.articles.timing_checks("旧记录") == {}


@pytest.mark.parametrize("raw", [[], [[1], []], [[True], [2]], [[1], [float("inf")]]])
def test_bad_timing_samples(raw):
    row = dict(name="链", protocol="16 次回放", raw=raw, fallback=False)
    with pytest.raises(ValueError):
        opt.articles.timing_checks("```timing\n" + json.dumps([row]) + "\n```")


def test_article_length():
    intro = "# 结论\n[实验原件](evidence.md)\n"
    long = "测" * 3001
    assert "3000" in opt.articles.revision_reason(intro + long)
    assert not opt.articles.revision_reason(intro + "<details>" + long + "</details>")
    assert "3000" in opt.articles.revision_reason(intro + "<details>" + long)


def test_long_article_pass_still_requires_revision(job, monkeypatch):
    calls = article_session(job, monkeypatch, ["pass", "pass"])
    invoke = opt.invoke

    def long_draft(prompt, *args, **kwargs):
        if "独立技术写作" in prompt and calls:
            assert "正文超过 3000 字符" in prompt
        result = invoke(prompt, *args, **kwargs)
        if "独立技术写作" in prompt:
            return result + "长" * 3001
        return result

    monkeypatch.setattr(opt, "invoke", long_draft)
    result = job.run("--review-model", "glm")
    assert calls == ["write", "review", "write", "review"]
    assert result["articles"] == {"round-002": "manual"}
    assert not (job.out / "round-002/article.md").exists()


def test_single_sample_timing():
    row = dict(name="回退", protocol="单次", raw=[[10], [10.1]], fallback=True)
    checks = opt.articles.timing_checks("  ```timing \r\n" + json.dumps([row]) + "\r\n  ```")
    assert checks["slower_count"] == 1
    assert checks["above_both_ranges"] == []
    del row["fallback"]
    with pytest.raises(ValueError, match="回退标记"):
        opt.articles.timing_checks("```timing\n" + json.dumps([row]) + "\n```")


def test_article_combines_feedback():
    long = "测" * 3001
    issue = opt.articles.revision_reason(long)
    assert "evidence.md" in issue and "3000" in issue
    fixed = "# 报告\n[实验原件](evidence.md)\n<DETAILS class='appendix'>" + long + "</DETAILS>"
    assert not opt.articles.revision_reason(fixed)
