"""Portable timing remains a single private proof, with new paired L4 originals."""

from copy import deepcopy

import pytest

from rsi_lab.core import profile_reuse as reuse
from rsi_lab.core.evidence import digest, evidence_files, save
from tests.multiagent_fixture import GRAPH
from tests.scope_fixture import plan_for


def plans():
    old = plan_for()
    old.update(verification_of="candidate", profile_rounds=5)
    old["environment"].update(local_parent="local", registry="registry", code={
        "worker.py": "w", "step_worker.py": "s", "alignment.py": "a"})
    old["environment"]["runtime"]["pin"] = {"development": "base"}
    new = deepcopy(old)
    new["node"]["node_id"] = "new"
    new["environment"]["runtime"].update(node=new["node"], logical_to_physical={"0": "5", "1": "6"})
    return old, new


@pytest.mark.parametrize("change", ["agent", "library", "weights", "shared", "mapping", "protocol"])
def test_lease_not_an_environment_waiver(change):
    old, new = plans()
    env = new["environment"]
    if change == "agent":
        new["node"]["agent_id"] = "other"
    elif change == "library":
        env["runtime"]["versions"]["torch"] = "new"
    elif change == "weights":
        env["weights_stat"] = {}
    elif change == "shared":
        for p in (old, new):
            del p["environment"]["local_parent"]
    elif change == "mapping":
        env["runtime"]["logical_to_physical"]["1"] = "5"
    else:
        del old["verification_of"]
    with pytest.raises(ValueError):
        reuse.local_capture_plan(old, new["node"], env)


def test_node_derived_identity_key():
    old, new = plans()
    for plan in (old, new):
        who = plan["node"]
        who["identity_key"] = reuse.node.format_identity_key(who)
        plan["environment"]["runtime"]["node"] = who.copy()
    assert reuse.local_capture_plan(old, new["node"], new["environment"]) == new


def test_private_l4_binds_both_arms_to_current_lease(tmp_path):
    old, new = plans()
    assert reuse.local_capture_plan(old, new["node"], new["environment"]) == new
    run = tmp_path / "verify"
    root = tmp_path / ".l4" / run.name
    run.mkdir()
    save(run / "R0.graph.json", GRAPH)
    save(run / "manifest.json", evidence_files(run))
    save(run / "result.json", {})
    rec = dict(run_id=run.name, manifest_sha256=digest(run / "manifest.json"),
               result_sha256=digest(run / "result.json"))
    arms = {"B0": {"env": {"flag": "0"}}, "B1": {"env": {"flag": "1"}}}
    save(run / "arms.json", arms)
    hashes = {}
    for arm, switches in arms.items():
        path = root / arm
        path.mkdir(parents=True)
        save(path / "plan.json", reuse.l4_plan(new, rec, arm, switches))
        save(path / "profile.graph.json", GRAPH)
        save(path / "profile.settings.json", switches)
        save(path / "crosscheck.json", {"vs_R0": []})
        save(path / "inputs.json", evidence_files(path))
        hashes[arm] = digest(path / "inputs.json")
    save(root / "captured.json", hashes)
    args = run, old, rec, arms, digest(root / "captured.json")
    bound = reuse.bind_local_capture(run, old, {}, new["node"])
    assert bound == {"local_capture_sha256": args[-1]}
    assert reuse.bind_local_capture(run, old, bound, new["node"]) == bound
    with pytest.raises(ValueError):
        reuse.bind_local_capture(run, old, {"local_capture_sha256": "wrong"}, new["node"])
    pair = reuse.local_l4_pair(*args, new)
    assert pair == ["5", "6"]
    assert not reuse.same_execution(old, new)
    assert reuse.same_execution(old, new, trial_pair=pair)
    with pytest.raises(ValueError):
        reuse.local_l4_pair(*args, old)
    with pytest.raises(ValueError):
        reuse.local_l4_pair(run, old, rec, dict(arms, B1=arms["B0"]), args[-1], new)
    swapped = deepcopy(new)
    swapped["environment"]["runtime"]["logical_to_physical"] = {"0": "6", "1": "5"}
    assert not reuse.same_execution(old, swapped, trial_pair=pair)
    (run / "R0.graph.json").unlink()
    save(run / "R0.graph.json", dict(GRAPH, max_cudagraph_capture_size=32))
    with pytest.raises(ValueError):
        reuse.local_l4_pair(*args, new)
    (run / "R0.graph.json").unlink(missing_ok=True)
    save(run / "R0.graph.json", GRAPH)
    (root / "B1/plan.json").write_text("{}")
    with pytest.raises(ValueError):
        reuse.local_l4_pair(*args, new)
