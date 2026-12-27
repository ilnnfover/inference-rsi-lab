import json
import unittest

from rsi_lab.core import experiment_scope


def plan_for(cards=("3", "4"), *, node="node-a", agent="agent-a"):
    """Synthetic live snapshot, no registry, machine or Hub access."""
    identity = dict(node_id=node, hardware_tag="Ascend910B2", agent_id=agent)
    mapping = dict(zip(("0", "1"), cards, strict=True))
    engine = dict(model="/private/model", dtype="bf16", tensor_parallel_size=2,
                  enable_expert_parallel=False, seed=42, enforce_eager=False,
                  compilation_config=dict(cudagraph_mode="FULL_AND_PIECEWISE"))
    runtime = dict(node=identity.copy(), versions=dict(torch="v1"), extensions={"lib.so": "sha"},
                   logical_to_physical=mapping, devices=["/dev/private"], token="secret")
    env = dict(source="/private/workspace", commit="base", host_commit="host",
               model_files={"config.json": "hash"}, weights_stat={"w": [100, 123]},
               runner="runner", launcher="launcher", runtime=runtime)
    return dict(mode="live", phase="decode", primary="tpot_s", batch=2, input_len=4, output_len=5,
                blocks=2, rounds=3, decode_steps=2, noise_floor=.01, node=identity, devices="0,1",
                profile_runtime=dict(runtime_env_sha256="env", inherited_sha256="switches", vllm_plugins="p"),
                baseline=dict(additional_config={}, env={"VLLM_HUST_SWITCH": "1"}),
                environment=env, engine=engine, protocol="patch", submission_patch_sha256="a" * 64)


class ScopeTest(unittest.TestCase):
    def test_identity_and_paths_are_not_execution_settings(self):
        left = experiment_scope.scope(plan_for())
        other = plan_for(agent="agent-b")
        env = other["environment"]
        env["source"] = "/other/path"
        other["engine"]["model"] = "/different/mount"
        env["runtime"]["logical_to_physical"].update({"2": "7"})
        self.assertEqual(left["physical"], ["3", "4"])
        self.assertEqual(experiment_scope.scope(other), left)
        self.assertTrue(experiment_scope.compare(left, left, repeat=True)["matched"])
        env["local_parent"] = "private-parent"
        for raw in ("private", "secret", "agent-b", "VLLM_HUST", "lib.so"):
            self.assertNotIn(raw, json.dumps(experiment_scope.scope(other)))

    def test_changed_conditions_are_named_individually(self):
        plan = plan_for()
        left = experiment_scope.scope(plan)
        for field, other in (
            ("physical", plan_for(("0", "5"))),
            ("physical", plan_for(("4", "3"))),
            ("node", plan_for(node="other")),
            ("parent", dict(plan, environment=dict(plan["environment"], local_parent="private"))),
            ("baseline", dict(plan, baseline=dict(env={}, additional_config={"opt": True}))),
            ("base", dict(plan, environment=dict(plan["environment"], commit="base2"))),
            ("host", dict(plan, environment=dict(plan["environment"], host_commit="host2"))),
            ("model", dict(plan, environment=dict(plan["environment"], weights_stat={"w": [111, 123]}))),
            ("dtype", dict(plan, engine=dict(plan["engine"], dtype="fp16"))),
            ("parallel", dict(plan, engine=dict(plan["engine"], enable_expert_parallel=True))),
            ("graph", dict(plan, engine=dict(plan["engine"], enforce_eager=True))),
            ("engine", dict(plan, engine=dict(plan["engine"], seed=1))),
            ("workload", dict(plan, input_len=9)),
            ("runtime", dict(plan, profile_runtime=dict(plan["profile_runtime"], vllm_plugins="x"))),
        ):
            with self.subTest(field=field):
                result = experiment_scope.compare(left, experiment_scope.scope(other))
                self.assertFalse(result["matched"])
                self.assertEqual(result["differences"], [field])
                self.assertEqual(result["missing"], [])

    def test_missing_and_conflicts(self):
        plan = plan_for()
        runtime = plan["environment"]["runtime"]
        runtime.pop("logical_to_physical")
        old = experiment_scope.scope(plan)
        self.assertEqual(experiment_scope.compare(old, old),
                         dict(matched=False, differences=[], missing=["physical"]))
        runtime["logical_to_physical"] = {"0": "3", "1": "3"}
        with self.assertRaises(ValueError):
            experiment_scope.scope(plan)
        for key in ("node_id", "hardware_tag"):
            plan = plan_for()
            plan["node"][key] = "other"
            with self.assertRaises(ValueError):
                experiment_scope.scope(plan)

    def test_only_repetition_needs_identical_candidate_and_measurement(self):
        plan = plan_for()
        left = experiment_scope.scope(plan)
        for field, change in (("candidate", dict(submission_patch_sha256="b" * 64)),
                              ("protocol", dict(blocks=4)), ("protocol", dict(protocol="switch"))):
            with self.subTest(change=change):
                right = experiment_scope.scope(dict(plan, **change))
                self.assertTrue(experiment_scope.compare(left, right)["matched"])
                self.assertEqual(experiment_scope.compare(left, right, repeat=True)["differences"], [field])
