"""Synthetic plans shared by the old and new consumer replays."""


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
