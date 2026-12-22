"""Produce offline TP2 profile inputs, never a pre-decided L4 verdict."""

import csv
import json

import alignment
import evidence
import lab
from tools import l4_capture

GRAPH = {
    "cudagraph_mode": "FULL_AND_PIECEWISE",
    "cudagraph_capture_sizes": [1, 32],
    "max_cudagraph_capture_size": 32,
}


def window(fused=False, step="1"):
    kinds = (
        ["_gdn_decode_preprocess"]
        if fused
        else ["Slice"] * 3
        + ["ConcatD", "fused_gdn_gating_kernel", "l2norm_fwd_kernel2", "l2norm_fwd_kernel2"]
    )
    rows = [
        {
            "Type": kind,
            "Device_id": "0",
            "Stream ID": "31",
            "Model ID": "103",
            "Step Id": step,
            "Start Time(us)": str(i * 3 + 1),
            "Task ID": str(i),
            "Duration(us)": "2.5",
            "Input Shapes": "N/A",
            "Output Shapes": "N/A",
            "Input Data Types": "N/A",
        }
        for i, kind in enumerate(["CausalConv1d", *kinds, "RecurrentGatedDeltaRule"])
    ]
    rows[0].update({"Output Shapes": '"32,4096"', "Output Data Types": "DT_BF16"})
    rows[-1].update(
        {
            "Input Shapes": '"32,8,128;32,8,128;32,16,128;32,16;1151,16,128,128;33;32;32,16"',
            "Input Data Types": "DT_BF16;DT_BF16;DT_BF16;DT_BF16;FLOAT;INT32;INT32;FLOAT",
        }
    )
    return rows


def _launch(path, label, plan, settings):
    clean = label in ("R0", "R1")
    command = {
        "cmd": ["bash", str(lab.ROOT / "launch.sh"), str(path), label],
        "exit_code": 0,
        "devices": plan["devices"],
        "source": "/test/reference" if clean else plan["environment"]["source"],
        "source_kind": "clean" if clean else "candidate",
        "commit": plan["environment"]["commit"],
    }
    evidence.save(path / f"{label}.command.json", command)
    evidence.save(path / f"{label}.settings.json", settings)
    evidence.save(path / f"{label}.graph.json", GRAPH)


def configure(run, plan, arms):
    model = run.parent / "Qwen3.5-35B-A3B"
    model.mkdir()
    layers = ["linear_attention"] * 3 + ["full_attention"]
    evidence.save(model / "config.json", {"text_config": {"layer_types": layers * 10}})
    plan["engine"] = {
        "model": str(model),
        "tensor_parallel_size": 2,
        "dtype": "bfloat16",
        "enable_expert_parallel": False,
        "compilation_config": GRAPH,
    }
    plan["devices"] = "0,1"
    plan["environment"].update(
        source="/test/candidate",
        commit="1" * 40,
        launcher=evidence.digest(lab.ROOT / "launch.sh"),
        runtime={"logical_to_physical": {"0": "5", "1": "6"}},
        model_files={"config.json": evidence.digest(model / "config.json")},
    )
    for label in plan["order"]:
        _launch(run, label, plan, arms["B1" if evidence.candidate(label) else "B0"])


def _csv(path, rank, anchors, arm, *, fallback):
    path.mkdir(parents=True)
    table = path / "step_trace_time.csv"
    rows = [f"{rank},{i},30,25,3,2" for i in anchors]
    table.write_text(
        "Device_id,Step,Stage,Computing,Communication(Not Overlapped),Free\n" + "\n".join(rows)
    )
    with (path / "kernel_details.csv").open("w", newline="") as target:
        writer = csv.DictWriter(target, fieldnames=list(window()[0]))
        writer.writeheader()
        for i, anchor in anchors.items():
            for layer in range(30):
                off = fallback and (rank, i, layer) == ("0", "1", 0)
                writer.writerows(
                    _kernel_rows(rank, i, anchor["batch"], layer, arm == "B1" and not off)
                )
    return table


def _kernel_rows(rank, step, batch, layer, fused):
    rows = window(fused, step)
    tail = rows[-1]["Input Shapes"]
    rows[-1]["Input Shapes"] = tail.replace(";33;32;", f";{batch + 1};{batch};")
    for j, row in enumerate(rows):
        row["Device_id"] = rank
        row["Duration(us)"] = "1"
        row["Task ID"] = str(layer * 10 + j)
        row["Start Time(us)"] = str((int(step) - 1) * 1000 + layer * 30 + j * 3)
        for key in ("Output Shapes", "Input Shapes"):
            row[key] = row[key].replace("32,", f"{batch},")
    return rows


def _raw(path, plan, arm, *, fallback, kv_offset=0):
    raw = path / "raw"
    raw.mkdir()
    batch = plan["batch"]
    anchors = {
        str(i + 1): {
            "logical_step": f"{arm}-{i}",
            "request_hash": f"{arm}-{i}",
            "cohort_hash": arm,
            "batch": batch,
            "phase": "decode",
            "graph": GRAPH["cudagraph_mode"],
            "tokens": batch,
            "spec_tokens": 0,
            "kv_lengths": [plan["input_len"] + kv_offset + i + n % 2 for n in range(batch)],
            "prompt_lengths": [plan["input_len"]] * batch,
        }
        for i in range(plan["decode_steps"])
    }
    ranks = dict.fromkeys(("0", "1"), anchors)
    tables = {}
    for rank in ranks:
        evidence.save(raw / f"anchors-{rank}.json", anchors)
        base = raw / f"test_tp{rank}_dp0_rank{rank}_1/ASCEND_PROFILER_OUTPUT"
        tables[rank] = _csv(base, rank, anchors, arm, fallback=fallback)
    evidence.save(raw / "step_map.json", {"evidence": "test", "ranks": ranks})
    aligned = alignment.align(raw, tables)
    aligned["mapping_sha256"] = evidence.digest(raw / "step_map.json")
    evidence.save(path / "alignment.json", aligned)


def profiles(run, *, fallback=False, kv_offset=0):
    root = run.parent / ".l4" / run.name
    plan, arms = lab.read(run / "plan.json"), lab.read(run / "arms.json")
    with (run / "R0.jsonl").open() as source:
        first = json.loads(source.readline())
    record = {
        "manifest_sha256": evidence.digest(run / "manifest.json"),
        "result_sha256": evidence.digest(run / "result.json"),
        "run_id": run.name,
    }
    inputs = {}
    for arm in ("B0", "B1"):
        path = root / arm
        path.mkdir(parents=True)
        _launch(path, "profile", plan, arms[arm])
        evidence.save(path / "plan.json", l4_capture.profile_plan(plan, record, arm, arms[arm]))
        evidence.save(path / "profile-rounds.jsonl", first)
        _raw(path, plan, arm, fallback=fallback, kv_offset=kv_offset)
        evidence.save(path / "inputs.json", evidence.evidence_files(path))
        inputs[arm] = evidence.digest(path / "inputs.json")
    evidence.save(root / "captured.json", inputs)
