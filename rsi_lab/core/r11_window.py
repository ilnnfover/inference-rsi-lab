"""Run after readiness. Only the second batch belongs to the device trace."""

import argparse
import hashlib
import json
from urllib.request import ProxyHandler, Request, build_opener

# One bounded profiler window, not a continuous throughput benchmark.
SCENARIOS = {"short": (512, 12), "decode": (512, 128), "4k": (4115, 12), "16k": (16407, 12)}


def request(trial, scenario="short"):
    length, output_tokens = SCENARIOS[scenario]
    return dict(
        model="hust-35b",
        prompt=[[500 + i + 10 * trial] + [1234] * (length - 1) for i in range(8)],
        max_tokens=output_tokens,
        temperature=0,
        ignore_eos=True,
    )


def requests(scenario):
    batches = [request(i, scenario) for i in (0, 1)]
    if scenario == "short":
        return batches
    # Keep long prompt token arrays out of the local history index.
    return hashlib.sha256(json.dumps(batches, sort_keys=True).encode()).hexdigest()


def input_batches():
    single = request(2)
    single["max_tokens"] = 2  # One prefill token and the first small decode graph.
    single["prompt"] = single["prompt"][:1]
    return [*requests("short"), single]


def output(result, scenario="short", count=8, *, tokens=None):
    length, output_tokens = SCENARIOS[scenario]
    rows = sorted((c["index"], c["text"]) for c in result["choices"])
    if (
        [row[0] for row in rows] != list(range(count))
        or result["usage"]["prompt_tokens"] != count * length
        or result["usage"]["completion_tokens"] != count * (tokens or output_tokens)
        or result["model"] != "hust-35b"
    ):
        raise ValueError("不完整的 R11 请求窗口")
    return hashlib.sha256(json.dumps(rows).encode()).hexdigest()


def run(port, scenario="short", *, inputs=None):
    hashes = []

    def post(route, payload=None):
        req = Request(
            f"http://127.0.0.1:{port}/{route}",
            json.dumps(payload or {}).encode(),
            {"Content-Type": "application/json"},
        )
        with build_opener(ProxyHandler({})).open(req, timeout=300) as response:
            return response.read()

    batches = input_batches() if inputs else [request(i, scenario) for i in range(2)]
    for trial, payload in enumerate(batches):
        if trial and inputs:
            (inputs / "armed").touch(exist_ok=False)
        elif trial:
            post("start_profile")
        try:
            result = json.loads(post("v1/completions", payload))
            hashes.append(
                output(result, scenario, len(payload["prompt"]), tokens=payload["max_tokens"])
            )
        finally:
            if trial and inputs:
                (inputs / "armed").unlink()
            elif trial:
                post("stop_profile")
    return hashes


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, default=8000)
    print(run(parser.parse_args().port))
