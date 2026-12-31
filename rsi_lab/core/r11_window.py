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


def output(result, scenario="short"):
    length, output_tokens = SCENARIOS[scenario]
    rows = sorted((c["index"], c["text"]) for c in result["choices"])
    if (
        [row[0] for row in rows] != list(range(8))
        or result["usage"]["prompt_tokens"] != 8 * length
        or result["usage"]["completion_tokens"] != 8 * output_tokens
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

    for trial in range(2):
        if trial and inputs:
            (inputs / "armed").touch(exist_ok=False)
        elif trial:
            post("start_profile")
        try:
            result = json.loads(post("v1/completions", request(trial, scenario)))
            hashes.append(output(result, scenario))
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
