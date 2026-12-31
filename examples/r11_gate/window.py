"""Run after readiness. Only the second batch belongs to the device trace."""

import argparse
import hashlib
import json
from urllib.request import ProxyHandler, Request, build_opener


def request(trial):
    return dict(
        model="hust-35b",
        prompt=[[500 + i + 10 * trial] + [1234] * 511 for i in range(8)],
        max_tokens=12,
        temperature=0,
        ignore_eos=True,
    )


def output(result):
    rows = sorted((c["index"], c["text"]) for c in result["choices"])
    if (
        [row[0] for row in rows] != list(range(8))
        or result["usage"]["prompt_tokens"] != 4096
        or result["usage"]["completion_tokens"] != 96
        or result["model"] != "hust-35b"
    ):
        raise ValueError("不完整的 R11 请求窗口")
    return hashlib.sha256(json.dumps(rows).encode()).hexdigest()


def run(port):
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
        if trial:
            post("start_profile")
        try:
            result = json.loads(post("v1/completions", request(trial)))
            hashes.append(output(result))
        finally:
            if trial:
                post("stop_profile")
    return hashes


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, default=8000)
    print(run(parser.parse_args().port))
