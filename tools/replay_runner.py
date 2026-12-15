"""Standalone trusted operator helper. Give the model only one prompt via stdin or chat."""

import argparse
import hashlib
import json
import os
import re
import subprocess
import tempfile
import time
from pathlib import Path

SECONDS = 180


def fingerprint(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def run_one(path, adapter):
    data = path.read_bytes()
    mode = "adapter" if adapter else "manual"
    record = dict(prompt_sha256=hashlib.sha256(data).hexdigest(), mode=mode,
                  status="invalid", reply=None, adapter_sha256=fingerprint(adapter) if adapter else None,
                  reported={k: os.getenv("RSI_REPORTED_" + k.upper()) or None
                            for k in ("model", "effort", "revision")})
    start = time.monotonic()
    try:
        if adapter:
            # Use a trusted, separately isolated adapter. A temporary cwd alone is not a sandbox.
            with tempfile.TemporaryDirectory() as work:
                output = subprocess.run([str(adapter)], cwd=work, input=data, stdout=subprocess.PIPE,
                                        timeout=SECONDS, check=True).stdout.decode()
        else:
            print(data.decode())
            output = input("新会话作答后粘贴单行 JSON，Ctrl-D 暂停：")
        reply = json.loads(output)
        if isinstance(reply, dict) and reply.get("ticket") == path.stem:
            answer = {key: reply.get(key) for key in ("ticket", "diagnosis", "action", "evidence")}
            markers = reply.get("receipts", [])
            if (all(type(answer[k]) is int and 1 <= answer[k] <= 3 for k in ("diagnosis", "action", "evidence"))
                    and isinstance(markers, list) and len(markers) <= 2
                    and all(isinstance(v, str) and re.fullmatch("[0-9a-f]{12}", v) for v in markers)):
                record.update(status="answered", reply=dict(answer, receipts=markers))
    except subprocess.TimeoutExpired:
        record["status"] = "timeout"
    except subprocess.CalledProcessError:
        record["status"] = "error"
    except (ValueError, UnicodeError):
        pass
    record["seconds"] = time.monotonic() - start
    if record["seconds"] > SECONDS:
        record.update(status="timeout", reply=None)
    return record


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("prompts", type=Path)
    parser.add_argument("answers", type=Path)
    parser.add_argument("--adapter", type=Path, help="可选的可信独立可执行文件，stdin 单题，stdout 单行 JSON")
    parser.add_argument("--limit", type=int, help="本次最多处理多少道新题")
    args = parser.parse_args()
    adapter = args.adapter.resolve(strict=True) if args.adapter else None
    prompts = sorted(args.prompts.glob("*.txt"))
    if not prompts or any(not re.fullmatch("[0-9a-f]{24}", p.stem) or p.is_symlink() for p in prompts):
        parser.error("请使用 prepare 导出的题目目录")
    args.answers.mkdir(parents=True, exist_ok=True)
    done = 0
    for path in prompts:
        target = args.answers / (path.stem + ".json")
        if target.exists():
            if json.loads(target.read_text())["prompt_sha256"] != fingerprint(path):
                parser.error("已有答卷不匹配")
            continue
        if args.limit is not None and done >= args.limit:
            break
        try:
            record = run_one(path, adapter)
        except (EOFError, KeyboardInterrupt):
            break
        with target.open("x") as f:
            json.dump(record, f, ensure_ascii=False)
        done += 1
        print(path.stem, record["status"])
    print("本次已记录", done)


if __name__ == "__main__":
    main()
