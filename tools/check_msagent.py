"""Check the pinned msAgent CLI and its two stdio servers, independently of the NPU."""
import argparse
import asyncio
import json
import os
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SERVERS = {"msprof-mcp": "msprof-mcp", "ascend-doc-mcp": "msagent-ascend-doc-mcp"}
QUERY = "aclnnGroupedMatmul"


def server_config():
    # msAgent 26.2.1 replaces each default server entry in full.
    home = Path(os.getenv("MSAGENT_HOME") or "~/.msagent").expanduser()
    path = home / "config/config.mcp.json"
    if not path.exists():
        return {}
    servers = json.loads(path.read_text()).get("mcpServers", {})
    if not isinstance(servers, dict):
        raise ValueError("mcpServers")
    return servers


def local_docs(prefix):
    package = prefix / "node_modules/@opencxd/ascend-doc-mcp"
    try:
        entry = json.loads((package / "package.json").read_text())["bin"]
        if isinstance(entry, dict):
            entry = entry.get("ascend-doc-mcp") or next(iter(entry.values()), None)
        return isinstance(entry, str) and (package / entry).is_file()
    except (OSError, ValueError, KeyError, TypeError):
        return False


def inspect_server(name, config, path):
    if not isinstance(config.get("enabled", True), bool):
        raise ValueError("enabled")
    if config.get("enabled", True) is False:
        return {"status": "disabled"}
    if config.get("transport", "stdio") != "stdio" or config.get("command") != SERVERS[name]:
        return {"status": "unsupported", "hint": "请检查自定义 MCP 服务的启动配置"}
    env = config.get("env", {})
    if not isinstance(env, dict) or not all(isinstance(v, str) for v in env.values()):
        raise ValueError("env")
    path = env.get("PATH", path)
    missing = []
    if not shutil.which(SERVERS[name], path=path):
        missing.append(SERVERS[name])
    result = {"status": "unverified"}
    if name == "ascend-doc-mcp":
        # The MCP stdio client inherits PATH and HOME, not arbitrary shell exports.
        home = Path(env.get("HOME", str(Path.home()))) / ".msagent"
        node = Path(env.get("MSAGENT_NODE_HOME") or home / "node").expanduser()
        prefix = Path(env.get("MSAGENT_ASCEND_DOC_MCP_PREFIX") or home / "ascend-doc-mcp").expanduser()
        local = local_docs(prefix)
        result["mode"] = "local" if local else "npx"
        for tool in (["node"] if local else ["node", "npx"]):
            if not shutil.which(tool, path=str(node / "bin") + os.pathsep + path):
                missing.append(tool)
    if missing:
        result.update(status="missing", missing=missing, hint="请按 README 的 msAgent 依赖检查章节补齐启动环境")
    return result


async def probe(name, config, path):
    from mcp import ClientSession, StdioServerParameters
    from mcp.client.stdio import stdio_client

    server = StdioServerParameters(
        command=SERVERS[name], args=config.get("args", []),
        env={"PATH": path, **config.get("env", {})},
    )
    # Do not echo server diagnostics, response bodies, credentials or private URLs.
    with open(os.devnull, "w") as sink:
        async with stdio_client(server, errlog=sink) as streams, ClientSession(*streams) as session:
            return await verify_session(name, config, session)


async def verify_session(name, config, session):
    await session.initialize()
    tools = sorted(t.name for t in (await session.list_tools()).tools)
    required = "search_docs" if name == "ascend-doc-mcp" else "analyze_op_statistic"
    names = {required, f"{name}_{required}", f"{name}__{required}"}
    include = config.get("include", [])
    if (required not in tools or (include and not names.intersection(include))
            or names.intersection(config.get("exclude", []))):
        return {"status": "unavailable", "hint": f"请检查服务版本和 {required} 工具过滤配置"}
    result = {"status": "available", "tools": tools}
    if name == "ascend-doc-mcp":
        result["query"] = QUERY
        reply = await session.call_tool(required, {"keyword": QUERY, "limit": 1})
        if not has_document(reply):
            result.update(status="unavailable", hint="文档检索未返回匹配项，请检查网络、代理和文档服务")
    return result


def has_document(reply):
    if reply.isError:
        return False
    for item in reply.content:
        if getattr(item, "type", None) == "text":
            try:
                hits = json.loads(item.text)["data"]["results"]
                if isinstance(hits, list) and any(QUERY.casefold() in row["title"].casefold() for row in hits):
                    return True
            except (ValueError, KeyError, TypeError, AttributeError):
                continue
    return False


async def check(program, *, live=False):
    executable = shutil.which(str(program))
    path = str(Path(executable or program).resolve().parent) + os.pathsep + os.environ.get("PATH", "")
    results = {"msagent": {"status": "installed" if executable else "missing"}}
    try:
        overrides = server_config()
    except (OSError, ValueError, AttributeError, TypeError):
        return {**results, "config": {"status": "invalid", "hint": "检查 config/config.mcp.json"}}
    for name, command in SERVERS.items():
        config = overrides.get(name, {"command": command})
        try:
            result = inspect_server(name, config, path)
        except (ValueError, AttributeError, TypeError):
            result = {"status": "invalid", "hint": "检查 config/config.mcp.json"}
        if live and result["status"] == "unverified":
            try:
                result.update(await asyncio.wait_for(probe(name, config, path), timeout=90))
            except TimeoutError:
                result.update(status="unavailable", hint="90 秒内未完成 MCP 检查，请检查网络和代理")
            except ImportError:
                result.update(status="unavailable", hint="请用安装 msAgent 的 Python 环境运行 --probe")
            except Exception:
                # MCP exceptions can embed URLs and credentials. Keep raw diagnostics private.
                result.update(status="unavailable", hint="检查 msAgent 虚拟环境、MCP 启动配置、依赖和网络")
        results[name] = result
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--probe", action="store_true", help="启动已启用服务并检索公开算子文档，可能下载 npm 包")
    args = parser.parse_args()
    local = ROOT / ".msagent-venv/bin/msagent"
    program = os.getenv("MSAGENT_BIN") or (local if local.exists() else shutil.which("msagent") or local)
    results = asyncio.run(check(program, live=args.probe))
    print(json.dumps(results, ensure_ascii=False, indent=2))
    return int(any(s["status"] not in {"installed", "available", "unverified", "disabled"} for s in results.values()))


if __name__ == "__main__":
    raise SystemExit(main())
