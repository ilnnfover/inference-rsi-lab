"""Local MCP profiling. Missing optional exports are recorded; no LLM required."""

import asyncio
import json
import sys
from pathlib import Path

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

EXTRAS = {
    "kernel_details.csv": ("analyze_kernel_details", "csv_path"),
    "communication_matrix.json": ("analyze_communication", "json_path"),
    "trace_view.json": ("analyze_overlap", "trace_path"),
}


async def call(session, name, key, path):
    reply = await session.call_tool(name, {key: str(path)})
    if reply.isError:
        raise ValueError(reply.content[0].text[:400])
    result = json.loads(reply.content[0].text)
    if not isinstance(result, dict) or result.get("error"):
        raise ValueError(str(result)[:400])
    return result


async def main(paths):
    server = StdioServerParameters(command=str(Path(sys.executable).with_name("msprof-mcp")))
    reports = []
    async with stdio_client(server) as streams, ClientSession(*streams) as session:
        await session.initialize()
        for path in paths:
            data = await call(session, "analyze_op_statistic", "csv_path", path)
            if not data.get("top_operators"):
                raise ValueError(f"msprof-mcp 无有效返回 {str(data)[:300]}")
            data["extras"] = {}
            for filename, (name, key) in EXTRAS.items():
                sibling = Path(path).with_name(filename)
                if not sibling.is_file():
                    output = {"status": "missing"}
                else:
                    try:
                        output = {"status": "ok", "data": await call(session, name, key, sibling)}
                    except ValueError as e:
                        output = {"status": "unavailable", "detail": str(e)}
                data["extras"][name] = output
            reports.append(data)
    print(json.dumps(reports, allow_nan=False))


if __name__ == "__main__":
    asyncio.run(main(sys.argv[1:]))
