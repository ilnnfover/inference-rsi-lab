"""Run with the msprof-mcp virtualenv. Only local stdio, no LLM credentials."""

import asyncio
import json
import sys
from pathlib import Path

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client


async def main(paths):
    server = StdioServerParameters(command=str(Path(sys.executable).with_name("msprof-mcp")))
    reports = []
    async with stdio_client(server) as streams, ClientSession(*streams) as session:
        await session.initialize()
        for path in paths:
            reply = await session.call_tool("analyze_op_statistic", {"csv_path": path})
            if reply.isError:
                raise RuntimeError(reply.content[0].text)
            data = json.loads(reply.content[0].text)
            if not data.get("top_operators"):
                raise ValueError(f"msprof-mcp 无有效返回 {str(data)[:300]}")
            reports.append(data)
    print(json.dumps(reports, allow_nan=False))


if __name__ == "__main__":
    asyncio.run(main(sys.argv[1:]))
