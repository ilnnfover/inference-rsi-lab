import json
import os
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

from tools import check_msagent as checker


class CheckMsagentTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.home = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.enterContext(patch.dict(os.environ, {
            "PATH": "", "HOME": str(self.home), "MSAGENT_HOME": str(self.home / "config-home"),
            "MSAGENT_NODE_HOME": str(self.home / "shell-only"),
        }))
        self.bin = self.home / "bin"
        self.bin.mkdir()
        self.program = self.bin / "msagent"
        self.probe = self.enterContext(patch.object(checker, "probe", new_callable=AsyncMock))
        for name in ["msagent", *checker.SERVERS.values()]:
            self.install(name)

    def install(self, name):
        (self.bin / name).touch(mode=0o700)

    def override(self, **settings):
        path = Path(os.environ["MSAGENT_HOME"]) / "config/config.mcp.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        cfg = {"command": "msagent-ascend-doc-mcp", **settings}
        path.write_text(json.dumps({"mcpServers": {"ascend-doc-mcp": cfg}}))

    async def test_static_check_never_starts_server(self):
        report = await checker.check(self.program)
        self.assertEqual(report["ascend-doc-mcp"]["missing"], ["node", "npx"])
        self.assertEqual(report["msprof-mcp"]["status"], "unverified")
        self.install("node")
        self.assertEqual((await checker.check(self.program))["ascend-doc-mcp"]["missing"], ["npx"])
        self.install("npx")
        self.assertEqual((await checker.check(self.program))["ascend-doc-mcp"]["status"], "unverified")
        self.probe.assert_not_called()

    async def test_server_environment_local_package_and_secret_redaction(self):
        package = self.home / "docs/node_modules/@opencxd/ascend-doc-mcp"
        package.mkdir(parents=True)
        (package / "package.json").write_text('{"bin":{"ascend-doc-mcp":"index.js"}}')
        (package / "index.js").touch()
        self.override(env={"MSAGENT_ASCEND_DOC_MCP_PREFIX": str(self.home / "docs"), "SECRET": "private-url"})
        self.install("node")
        self.probe.side_effect = [{"status": "available"}, RuntimeError("private-url")]
        result = await checker.check(self.program, live=True)
        self.assertEqual(result["ascend-doc-mcp"]["mode"], "local")
        self.assertEqual(result["ascend-doc-mcp"]["status"], "unavailable")
        self.assertEqual(result["msprof-mcp"]["status"], "available")
        self.assertNotIn("private-url", json.dumps(result))

    async def test_disabled_and_broken_configuration(self):
        self.override(enabled=False)
        self.probe.return_value = {"status": "available"}
        self.assertEqual((await checker.check(self.program, live=True))["ascend-doc-mcp"]["status"], "disabled")
        self.probe.assert_awaited_once()
        self.override(env=None)
        self.assertEqual((await checker.check(self.program))["ascend-doc-mcp"]["status"], "invalid")

    async def test_probe_validates_public_document_hits(self):
        def reply(results, error=False):
            item = SimpleNamespace(type="text", text=json.dumps({"data": {"results": results}}))
            return SimpleNamespace(isError=error, content=[item])

        hits = [{"title": checker.QUERY + " - CANN"}]
        session = AsyncMock()
        session.list_tools.return_value = SimpleNamespace(tools=[SimpleNamespace(name="search_docs")])
        session.call_tool.return_value = reply(hits)
        result = await checker.verify_session("ascend-doc-mcp", {}, session)
        session.initialize.assert_awaited_once()
        session.list_tools.assert_awaited_once()
        session.call_tool.assert_awaited_once_with("search_docs", {"keyword": "aclnnGroupedMatmul", "limit": 1})
        self.assertEqual(result["status"], "available")
        blocked = await checker.verify_session("ascend-doc-mcp", {"exclude": ["search_docs"]}, session)
        self.assertEqual(blocked["status"], "unavailable")
        self.assertEqual(session.call_tool.await_count, 1)
        for invalid in [reply(hits, True), reply([]), reply([{"title": "other"}]), reply(None)]:
            self.assertFalse(checker.has_document(invalid))
        self.install("node")
        self.install("npx")
        self.probe.return_value = {"status": "available"}
        report = await checker.check(self.program, live=True)
        self.assertEqual(self.probe.await_count, 2)
        self.assertEqual(report["ascend-doc-mcp"]["status"], "available")
