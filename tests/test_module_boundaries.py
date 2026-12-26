import ast
import re
import subprocess
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
KNOWN_CYCLES = set()
ALLOWED_ROOT_PY = {"lab.py", "worker.py"}
ALLOWED_TOOLS_TOP_PY = {"__init__.py", "pipeline.py", "check_msagent.py"}


def imports(path):
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    return module_names(tree)


def module_names(tree):
    """Check explicit module paths, without resolving imported symbols or re-exports."""
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                yield alias.name
        elif isinstance(node, ast.ImportFrom) and node.module:
            yield node.module
            if node.module == "rsi_lab" and any(a.name == "lab" for a in node.names):
                yield "rsi_lab.lab"


def is_test_module(name):
    return any(part == "tests" or part.startswith("test_") for part in name.split("."))


class ModuleBoundaries(unittest.TestCase):
    def test_from_imports_distinguish_modules_from_symbols(self):
        legal = module_names(ast.parse("from helpers import test_mode"))
        forbidden = module_names(ast.parse("from tests import hub_fixture"))
        self.assertFalse(any(is_test_module(name) for name in legal))
        self.assertTrue(any(is_test_module(name) for name in forbidden))
        self.assertIn("rsi_lab.lab", module_names(ast.parse("from rsi_lab import lab")))

    def test_production_does_not_import_tests(self):
        paths = list(ROOT.glob("*.py"))
        for folder in ("tools", "rsi_lab"):
            paths.extend((ROOT / folder).rglob("*.py"))
        for path in paths:
            for name in imports(path):
                if is_test_module(name):
                    self.fail(f"{path.relative_to(ROOT)} imports {name}")

    def test_lab_cli_does_not_import_lab(self):
        for name in imports(ROOT / "rsi_lab" / "lab" / "cli.py"):
            self.assertFalse((name + ".").startswith(("lab.", "rsi_lab.lab.")), name)

    def test_root_python_files_allowlist(self):
        """Prevent flat .py sprawl at the repository root."""
        found = {path.name for path in ROOT.glob("*.py")}
        unexpected = sorted(found - ALLOWED_ROOT_PY)
        self.assertEqual(
            unexpected,
            [],
            f"Do not add flat .py files to repo root; place modules under rsi_lab/: {unexpected}",
        )

    def test_tools_top_level_python_files_allowlist(self):
        """Prevent flat .py sprawl at tools/ top level; use domain subpackages."""
        found = {path.name for path in (ROOT / "tools").glob("*.py")}
        unexpected = sorted(found - ALLOWED_TOOLS_TOP_PY)
        self.assertEqual(
            unexpected,
            [],
            f"Do not add flat .py files to tools/; use tools/{{probes,quick,tp2,matrix,replay,operator_lab}}/: {unexpected}",
        )

    def test_tools_has_no_markdown_docs(self):
        """Keep Markdown documentation under docs/ rather than scattered inside tools/."""
        found = sorted(p.relative_to(ROOT).as_posix() for p in (ROOT / "tools").rglob("*.md"))
        self.assertEqual(found, [], f"Move Markdown docs out of tools/ into docs/: {found}")

    def test_root_docs_have_no_out_of_repo_parent_links(self):
        """Root documentation must not link outside the repository via '../'."""
        for name in ("README.md", "AGENTS.md"):
            text = (ROOT / name).read_text(encoding="utf-8")
            self.assertNotIn("](../", text, f"{name} contains an out-of-repo '../' link")
            self.assertNotIn("`../", text, f"{name} references an out-of-repo '../' path")

    def test_markdown_relative_links_stay_in_repo_and_resolve(self):
        """All tracked Markdown docs (root, docs/, .agents/) must have valid in-repo relative links."""
        root_resolved = ROOT.resolve()
        md_files = [ROOT / "README.md", ROOT / "AGENTS.md"]
        for folder in ("docs", ".agents"):
            base = ROOT / folder
            if base.exists():
                md_files.extend(sorted(base.rglob("*.md")))

        link_re = re.compile(r"\[[^\]]*\]\(([^)]+)\)")
        issues = []
        for path in md_files:
            if not path.exists():
                continue
            in_fence = False
            for lineno, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
                stripped = line.lstrip()
                if stripped.startswith(("```", "~~~")):
                    in_fence = not in_fence
                    continue
                if in_fence:
                    continue
                for raw_target in link_re.findall(line):
                    target = raw_target.strip()
                    if not target or target.startswith(("http://", "https://", "mailto:", "#")):
                        continue
                    rel_part = target.split("#", 1)[0].strip()
                    if not rel_part:
                        continue
                    resolved = (path.parent / rel_part).resolve()
                    rel_doc = path.relative_to(ROOT).as_posix()
                    try:
                        resolved.relative_to(root_resolved)
                    except ValueError:
                        issues.append(f"{rel_doc}:{lineno}: out-of-repo link {target!r}")
                        continue
                    if not resolved.exists():
                        issues.append(f"{rel_doc}:{lineno}: broken link {target!r}")
        self.assertEqual(issues, [], "Broken or out-of-repo Markdown links:\n" + "\n".join(issues))

    def test_hub_state_is_not_tracked_in_code_repo(self):
        """Collaboration state belongs in the separate state repo (inference-rsi-state), not code Git."""
        if not (ROOT / ".git").exists():
            return
        tracked = subprocess.check_output(
            ["git", "-C", str(ROOT), "ls-files", "hub"], text=True
        ).strip()
        self.assertEqual(
            tracked,
            "",
            f"hub/ must stay untracked in the code repository; found tracked files:\n{tracked}",
        )

    def test_core_layer_has_no_upward_dependencies(self):
        """rsi_lab/core/ is the bottom layer and must not import hub, lab, agent, delivery, pipeline, or tools."""
        forbidden = (
            "lab",
            "rsi_lab.hub",
            "rsi_lab.lab",
            "rsi_lab.agent",
            "rsi_lab.delivery",
            "rsi_lab.pipeline",
            "tools",
        )
        for path in sorted((ROOT / "rsi_lab" / "core").rglob("*.py")):
            for name in imports(path):
                if any(name == prefix or name.startswith(prefix + ".") for prefix in forbidden):
                    self.fail(f"Layer inversion: {path.relative_to(ROOT)} imports {name}")

    def test_hub_layer_boundary(self):
        """rsi_lab/hub/ must not import lab, agent, delivery, pipeline, or tools."""
        forbidden = (
            "lab",
            "rsi_lab.lab",
            "rsi_lab.agent",
            "rsi_lab.delivery",
            "rsi_lab.pipeline",
            "tools",
        )
        for path in sorted((ROOT / "rsi_lab" / "hub").rglob("*.py")):
            rel = path.relative_to(ROOT).as_posix()
            for name in imports(path):
                if any(name == prefix or name.startswith(prefix + ".") for prefix in forbidden):
                    self.fail(f"Layer inversion: {rel} imports {name}")

    def test_delivery_layer_boundary(self):
        """rsi_lab/delivery/ must not import lab, pipeline, or tools."""
        forbidden = ("lab", "rsi_lab.lab", "rsi_lab.pipeline", "tools")
        for path in sorted((ROOT / "rsi_lab" / "delivery").rglob("*.py")):
            for name in imports(path):
                if any(name == prefix or name.startswith(prefix + ".") for prefix in forbidden):
                    self.fail(f"Layer inversion: {path.relative_to(ROOT)} imports {name}")

    def test_production_has_no_runtime_asserts(self):
        """Production code must raise explicit exceptions instead of relying on assert (stripped under -O)."""
        paths = list(ROOT.glob("*.py"))
        for folder in ("tools", "rsi_lab"):
            paths.extend((ROOT / folder).rglob("*.py"))
        offenders = []
        for path in sorted(paths):
            tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
            lines = [n.lineno for n in ast.walk(tree) if isinstance(n, ast.Assert)]
            if lines:
                offenders.append(f"{path.relative_to(ROOT).as_posix()}: lines {lines[:5]}")
        self.assertEqual(offenders, [], f"Runtime assert statements found in production code: {offenders}")

    def test_production_has_no_methodtype_facade_bindings(self):
        """Do not use types.MethodType to bind module facades; import direct functions instead."""
        paths = list(ROOT.glob("*.py"))
        for folder in ("tools", "rsi_lab"):
            paths.extend((ROOT / folder).rglob("*.py"))
        offenders = []
        for path in sorted(paths):
            tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
            for node in ast.walk(tree):
                if isinstance(node, ast.ImportFrom) and node.module == "types":
                    if any(a.name == "MethodType" for a in node.names):
                        offenders.append(f"{path.relative_to(ROOT).as_posix()}:{node.lineno}")
        self.assertEqual(offenders, [], f"MethodType facade bindings found in production code: {offenders}")

    def test_direct_cycles(self):
        """Only direct, mutual imports between root modules, including inside functions."""
        dependencies = {
            path.stem: {name.split(".")[0] for name in imports(path)}
            for path in ROOT.glob("*.py")
        }
        cycles = {
            (a, b)
            for a, targets in dependencies.items()
            for b in targets
            if a < b and a in dependencies.get(b, ())
        }
        self.assertEqual(cycles, KNOWN_CYCLES)
