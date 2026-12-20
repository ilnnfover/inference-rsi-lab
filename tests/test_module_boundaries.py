import ast
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
KNOWN_CYCLES = {("coding", "progress"), ("evidence", "hub"), ("hub", "report")}


def imports(path):
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                yield alias.name
        elif isinstance(node, ast.ImportFrom):
            for alias in node.names:
                yield f"{node.module or ''}.{alias.name}"


class ModuleBoundaries(unittest.TestCase):
    def test_production_does_not_import_tests(self):
        paths = list(ROOT.glob("*.py"))
        for folder in ("tools", "rsi_lab"):
            paths.extend((ROOT / folder).rglob("*.py"))
        for path in paths:
            for name in imports(path):
                if any(part == "tests" or part.startswith("test_") for part in name.split(".")):
                    self.fail(f"{path.relative_to(ROOT)} imports {name}")

    def test_lab_cli_does_not_import_lab_or_hub(self):
        modules = {name.split(".")[0] for name in imports(ROOT / "lab_cli.py")}
        self.assertEqual(modules & {"lab", "hub"}, set())

    def test_direct_cycles(self):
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
