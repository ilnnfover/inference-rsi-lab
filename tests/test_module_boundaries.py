import ast
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
KNOWN_CYCLES = set()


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
        for name in imports(ROOT / "lab_cli.py"):
            self.assertFalse((name + ".").startswith(("lab.", "rsi_lab.lab.")), name)

    def test_replay_validation_does_not_import_the_adapter_registry_or_cli(self):
        # Both pull in replay execution and would lead back to the auditor.
        for module in ("replay_inputs", "sources", "gdn_workloads"):
            path = ROOT / "tools" / "operator_lab" / f"{module}.py"
            with self.subTest(module=module):
                for name in imports(path):
                    self.assertNotIn("adapters", name.split("."))
                    self.assertNotIn(name, {"lab", "runner", "service"})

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
