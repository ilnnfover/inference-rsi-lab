import unittest
from types import SimpleNamespace

from tools.replay.subgraphs import summarize, trace


class StopCompiling(Exception):
    pass


class Subgraphs(unittest.TestCase):
    def setUp(self):
        self.events = []
        self.cache = SimpleNamespace(autograd_cache_key=lambda x: (x,) if x else None)
        self.compiler = SimpleNamespace(compile=self.backend)
        self.bounds = SimpleNamespace(start=1, end=8192)

    def backend(self, graph):
        if graph == "error":
            raise RuntimeError("compiler failed")
        if graph == "disabled":
            return graph
        key = self.cache.autograd_cache_key(graph)
        if key == ("hit",):
            raise StopCompiling
        return graph

    def manager(self, manager, graph, *_args):
        if graph == "file":
            return graph
        try:
            return manager.compiler.compile(graph)
        except StopCompiling:
            return "loaded"

    def call(self, graph, index=0, count=1):
        compile_graph = trace(self.manager, self.cache, StopCompiling, 1, self.events.append)
        return compile_graph(self, graph, [], {}, None, self.bounds, index, count)

    def test_backend_counts(self):
        graphs = ["same", "same", "hit", None, "disabled", "file"]
        actual = [self.call(name, i, len(graphs)) for i, name in enumerate(graphs)]
        self.assertEqual(actual, ["same", "same", "loaded", None, "disabled", "file"])
        result, = summarize(self.events, [1])
        self.assertEqual(result["submitted"], 6)
        self.assertEqual(result["memory_hits"], 1)
        self.assertEqual(result["manager_loads"], 1)
        self.assertEqual(result["backend_compiles"], 4)
        self.assertEqual(result["unique_keys"], 2)
        self.assertEqual(result["no_key"], 3)
        self.assertEqual(result["key_not_called"], 2)
        self.assertIsNone(self.events[2]["backend_s"])

    def test_region_cost_excludes_hits_triton_and_different_layouts(self):
        for i, name in enumerate(["a", "hit", "a", "b", "b", "c"]):
            self.call(name, i, 6)
            self.events[-1].update(
                diagnostic={"operations": "same", "input_layout": int(name == "c"), "triton_calls": int(name == "b")},
                backend_s=None if name == "hit" else i + 1,
            )
        result, = summarize(self.events, [1])
        self.assertEqual(result["repeated_non_triton"], [
            {"indices": [0, 2], "backend_s": 4, "after_first_s": 3},
        ])

    def test_restores_hooks_on_failure(self):
        key, backend = self.cache.autograd_cache_key, self.compiler.compile
        with self.assertRaisesRegex(RuntimeError, "compiler failed"):
            self.call("error")
        self.assertIs(self.cache.autograd_cache_key, key)
        self.assertIs(self.compiler.compile, backend)
        self.assertEqual(self.events, [])

    def test_reject_partial_trace(self):
        self.call("first", 0, 2)
        with self.assertRaisesRegex(ValueError, "rank"):
            summarize(self.events, [0, 1])
        with self.assertRaisesRegex(ValueError, "编号"):
            summarize(self.events, [1])
        self.call("second", 1, 2)
        self.bounds.start = 32
        self.call("third")
        self.assertEqual(len(summarize(self.events, [1])), 2)
