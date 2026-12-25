import fcntl
import io
import json
import os
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from functools import lru_cache
from itertools import combinations, combinations_with_replacement, pairwise
from pathlib import Path
from unittest.mock import patch

from tools.quick import quick_batches as batches
from tools.quick import quick_submissions as quick


def compatible(keys, chain):
    ordered = sorted((keys[i] for i in chain), key=len)
    return (len(ordered) == 1 or (all(len(set(k)) == len(k) for k in ordered)
                                  and all(set(x) <= set(y) for x, y in pairwise(ordered))))


def cost(chain, rounds):
    copies = 1 if len(chain) == 1 else 2
    return copies, copies * max(rounds[i] for i in chain)


def exhaustive(keys, rounds):
    """Independent oracle enumerating every partition, including singletons."""
    @lru_cache(None)
    def best(left):
        if not left:
            return 0, 0
        options = []
        for count in range(len(left)):
            for rest in combinations(left[1:], count):
                chain = (left[0], *rest)
                if compatible(keys, chain):
                    a, b = cost(chain, rounds)
                    x, y = best(tuple(i for i in left if i not in chain))
                    options.append((a + x, b + y))
        return min(options)

    return best(tuple(range(len(keys))))


def groups(*rows):
    return [[{"submission_id": f"{i}-{j}", "workload_sha256": key,
              "workload": {"rounds": 7, "phase": "decode", "batch": 32, "input_len": 1024, "output_len": 64,
                           "primary": "tpot_s", "decode_steps": 32, "noise_floor": 0.01, "blocks": 2}}
             for j, key in enumerate(row)] for i, row in enumerate(rows)]


def fixture(rows):
    return patch.object(quick, "load_groups", return_value=([(r, None) for r in rows], {}))


def ids(rows):
    return [s["submission_id"] for row in rows for s in row]


class BatchPlanner(unittest.TestCase):
    def test_matches_all_small_partitions_with_unequal_rounds(self):
        weights = {"a": 3, "b": 7, "c": 9}
        for keys in combinations_with_replacement(("a", "b", "ab", "ac", "bc", "abc"), 5):
            rounds = [sum(weights[k] for k in group) for group in keys]
            chains = batches.partition(keys, rounds)
            self.assertEqual(sorted(i for c in chains for i in c), list(range(len(keys))))
            self.assertTrue(all(compatible(keys, c) for c in chains))
            actual = tuple(map(sum, zip(*(cost(c, rounds) for c in chains), strict=True)))
            self.assertEqual(actual, exhaustive(keys, rounds), keys)

    def test_reassigns_earlier_chain_to_save_a_second_start(self):
        # Greedily joining a, a, ab leaves b, b, ac with no useful shared batch.
        keys = ("a", "a", "b", "b", "ab", "ac")
        self.assertEqual(batches.partition(keys, list(map(len, keys))), [[0, 1, 5], [2, 3, 4]])

    def test_reorders_whole_patches_without_extra_measurements(self):
        rows = groups("pd", "d", "l", "d")
        rows[0][0]["workload"]["input_len"] = 2048
        rows[2][0]["workload"]["input_len"] = 512
        with fixture(rows):
            result = batches.plan(ids(rows), compact_graphs=True)
        self.assertIsNone(result["acceptance_passed"])
        self.assertEqual(result["as_given_shared"]["order_conflicts"], ["1-0", "2-0", "3-0"])
        self.assertEqual((result["separate_starts"], result["grouped_starts"], result["planned_starts"]), (10, 8, 7))
        self.assertEqual(result["grouped_reference_rounds"], result["planned_reference_rounds"])
        first, second = result["batches"]
        self.assertEqual(first["submissions"], ["0-1", "0-0", "1-0", "3-0"])
        # Each batch must use exactly the worker's grid for its own workloads.
        engine = dict(batches.lab.engine_config(), language_model_only=True)
        for spec, group in ((first, rows[0]), (second, rows[2])):
            expected = batches.quick_graphs.compact_engine(engine, [sub["workload"] for sub in group])
            self.assertEqual(spec["capture_sizes"], expected["compilation_config"]["cudagraph_capture_sizes"])
        self.assertNotEqual(first["capture_sizes"], second["capture_sizes"])
        self.assertTrue(first["shared_baseline"])
        self.assertEqual(second["submissions"], ["2-0"])
        self.assertFalse(second["shared_baseline"])

    def test_duplicate_workloads_remain_in_their_own_patch(self):
        rows = groups("aba", "b", "b", "b")
        with fixture(rows):
            first, second = batches.plan(ids(rows))["batches"]
        self.assertEqual(first["submissions"], ids(rows[:1]))
        self.assertFalse(first["shared_baseline"])
        self.assertEqual(first["reference_rounds"], 21)
        self.assertEqual(second["submissions"], ids(rows[1:]))
        self.assertEqual(second["engine_starts"], 5)
        self.assertEqual(batches.partition(["a", "a"], [3, 3]), [[0], [1]])

    def test_pending_is_read_only_and_run_requires_explicit_ids(self):
        with (patch.object(batches.lab.hub, "board", return_value={"mode_c_verification_queue": []}),
              patch.object(quick, "screen") as screen, redirect_stdout(io.StringIO()) as out,
              redirect_stderr(io.StringIO())):
            batches.main(["--pending"])
            self.assertEqual(json.loads(out.getvalue())["planned_starts"], 0)
            for args in (["--pending", "--run", "--devices", "0,1"], ["--run", "s"],
                         ["--pending", "--request-id", "resume"], ["--request-id", "resume", "s"],
                         ["--pending", "s"], ["--compact-graphs", "s"], ["--devices", "0,1", "s"]):
                with self.assertRaises(SystemExit):
                    batches.main(args)
            with self.assertRaisesRegex(ValueError, "无效预筛请求编号"):
                batches.main(["--run", "--request-id", "../escape", "--devices", "0,1", "s"])
            screen.assert_not_called()

    def test_lock_only_serializes_the_same_request_and_releases_on_failure(self):
        lock = batches.quick_requests.request_lock
        with tempfile.TemporaryDirectory() as tmp, patch.object(batches.lab, "RUNS", Path(tmp)):
            with self.assertRaisesRegex(RuntimeError, "interrupted"), lock("first") as root:
                fd = os.open(root, os.O_RDONLY | os.O_DIRECTORY)
                self.addCleanup(os.close, fd)
                with self.assertRaises(BlockingIOError):
                    fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                with lock("other") as other:
                    self.assertNotEqual(root, other)
                raise RuntimeError("interrupted")
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            (root.parent / "alias").symlink_to(root)
            with self.assertRaisesRegex(ValueError, "符号链接"), lock("alias"):
                self.fail("symlink accepted")

    def test_preflight_rejects_the_last_batch_before_launching_the_first(self):
        rows = groups("a", "a", "a", "b")
        rows[-1][0]["workload"]["input_len"] = 129
        with fixture(rows), patch.object(quick, "screen") as screen, self.assertRaises(ValueError):
            batches.run(ids(rows), "0,1", fast_start=True, compact_graphs=True)
        screen.assert_not_called()

    def test_no_comparable_rows_never_look_free(self):
        rows = groups("x")
        report = {"starts": 2, "card_minutes": 19, "rows": [{"submission_id": "0-0", "next": "inspect_tokens"}]}
        with (fixture(rows), patch.object(quick, "screen"), redirect_stdout(io.StringIO()),
              patch.object(batches.quick_value, "load_batch", return_value=report)):
            result = batches.run(ids(rows), "0,1")
        self.assertEqual(result["card_minutes"], 19)
        self.assertEqual(result["comparable"], 0)
        self.assertIsNone(result["card_minutes_per_comparable"])

    def test_execute_uses_bound_results_and_does_not_promote_unstable_rows(self):
        rows = groups("pd", "d", "l", "d")
        folders = [Path("shared"), Path("single")]
        reports = [
            {"starts": 5, "card_minutes": 40, "rows": [
                {"submission_id": sid, "next": "unstable_reference" if sid == "3-0" else "needs_full_verify"}
                for sid in ("0-1", "0-0", "1-0", "3-0")]},
            {"starts": 2, "card_minutes": 14, "rows": [{"submission_id": "2-0", "next": "needs_full_verify"}]},
        ]
        with (fixture(rows), patch.object(quick, "screen", side_effect=folders) as screen,
              patch.object(batches, "matching_graphs", return_value=True),
              patch.object(batches.quick_value, "load_batch", side_effect=reports), redirect_stdout(io.StringIO())):
            result = batches.run(ids(rows), "0,1", fast_start=True, compact_graphs=True)
        self.assertEqual([call.kwargs["shared"] for call in screen.call_args_list], [True, False])
        self.assertEqual([call.args[0] for call in screen.call_args_list],
                         [["0-1", "0-0", "1-0", "3-0"], ["2-0"]])
        self.assertEqual(result["engine_starts"], 7)
        self.assertEqual(result["card_minutes"], 54)
        self.assertEqual(result["comparable"], 4)
        self.assertEqual(result["card_minutes_per_comparable"], 13.5)
        self.assertLessEqual(result["time_to_first_batch_s"], result["time_to_result_s"])
        self.assertIsNone(result["acceptance_passed"])
        with (fixture(rows), patch.object(quick, "screen", return_value=folders[0]) as screen,
              patch.object(batches.quick_value, "load_batch", return_value=reports[1]), redirect_stdout(io.StringIO()),
              self.assertRaisesRegex(ValueError, "排批计划")):
            batches.run(ids(rows), "0,1")
        screen.assert_called_once()
