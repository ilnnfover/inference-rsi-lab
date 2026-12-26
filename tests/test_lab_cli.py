import io
import unittest
from contextlib import redirect_stderr, redirect_stdout
from unittest.mock import patch

import lab
from rsi_lab import hub
from rsi_lab.lab.cli import hub_parser


class LabCLI(unittest.TestCase):
    def test_hub_help_and_dispatch_cover_the_same_commands(self):
        parser = hub_parser()
        commands = next(action.choices for action in parser._actions if action.dest == "cmd")
        self.assertEqual(set(commands), lab.HUB_COMMANDS)
        for name, command in commands.items():
            with self.subTest(name=name), redirect_stdout(io.StringIO()) as out:
                with self.assertRaises(SystemExit) as result:
                    lab._main([name, "--help"])
                self.assertEqual(result.exception.code, 0)
                self.assertEqual(out.getvalue(), command.format_help())

    def test_task_and_opportunity_keep_workload_fields_separate_from_confirmation(self):
        common = ["--title", "trial", "--phase", "decode", "--workspace", "isolated"]
        declared = ["--input-len", "64", "--batch", "2", "--noise-floor", "0", "--blocks", "1"]
        cases = [
            (["task", "create", "task1", "--confirm-blocks", "3"], "create_task", {}),
            (["opp", "add", "opp1", "--target", "x", "--observation", "y",
              "--hypothesis", "z", "--falsifier", "f"], "create_opportunity", None),
        ]
        for argv, handler, empty in cases:
            with (
                self.subTest(command=argv[0]),
                patch.object(hub, handler, return_value={}) as create,
                patch.object(lab, "_select_workspace") as select,
                redirect_stdout(io.StringIO()),
            ):
                lab._main(argv + common)
                self.assertEqual(create.call_args.kwargs["workload"], empty)
                lab._main(argv + common + declared)
                select.assert_called_with("isolated")
                args = create.call_args.kwargs
                self.assertEqual(args["phase"], "decode")
                self.assertEqual(args["workload"], {"input_len": 64, "batch": 2, "noise_floor": 0.0, "blocks": 1})
                if handler == "create_task":
                    self.assertEqual(args["confirm_settings"], {"blocks": 3})

    def test_conflicting_routes_fail_before_execution(self):
        for argv in [
            ["submit", "r", "--task", "t", "--pre-verify", "--from-quick"],
            ["task", "release", "t", "--claim-id", "a", "--status", "submitted"],
        ]:
            with self.subTest(argv=argv), redirect_stderr(io.StringIO()):
                with self.assertRaises(SystemExit) as result:
                    hub_parser().parse_args(argv)
                self.assertEqual(result.exception.code, 2)
