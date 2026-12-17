from __future__ import annotations

import csv
import json
import subprocess
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from neurosafe_studio.config import ConfigurationError, StudioConfig
from neurosafe_studio.experiments import (
    DEFAULT_SEEDS,
    RESULT_PREFIX,
    ExperimentPlan,
    ExperimentRunner,
    git_commit,
)


def make_config(root: Path) -> StudioConfig:
    return StudioConfig(
        repository_root=root,
        repository_wsl="/mnt/c/My PC/repo",
        workspace_wsl="/mnt/c/My PC/repo/ros2_ws",
        companion_token="experiment-test-token-entropy",
    )


class ImmediateProcesses:
    def __init__(self, *, emit_result=True, returncode=0):
        self.run_directory = "/tmp/neurosafe-experiment"
        self.calls = []
        self.emit_result = emit_result
        self.returncode = returncode

    def start(self, name, argv, **kwargs):
        self.calls.append((name, tuple(argv), kwargs))
        seed = int(name.rsplit("-", 1)[1])
        kwargs["on_line"](f"launch seed={seed}")
        if self.emit_result:
            kwargs["on_line"](RESULT_PREFIX + json.dumps({"seed": seed, "measured": seed / 10}))
        kwargs["on_exit"](SimpleNamespace(name=name), self.returncode)
        return SimpleNamespace(name=name)

    def stop(self, name):
        return True


class PausedProcesses:
    def __init__(self):
        self.run_directory = "/tmp/neurosafe-paused"
        self.pending = {}

    def start(self, name, argv, **kwargs):
        self.pending[name] = kwargs
        return SimpleNamespace(name=name)

    def stop(self, name):
        kwargs = self.pending[name]
        kwargs["on_line"]("termination requested")
        kwargs["on_exit"](SimpleNamespace(name=name), -15)
        return True


class ExperimentPlanTests(unittest.TestCase):
    def test_default_is_editable_ten_seed_protocol(self):
        plan = ExperimentPlan()
        self.assertEqual(plan.seeds, tuple(range(1, 11)))
        self.assertEqual(DEFAULT_SEEDS, tuple(range(1, 11)))
        self.assertEqual(ExperimentPlan(seeds=(9, 2)).seeds, (9, 2))

    def test_invalid_seed_sets_and_scenarios(self):
        for seeds in ((), (1, 1), (0,), (1_000_000,), (True,)):
            with self.subTest(seeds=seeds), self.assertRaises(ConfigurationError):
                ExperimentPlan(seeds=seeds)
        with self.assertRaises(ConfigurationError):
            ExperimentPlan(scenario="unknown")

    def test_command_uses_real_integrated_sim_cli(self):
        with tempfile.TemporaryDirectory() as directory:
            config = make_config(Path(directory))
            command = ExperimentPlan(seeds=(4,), learning=False).command(config, 4)
            self.assertEqual(command[:4], (config.wsl_python, "-m", "neurosafe.cli", "integrated-sim"))
            self.assertEqual(command[command.index("--seed") + 1], "4")
            self.assertIn("--no-learning", command)
            self.assertIn("/tmp/neurosafe-studio/integrated-seed-4.json", command)
            with self.assertRaises(ConfigurationError):
                ExperimentPlan(seeds=(4,)).command(config, 5)


class ExperimentRunnerTests(unittest.TestCase):
    def test_real_stdout_result_commit_and_exports(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            processes = ImmediateProcesses()
            runner = ExperimentRunner(
                make_config(root),
                processes,
                commit_provider=lambda _root: "abc123",
            )
            runner.start(ExperimentPlan(scenario="conflict", seeds=(1, 2)))
            snapshot = runner.snapshot()
            self.assertFalse(snapshot["running"])
            self.assertEqual(snapshot["commit"], "abc123")
            self.assertEqual([run["seed"] for run in snapshot["runs"]], [1, 2])
            self.assertEqual(snapshot["settings"]["scenario"], "conflict")
            self.assertIn("launch seed=1", snapshot["runs"][0]["stdout"])
            self.assertEqual(snapshot["runs"][1]["result"], {"seed": 2, "measured": 0.2})
            self.assertTrue(all(not call[2]["build_if_missing"] for call in processes.calls))
            self.assertTrue(all(not call[2]["requires_workspace"] for call in processes.calls))

            json_path = runner.export_json(root / "report.json")
            exported = json.loads(json_path.read_text(encoding="utf-8"))
            self.assertEqual(exported["commit"], "abc123")
            self.assertEqual(exported["runs"][0]["returncode"], 0)
            self.assertTrue(exported["runs"][0]["command"][0].endswith("/.venv-wsl/bin/python"))

            csv_path = runner.export_csv(root / "report.csv")
            with csv_path.open(encoding="utf-8", newline="") as stream:
                rows = list(csv.DictReader(stream))
            self.assertEqual(len(rows), 2)
            self.assertEqual(rows[0]["scenario"], "conflict")
            self.assertEqual(rows[0]["commit"], "abc123")
            self.assertIn("launch seed=2", rows[1]["stdout"])
            self.assertIn('"measured": 0.2', rows[1]["result_json"])

    def test_missing_result_is_explicitly_unavailable(self):
        with tempfile.TemporaryDirectory() as directory:
            runner = ExperimentRunner(
                make_config(Path(directory)),
                ImmediateProcesses(emit_result=False),
                commit_provider=lambda _root: "unavailable",
            )
            runner.start(ExperimentPlan(seeds=(8,)))
            run = runner.snapshot()["runs"][0]
            self.assertEqual(run["returncode"], 0)
            self.assertEqual(run["result"], "unavailable")
            self.assertIn("launch seed=8", run["stdout"])

    def test_nonzero_exit_is_failure_not_fabricated_success(self):
        with tempfile.TemporaryDirectory() as directory:
            runner = ExperimentRunner(
                make_config(Path(directory)),
                ImmediateProcesses(returncode=2),
                commit_provider=lambda _root: "deadbeef",
            )
            runner.start(ExperimentPlan(seeds=(1, 2)))
            self.assertEqual([run["state"] for run in runner.snapshot()["runs"]], ["failed", "failed"])

    def test_stop_cancels_active_and_pending_seeds(self):
        with tempfile.TemporaryDirectory() as directory:
            processes = PausedProcesses()
            runner = ExperimentRunner(make_config(Path(directory)), processes, commit_provider=lambda _root: "abc")
            runner.start(ExperimentPlan(seeds=(1, 2, 3)))
            self.assertTrue(runner.running)
            runner.stop()
            runs = runner.snapshot()["runs"]
            self.assertEqual([run["state"] for run in runs], ["cancelled", "cancelled", "cancelled"])
            self.assertIn("termination requested", runs[0]["stdout"])
            self.assertFalse(runner.snapshot()["running"])

    def test_cli_pretty_json_is_decoded_only_from_real_stdout(self):
        stdout = '{\n  "source": "synthetic 2-D simulation",\n  "runs": [{"seed": 4}]\n}\nIntegrated simulation report: /tmp/x.json\n'
        result = ExperimentRunner._decode_cli_stdout(stdout)
        self.assertEqual(result["runs"], [{"seed": 4}])
        self.assertIsNone(ExperimentRunner._decode_cli_stdout("no result emitted"))

    def test_stdout_limit_is_recorded(self):
        with tempfile.TemporaryDirectory() as directory:
            processes = ImmediateProcesses()
            runner = ExperimentRunner(make_config(Path(directory)), processes, commit_provider=lambda _root: "abc", stdout_limit=2)
            runner.start(ExperimentPlan(seeds=(1,)))
            self.assertTrue(runner.snapshot()["runs"][0]["stdout_truncated"])


class GitTests(unittest.TestCase):
    @patch("neurosafe_studio.experiments.subprocess.run")
    def test_git_commit_uses_argument_array_without_shell(self, run):
        run.return_value = SimpleNamespace(returncode=0, stdout="abc123\n")
        self.assertEqual(git_commit(Path(".")), "abc123")
        self.assertEqual(run.call_args.args[0], ["git", "rev-parse", "HEAD"])
        self.assertFalse(run.call_args.kwargs["shell"])

    @patch("neurosafe_studio.experiments.subprocess.run", side_effect=subprocess.TimeoutExpired("git", 3))
    def test_git_failure_is_unavailable(self, _run):
        self.assertEqual(git_commit(Path(".")), "unavailable")


if __name__ == "__main__":
    unittest.main()
