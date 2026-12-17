"""Seeded ``neurosafe integrated-sim`` runs with evidence-only JSON/CSV exports."""

from __future__ import annotations

import csv
import json
import subprocess
import threading
from collections.abc import Callable
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .config import (
    EXPERIMENT_SCENARIOS,
    ConfigurationError,
    StudioConfig,
    validate_posix_path,
)
from .process import ManagedProcess, ProcessManager

RESULT_PREFIX = "NEUROSAFE_RESULT_JSON="
DEFAULT_SEEDS = tuple(range(1, 11))
SOURCE_MODES = ("scripted", "simulated")


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def git_commit(repository_root: Path, *, timeout: float = 3.0) -> str:
    """Return the actual Git HEAD or an explicit unavailable marker."""

    try:
        completed = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=repository_root,
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            timeout=timeout,
            check=False,
            shell=False,
        )
    except (OSError, subprocess.SubprocessError):
        return "unavailable"
    value = completed.stdout.strip()
    return value if completed.returncode == 0 and value else "unavailable"


@dataclass(frozen=True)
class ExperimentPlan:
    """Arguments supported by the repository's real integrated-sim CLI."""

    scenario: str = "agreement"
    seeds: tuple[int, ...] = DEFAULT_SEEDS
    source: str = "scripted"
    learning: bool = True

    def __post_init__(self) -> None:
        if self.scenario not in EXPERIMENT_SCENARIOS:
            raise ConfigurationError("Invalid integrated-sim experiment scenario")
        if self.source not in SOURCE_MODES or not isinstance(self.learning, bool):
            raise ConfigurationError("Invalid integrated-sim source or learning setting")
        if not 1 <= len(self.seeds) <= 100 or len(set(self.seeds)) != len(self.seeds):
            raise ConfigurationError("Use 1..100 unique seeds")
        if any(
            isinstance(seed, bool) or not isinstance(seed, int) or not 1 <= seed <= 999_999
            for seed in self.seeds
        ):
            raise ConfigurationError("Experiment seeds must be integers in 1..999999")

    def command(
        self,
        config: StudioConfig,
        seed: int,
        *,
        output_directory: str | None = None,
    ) -> tuple[str, ...]:
        if seed not in self.seeds:
            raise ConfigurationError("Seed is not part of this experiment plan")
        output_directory = output_directory or config.run_root_wsl
        validate_posix_path(output_directory, "experiment output directory")
        command = [
            config.wsl_python,
            "-m",
            "neurosafe.cli",
            "integrated-sim",
            "--scenario",
            self.scenario,
            "--seed",
            str(seed),
            "--source",
            self.source,
            "--output",
            f"{output_directory}/integrated-seed-{seed}.json",
        ]
        if not self.learning:
            command.append("--no-learning")
        return tuple(command)


@dataclass
class ExperimentRecord:
    seed: int
    state: str = "queued"
    command: tuple[str, ...] = ()
    output_file_wsl: str = ""
    started_at: str | None = None
    ended_at: str | None = None
    returncode: int | None = None
    result: dict[str, Any] | None = None
    stdout: str = ""
    stdout_truncated: bool = False

    def public(self) -> dict[str, Any]:
        value = asdict(self)
        value["command"] = list(self.command)
        value["result"] = self.result if self.result is not None else "unavailable"
        return value


class ExperimentRunner:
    """Run one real CLI process per seed sequentially and capture its actual stdout."""

    def __init__(
        self,
        config: StudioConfig,
        processes: ProcessManager,
        *,
        on_update: Callable[[dict[str, Any]], None] | None = None,
        commit_provider: Callable[[Path], str] = git_commit,
        stdout_limit: int = 16_000_000,
    ) -> None:
        self.config = config
        self.processes = processes
        self.on_update = on_update
        self.commit_provider = commit_provider
        self.stdout_limit = stdout_limit
        self._lock = threading.RLock()
        self._plan: ExperimentPlan | None = None
        self._records: list[ExperimentRecord] = []
        self._active_name: str | None = None
        self._cancel_requested = False
        self._commit = "unavailable"
        self._created_at: str | None = None

    @property
    def running(self) -> bool:
        with self._lock:
            return self._active_name is not None

    def start(self, plan: ExperimentPlan) -> None:
        with self._lock:
            if self.running:
                raise RuntimeError("An integrated-sim experiment is already running")
            self._plan = plan
            self._records = [ExperimentRecord(seed=seed) for seed in plan.seeds]
            self._cancel_requested = False
            self._commit = self.commit_provider(self.config.repository_root)
            self._created_at = utc_now()
        self._notify()
        self._start_next()

    def _start_next(self) -> None:
        with self._lock:
            if self._plan is None:
                return
            pending = next((record for record in self._records if record.state == "queued"), None)
            if self._cancel_requested or pending is None:
                if self._cancel_requested:
                    for record in self._records:
                        if record.state == "queued":
                            record.state = "cancelled"
                            record.ended_at = utc_now()
                self._active_name = None
                self._notify()
                return
            index = self._records.index(pending)
            name = f"experiment-{index + 1}-seed-{pending.seed}"
            pending.state = "running"
            pending.command = self._plan.command(
                self.config, pending.seed, output_directory=self.processes.run_directory
            )
            pending.output_file_wsl = pending.command[pending.command.index("--output") + 1]
            pending.started_at = utc_now()
            self._active_name = name
        try:
            self.processes.start(
                name,
                pending.command,
                cwd=self.config.repository_wsl,
                requires_workspace=False,
                build_if_missing=False,
                on_line=lambda line, record=pending: self._on_line(record, line),
                on_exit=lambda process, code, record=pending: self._on_exit(record, process, code),
            )
        except Exception:
            with self._lock:
                pending.state = "failed"
                pending.ended_at = utc_now()
                self._active_name = None
            self._notify()
            raise
        self._notify()

    def _on_line(self, record: ExperimentRecord, line: str) -> None:
        with self._lock:
            addition = line + "\n"
            if len(record.stdout) + len(addition) <= self.stdout_limit:
                record.stdout += addition
            else:
                record.stdout_truncated = True
            if line.startswith(RESULT_PREFIX):
                try:
                    result = json.loads(line[len(RESULT_PREFIX):])
                except json.JSONDecodeError:
                    return
                if isinstance(result, dict):
                    record.result = result
        # Process logs already stream every line.  Do not emit a full experiment snapshot
        # per JSON line; state transitions are notified on start/exit instead.

    @staticmethod
    def _decode_cli_stdout(stdout: str) -> dict[str, Any] | None:
        """Decode the real JSON object printed by neurosafe.cli, if complete."""

        start = stdout.find("{")
        if start < 0:
            return None
        try:
            value, _end = json.JSONDecoder().raw_decode(stdout[start:])
        except json.JSONDecodeError:
            return None
        return value if isinstance(value, dict) else None

    def _on_exit(self, record: ExperimentRecord, _process: ManagedProcess, code: int) -> None:
        with self._lock:
            record.returncode = code
            record.ended_at = utc_now()
            record.state = (
                "cancelled" if self._cancel_requested else "completed" if code == 0 else "failed"
            )
            if (
                record.result is None
                and code == 0
                and not record.stdout_truncated
                and not self._cancel_requested
            ):
                record.result = self._decode_cli_stdout(record.stdout)
            self._active_name = None
        self._notify()
        self._start_next()

    def stop(self) -> None:
        with self._lock:
            self._cancel_requested = True
            name = self._active_name
        if name is not None:
            self.processes.stop(name)

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            plan = asdict(self._plan) if self._plan is not None else None
            return {
                "experiment": "integrated-sim",
                "created_at": self._created_at,
                "commit": self._commit,
                "settings": plan,
                "running": self._active_name is not None,
                "cancel_requested": self._cancel_requested,
                "run_directory_wsl": self.processes.run_directory,
                "runs": [record.public() for record in self._records],
            }

    def _notify(self) -> None:
        if self.on_update is not None:
            try:
                self.on_update(self.snapshot())
            except Exception:  # noqa: BLE001 - UI updates cannot stop the experiment runner
                return

    def export_json(self, path: str | Path) -> Path:
        destination = Path(path)
        payload = self.snapshot()
        destination.write_text(
            json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
        return destination

    def export_csv(self, path: str | Path) -> Path:
        destination = Path(path)
        snapshot = self.snapshot()
        settings = snapshot["settings"] or {}
        with destination.open("w", encoding="utf-8", newline="") as stream:
            fields = [
                "experiment",
                "commit",
                "created_at",
                "scenario",
                "source",
                "learning",
                "seed",
                "state",
                "returncode",
                "started_at",
                "ended_at",
                "output_file_wsl",
                "result_json",
                "stdout",
                "stdout_truncated",
                "run_directory_wsl",
            ]
            writer = csv.DictWriter(stream, fieldnames=fields)
            writer.writeheader()
            for run in snapshot["runs"]:
                result = run["result"]
                writer.writerow(
                    {
                        "experiment": "integrated-sim",
                        "commit": snapshot["commit"],
                        "created_at": snapshot["created_at"],
                        "scenario": settings.get("scenario"),
                        "source": settings.get("source"),
                        "learning": settings.get("learning"),
                        "seed": run["seed"],
                        "state": run["state"],
                        "returncode": run["returncode"],
                        "started_at": run["started_at"],
                        "ended_at": run["ended_at"],
                        "output_file_wsl": run["output_file_wsl"],
                        "result_json": (
                            json.dumps(result, ensure_ascii=False, sort_keys=True)
                            if isinstance(result, dict)
                            else "unavailable"
                        ),
                        "stdout": run["stdout"],
                        "stdout_truncated": run["stdout_truncated"],
                        "run_directory_wsl": snapshot["run_directory_wsl"],
                    }
                )
        return destination
