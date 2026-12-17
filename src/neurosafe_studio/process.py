"""Narrow WSL process manager using per-process sessions and owned PGIDs only."""

from __future__ import annotations

import shlex
import subprocess
import threading
import uuid
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any

from .config import StudioConfig, validate_name, validate_posix_path

LogCallback = Callable[[str, str], None]
ExitCallback = Callable[["ManagedProcess", int], None]
LineCallback = Callable[[str], None]

# wsl.exe can discard positional arguments following bash -lc on Windows. Fixed,
# shell-quoted environment assignments and an argv array are therefore prepended to this
# constant script. setsid creates one owned WSL session/PGID per process.
_WRAPPER = r"""set -eo pipefail
export ROS_DOMAIN_ID="$NEUROSAFE_ROS_DOMAIN_ID"
export ROS_LOCALHOST_ONLY=1
export NEUROSAFE_SIMULATION_ONLY=1
export PYTHONPATH="$NEUROSAFE_REPOSITORY_ROOT/src:$NEUROSAFE_REPOSITORY_ROOT/.venv-wsl/lib/python3.12/site-packages${PYTHONPATH:+:$PYTHONPATH}"
export NEUROSAFE_RUN_DIR="$NEUROSAFE_RUN_DIRECTORY"
mkdir -p -- "$NEUROSAFE_RUN_DIR"
cd -- "$NEUROSAFE_CWD"
source "$NEUROSAFE_ROS_SETUP"
if [[ "$NEUROSAFE_REQUIRES_WORKSPACE" == "1" ]]; then
    if [[ ! -f install/setup.bash ]]; then
        if [[ "$NEUROSAFE_BUILD_IF_MISSING" == "1" ]]; then
            colcon build --symlink-install --packages-select neurosafe_ros
        else
            printf '%s\n' 'ROS workspace is not built: install/setup.bash is missing' >&2
            exit 20
        fi
    fi
    source install/setup.bash
fi
cd -- "$NEUROSAFE_RUN_DIR"
pid_file="$NEUROSAFE_RUN_DIR/$NEUROSAFE_PROCESS_NAME.pid"
exec setsid --wait bash -c 'printf "%s\n" "$$" > "$1"; printf "__NEUROSAFE_PGID__=%s\n" "$$"; shift; exec "$@"' neurosafe-studio "$pid_file" "${NEUROSAFE_ARGV[@]}"
"""


@dataclass
class ManagedProcess:
    """A single WSL Popen and, once announced by the wrapper, its inner PGID."""

    name: str
    popen: subprocess.Popen[str]
    argv: tuple[str, ...]
    run_directory: str
    started_at: str
    pgid: int | None = None
    returncode: int | None = None
    pgid_ready: threading.Event = field(default_factory=threading.Event, repr=False)

    @property
    def display_command(self) -> str:
        redacted = [
            "token:=<redacted>" if part.startswith("token:=") else part
            for part in self.argv
        ]
        return shlex.join(redacted)


class ProcessManager:
    """Start and stop only processes created by this manager instance.

    There is intentionally no ``wsl --terminate``, distribution shutdown, ``pkill``,
    ``killall``, arbitrary shell command, or device-management API.
    """

    def __init__(
        self,
        config: StudioConfig,
        *,
        popen_factory: Callable[..., subprocess.Popen[str]] = subprocess.Popen,
        run_factory: Callable[..., Any] = subprocess.run,
        on_log: LogCallback | None = None,
        on_exit: ExitCallback | None = None,
    ) -> None:
        self.config = config
        self._popen = popen_factory
        self._run = run_factory
        self._on_log = on_log
        self._on_exit = on_exit
        self._processes: dict[str, ManagedProcess] = {}
        self._lock = threading.RLock()
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S")
        self.run_directory = f"{config.run_root_wsl}/{stamp}-{uuid.uuid4().hex[:12]}"

    @property
    def processes(self) -> dict[str, ManagedProcess]:
        with self._lock:
            return dict(self._processes)

    def _wsl_prefix(self) -> list[str]:
        # --exec preserves the bash script as one argv element. The plain `--` route
        # reparses it through the default shell on some WSL versions and loses assignments.
        return ["wsl.exe", "-d", self.config.wsl_distro, "--exec"]

    def start(
        self,
        name: str,
        argv: Sequence[str],
        *,
        cwd: str | None = None,
        requires_workspace: bool = True,
        build_if_missing: bool = False,
        env: Mapping[str, str] | None = None,
        on_line: LineCallback | None = None,
        on_exit: ExitCallback | None = None,
    ) -> ManagedProcess:
        validate_name(name)
        if not argv or any(not isinstance(part, str) or not part or "\x00" in part for part in argv):
            raise ValueError("argv must contain non-empty NUL-free strings")
        if "\n" in name or "\r" in name:
            raise ValueError("Unsafe process name")
        cwd = cwd or self.config.workspace_wsl
        validate_posix_path(cwd, "process cwd")
        if env:
            # Keep the environment surface narrow: values become fixed exports in a
            # separately quoted prelude; no arbitrary shell syntax is accepted.
            import re
            if any(not re.fullmatch(r"[A-Z][A-Z0-9_]*", key) for key in env):
                raise ValueError("Only UPPER_SNAKE environment keys are allowed")
        with self._lock:
            existing = self._processes.get(name)
            if existing is not None and existing.popen.poll() is None:
                raise RuntimeError(f"Process {name!r} is already running")
            environment = {
                "NEUROSAFE_ROS_DOMAIN_ID": str(self.config.ros_domain_id),
                "NEUROSAFE_RUN_DIRECTORY": self.run_directory,
                "NEUROSAFE_CWD": cwd,
                "NEUROSAFE_ROS_SETUP": self.config.ros_setup,
                "NEUROSAFE_REQUIRES_WORKSPACE": "1" if requires_workspace else "0",
                "NEUROSAFE_BUILD_IF_MISSING": "1" if build_if_missing else "0",
                "NEUROSAFE_PROCESS_NAME": name,
                "NEUROSAFE_REPOSITORY_ROOT": self.config.repository_wsl,
            }
            if env:
                environment.update({key: str(value) for key, value in env.items()})
            prelude = "\n".join(
                f"export {key}={shlex.quote(value)}" for key, value in environment.items()
            )
            # shlex.join preserves every argument as one array element, including spaces
            # and shell metacharacters, without eval or an arbitrary-command endpoint.
            script = f"{prelude}\nNEUROSAFE_ARGV=({shlex.join(tuple(argv))})\n{_WRAPPER}"
            command = self._wsl_prefix() + ["bash", "-lc", script]
            popen = self._popen(
                command,
                stdin=subprocess.DEVNULL,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                encoding="utf-8",
                errors="replace",
                bufsize=1,
                shell=False,
            )
            managed = ManagedProcess(
                name=name,
                popen=popen,
                argv=tuple(argv),
                run_directory=self.run_directory,
                started_at=datetime.now(timezone.utc).isoformat(),
            )
            self._processes[name] = managed
            reader = threading.Thread(
                target=self._reader,
                args=(managed, on_line, on_exit),
                name=f"neurosafe-{name}-output",
                daemon=True,
            )
            reader.start()
            self._emit_log(name, f"started: {managed.display_command}")
            return managed

    def _reader(
        self,
        managed: ManagedProcess,
        on_line: LineCallback | None,
        on_exit: ExitCallback | None,
    ) -> None:
        try:
            stream = managed.popen.stdout
            if stream is not None:
                for raw_line in stream:
                    line = raw_line.rstrip("\r\n")
                    if line.startswith("__NEUROSAFE_PGID__="):
                        raw_pgid = line.partition("=")[2]
                        if raw_pgid.isdecimal() and int(raw_pgid) > 1:
                            managed.pgid = int(raw_pgid)
                            managed.pgid_ready.set()
                        continue
                    self._emit_log(managed.name, line)
                    if on_line is not None:
                        self._safe_call(on_line, line)
        except (OSError, ValueError) as exc:
            self._emit_log(managed.name, f"output reader error: {exc}")
        finally:
            try:
                code = managed.popen.wait()
            except (OSError, subprocess.SubprocessError):
                code = -1
            managed.returncode = int(code)
            managed.pgid_ready.set()
            self._emit_log(managed.name, f"exited with code {code}")
            if on_exit is not None:
                self._safe_call(on_exit, managed, int(code))
            if self._on_exit is not None:
                self._safe_call(self._on_exit, managed, int(code))

    @staticmethod
    def _safe_call(callback: Callable[..., Any], *args: Any) -> None:
        try:
            callback(*args)
        except Exception:  # noqa: BLE001 - callback failures cannot interrupt cleanup
            # UI/log callbacks must never kill output draining or process cleanup.
            return

    def _emit_log(self, name: str, line: str) -> None:
        if self._on_log is not None:
            self._safe_call(self._on_log, name, line)

    def _signal_pgid(self, pgid: int, signal: str) -> bool:
        if isinstance(pgid, bool) or not isinstance(pgid, int) or pgid <= 1:
            raise ValueError("Refusing to signal an invalid PGID")
        if signal not in ("-TERM", "-KILL"):
            raise ValueError("Unsupported process signal")
        try:
            completed = self._run(
                self._wsl_prefix() + ["kill", signal, "--", f"-{pgid}"],
                stdin=subprocess.DEVNULL,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                timeout=5,
                check=False,
                shell=False,
            )
            return completed.returncode == 0
        except (OSError, subprocess.SubprocessError):
            return False

    def stop(self, name: str, *, timeout: float = 5.0) -> bool:
        """Stop one owned PGID; fall back only to its own Windows Popen handle."""

        with self._lock:
            managed = self._processes.get(name)
        if managed is None:
            return True
        if managed.popen.poll() is not None:
            return True
        if managed.pgid is None:
            managed.pgid_ready.wait(timeout=min(2.0, max(0.0, timeout)))
        stopped = self._signal_pgid(managed.pgid, "-TERM") if managed.pgid else False
        if managed.pgid is None or not stopped:
            # This is still exclusively the Popen created above, never a system-wide match.
            try:
                managed.popen.terminate()
            except OSError:
                pass
        try:
            managed.popen.wait(timeout=max(0.1, timeout))
            return True
        except subprocess.TimeoutExpired:
            pass
        if managed.pgid:
            self._signal_pgid(managed.pgid, "-KILL")
        else:
            try:
                managed.popen.kill()
            except OSError:
                pass
        try:
            managed.popen.wait(timeout=1.0)
        except (OSError, subprocess.SubprocessError):
            return False
        return managed.popen.poll() is not None

    def stop_all(self, *, timeout_per_process: float = 5.0) -> bool:
        with self._lock:
            names = list(self._processes)
        results = [self.stop(name, timeout=timeout_per_process) for name in reversed(names)]
        return all(results)

    def close(self) -> None:
        self.stop_all()


def group_command(commands: Sequence[Sequence[str]]) -> tuple[str, ...]:
    """Build a fixed bash process group from validated internal argv arrays.

    Every argument is quoted with :func:`shlex.quote`.  The function is not exposed as a
    custom-command endpoint; callers supply only the backend's fixed ROS executables.
    """

    if not commands:
        raise ValueError("At least one command is required")
    rendered = []
    for command in commands:
        if not command or any("\x00" in part or "\n" in part or "\r" in part for part in command):
            raise ValueError("Unsafe grouped command")
        rendered.append(" ".join(shlex.quote(part) for part in command))
    # The wrapper waits for every child; stop() signals the shared setsid PGID.
    script = "set -e; " + " & ".join(rendered) + "; wait"
    return ("bash", "-lc", script)
