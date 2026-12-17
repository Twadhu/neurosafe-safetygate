"""Non-blocking JSON-lines client for the loopback NeuroSafe companion protocol."""

from __future__ import annotations

import json
import socket
import threading
from collections.abc import Callable
from concurrent.futures import Future
from typing import Any

ACTIONS = ("emergency_stop", "release_emergency_stop", "pause", "resume", "reset")
SNAPSHOT_FIELDS = (
    "timestamp",
    "status",
    "eeg",
    "odometry",
    "front_lidar",
    "rear_lidar",
    "cmd_vel",
    "path",
    "ages_s",
    "connected",
    "socket_connected",
    "simulation_ready",
    "telemetry_fresh",
    "generation",
    "nodes",
)
MAX_LINE_BYTES = 1_048_576


class CompanionClient:
    """Receive snapshots and resolve command Futures without blocking the UI thread."""

    def __init__(
        self,
        host: str,
        port: int,
        token: str,
        *,
        on_snapshot: Callable[[dict[str, Any]], None] | None = None,
        on_connection: Callable[[bool], None] | None = None,
        on_ack: Callable[[dict[str, Any]], None] | None = None,
        on_error: Callable[[str], None] | None = None,
        connect_factory: Callable[..., socket.socket] = socket.create_connection,
        command_timeout_s: float = 0.8,
    ) -> None:
        if host != "127.0.0.1":
            raise ValueError("Companion connections are restricted to 127.0.0.1")
        self.host = host
        self.port = port
        self.token = token
        self.on_snapshot = on_snapshot
        self.on_connection = on_connection
        self.on_ack = on_ack
        self.on_error = on_error
        self._connect = connect_factory
        self.command_timeout_s = command_timeout_s
        self._socket: socket.socket | None = None
        self._socket_lock = threading.Lock()
        self._pending_lock = threading.Lock()
        self._pending: dict[str, Future[dict[str, Any]]] = {}
        self._stop = threading.Event()
        self._connected = threading.Event()
        self._thread: threading.Thread | None = None
        self._latest: dict[str, Any] | None = None
        self._latest_lock = threading.Lock()

    @property
    def connected(self) -> bool:
        return self._connected.is_set()

    @property
    def latest(self) -> dict[str, Any] | None:
        with self._latest_lock:
            return dict(self._latest) if self._latest is not None else None

    def start(self) -> None:
        if self._thread is not None and self._thread.is_alive():
            return
        self._stop.clear()
        self._thread = threading.Thread(
            target=self._run, name="neurosafe-companion", daemon=True
        )
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        self._close_socket()
        if self._thread is not None:
            self._thread.join(timeout=2.0)
        self._set_connected(False)
        self._fail_pending(ConnectionError("Companion client stopped"))

    def _run(self) -> None:
        while not self._stop.is_set():
            try:
                sock = self._connect((self.host, self.port), timeout=1.0)
                sock.settimeout(0.5)
                with self._socket_lock:
                    self._socket = sock
                self._set_connected(True)
                self._read_loop(sock)
            except (OSError, ValueError) as exc:
                if not self._stop.is_set():
                    self._emit_error(f"companion: {exc}")
            finally:
                self._close_socket()
                self._set_connected(False)
                if not self._stop.is_set():
                    self._fail_pending(ConnectionError("Companion socket disconnected"))
            self._stop.wait(0.5)

    def _read_loop(self, sock: socket.socket) -> None:
        # Raw recv tolerates transient socket timeouts; makefile/readline may permanently
        # poison its buffered reader after a timeout on some Python versions.
        incoming = bytearray()
        while not self._stop.is_set():
            try:
                chunk = sock.recv(65536)
            except TimeoutError:
                continue
            if not chunk:
                return
            incoming.extend(chunk)
            if len(incoming) > MAX_LINE_BYTES and b"\n" not in incoming:
                raise ValueError("Companion JSON line exceeds 1 MiB")
            while b"\n" in incoming:
                line, _, remainder = incoming.partition(b"\n")
                incoming = bytearray(remainder)
                if len(line) > MAX_LINE_BYTES:
                    raise ValueError("Companion JSON line exceeds 1 MiB")
                try:
                    text = line.decode("utf-8")
                except UnicodeDecodeError:
                    self._emit_error("companion: ignored non-UTF-8 line")
                    continue
                self.handle_line(text)

    def handle_line(self, text: str) -> None:
        """Validate one protocol line; malformed input is ignored, never synthesized."""

        try:
            payload = json.loads(text)
        except (TypeError, json.JSONDecodeError):
            self._emit_error("companion: ignored malformed JSON")
            return
        if not isinstance(payload, dict):
            self._emit_error("companion: expected a JSON object")
            return
        kind = payload.get("type")
        if kind == "snapshot":
            data = payload.get("data")
            if not isinstance(data, dict):
                self._emit_error("companion: snapshot data must be an object")
                return
            normalized = {key: data.get(key) for key in SNAPSHOT_FIELDS}
            if not isinstance(normalized["ages_s"], dict):
                normalized["ages_s"] = {}
            with self._latest_lock:
                self._latest = normalized
            if self.on_snapshot is not None:
                self.on_snapshot(dict(normalized))
        elif kind in ("ack", "command_result"):
            action = payload.get("action")
            if action not in ACTIONS or not isinstance(payload.get("ok"), bool):
                self._emit_error("companion: invalid command acknowledgement")
                return
            ack = {
                "action": action,
                "ok": payload["ok"],
                "message": str(payload.get("message", "")),
                "kind": kind,
            }
            with self._pending_lock:
                future = self._pending.get(action)
            if kind == "ack" and future is not None and not future.done():
                future.set_result(ack)
            if self.on_ack is not None:
                self.on_ack(ack)

    def request(self, action: str) -> Future[dict[str, Any]]:
        """Send a command and immediately return a Future with a short ack deadline."""

        if action not in ACTIONS:
            raise ValueError(f"Unsupported companion action: {action}")
        future: Future[dict[str, Any]] = Future()
        with self._pending_lock:
            if action in self._pending and not self._pending[action].done():
                future.set_exception(RuntimeError(f"Command {action} is already pending"))
                return future
            self._pending[action] = future
        future.add_done_callback(lambda _future: self._forget_pending(action, future))
        if not self.connected:
            future.set_exception(ConnectionError("Companion socket is unavailable"))
            return future
        message = {
            "type": "command",
            "token": self.token,
            "action": action,
        }
        try:
            raw = (json.dumps(message, separators=(",", ":")) + "\n").encode("utf-8")
            with self._socket_lock:
                if self._socket is None:
                    raise ConnectionError("Companion socket is unavailable")
                self._socket.sendall(raw)
        except OSError as exc:
            future.set_exception(ConnectionError(str(exc)))
            return future
        timer = threading.Timer(
            self.command_timeout_s,
            lambda: future.set_exception(TimeoutError(f"No ack for {action}")),
        )
        timer.name = f"neurosafe-{action}-ack"
        timer.daemon = True
        future.add_done_callback(lambda _future: timer.cancel())
        timer.start()
        return future

    def _forget_pending(self, action: str, future: Future[dict[str, Any]]) -> None:
        with self._pending_lock:
            if self._pending.get(action) is future:
                self._pending.pop(action, None)

    def _fail_pending(self, error: Exception) -> None:
        with self._pending_lock:
            pending = list(self._pending.values())
        for future in pending:
            if not future.done():
                future.set_exception(error)

    def _set_connected(self, connected: bool) -> None:
        was_connected = self.connected
        if connected:
            self._connected.set()
        else:
            self._connected.clear()
        if was_connected != connected and self.on_connection is not None:
            self.on_connection(connected)

    def _close_socket(self) -> None:
        with self._socket_lock:
            sock, self._socket = self._socket, None
        if sock is not None:
            try:
                sock.shutdown(socket.SHUT_RDWR)
            except OSError:
                pass
            try:
                sock.close()
            except OSError:
                pass

    def _emit_error(self, message: str) -> None:
        if self.on_error is not None:
            try:
                self.on_error(message)
            except Exception:  # noqa: BLE001 - error callbacks are isolated from the socket loop
                return
