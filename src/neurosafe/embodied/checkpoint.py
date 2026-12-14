"""Versioned, checksummed context-memory files and a controller factory (phase 3).

A context checkpoint is prior knowledge about body gains (for example "this floor makes the
robot move at 0.6x"). It never stores a safety setting, a threshold or live sensor state, and
the loader treats the file as untrusted input: a missing, corrupt, tampered or out-of-range file
makes the robot start with an empty memory instead of failing or accepting bad gains.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import tempfile
from math import isfinite
from pathlib import Path

from ..safety_gate import SafetyGateConfig
from ..wheelchair import WheelchairProfile
from .context import GAIN_MAX, GAIN_MIN, ContextLibrary, PredictiveMotorController
from .controller import MotorController

SCHEMA = "neurosafe.context-memory"
VERSION = 1
MAX_FILE_BYTES = 64 * 1024
_NAME = re.compile(r"ctx\d{1,6}")
_ROW_KEYS = {"name", "forward", "turn", "visits"}
_TOP_KEYS = {"schema", "version", "contexts", "sha256"}
CONTROLLER_KINDS = ("adaptive", "contextual")


class ContextMemoryError(ValueError):
    """The checkpoint file cannot be trusted."""


def _digest(contexts: list[dict]) -> str:
    body = json.dumps({"schema": SCHEMA, "version": VERSION, "contexts": contexts},
                      sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(body.encode("utf-8")).hexdigest()


def save_context_memory(library: ContextLibrary, path: str | Path, min_ticks: int = 5) -> dict:
    """Write the trusted contexts atomically (temp file, then replace)."""

    contexts = library.to_dict(min_ticks=min_ticks)["contexts"]
    document = {"schema": SCHEMA, "version": VERSION, "contexts": contexts,
                "sha256": _digest(contexts)}
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    handle, temporary = tempfile.mkstemp(dir=target.parent, prefix=target.name, suffix=".tmp")
    try:
        with os.fdopen(handle, "w", encoding="utf-8") as stream:
            json.dump(document, stream, indent=2, sort_keys=True)
            stream.write("\n")
        os.replace(temporary, target)
    except BaseException:
        Path(temporary).unlink(missing_ok=True)
        raise
    return document


def _number(value: object, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not isfinite(value):
        raise ContextMemoryError(f"{name} must be a finite number")
    return float(value)


def load_context_memory(path: str | Path, **parameters) -> ContextLibrary:
    """Load and fully validate a checkpoint; raise ``ContextMemoryError`` if anything is off."""

    source = Path(path)
    try:
        size = source.stat().st_size
    except OSError as exc:
        raise ContextMemoryError(f"cannot read checkpoint: {exc.strerror or exc}") from exc
    if size > MAX_FILE_BYTES:
        raise ContextMemoryError("checkpoint file is too large")
    try:
        document = json.loads(source.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, ValueError) as exc:
        raise ContextMemoryError("checkpoint is not valid JSON") from exc
    if not isinstance(document, dict) or set(document) != _TOP_KEYS:
        raise ContextMemoryError("checkpoint has unexpected fields")
    if document["schema"] != SCHEMA or document["version"] != VERSION:
        raise ContextMemoryError("unsupported checkpoint schema or version")
    rows = document["contexts"]
    if not isinstance(rows, list) or not rows:
        raise ContextMemoryError("checkpoint has no contexts")
    clean = []
    for row in rows:
        if not isinstance(row, dict) or set(row) != _ROW_KEYS:
            raise ContextMemoryError("context has unexpected fields")
        name = row["name"]
        if not isinstance(name, str) or not _NAME.fullmatch(name):
            raise ContextMemoryError("invalid context name")
        forward, turn = _number(row["forward"], "forward"), _number(row["turn"], "turn")
        if not all(GAIN_MIN <= gain <= GAIN_MAX for gain in (forward, turn)):
            raise ContextMemoryError("context gain outside bounds")
        visits = row["visits"]
        if isinstance(visits, bool) or not isinstance(visits, int) or not 1 <= visits <= 10**6:
            raise ContextMemoryError("invalid visit count")
        clean.append({"name": name, "forward": forward, "turn": turn, "visits": visits})
    if document["sha256"] != _digest(rows):
        raise ContextMemoryError("checkpoint checksum mismatch")
    try:
        return ContextLibrary.from_dict({"contexts": clean}, **parameters)
    except (ValueError, KeyError, TypeError) as exc:
        raise ContextMemoryError(str(exc)) from exc


def load_or_new(path: str | Path | None, **parameters) -> tuple[ContextLibrary, str]:
    """Warm start when the file is trustworthy, cold start otherwise. Never raises."""

    if not path:
        return ContextLibrary(**parameters), "cold: no checkpoint configured"
    if not Path(path).exists():
        return ContextLibrary(**parameters), "cold: checkpoint file not found"
    try:
        return load_context_memory(path, **parameters), "warm: checkpoint loaded"
    except ContextMemoryError as exc:
        return ContextLibrary(**parameters), f"cold: checkpoint rejected ({exc})"


def build_motor_controller(
    kind: str,
    gate_config: SafetyGateConfig | None = None,
    *,
    checkpoint: str | Path | None = None,
    recovery: bool = False,
    profile: WheelchairProfile | None = None,
) -> tuple[MotorController, str]:
    """Create the controller the ROS node runs; the second item says how memory started."""

    if kind not in CONTROLLER_KINDS:
        raise ValueError(f"controller kind must be one of {CONTROLLER_KINDS}")
    # A platform profile adds inertia, a stopping margin and slower planner limits. Without one
    # nothing changes, so every earlier result stays reproducible. The controller's own gate
    # keeps its configured distance: with inertia it already sweeps the braking path, and a
    # larger value there would stop the planner inside the buffer it routes through. The
    # profile's stricter distance applies to the EEG-input gate (see the ROS node).
    options = {} if profile is None else profile.controller_options()
    if kind == "adaptive":
        return MotorController("adaptive-spiking", gate_config, recovery=recovery, **options), \
            "adaptive: no context memory"
    library, status = load_or_new(checkpoint)
    controller = PredictiveMotorController(
        library, gate_config=gate_config, recovery=recovery, **options
    )
    return controller, status
