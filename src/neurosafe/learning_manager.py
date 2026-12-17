"""Safe, bounded and reversible learning memory for use between missions.

Only learned channel gains, motor-skill weights and body/context gains are persisted.  In
particular, this module has no ROS dependency and never serializes or changes safety-gate
configuration, decision thresholds, emergency limits, live eligibility traces or raw sensor data.
Files are untrusted: strict validation and a checksum precede every restore, and the convenience
restore/rollback APIs fall back to nominal cold-start state when a checkpoint cannot be trusted.
"""

from __future__ import annotations

import hashlib
import hmac
import json
import os
import re
import stat
import tempfile
from collections.abc import Mapping
from dataclasses import dataclass, field
from math import isfinite
from pathlib import Path

from .embodied.context import (
    BODY_GAIN_MAX,
    BODY_GAIN_MIN,
    GAIN_MAX,
    GAIN_MIN,
    ContextLibrary,
    ContextRecord,
)
from .embodied.plasticity import RewardModulatedPlasticity
from .spiking_brain import ChannelReliability

SCHEMA = "neurosafe.safe-learning"
VERSION = 1
MAX_FILE_BYTES = 128 * 1024
MAX_ENTRIES = 64
MAX_CONTEXTS = 32
_NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,63}")
_BODY_NAME = re.compile(r"(?:base|marked|low_gain|ctx[0-9]{1,6})")
_CONTEXT_NAME = re.compile(r"ctx[0-9]{1,6}")
_TOP_KEYS = {"schema", "version", "revision", "snapshot", "sha256"}
_SNAPSHOT_KEYS = {"channel_gains", "skill_weights", "body_gains", "contexts"}
_CONTEXT_KEYS = {"name", "forward", "turn", "visits"}


class LearningCheckpointError(ValueError):
    """A learning checkpoint is missing, malformed, inconsistent or untrusted."""


@dataclass(frozen=True)
class MissionOutcome:
    """Safety evidence required before learned state may become an accepted checkpoint."""

    completed: bool
    collisions: int
    margin_violations: int
    safety_violations: int
    samples: int

    def rejection_reason(self, minimum_samples: int) -> str | None:
        if type(self.completed) is not bool:
            return "completed must be a boolean"
        for name in ("collisions", "margin_violations", "safety_violations", "samples"):
            value = getattr(self, name)
            if type(value) is not int or value < 0:
                return f"{name} must be a non-negative integer"
        if not self.completed:
            return "mission did not complete"
        if self.collisions:
            return "mission had collisions"
        if self.margin_violations:
            return "mission had safety-margin violations"
        if self.safety_violations:
            return "mission had safety violations"
        if self.samples < minimum_samples:
            return f"mission has fewer than {minimum_samples} samples"
        return None


def _number(value: object, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not isfinite(value):
        raise LearningCheckpointError(f"{name} must be a finite number")
    return float(value)


def _mapping(value: object, name: str) -> dict:
    if not isinstance(value, dict):
        raise LearningCheckpointError(f"{name} must be an object")
    return value


def _validate_named_gains(
    rows: object,
    name: str,
    *,
    minimum: float,
    maximum: float,
    name_pattern: re.Pattern[str] = _NAME,
) -> dict[str, float]:
    values = _mapping(rows, name)
    if len(values) > MAX_ENTRIES:
        raise LearningCheckpointError(f"{name} has too many entries")
    clean: dict[str, float] = {}
    for key, value in values.items():
        if not isinstance(key, str) or not name_pattern.fullmatch(key):
            raise LearningCheckpointError(f"invalid name in {name}")
        gain = _number(value, f"{name}.{key}")
        if not minimum <= gain <= maximum:
            raise LearningCheckpointError(f"{name}.{key} is outside safe bounds")
        clean[key] = gain
    return clean


@dataclass
class LearningSnapshot:
    """Detached learned state; empty sections mean nominal cold start for that component."""

    channel_gains: dict[str, float] = field(default_factory=dict)
    skill_weights: dict[str, float] = field(default_factory=dict)
    body_gains: dict[str, dict[str, float]] = field(default_factory=dict)
    contexts: tuple[dict[str, object], ...] = ()

    def __post_init__(self) -> None:
        self.validate()

    @property
    def empty(self) -> bool:
        return not (self.channel_gains or self.skill_weights or self.body_gains or self.contexts)

    def validate(self) -> None:
        self.channel_gains = _validate_named_gains(
            self.channel_gains, "channel_gains", minimum=0.01, maximum=4.0
        )
        self.skill_weights = _validate_named_gains(
            self.skill_weights, "skill_weights", minimum=0.05, maximum=4.0
        )
        if self.skill_weights.get("wait", 1.0) != 1.0:
            raise LearningCheckpointError("the wait skill cannot be learned")

        body = _mapping(self.body_gains, "body_gains")
        if len(body) > MAX_CONTEXTS:
            raise LearningCheckpointError("body_gains has too many entries")
        clean_body: dict[str, dict[str, float]] = {}
        for name, row in body.items():
            if not isinstance(name, str) or not _BODY_NAME.fullmatch(name):
                raise LearningCheckpointError("invalid body context name")
            values = _mapping(row, f"body_gains.{name}")
            if set(values) != {"forward", "turn"}:
                raise LearningCheckpointError("body context has unexpected fields")
            gains = {
                key: _number(values[key], f"body_gains.{name}.{key}")
                for key in ("forward", "turn")
            }
            if any(not BODY_GAIN_MIN <= gain <= BODY_GAIN_MAX for gain in gains.values()):
                raise LearningCheckpointError("body gain outside safe bounds")
            clean_body[name] = gains
        self.body_gains = clean_body

        if not isinstance(self.contexts, (list, tuple)) or len(self.contexts) > MAX_CONTEXTS:
            raise LearningCheckpointError("invalid contexts")
        clean_contexts = []
        names = set()
        for row in self.contexts:
            values = _mapping(row, "context")
            if set(values) != _CONTEXT_KEYS:
                raise LearningCheckpointError("context has unexpected fields")
            name = values["name"]
            if not isinstance(name, str) or not _CONTEXT_NAME.fullmatch(name) or name in names:
                raise LearningCheckpointError("invalid or duplicate context name")
            names.add(name)
            forward = _number(values["forward"], "context forward")
            turn = _number(values["turn"], "context turn")
            if not GAIN_MIN <= forward <= GAIN_MAX or not GAIN_MIN <= turn <= GAIN_MAX:
                raise LearningCheckpointError("context gain outside safe bounds")
            if forward < 0.25:
                raise LearningCheckpointError("a stalled context cannot be restored as a skill")
            visits = values["visits"]
            if type(visits) is not int or not 1 <= visits <= 10**6:
                raise LearningCheckpointError("invalid context visit count")
            clean_contexts.append(
                {"name": name, "forward": forward, "turn": turn, "visits": visits}
            )
        self.contexts = tuple(clean_contexts)

    def as_dict(self) -> dict[str, object]:
        self.validate()
        return {
            "channel_gains": dict(self.channel_gains),
            "skill_weights": dict(self.skill_weights),
            "body_gains": {name: dict(gains) for name, gains in self.body_gains.items()},
            "contexts": [dict(row) for row in self.contexts],
        }

    @classmethod
    def from_dict(cls, value: object) -> LearningSnapshot:
        rows = _mapping(value, "snapshot")
        if set(rows) != _SNAPSHOT_KEYS:
            raise LearningCheckpointError("snapshot has unexpected fields")
        return cls(
            dict(_mapping(rows["channel_gains"], "channel_gains")),
            dict(_mapping(rows["skill_weights"], "skill_weights")),
            dict(_mapping(rows["body_gains"], "body_gains")),
            tuple(rows["contexts"]) if isinstance(rows["contexts"], list) else rows["contexts"],
        )


@dataclass(frozen=True)
class CommitResult:
    committed: bool
    reason: str
    revision: int | None = None
    snapshot: LearningSnapshot | None = None

    @property
    def accepted(self) -> bool:
        return self.committed


@dataclass(frozen=True)
class RestoreResult:
    restored: bool
    source: str
    status: str
    revision: int | None
    snapshot: LearningSnapshot

    @property
    def cold(self) -> bool:
        return not self.restored


def _canonical_body(schema: str, version: int, revision: int, snapshot: dict) -> bytes:
    return json.dumps(
        {"schema": schema, "version": version, "revision": revision, "snapshot": snapshot},
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    ).encode("utf-8")


def _digest(schema: str, version: int, revision: int, snapshot: dict) -> str:
    return hashlib.sha256(_canonical_body(schema, version, revision, snapshot)).hexdigest()


def _json_object(pairs: list[tuple[str, object]]) -> dict:
    result = {}
    for key, value in pairs:
        if key in result:
            raise LearningCheckpointError(f"duplicate JSON field: {key}")
        result[key] = value
    return result


def _reject_json_constant(value: str) -> None:
    raise LearningCheckpointError(f"non-finite JSON number: {value}")


class LearningManager:
    """Persist accepted learning and retain exactly one previous accepted revision.

    ``accepted.json`` is the latest accepted checkpoint and ``previous.json`` is its immediate
    predecessor.  Each commit rotates those files using atomic replacement.  A rollback promotes
    the predecessor and discards the rejected newer revision; it never toggles back to that
    rejected state on a subsequent rollback.
    """

    def __init__(
        self,
        directory: str | Path,
        *,
        min_samples: int = 20,
        min_context_ticks: int = 5,
        max_file_bytes: int = MAX_FILE_BYTES,
    ) -> None:
        if type(min_samples) is not int or min_samples < 1:
            raise ValueError("min_samples must be a positive integer")
        if type(min_context_ticks) is not int or min_context_ticks < 1:
            raise ValueError("min_context_ticks must be a positive integer")
        if type(max_file_bytes) is not int or not 1 <= max_file_bytes <= MAX_FILE_BYTES:
            raise ValueError(f"max_file_bytes must be in [1, {MAX_FILE_BYTES}]")
        self.directory = Path(directory)
        self.min_samples = min_samples
        self.min_context_ticks = min_context_ticks
        self.max_file_bytes = max_file_bytes

    @property
    def latest_path(self) -> Path:
        return self.directory / "accepted.json"

    @property
    def previous_path(self) -> Path:
        return self.directory / "previous.json"

    # ----- capture and restore -----------------------------------------------------------

    def capture(
        self,
        *,
        reliability: ChannelReliability | None = None,
        plasticity: RewardModulatedPlasticity | None = None,
        body_models: Mapping[str, object] | None = None,
        context_library: ContextLibrary | None = None,
    ) -> LearningSnapshot:
        """Capture only allow-listed learned values, never transient traces or raw signals."""

        channels = (
            {name: reliability.gains[name] for name in reliability.channels}
            if reliability is not None
            else {}
        )
        skills = (
            {name: plasticity.weights[name] for name in plasticity.skills}
            if plasticity is not None
            else {}
        )
        body = (
            {
                str(name): {"forward": model.forward, "turn": model.turn}
                for name, model in body_models.items()
            }
            if body_models is not None
            else {}
        )
        contexts = (
            tuple(context_library.to_dict(min_ticks=self.min_context_ticks)["contexts"])
            if context_library is not None
            else ()
        )
        return LearningSnapshot(channels, skills, body, contexts)

    def restore_snapshot(
        self,
        snapshot: LearningSnapshot,
        *,
        reliability: ChannelReliability | None = None,
        plasticity: RewardModulatedPlasticity | None = None,
        body_models: Mapping[str, object] | None = None,
        context_library: ContextLibrary | None = None,
    ) -> None:
        """Validate every supplied target before applying an all-or-nothing logical restore.

        Runtime bounds and configuration are read for validation but are never replaced from the
        checkpoint.  Missing snapshot sections deliberately reset their supplied targets to nominal.
        """

        snapshot.validate()
        channel_gains: dict[str, float] = {}
        skill_weights: dict[str, float] = {}
        body_updates: list[tuple[object, float, float]] = []
        context_records: list[ContextRecord] = []

        if reliability is not None:
            if snapshot.channel_gains:
                if set(snapshot.channel_gains) != set(reliability.channels):
                    raise LearningCheckpointError("channel set does not match the runtime")
                channel_gains = dict(snapshot.channel_gains)
            else:
                channel_gains = dict.fromkeys(reliability.channels, 1.0)
            if any(
                not reliability.lower <= gain <= reliability.upper
                for gain in channel_gains.values()
            ):
                raise LearningCheckpointError("channel gain outside this runtime's bounds")

        if plasticity is not None:
            if snapshot.skill_weights:
                if set(snapshot.skill_weights) != set(plasticity.skills):
                    raise LearningCheckpointError("motor-skill set does not match the runtime")
                skill_weights = dict(snapshot.skill_weights)
            else:
                skill_weights = dict.fromkeys(plasticity.skills, 1.0)
            if any(
                not plasticity.minimum_weight <= weight <= plasticity.maximum_weight
                for weight in skill_weights.values()
            ):
                raise LearningCheckpointError("motor-skill weight outside this runtime's bounds")

        if body_models is not None:
            if snapshot.body_gains and set(snapshot.body_gains) != set(body_models):
                raise LearningCheckpointError("body context set does not match the runtime")
            for name, model in body_models.items():
                gains = snapshot.body_gains.get(name, {"forward": 1.0, "turn": 1.0})
                body_updates.append((model, gains["forward"], gains["turn"]))

        if context_library is not None:
            if len(snapshot.contexts) > context_library.max_contexts:
                raise LearningCheckpointError("too many contexts for this runtime")
            rows = snapshot.contexts or (
                {"name": "ctx0", "forward": 1.0, "turn": 1.0, "visits": 1},
            )
            for row in rows:
                if row["forward"] < context_library.stall_gain:
                    raise LearningCheckpointError("context is below this runtime's stall bound")
                context_records.append(
                    ContextRecord(
                        str(row["name"]), float(row["forward"]), float(row["turn"]), 0,
                        int(row["visits"]),
                    )
                )

        # Mutations begin only after every section and runtime compatibility check has passed.
        if reliability is not None:
            reliability.gains = channel_gains
            reliability.updates = 0
        if plasticity is not None:
            plasticity.weights = skill_weights
            plasticity.clear_eligibility()
            plasticity.last_reward = None
            plasticity.update_count = 0
            plasticity.positive_update_count = 0
            plasticity.negative_update_count = 0
        for model, forward, turn in body_updates:
            model.forward = forward
            model.turn = turn
        if context_library is not None:
            context_library.contexts = context_records
            context_library.active = 0
            context_library.created = 0
            context_library.recalled = 0
            context_library._counter = 1 + max(
                int(record.name[3:]) for record in context_records
            )
            context_library.start_mission()

    # ----- strict file handling ----------------------------------------------------------

    def _encode(self, revision: int, snapshot: LearningSnapshot) -> bytes:
        body = snapshot.as_dict()
        document = {
            "schema": SCHEMA,
            "version": VERSION,
            "revision": revision,
            "snapshot": body,
            "sha256": _digest(SCHEMA, VERSION, revision, body),
        }
        try:
            encoded = (json.dumps(document, indent=2, sort_keys=True, allow_nan=False) + "\n").encode(
                "utf-8"
            )
        except (TypeError, ValueError) as exc:
            raise LearningCheckpointError("snapshot cannot be encoded safely") from exc
        if len(encoded) > self.max_file_bytes:
            raise LearningCheckpointError("checkpoint exceeds the configured size limit")
        return encoded

    def _read(self, path: Path) -> tuple[int, LearningSnapshot, bytes]:
        try:
            info = path.stat()
            if not stat.S_ISREG(info.st_mode):
                raise LearningCheckpointError("checkpoint is not a regular file")
            if not 0 < info.st_size <= self.max_file_bytes:
                raise LearningCheckpointError("checkpoint is empty or too large")
            with path.open("rb") as stream:
                raw = stream.read(self.max_file_bytes + 1)
            if len(raw) > self.max_file_bytes:
                raise LearningCheckpointError("checkpoint grew beyond the size limit")
            document = json.loads(
                raw.decode("utf-8"),
                object_pairs_hook=_json_object,
                parse_constant=_reject_json_constant,
            )
        except LearningCheckpointError:
            raise
        except (OSError, UnicodeDecodeError, ValueError, TypeError, RecursionError) as exc:
            raise LearningCheckpointError(f"cannot read valid checkpoint JSON: {exc}") from exc

        if not isinstance(document, dict) or set(document) != _TOP_KEYS:
            raise LearningCheckpointError("checkpoint has unexpected fields")
        if document["schema"] != SCHEMA or type(document["version"]) is not int \
                or document["version"] != VERSION:
            raise LearningCheckpointError("unsupported checkpoint schema or version")
        revision = document["revision"]
        if type(revision) is not int or revision < 1:
            raise LearningCheckpointError("invalid checkpoint revision")
        snapshot_rows = _mapping(document["snapshot"], "snapshot")
        checksum = document["sha256"]
        if not isinstance(checksum, str) or not re.fullmatch(r"[0-9a-f]{64}", checksum):
            raise LearningCheckpointError("invalid checkpoint checksum")
        expected = _digest(SCHEMA, VERSION, revision, snapshot_rows)
        if not hmac.compare_digest(checksum, expected):
            raise LearningCheckpointError("checkpoint checksum mismatch")
        snapshot = LearningSnapshot.from_dict(snapshot_rows)
        return revision, snapshot, raw

    def load(
        self, path: str | Path | None = None
    ) -> LearningSnapshot:
        """Strictly load one checkpoint; invalid or absent files raise and restore nothing."""

        _, snapshot, _ = self._read(Path(path) if path is not None else self.latest_path)
        return snapshot

    def _atomic_write(self, path: Path, content: bytes) -> None:
        if len(content) > self.max_file_bytes:
            raise LearningCheckpointError("checkpoint exceeds the configured size limit")
        path.parent.mkdir(parents=True, exist_ok=True)
        descriptor, temporary = tempfile.mkstemp(
            dir=path.parent, prefix=f".{path.name}.", suffix=".tmp"
        )
        try:
            with os.fdopen(descriptor, "wb") as stream:
                stream.write(content)
                stream.flush()
                os.fsync(stream.fileno())
            os.replace(temporary, path)
        except BaseException:
            Path(temporary).unlink(missing_ok=True)
            raise

    def _discard_files(self) -> None:
        self.latest_path.unlink(missing_ok=True)
        self.previous_path.unlink(missing_ok=True)

    def _cold(
        self,
        status: str,
        targets: dict[str, object],
        *,
        discard: bool = False,
    ) -> RestoreResult:
        empty = LearningSnapshot()
        # Runtime safety takes precedence over checkpoint cleanup.  Even an unlink failure must
        # never strand the rejected learned values in the live controller.
        self.restore_snapshot(empty, **targets)
        if discard:
            try:
                self._discard_files()
            except OSError as exc:
                raise LearningCheckpointError(
                    f"runtime reset to nominal, but checkpoint cleanup failed: {exc}"
                ) from exc
        return RestoreResult(False, "cold", status, None, empty)

    def restore(
        self,
        *,
        reliability: ChannelReliability | None = None,
        plasticity: RewardModulatedPlasticity | None = None,
        body_models: Mapping[str, object] | None = None,
        context_library: ContextLibrary | None = None,
    ) -> RestoreResult:
        """Warm-start from the latest accepted file, or reset supplied targets to cold start."""

        targets = {
            "reliability": reliability,
            "plasticity": plasticity,
            "body_models": body_models,
            "context_library": context_library,
        }
        try:
            revision, snapshot, _ = self._read(self.latest_path)
            self.restore_snapshot(snapshot, **targets)
        except (LearningCheckpointError, OSError, ValueError, TypeError, KeyError) as exc:
            return self._cold(f"cold: checkpoint rejected ({exc})", targets)
        return RestoreResult(
            True, "latest", "warm: accepted checkpoint restored", revision, snapshot
        )

    # ----- mission-gated commit and rollback --------------------------------------------

    def commit(
        self,
        outcome: MissionOutcome,
        *,
        snapshot: LearningSnapshot | None = None,
        reliability: ChannelReliability | None = None,
        plasticity: RewardModulatedPlasticity | None = None,
        body_models: Mapping[str, object] | None = None,
        context_library: ContextLibrary | None = None,
    ) -> CommitResult:
        """Commit only a completed, violation-free mission with enough independent samples.

        A rejected outcome never captures state and never touches either checkpoint file.  Supply
        either a detached ``snapshot`` or component sources, not both.
        """

        if not isinstance(outcome, MissionOutcome):
            return CommitResult(False, "rejected: outcome must be a MissionOutcome")
        reason = outcome.rejection_reason(self.min_samples)
        if reason is not None:
            return CommitResult(False, f"rejected: {reason}")
        if snapshot is not None and any(
            source is not None for source in (reliability, plasticity, body_models, context_library)
        ):
            return CommitResult(False, "rejected: provide snapshot or component sources, not both")
        try:
            candidate = snapshot if snapshot is not None else self.capture(
                reliability=reliability,
                plasticity=plasticity,
                body_models=body_models,
                context_library=context_library,
            )
            candidate.validate()
            if candidate.empty:
                return CommitResult(False, "rejected: snapshot contains no learned state")
        except (LearningCheckpointError, ValueError, TypeError, KeyError, AttributeError) as exc:
            return CommitResult(False, f"rejected: invalid snapshot ({exc})")

        current: tuple[int, LearningSnapshot, bytes] | None = None
        if self.latest_path.exists():
            try:
                current = self._read(self.latest_path)
            except LearningCheckpointError:
                # A corrupt latest file is not evidence and cannot become the previous accepted
                # revision. The verified candidate may instead begin a clean revision history.
                current = None
        revision = 1 if current is None else current[0] + 1
        try:
            encoded = self._encode(revision, candidate)
            if current is not None:
                self._atomic_write(self.previous_path, current[2])
            self._atomic_write(self.latest_path, encoded)
            if current is None:
                self.previous_path.unlink(missing_ok=True)
        except (LearningCheckpointError, OSError) as exc:
            return CommitResult(False, f"rejected: checkpoint write failed ({exc})", revision)
        return CommitResult(True, f"accepted revision {revision}", revision, candidate)

    def rollback(
        self,
        *,
        reliability: ChannelReliability | None = None,
        plasticity: RewardModulatedPlasticity | None = None,
        body_models: Mapping[str, object] | None = None,
        context_library: ContextLibrary | None = None,
    ) -> RestoreResult:
        """Restore the previous accepted revision, or nominal cold start if none is trustworthy."""

        targets = {
            "reliability": reliability,
            "plasticity": plasticity,
            "body_models": body_models,
            "context_library": context_library,
        }
        try:
            latest_revision, _, _ = self._read(self.latest_path)
            previous_revision, previous, previous_raw = self._read(self.previous_path)
            if previous_revision >= latest_revision:
                raise LearningCheckpointError("previous revision is not older than the latest")
            # Rotate on disk before exposing the state. Any failure below invalidates both files
            # and resets runtime state rather than leaving a rejected revision active.
            self._atomic_write(self.latest_path, previous_raw)
            self.previous_path.unlink()
            self.restore_snapshot(previous, **targets)
        except (LearningCheckpointError, OSError, ValueError, TypeError, KeyError) as exc:
            try:
                return self._cold(
                    f"cold: rollback rejected ({exc})", targets, discard=True
                )
            except (OSError, ValueError, TypeError, KeyError, AttributeError) as cold_exc:
                raise LearningCheckpointError(f"rollback failed closed: {cold_exc}") from cold_exc
        return RestoreResult(
            True,
            "previous",
            "warm: rolled back to previous accepted checkpoint",
            previous_revision,
            previous,
        )
