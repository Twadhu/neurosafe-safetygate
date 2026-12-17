"""Strict transport validation for explicitly reviewed mission-learning decisions."""

from __future__ import annotations

from math import isfinite

from .learning_manager import MissionOutcome

_REQUIRED = {
    "completed",
    "collisions",
    "margin_violations",
    "safety_violations",
    "samples",
}
_ALLOWED = _REQUIRED | {"reviewed", "mission_id", "notes"}


def parse_reviewed_mission_outcome(payload: object) -> MissionOutcome:
    """Require an explicit review flag and exact, non-negative mission safety evidence."""

    if not isinstance(payload, dict):
        raise TypeError("mission outcome must be a JSON object")
    if set(payload) - _ALLOWED or not _REQUIRED <= set(payload):
        raise ValueError("mission outcome has missing or unexpected fields")
    if payload.get("reviewed") is not True:
        raise ValueError("learning commit requires reviewed=true")
    if "mission_id" in payload and (
        not isinstance(payload["mission_id"], str) or not payload["mission_id"].strip()
    ):
        raise ValueError("mission_id must be a non-empty string")
    if "notes" in payload and not isinstance(payload["notes"], str):
        raise TypeError("notes must be a string")
    if type(payload["completed"]) is not bool:
        raise TypeError("completed must be boolean")
    for name in ("collisions", "margin_violations", "safety_violations", "samples"):
        if type(payload[name]) is not int or payload[name] < 0:
            raise ValueError(f"{name} must be a non-negative integer")
    return MissionOutcome(
        completed=payload["completed"],
        collisions=payload["collisions"],
        margin_violations=payload["margin_violations"],
        safety_violations=payload["safety_violations"],
        samples=payload["samples"],
    )


def parse_reviewed_channel_feedback(payload: object) -> tuple[int, float]:
    """Validate one reviewed confirm/undo for a specific fusion decision."""

    if not isinstance(payload, dict):
        raise TypeError("channel feedback must be a JSON object")
    required = {"reviewed", "decision_id", "reward"}
    if set(payload) != required:
        raise ValueError("channel feedback must contain exactly reviewed, decision_id and reward")
    if payload.get("reviewed") is not True:
        raise ValueError("channel feedback requires reviewed=true")
    decision_id = payload["decision_id"]
    if type(decision_id) is not int or decision_id < 1:
        raise ValueError("decision_id must be a positive integer")
    reward = payload["reward"]
    if isinstance(reward, bool) or not isinstance(reward, (int, float)):
        raise TypeError("reward must be a number, not a boolean")
    if not isfinite(reward) or not -1.0 <= float(reward) <= 1.0:
        raise ValueError("reward must be finite and in [-1, 1]")
    return decision_id, float(reward)
