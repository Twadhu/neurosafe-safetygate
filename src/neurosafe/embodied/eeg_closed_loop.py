"""Recorded-EEG steering decisions in the closed loop with the contextual controller (phase 3).

The recorded pilot (``reports/eeg-command-steering-pilot/trials.csv``, PhysioNet EEGMMIDB, ten
participants, leave-participant-out decoder) stores, for every cue-aligned trial, the true cue and
what each decision policy did with the decoder output. This module replays those *recorded
decisions* as the intent input of the embodied controller:

* the simulated operator wants to steer toward the next waypoint, so every few seconds a recorded
  trial of the matching cue (LEFT_FIST when the waypoint is on the left, RIGHT_FIST on the right)
  is drawn and its recorded policy output (HOLD / LEFT / RIGHT) becomes the intent for that window;
* a decision arrives every ``TRIAL_SECONDS`` (the ROS replay node publishes every 2 s) and stays
  valid for ``VALID_SECONDS`` (the SafetyGate command timeout, 0.5 s); after that the intent is
  STOP, so the robot moves only in short bursts, exactly like the ROS node;
* the controller only ever lets an intent bias a candidate that already passes its own safety
  checks, and HOLD freezes the robot, exactly like the ROS node;
* the recorded file keeps the decoder's top score, not the full probability vector, so the score
  is used as the intent confidence and the SafetyGate input path is not re-run here.

It is a cue-conditioned replay: it answers "what does today's measured decoder do to a closed
loop", not "can a person drive the robot". Nothing here is live or online EEG.
"""

from __future__ import annotations

import csv
import json
from collections import defaultdict
from dataclasses import dataclass, replace
from math import atan2, isfinite
from pathlib import Path
from random import Random
from statistics import mean

from ..models import Command
from .shift import (
    BRAKING_GAIN_FLOOR,
    INERTIA_PROFILES,
    SIGHT_M,
    ShiftMission,
    _bootstrap_ci,
    make_scenario,
)
from .world import Pose, wrap

POLICIES = ("always_hold", "forced_binary_motion", "three_class_argmax", "three_class_abstention")
PERFECT = "perfect_decoder"  # reference: the decoder always returns the operator's wish
DECISIONS = {"HOLD": Command.STOP, "LEFT": Command.LEFT, "RIGHT": Command.RIGHT}
NEED_CUES = {Command.LEFT: "LEFT_FIST", Command.RIGHT: "RIGHT_FIST"}
CUES = ("REST", "LEFT_FIST", "RIGHT_FIST")
DEFAULT_TRIALS = Path(__file__).resolve().parents[3] / "reports" / "eeg-command-steering-pilot" / "trials.csv"
TRIAL_SECONDS = 2.0  # ROS replay node period_seconds default
VALID_SECONDS = 0.5  # SafetyGate command_timeout_ms default; the node holds after this
EEG_MAX_TICKS = 2400  # 240 s: the 42 s autonomous limit would only measure how rarely EEG acts
EEG_FAMILIES = ("popup", "blocked-mud", "recurring")
EEG_SEEDS = tuple(range(6000, 6015))  # fresh; no tuning happens in this module
CONTROLLERS = ("adaptive-spiking", "contextual")
PROFILES = ("ideal", "heavy")


@dataclass(frozen=True)
class Trial:
    participant: int
    true_cue: str
    top_score: float
    decisions: dict[str, Command]


def load_trials(path: str | Path = DEFAULT_TRIALS) -> list[Trial]:
    """Read and validate the recorded trials; any malformed row rejects the whole file."""

    with Path(path).open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    if not rows:
        raise ValueError("no recorded EEG trials")
    trials = []
    for index, row in enumerate(rows, start=1):
        try:
            participant = int(row["participant"])
            cue = row["true_cue"]
            score = float(row["top_score"])
            decisions = {policy: DECISIONS[row[policy]] for policy in POLICIES}
        except (KeyError, ValueError) as exc:
            raise ValueError(f"trial {index} is malformed: {exc}") from exc
        if cue not in CUES or not isfinite(score) or not 0.0 <= score <= 1.0:
            raise ValueError(f"trial {index} has an invalid cue or score")
        trials.append(Trial(participant, cue, score, decisions))
    return trials


class RecordedIntent:
    """Supply one recorded decision per trial window to ``ShiftMission``."""

    def __init__(self, trials: list[Trial], policy: str, participant: int, seed: int,
                 trial_seconds: float = TRIAL_SECONDS, valid_seconds: float = VALID_SECONDS) -> None:
        if policy not in (*POLICIES, PERFECT):
            raise ValueError(f"policy must be one of {(*POLICIES, PERFECT)}")
        if not all(isfinite(v) and v > 0 for v in (trial_seconds, valid_seconds)):
            raise ValueError("trial_seconds and valid_seconds must be positive and finite")
        self.policy = policy
        self.trial_seconds = trial_seconds
        self.valid_seconds = valid_seconds
        self._pool: dict[str, list[Trial]] = defaultdict(list)
        for trial in trials:
            if trial.participant == participant:
                self._pool[trial.true_cue].append(trial)
        if not all(self._pool[cue] for cue in NEED_CUES.values()):
            raise ValueError("the participant has no recorded LEFT_FIST / RIGHT_FIST trials")
        self._rng = Random(seed)
        self._slot = -1
        self._current: tuple[Command, float] = (Command.STOP, 0.0)
        # Decision-level counts, judged against the operator's wish when the decision is made.
        self.decisions = {"hold": 0, "correct": 0, "wrong": 0}

    @staticmethod
    def need(pose: Pose, route: tuple, goal: tuple[float, float]) -> Command:
        """Which way the operator wants to steer: toward the next waypoint (else the goal)."""

        target = route[0] if route else goal
        angle = wrap(atan2(target[1] - pose.y, target[0] - pose.x) - pose.heading)
        return Command.LEFT if angle >= 0 else Command.RIGHT

    def sample(self, now: float, need: Command) -> tuple[Command, float]:
        slot = int(now // self.trial_seconds)
        if slot != self._slot:
            self._slot = slot
            if self.policy == PERFECT:
                self._current = (need, 0.9)
            else:
                trial = self._rng.choice(self._pool[NEED_CUES[need]])
                decision = trial.decisions[self.policy]
                self._current = (decision, trial.top_score if decision != Command.STOP else 0.0)
            kind = ("hold" if self._current[0] == Command.STOP
                    else "correct" if self._current[0] == need else "wrong")
            self.decisions[kind] += 1
        if now - slot * self.trial_seconds >= self.valid_seconds:
            return Command.STOP, 0.0  # the decision has timed out; hold until the next one
        return self._current


def _run(family: str, seed: int, controller: str, profile: str, policy: str | None,
         trials: list[Trial], participants: list[int]) -> dict:
    truth = None if profile == "ideal" else INERTIA_PROFILES[profile]
    scenario = make_scenario(family, seed)
    if truth is not None:
        scenario = replace(scenario, dynamics=truth)
    options = {} if truth is None else {"braking_gain_floor": BRAKING_GAIN_FLOOR,
                                        "sight_m": SIGHT_M, "recovery": True}
    participant = participants[seed % len(participants)]
    source = (None if policy is None else
              RecordedIntent(trials, policy, participant, seed * 7919 + len(policy)))
    row = ShiftMission(family, seed, controller, scenario=scenario, dynamics=truth,
                       intent_source=source, max_ticks=EEG_MAX_TICKS, **options).run()
    counts = source.decisions if source else {"hold": 0, "correct": 0, "wrong": 0}
    return {**row, "profile": profile, "policy": policy or "autonomous",
            "participant": participant, "decisions": dict(counts)}


def _summ(rows: list[dict]) -> dict:
    done = [r for r in rows if r["reached_goal"]]
    decided = {k: sum(r["decisions"][k] for r in rows) for k in ("hold", "correct", "wrong")}
    total = sum(decided.values())
    moved = decided["correct"] + decided["wrong"]
    return {
        "missions": len(rows), "completed": len(done),
        "collided_missions": sum(bool(r["collisions"]) for r in rows),
        "margin_violation_missions": sum(r["margin_violations"] > 0 for r in rows),
        "false_halts": sum(r["halted_safely"] for r in rows),
        "mean_completed_time_s": round(mean(r["time_s"] for r in done), 1) if done else None,
        "mean_goal_error_m": round(mean(r["goal_error_m"] for r in rows), 2),
        "decisions": total,
        "hold_share": round(decided["hold"] / total, 3) if total else None,
        "steer_accuracy": round(decided["correct"] / moved, 3) if moved else None,
    }


def _paired(rows: list[dict]) -> dict:
    """Contextual minus adaptive, same family/seed/policy/profile, on jointly completed missions."""

    key = lambda r: (r["profile"], r["policy"], r["family"], r["seed"])
    base = {key(r): r for r in rows if r["arm"] == "adaptive-spiking"}
    both = [(r, base[key(r)]) for r in rows if r["arm"] == "contextual" and key(r) in base
            and r["reached_goal"] and base[key(r)]["reached_goal"]]
    out = {"pairs": sum(1 for r in rows if r["arm"] == "contextual"), "jointly_completed": len(both)}
    if len(both) >= 2:
        deltas = [a["time_s"] - b["time_s"] for a, b in both]
        low, high = _bootstrap_ci(deltas)
        out.update(mean_time_delta_s=round(mean(deltas), 2),
                   ci95_time_delta_s=[round(low, 2), round(high, 2)])
        rmse = [(a["prediction_rmse_m"], b["prediction_rmse_m"]) for a, b in both
                if a["prediction_rmse_m"] is not None and b["prediction_rmse_m"]]
        if rmse:
            out["mean_prediction_rmse_ratio"] = round(mean(x / y for x, y in rmse), 3)
    return out


def eeg_context_study(seeds: tuple[int, ...] = EEG_SEEDS,
                      families: tuple[str, ...] = EEG_FAMILIES,
                      profiles: tuple[str, ...] = PROFILES,
                      policies: tuple[str, ...] = (*POLICIES, PERFECT),
                      trials: list[Trial] | None = None) -> dict:
    if not seeds or len(set(seeds)) != len(seeds):
        raise ValueError("seeds must be non-empty and unique")
    trials = load_trials() if trials is None else trials
    participants = sorted({t.participant for t in trials})
    rows = [_run(f, s, c, p, pol, trials, participants)
            for p in profiles for f in families for s in seeds for c in CONTROLLERS
            for pol in (None, *policies)]
    table = {
        p: {pol or "autonomous": {c: _summ([r for r in rows if r["profile"] == p
                                            and r["policy"] == (pol or "autonomous")
                                            and r["arm"] == c]) for c in CONTROLLERS}
            for pol in (None, *policies)} for p in profiles}
    paired = {p: {pol or "autonomous": _paired([r for r in rows if r["profile"] == p
                                                 and r["policy"] == (pol or "autonomous")])
                  for pol in (None, *policies)} for p in profiles}
    return {
        "source": "cue-conditioned replay of recorded PhysioNet EEGMMIDB decoder decisions",
        "trials_file": "reports/eeg-command-steering-pilot/trials.csv",
        "participants": participants, "seeds": list(seeds), "families": list(families),
        "max_seconds": EEG_MAX_TICKS * 0.1, "trial_seconds": TRIAL_SECONDS,
        "aggregate": table, "paired_contextual_minus_adaptive": paired,
        "limitations": "Offline decisions replayed in a simulator; the operator model chooses the "
                       "matching cue for the next waypoint. Not live EEG, not a person driving, "
                       "not a medical device. The file stores top scores, not full probability "
                       "vectors, so the SafetyGate input path is not re-run.",
        "runs": rows,
    }


def main() -> None:  # pragma: no cover - thin artifact writer exercised by CI
    result = eeg_context_study()
    out = Path("artifacts")
    out.mkdir(exist_ok=True)
    (out / "shift_eeg_context_study.json").write_text(json.dumps(result, indent=2) + "\n",
                                                       encoding="utf-8")
    print(json.dumps({"aggregate": result["aggregate"],
                      "paired": result["paired_contextual_minus_adaptive"]}, indent=2))


if __name__ == "__main__":
    main()
