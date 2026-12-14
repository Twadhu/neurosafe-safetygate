"""Offline study of the channel-fusion brain on recorded EEG plus simulated voice/silent speech.

The EEG readings are the decoder's real probabilities on held-out people (three overlapping
windows per trial, for two imagery modes: steering and longitudinal). Voice and silent-speech
readings are simulated (see ``channels``), so every number involving them is conditional on the
assumed error models. Operating points are chosen on validation people and reported on other
people; confidence intervals resample people, not trials.
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np

from .channels import (
    CHANNELS,
    EEG,
    THROAT,
    THROAT_MODEL,
    VOICE,
    VOICE_MODEL,
    ChannelModel,
    eeg_vector,
    simulate_channel,
)
from .models import Command
from .spiking_brain import (
    COMMANDS,
    BrainConfig,
    ChannelReliability,
    SpikingDecisionCircuit,
)

STOP = COMMANDS.index(Command.STOP)
FALSE_MOTION_LIMIT = 0.10
COMBOS = (
    (EEG,), (VOICE,), (THROAT,), (EEG, VOICE), (EEG, THROAT), (VOICE, THROAT),
    (EEG, VOICE, THROAT),
)


@dataclass
class Trials:
    readings: np.ndarray  # (B, S, 3 channels, 5 commands)
    present: np.ndarray  # (B, 3) the channel produced a reading for this trial
    truth: np.ndarray  # (B,) command index
    person: np.ndarray  # (B,)
    split: np.ndarray  # (B,) "val" or "test"

    def subset(self, mask: np.ndarray) -> Trials:
        return Trials(self.readings[mask], self.present[mask], self.truth[mask],
                      self.person[mask], self.split[mask])


def load_eeg(path: str | Path, mode: str) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    data = np.load(path)
    probabilities, labels = data["P"], data["y"]
    steering = mode == "steering"
    table = (
        {0: STOP, 1: COMMANDS.index(Command.LEFT), 2: COMMANDS.index(Command.RIGHT)}
        if steering
        else {0: STOP, 1: COMMANDS.index(Command.FORWARD), 2: COMMANDS.index(Command.BACK)}
    )
    readings = np.array(
        [[eeg_vector(window, mode) for window in trial] for trial in probabilities]
    )
    truth = np.array([table[int(label)] for label in labels])
    return readings, truth, data["g"].astype(int), data["split"].astype(str)


def build_trials(
    steering_path: str | Path,
    longitudinal_path: str | Path,
    *,
    voice: ChannelModel = VOICE_MODEL,
    throat: ChannelModel = THROAT_MODEL,
    seed: int = 7,
) -> Trials:
    parts = [load_eeg(steering_path, "steering"), load_eeg(longitudinal_path, "longitudinal")]
    eeg = np.concatenate([part[0] for part in parts])
    truth = np.concatenate([part[1] for part in parts])
    person = np.concatenate([part[2] for part in parts])
    split = np.concatenate([part[3] for part in parts])
    rng = np.random.default_rng(seed)
    segments = eeg.shape[1]
    voice_reading, voice_present = simulate_channel(truth, voice, segments, rng)
    throat_reading, throat_present = simulate_channel(truth, throat, segments, rng)
    readings = np.stack([eeg, voice_reading, throat_reading], axis=2)
    present = np.stack([np.ones(len(truth), bool), voice_present, throat_present], axis=1)
    return Trials(readings, present, truth, person, split)


def _mask(trials: Trials, combo: Sequence[str]) -> np.ndarray:
    chosen = np.array([name in combo for name in CHANNELS])
    return trials.present & chosen


# ---- baselines -----------------------------------------------------------------------------

def decide_rule(trials: Trials, combo: Sequence[str], strictness: float) -> np.ndarray:
    """Confirm-or-hold: agreeing channels may each be less sure; disagreement holds."""

    active = _mask(trials, combo)
    means = trials.readings.mean(axis=1)  # (B, C, K)
    out = np.full(len(trials.truth), -1)
    for row in range(len(out)):
        channels = np.flatnonzero(active[row])
        if channels.size == 0:
            continue
        votes = means[row, channels].argmax(axis=1)
        confidences = means[row, channels, votes]
        if len(set(votes.tolist())) != 1:
            continue
        agreeing = len(channels)
        score = confidences.mean()
        if score >= strictness - 0.12 * (agreeing - 1) and votes[0] != STOP:
            out[row] = votes[0]
    return out


def decide_pool(trials: Trials, combo: Sequence[str], strictness: float) -> np.ndarray:
    """Log-opinion pool (naive Bayes with equal weights) over channels and windows."""

    active = _mask(trials, combo)
    logs = np.log(trials.readings + 0.02).mean(axis=1)  # (B, C, K)
    total = (logs * active[:, :, None]).sum(axis=1)
    total -= total.max(axis=1, keepdims=True)
    posterior = np.exp(total)
    posterior /= posterior.sum(axis=1, keepdims=True)
    best = posterior.argmax(axis=1)
    out = np.where((posterior.max(axis=1) >= strictness) & (best != STOP), best, -1)
    out[~active.any(axis=1)] = -1
    return out


def decide_spiking(
    trials: Trials, combo: Sequence[str], strictness: float, *, gains=None,
    config: BrainConfig | None = None, seed: int = 11,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    base = config or BrainConfig()
    circuit = SpikingDecisionCircuit(replace(base, decision_rate_hz=strictness), seed=seed)
    active = _mask(trials, combo)
    result = circuit.run(trials.readings, np.ones(3) if gains is None else gains, active)
    decision = np.where(result.decision == STOP, -1, result.decision)
    decision[~active.any(axis=1)] = -1
    return decision, result.time_s, result.evidence


# ---- metrics -------------------------------------------------------------------------------

def score(truth: np.ndarray, decision: np.ndarray) -> dict[str, float]:
    motion = truth != STOP
    moved = decision >= 0
    rest = ~motion
    def rate(flags: np.ndarray) -> float:
        return float(flags.mean()) if flags.size else float("nan")

    return {
        "rest_false_motion": rate(moved[rest]),
        "correct": rate(decision[motion] == truth[motion]),
        "wrong": rate(moved[motion] & (decision[motion] != truth[motion])),
        "held": rate(~moved[motion]),
    }


def cluster_bootstrap(
    trials: Trials, decision_a: np.ndarray, decision_b: np.ndarray, metric: str,
    *, rounds: int = 1000, seed: int = 3,
) -> tuple[float, float, float]:
    """Mean difference (a - b) with a person-level bootstrap 95% interval."""

    people = np.unique(trials.person)
    rng = np.random.default_rng(seed)
    rows = {int(p): np.flatnonzero(trials.person == p) for p in people}
    full = score(trials.truth, decision_a)[metric] - score(trials.truth, decision_b)[metric]
    diffs = []
    for _ in range(rounds):
        sample = rng.choice(people, size=len(people), replace=True)
        index = np.concatenate([rows[int(p)] for p in sample])
        a = score(trials.truth[index], decision_a[index])[metric]
        b = score(trials.truth[index], decision_b[index])[metric]
        diffs.append(a - b)
    low, high = np.nanpercentile(diffs, [2.5, 97.5])
    return float(full), float(low), float(high)


def choose_strictness(
    decide: Callable[[Trials, float], np.ndarray], validation: Trials, grid: Sequence[float],
    limit: float = FALSE_MOTION_LIMIT,
) -> float:
    """Loosest setting whose false motion on rest stays within the limit (the best 'correct')."""

    best, best_correct = None, -1.0
    for value in grid:
        metrics = score(validation.truth, decide(validation, value))
        if metrics["rest_false_motion"] <= limit and metrics["correct"] > best_correct:
            best, best_correct = value, metrics["correct"]
    return float(best if best is not None else max(grid))


# ---- learning experiment --------------------------------------------------------------------

def reliability_experiment(
    trials: Trials, combo: Sequence[str], *, degrade: str = VOICE, good: float = 0.92,
    bad: float = 0.35, strictness: float = 29.0, block: int = 60, seed: int = 5,
    learn: bool = True, label_noise: float = 0.10,
) -> dict[str, object]:
    """A channel is accurate, then becomes unreliable (loud room). Does learned trust help?

    Trials are processed in blocks. After each block, decisions the user would confirm (+1) or
    undo (-1) update the channel gains (label_noise flips that feedback). With ``learn`` False
    the gains stay equal, which is the control.
    """

    rng = np.random.default_rng(seed)
    order = rng.permutation(len(trials.truth))
    half = len(order) // 2
    rebuilt = []
    for part, accuracy in ((order[:half], good), (order[half:], bad)):
        model = (VOICE_MODEL if degrade == VOICE else THROAT_MODEL).with_accuracy(accuracy)
        sub = trials.subset(part)
        reading, present = simulate_channel(
            sub.truth, model, sub.readings.shape[1], np.random.default_rng(seed + int(accuracy * 100))
        )
        index = CHANNELS.index(degrade)
        readings = sub.readings.copy()
        readings[:, :, index, :] = reading
        sub_present = sub.present.copy()
        sub_present[:, index] = present
        rebuilt.append(Trials(readings, sub_present, sub.truth, sub.person, sub.split))
    stream = Trials(*(np.concatenate([getattr(r, f) for r in rebuilt]) for f in
                      ("readings", "present", "truth", "person", "split")))
    learner = ChannelReliability(CHANNELS, rate=0.15)
    outcomes, gain_trace = [], []
    for start in range(0, len(stream.truth), block):
        chunk = stream.subset(np.arange(start, min(start + block, len(stream.truth))))
        active = _mask(chunk, combo)
        circuit = SpikingDecisionCircuit(replace(BrainConfig(), decision_rate_hz=strictness),
                                         seed=seed + start)
        result = circuit.run(chunk.readings, learner.vector() if learn else np.ones(3), active)
        decided = (result.decision >= 0) & (result.decision != STOP)
        right = result.decision == chunk.truth
        outcomes.append((start, decided, right, chunk.truth != STOP))
        gain_trace.append(dict(learner.gains))
        if learn:
            means = chunk.readings.mean(axis=1)  # (block, channels, commands)
            for row in np.flatnonzero(decided):
                reward = 1.0 if right[row] else -1.0
                if rng.random() < label_noise:
                    reward = -reward
                agrees = means[row].argmax(axis=1) == result.decision[row]
                learner.update(reward, agrees, active[row])
    phase = lambda lo, hi: [o for o in outcomes if lo <= o[0] < hi]
    summary = {}
    for name, lo, hi in (("good", 0, half), ("bad", half, len(stream.truth))):
        decided = np.concatenate([o[1] for o in phase(lo, hi)])
        right = np.concatenate([o[2] for o in phase(lo, hi)])
        motion = np.concatenate([o[3] for o in phase(lo, hi)])
        summary[name] = {
            "correct": float((right & motion).sum() / max(motion.sum(), 1)),
            "wrong": float((decided & ~right & motion).sum() / max(motion.sum(), 1)),
            "rest_false_motion": float((decided & ~motion).sum() / max((~motion).sum(), 1)),
        }
    summary["final_gains"] = gain_trace[-1]
    return summary


def operating_curve(
    decide: Callable[[Trials, float], np.ndarray], trials: Trials, grid: Sequence[float]
) -> list[dict[str, float]]:
    """(rest false motion, correct, wrong) for every strictness value, sorted by false motion."""

    rows = [{"strictness": float(v), **score(trials.truth, decide(trials, v))} for v in grid]
    return sorted(rows, key=lambda r: (r["rest_false_motion"], -r["correct"]))


def correct_at_false_motion(curve: Sequence[dict[str, float]], level: float) -> float | None:
    """Best correct-motion rate reachable at or below ``level`` false motion (linear between
    the two bracketing points); ``None`` if no point is that strict."""

    points = [(r["rest_false_motion"], r["correct"]) for r in curve]
    below = [p for p in points if p[0] <= level]
    if not below:
        return None
    best = max(below, key=lambda p: p[1])
    above = [p for p in points if p[0] > level]
    if not above:
        return best[1]
    nxt = min(above, key=lambda p: p[0])
    span = nxt[0] - best[0]
    if span <= 0:
        return best[1]
    return best[1] + (nxt[1] - best[1]) * (level - best[0]) / span


def curve_study(steering: str, longitudinal: str, out: str,
                combos: Sequence[Sequence[str]] = ((EEG,), (EEG, VOICE), (EEG, THROAT)),
                levels: Sequence[float] = (0.02, 0.05, 0.10)) -> dict:
    """Compare methods at the same false-motion level on the test people (no threshold choice)."""

    test = build_trials(steering, longitudinal)
    test = test.subset(test.split == "test")
    grids = {
        "rule": [round(x, 3) for x in np.linspace(0.30, 0.98, 24)],
        "pool": [round(x, 3) for x in np.linspace(0.30, 0.995, 24)],
        "spiking": [float(x) for x in np.arange(20.0, 33.5, 1.0)],
    }
    results: dict[str, object] = {}
    for combo in combos:
        deciders = {
            "rule": lambda t, v, c=combo: decide_rule(t, c, v),
            "pool": lambda t, v, c=combo: decide_pool(t, c, v),
            "spiking": lambda t, v, c=combo: decide_spiking(t, c, v)[0],
        }
        row = {}
        for label, decide in deciders.items():
            curve = operating_curve(decide, test, grids[label])
            row[label] = {f"correct_at_{level:.2f}": correct_at_false_motion(curve, level)
                          for level in levels}
            row[label]["curve"] = curve
        results["+".join(combo)] = row
        print("+".join(combo), {k: {m: v for m, v in r.items() if m != "curve"}
                              for k, r in row.items()}, flush=True)
    Path(out).write_text(json.dumps(results, indent=2))
    return results


def run_study(steering: str, longitudinal: str, out: str, *, quick: bool = False) -> dict:
    trials = build_trials(steering, longitudinal)
    validation = trials.subset(trials.split == "val")
    test = trials.subset(trials.split == "test")
    rule_grid = [round(x, 2) for x in np.linspace(0.30, 0.95, 14)]
    pool_grid = [round(x, 2) for x in np.linspace(0.30, 0.98, 14)]
    spike_grid = [20.0, 23.0, 25.0, 27.0, 29.0, 31.0, 33.0] if not quick else [25.0]
    results: dict[str, object] = {}
    for combo in COMBOS:
        name = "+".join(combo)
        row: dict[str, object] = {}
        decisions = {}
        for label, decide, grid in (
            ("rule", lambda t, v, c=combo: decide_rule(t, c, v), rule_grid),
            ("pool", lambda t, v, c=combo: decide_pool(t, c, v), pool_grid),
            ("spiking", lambda t, v, c=combo: decide_spiking(t, c, v)[0], spike_grid),
        ):
            chosen = choose_strictness(decide, validation, grid)
            decision = decide(test, chosen)
            decisions[label] = decision
            row[label] = {"strictness": chosen, **score(test.truth, decision)}
        _, times, _ = decide_spiking(test, combo, row["spiking"]["strictness"])
        correct = decisions["spiking"] == test.truth
        row["spiking"]["median_time_s"] = (
            float(np.nanmedian(times[correct])) if correct.any() else None
        )
        for metric in ("correct", "rest_false_motion", "wrong"):
            for rival in ("rule", "pool"):
                row[f"spiking_minus_{rival}_{metric}"] = cluster_bootstrap(
                    test, decisions["spiking"], decisions[rival], metric
                )
        results[name] = row
        print(name, json.dumps({k: row[k] for k in ("rule", "pool", "spiking")}), flush=True)
    results["reliability"] = {
        "learned": reliability_experiment(trials, (EEG, VOICE), learn=True),
        "equal_gains": reliability_experiment(trials, (EEG, VOICE), learn=False),
    }
    Path(out).write_text(json.dumps(results, indent=2))
    return results


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("steering")
    parser.add_argument("longitudinal")
    parser.add_argument("--out", default="fusion_study.json")
    parser.add_argument("--quick", action="store_true")
    args = parser.parse_args(argv)
    run_study(args.steering, args.longitudinal, args.out, quick=args.quick)


if __name__ == "__main__":
    main()

