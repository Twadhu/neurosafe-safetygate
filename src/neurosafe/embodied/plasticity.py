"""Bounded reward-modulated eligibility traces for embodied motor-skill learning."""

from collections.abc import Iterable
from math import exp, isfinite


class RewardModulatedPlasticity:
    """Adapt software motor-skill weights from measured task progress.

    This is a controller-level learning rule inspired by reward-modulated plasticity.
    It is not a model of biological synapses. Only fired skill channels receive an
    eligibility trace, and external safety interlocks can discard those traces.
    """

    def __init__(
        self,
        skills: Iterable[str],
        *,
        learning_rate: float = 0.025,
        trace_time_constant_s: float = 0.75,
        minimum_weight: float = 0.75,
        maximum_weight: float = 1.25,
    ) -> None:
        names = tuple(dict.fromkeys(str(skill) for skill in skills))
        if not names or any(not name for name in names):
            raise ValueError("skills must contain at least one non-empty name")
        if not isfinite(learning_rate) or not 0 < learning_rate <= 0.1:
            raise ValueError("learning_rate must be finite and in (0, 0.1]")
        if not isfinite(trace_time_constant_s) or trace_time_constant_s <= 0:
            raise ValueError("trace_time_constant_s must be finite and positive")
        if (
            not isfinite(minimum_weight)
            or not isfinite(maximum_weight)
            or not 0 < minimum_weight < 1 < maximum_weight
        ):
            raise ValueError("weight bounds must satisfy 0 < minimum < 1 < maximum")

        self.skills = names
        self.learning_rate = float(learning_rate)
        self.trace_time_constant_s = float(trace_time_constant_s)
        self.minimum_weight = float(minimum_weight)
        self.maximum_weight = float(maximum_weight)
        self.weights = dict.fromkeys(names, 1.0)
        self.eligibility = dict.fromkeys(names, 0.0)
        self.last_time: float | None = None
        self.last_reward: float | None = None
        self.last_updated_skills: tuple[str, ...] = ()
        self.update_count = 0
        self.positive_update_count = 0
        self.negative_update_count = 0

    def _advance_time(self, now: float) -> None:
        if isinstance(now, bool) or not isfinite(now):
            raise ValueError("plasticity time must be finite")
        if self.last_time is not None:
            if now < self.last_time:
                raise ValueError("plasticity time cannot move backwards")
            decay = exp(-(now - self.last_time) / self.trace_time_constant_s)
            for skill in self.skills:
                self.eligibility[skill] *= decay
        self.last_time = float(now)

    def record(self, fired_skills: Iterable[str], now: float) -> None:
        """Increase eligibility only for skill channels that actually fired."""

        fired = tuple(dict.fromkeys(str(skill) for skill in fired_skills))
        unknown = set(fired) - set(self.skills)
        if unknown:
            raise ValueError(f"unknown motor skill(s): {', '.join(sorted(unknown))}")
        self._advance_time(now)
        for skill in fired:
            if skill != "wait":
                self.eligibility[skill] = min(1.0, self.eligibility[skill] + 0.65)

    def apply_reward(self, reward: float, now: float) -> dict[str, object]:
        """Apply one bounded outcome signal to recently active skill channels."""

        if isinstance(reward, bool):
            raise ValueError("reward must be finite and in [-1, 1]")
        try:
            value = float(reward)
        except (TypeError, ValueError, OverflowError) as exc:
            raise ValueError("reward must be finite and in [-1, 1]") from exc
        if not isfinite(value) or not -1.0 <= value <= 1.0:
            raise ValueError("reward must be finite and in [-1, 1]")

        self._advance_time(now)
        updated = []
        for skill in self.skills:
            trace = self.eligibility[skill]
            if trace <= 1e-12:
                continue
            previous = self.weights[skill]
            adjusted = previous + self.learning_rate * value * trace
            self.weights[skill] = min(
                self.maximum_weight, max(self.minimum_weight, adjusted)
            )
            if abs(self.weights[skill] - previous) > 1e-12:
                updated.append(skill)
                self.update_count += 1
                if value > 0:
                    self.positive_update_count += 1
                elif value < 0:
                    self.negative_update_count += 1
            self.eligibility[skill] = 0.0

        self.last_reward = value
        self.last_updated_skills = tuple(updated)
        return self.diagnostics()

    def weighted_score(self, skill: str, score: float) -> float:
        """Scale a candidate drive by its learned, bounded synaptic weight."""

        if skill not in self.weights:
            raise KeyError(f"unknown motor skill: {skill}")
        value = float(score)
        if not isfinite(value) or value < 0:
            raise ValueError("candidate score must be finite and non-negative")
        return value * self.weights[skill]

    def clear_eligibility(self) -> None:
        """Discard pending credit after HOLD, stale data or a safety interlock."""

        for skill in self.skills:
            self.eligibility[skill] = 0.0
        self.last_time = None
        self.last_updated_skills = ()

    def diagnostics(self) -> dict[str, object]:
        """Return a detached telemetry snapshot."""

        return {
            "weights": dict(self.weights),
            "eligibility": dict(self.eligibility),
            "last_reward": self.last_reward,
            "last_updated_skills": list(self.last_updated_skills),
            "update_count": self.update_count,
            "positive_update_count": self.positive_update_count,
            "negative_update_count": self.negative_update_count,
            "learning_rate": self.learning_rate,
            "trace_time_constant_s": self.trace_time_constant_s,
            "weight_bounds": [self.minimum_weight, self.maximum_weight],
        }
