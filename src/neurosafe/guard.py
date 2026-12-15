"""A drop-in SafetyGate with calibration, confirmation and stream health (all opt-in).

``GuardedGate.evaluate`` has the same signature and result type as ``SafetyGate.evaluate``. With
no extras it returns exactly what the plain gate returns. The original gate caps permission and speed. Calibration may further restrict movement.
Confirmation and stream health may stop it.
"""

from __future__ import annotations

from collections import deque
from collections.abc import Iterable
from dataclasses import dataclass, replace

from .calibration import TemperatureCalibrator
from .channels import PolicyGate
from .health import HealthConfig, HealthMonitor
from .models import Command, Decision, Prediction, RobotContext, SafetyResult
from .safety_gate import SafetyGate, SafetyGateConfig


@dataclass(frozen=True)
class PersistenceRule:
    """A motion command must win ``required`` of the last ``window`` gate decisions, the latest
    one included. A stop or a different command in the window counts against it."""

    required: int = 2
    window: int = 3

    def __post_init__(self) -> None:
        if not (isinstance(self.required, int) and isinstance(self.window, int)):
            raise TypeError("required and window must be integers")
        if not 1 <= self.required <= self.window:
            raise ValueError("need 1 <= required <= window")


class GuardedGate:
    def __init__(
        self,
        config: SafetyGateConfig | None = None,
        *,
        calibrator: TemperatureCalibrator | None = None,
        persistence: PersistenceRule | None = None,
        monitor: HealthMonitor | None = None,
        channel_gate: PolicyGate | None = None,
    ) -> None:
        self.gate = SafetyGate(config)
        self.config = self.gate.config
        # Optional channel-aware thresholds. Without source metadata, the plain gate remains active.
        self.channel_gate = channel_gate
        self.calibrator = calibrator
        self.persistence = persistence
        self.monitor = monitor
        self._recent: deque[Command] = deque(maxlen=persistence.window if persistence else 1)

    @classmethod
    def from_options(
        cls,
        config: SafetyGateConfig | None = None,
        *,
        temperature: float = 1.0,
        confirm_required: int = 1,
        confirm_window: int = 1,
        health: bool = False,
        health_flip_limit: int = 4,
        channel_policy: bool = False,
    ) -> GuardedGate:
        """Build a gate from plain parameters (the ROS nodes use this). The defaults add nothing,
        so the result then behaves exactly like ``SafetyGate``."""

        return cls(
            config,
            calibrator=TemperatureCalibrator(temperature) if temperature != 1.0 else None,
            persistence=(PersistenceRule(confirm_required, confirm_window)
                         if (confirm_required, confirm_window) != (1, 1) else None),
            monitor=(HealthMonitor(HealthConfig(max_flips_in_window=health_flip_limit))
                     if health else None),
            channel_gate=PolicyGate(config) if channel_policy else None,
        )

    def reset(self) -> None:
        self._recent.clear()
        if self.monitor is not None:
            self.monitor.reset()

    def evaluate(
        self,
        prediction: Prediction,
        context: RobotContext,
        sources: Iterable[str] | None = None,
    ) -> SafetyResult:
        faults = self.monitor.observe(prediction, context.now) if self.monitor else ()
        source_names = tuple(sources) if sources is not None else None

        def evaluate_with_sources(item: Prediction) -> SafetyResult:
            if self.channel_gate is not None and source_names is not None:
                return self.channel_gate.evaluate(item, context, source_names)
            return self.gate.evaluate(item, context)

        result = evaluate_with_sources(prediction)
        if self.calibrator is not None and result.output_command != Command.STOP:
            calibrated = replace(
                prediction, probabilities=self.calibrator.apply(prediction.probabilities)
            )
            candidate = evaluate_with_sources(calibrated)
            # Sharpening the distribution must never upgrade a restricted command.
            if candidate.decision == Decision.SAFE_STOP or candidate.speed_scale < result.speed_scale:
                result = candidate
        if faults:
            self._recent.clear()
            reasons = tuple(f"health:{name}" for name in faults)
            return replace(
                result, decision=Decision.SAFE_STOP, output_command=Command.STOP,
                speed_scale=0.0, reasons=reasons,
            )
        if self.persistence is None:
            return result
        accepted = result.output_command if result.decision != Decision.SAFE_STOP else Command.STOP
        self._recent.append(accepted)
        if accepted == Command.STOP:
            return result
        votes = sum(1 for command in self._recent if command == accepted)
        if votes >= self.persistence.required:
            return result
        return replace(
            result, decision=Decision.SAFE_STOP, output_command=Command.STOP,
            speed_scale=0.0, reasons=(*result.reasons, "awaiting_confirmation"),
        )
