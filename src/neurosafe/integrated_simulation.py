"""Deterministic 2-D integration of intent fusion, policy and embodied control.

This is a software-only experiment: three synthetic intent streams feed the real
``StreamingBrain`` through ``FusionRuntime`` admission checks, every resulting prediction
passes through ``PolicyGate``, and only its output reaches ``MotorController`` and ``World``.
No ROS graph, wall-clock sleep, microphone, EEG headset or robot is required.

Learning is an experimental condition, never a safety override.  The fixed/no-learning arm
uses the fixed controller and performs no channel-reliability updates.  The learning arm uses
bounded channel gains and the existing bounded body/plasticity models with identical gate
configuration and per-seed stimulus streams.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, field, replace
from math import hypot, isfinite
from statistics import mean
from typing import Any

import numpy as np

from .channels import THROAT_MODEL, VOICE_MODEL, ChannelModel, simulate_channel
from .embodied.controller import Action, MotorController
from .embodied.world import (
    BARRIER,
    DESTINATION,
    Observation,
    Point,
    Pose,
    Scene,
    Twist,
    World,
    segment_clearance,
)
from .fusion_runtime import FusionConfig, FusionResult, FusionRuntime
from .intent_channels import CHANNEL_NAMES, ChannelReading
from .models import Command, Decision, Prediction, RobotContext, SafetyResult
from .robot_simulator import CircleObstacle
from .safety_gate import SafetyGateConfig
from .spiking_brain import COMMANDS, BrainConfig, ChannelReliability, StreamingBrain

SOURCE_MODES = ("scripted", "simulated")
SCENARIOS = (
    "agreement",
    "rest",
    "conflict",
    "weak_channel",
    "obstacle",
    "blocked",
    "emergency",
    "stale",
    "reverse",
    "surface-change",
)
_ALIASES = {"delivery": "agreement", "route-blocked": "obstacle"}
_COMMAND_INDEX = {command: index for index, command in enumerate(COMMANDS)}
_EEG_MODEL = ChannelModel(accuracy=0.90, speak_probability=0.95, false_activation=0.02)


@dataclass(frozen=True)
class IntegratedSimulationConfig:
    """Inputs and fixed safety limits for one integrated synthetic mission."""

    source_mode: str = "scripted"
    learning_enabled: bool = True
    goal: Point = DESTINATION
    max_ticks: int = 180
    pending_window_ticks: int = 3
    scripted_confidence: float = 0.94
    weak_quality: float = 0.10
    brain_config: BrainConfig = field(default_factory=BrainConfig)
    fusion_config: FusionConfig = field(default_factory=FusionConfig)
    safety_config: SafetyGateConfig = field(default_factory=SafetyGateConfig)
    channel_learning_rate: float = 0.08
    channel_gain_lower: float = 0.25
    channel_gain_upper: float = 1.0

    def __post_init__(self) -> None:
        if self.source_mode not in SOURCE_MODES:
            raise ValueError(f"source_mode must be one of {SOURCE_MODES}")
        if not isinstance(self.learning_enabled, bool):
            raise TypeError("learning_enabled must be a boolean")
        if (
            isinstance(self.max_ticks, bool)
            or not isinstance(self.max_ticks, int)
            or self.max_ticks < 1
        ):
            raise ValueError("max_ticks must be a positive integer")
        if (
            isinstance(self.pending_window_ticks, bool)
            or not isinstance(self.pending_window_ticks, int)
            or self.pending_window_ticks < 1
        ):
            raise ValueError("pending_window_ticks must be a positive integer")
        if len(self.goal) != 2 or not all(isfinite(value) for value in self.goal):
            raise ValueError("goal must contain two finite coordinates")
        if not isfinite(self.scripted_confidence) or not 0 < self.scripted_confidence <= 1:
            raise ValueError("scripted_confidence must be in (0, 1]")
        if not isfinite(self.weak_quality) or not 0 <= self.weak_quality <= 1:
            raise ValueError("weak_quality must be in [0, 1]")
        if not isinstance(self.brain_config, BrainConfig):
            raise TypeError("brain_config must be a BrainConfig")
        if not isinstance(self.fusion_config, FusionConfig):
            raise TypeError("fusion_config must be a FusionConfig")
        if not isinstance(self.safety_config, SafetyGateConfig):
            raise TypeError("safety_config must be a SafetyGateConfig")
        self.brain_config.validate()
        self.safety_config.validate()
        # Reuse ChannelReliability's strict, one-sided gain-bound validation.
        ChannelReliability(
            CHANNEL_NAMES,
            rate=self.channel_learning_rate,
            lower=self.channel_gain_lower,
            upper=self.channel_gain_upper,
        )


@dataclass(frozen=True)
class IntegratedStep:
    """Auditable per-tick evidence; positions describe the world after the action."""

    tick: int
    time_s: float
    truth: Command
    fused_command: Command | None
    output_command: Command
    policy_decision: Decision | None
    controller_decision: Decision
    forward_mps: float
    turn_rad_s: float
    x: float
    y: float
    heading_rad: float
    clearance_m: float | None
    sources: tuple[str, ...]
    reason: str
    rejected_readings: int


@dataclass(frozen=True)
class IntegratedMissionResult:
    """Mission outcomes and conservative, tick-based safety/performance measurements."""

    seed: int
    scenario: str
    source_mode: str
    learning_enabled: bool
    controller_mode: str
    completed: bool
    completion_time_s: float | None
    duration_s: float
    ticks: int
    samples: int
    collisions: int
    margin_violations: int
    safety_violations: int
    minimum_clearance_m: float | None
    false_motion: int
    wrong_direction: int
    rest_ticks: int
    intended_motion_ticks: int
    rest_hold_ticks: int
    motion_ticks: int
    safety_stops: int
    learning_updates: int
    channel_learning_updates: int
    model_parameter_updates: int
    plasticity_updates: int
    brain_decisions: int
    policy_decisions: int
    accepted_decisions: int
    rejected_decisions: int
    rejected_readings: int
    pending_timeouts: int
    mean_latency_s: float | None
    max_latency_s: float | None
    mean_brain_latency_s: float | None
    decision_counts: Mapping[str, int]
    rejection_reasons: Mapping[str, int]
    final_channel_gains: Mapping[str, float]
    channel_gain_bounds: tuple[float, float]
    final_skill_weights: Mapping[str, float]
    safety_config: SafetyGateConfig
    goal: Point
    goal_error_m: float
    final_pose: Pose
    trace: tuple[IntegratedStep, ...]

    @property
    def false_motion_rate(self) -> float:
        return self.false_motion / self.rest_ticks if self.rest_ticks else 0.0

    @property
    def wrong_direction_rate(self) -> float:
        if not self.intended_motion_ticks:
            return 0.0
        return self.wrong_direction / self.intended_motion_ticks

    def as_mission_outcome(self):
        """Adapt actual mission evidence to the reviewed-learning commit contract.

        Safety stops are successful mitigations, not violations.  Violations count non-zero
        motion despite REST, a contradictory direction, an emergency/hard-stop interlock, or
        an internal decision/motion inconsistency; collisions and margin violations retain
        their own independent fields.
        """

        from .learning_manager import MissionOutcome

        return MissionOutcome(
            completed=self.completed,
            collisions=self.collisions,
            margin_violations=self.margin_violations,
            safety_violations=self.safety_violations,
            samples=self.samples,
        )

    def to_dict(self) -> dict[str, Any]:
        """Return detached, JSON-compatible summary data (Enums become strings)."""

        def convert(value: Any) -> Any:
            if isinstance(value, (Command, Decision)):
                return value.value
            if isinstance(value, Mapping):
                return {str(key): convert(item) for key, item in value.items()}
            if isinstance(value, tuple):
                return [convert(item) for item in value]
            if hasattr(value, "__dataclass_fields__"):
                return {key: convert(item) for key, item in asdict(value).items()}
            return value

        return {key: convert(value) for key, value in asdict(self).items()}


class _TickBrain:
    """Batch fresh channels within a tick, then advance one real StreamingBrain.

    ``FusionRuntime`` normally advances on each individual reading.  That is appropriate for
    asynchronous live input, but would let the first channel of a simultaneous scripted frame
    decide before the conflicting channels arrive.  This small adapter retains FusionRuntime's
    validation/cache semantics and calls the actual brain once, after all readings for the tick.
    """

    def __init__(self, brain: StreamingBrain) -> None:
        self._brain = brain
        self.channels = brain.channels
        self._pending: dict[str, dict[Command, float]] = {}

    @property
    def learner(self) -> ChannelReliability:
        return self._brain.learner

    @property
    def last_result(self):  # FusionRuntime's structural brain interface
        return self._brain.last_result

    def push(self, readings: dict[str, dict[Command, float]], now: float) -> None:
        self._pending = dict(readings)

    def flush(self, now: float) -> Prediction | None:
        if not self._pending:
            return None
        readings, self._pending = self._pending, {}
        return self._brain.push(readings, now)

    def reset(self) -> None:
        self._pending.clear()
        self._brain.reset()


def _probabilities(command: Command, confidence: float) -> dict[Command, float]:
    remainder = (1.0 - confidence) / (len(COMMANDS) - 1)
    return {
        candidate: confidence if candidate == command else remainder
        for candidate in COMMANDS
    }


def _scenario_name(scenario: str) -> str:
    name = _ALIASES.get(scenario, scenario)
    if name not in SCENARIOS:
        raise ValueError(f"Unknown integrated scenario: {scenario}")
    return name


def _truth(scenario: str) -> Command:
    if scenario in ("rest", "conflict"):
        return Command.STOP
    if scenario == "reverse":
        return Command.BACK
    return Command.FORWARD


def _channel_truths(scenario: str, truth: Command) -> dict[str, Command]:
    if scenario == "conflict":
        return {
            "eeg": Command.LEFT,
            "voice": Command.RIGHT,
            "silent_speech": Command.FORWARD,
        }
    return dict.fromkeys(CHANNEL_NAMES, truth)


def _simulated_probabilities(
    command: Command, channel: str, rng: np.random.Generator
) -> dict[Command, float] | None:
    model = {"eeg": _EEG_MODEL, "voice": VOICE_MODEL, "silent_speech": THROAT_MODEL}[channel]
    values, present = simulate_channel(
        np.array([_COMMAND_INDEX[command]]), model, 1, rng
    )
    if not present[0]:
        return None
    return {candidate: float(values[0, 0, index]) for index, candidate in enumerate(COMMANDS)}


def _wrong_motion(truth: Command, output: Command, motion: Twist) -> bool:
    """Count only actual non-zero motor output, not a wrong but safely stopped proposal."""

    if truth == Command.STOP or motion == Twist():
        return False
    if output != truth:
        return True
    if truth == Command.LEFT:
        return motion.turn <= 0.0
    if truth == Command.RIGHT:
        return motion.turn >= 0.0
    if truth == Command.FORWARD:
        return motion.forward <= 0.0
    # BACK currently has no reverse-capable controller; any motion is inconsistent with it.
    return True


def _supporting_sources(
    prediction: Prediction, readings: Mapping[str, ChannelReading], active: Sequence[str]
) -> tuple[str, ...]:
    return tuple(
        channel
        for channel in active
        if channel in readings
        and max(
            readings[channel].probabilities,
            key=readings[channel].probabilities.get,
        )
        == prediction.command
    )


def run_integrated_mission(
    seed: int = 0,
    scenario: str = "agreement",
    *,
    config: IntegratedSimulationConfig | None = None,
    source: str | None = None,
    learning: bool | None = None,
) -> IntegratedMissionResult:
    """Run one complete, seeded 2-D mission without ROS or hardware.

    ``source`` and ``learning`` are convenient per-run overrides; the configuration remains
    unchanged.  Stale/low-quality readings and absent evidence produce REST/HOLD, never an
    autonomous fallback.  ``BACK`` is also expected to hold because this controller has no
    rear-aware reverse implementation.
    """

    base = config or IntegratedSimulationConfig()
    scenario = _scenario_name(scenario)
    source_mode = base.source_mode if source is None else source
    learning_enabled = base.learning_enabled if learning is None else learning
    cfg = replace(base, source_mode=source_mode, learning_enabled=learning_enabled)
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise TypeError("seed must be an integer")

    reliability = ChannelReliability(
        CHANNEL_NAMES,
        rate=cfg.channel_learning_rate,
        lower=cfg.channel_gain_lower,
        upper=cfg.channel_gain_upper,
    )
    streaming = StreamingBrain(CHANNEL_NAMES, cfg.brain_config, seed=seed, learner=reliability)
    tick_brain = _TickBrain(streaming)
    runtime = FusionRuntime(tick_brain, cfg.fusion_config, seed=seed)  # type: ignore[arg-type]
    # Imported lazily to keep the module's channel/PolicyGate dependency obvious at runtime.
    from .channels import PolicyGate

    policy = PolicyGate(cfg.safety_config)
    mode = "adaptive-spiking" if cfg.learning_enabled else "fixed"
    controller = MotorController(
        mode,
        cfg.safety_config,
        plasticity_enabled=cfg.learning_enabled,
    )
    scene = Scene(
        surface=scenario == "surface-change",
        obstacle=scenario in ("obstacle", "blocked"),
    )
    world = World(scene, seed)
    obstacles: tuple[CircleObstacle, ...] = ()
    if scenario == "obstacle":
        obstacles = (BARRIER,)
    elif scenario == "blocked":
        obstacles = (CircleObstacle(0.55, 0.0, 0.10),)

    # Independent RNGs keep channel errors unchanged by pose-sensor noise and vice versa.
    channel_rng = np.random.default_rng(seed + 1_000_003)
    sequences = Counter()
    latest_accepted: dict[str, ChannelReading] = {}
    rejection_reasons: Counter[str] = Counter()
    trace: list[IntegratedStep] = []
    latencies: list[float] = []
    brain_latencies: list[float] = []
    clearances: list[float] = []
    counts: Counter[str] = Counter()
    pending_ticks = 0
    window_started_at: float | None = None
    completed = False
    completion_time_s: float | None = None

    for tick in range(cfg.max_ticks):
        now = world.time
        truth = _truth(scenario)
        channel_truths = _channel_truths(scenario, truth)
        accepted_this_tick = 0
        rejected_this_tick = 0
        active_qualities: dict[str, float] = {}
        last_fusion: FusionResult | None = None

        for channel_index, channel in enumerate(CHANNEL_NAMES):
            if source_mode == "scripted":
                probabilities = _probabilities(
                    channel_truths[channel], cfg.scripted_confidence
                )
            else:
                probabilities = _simulated_probabilities(
                    channel_truths[channel], channel, channel_rng
                )
            if probabilities is None:
                continue
            quality = (
                cfg.weak_quality
                if scenario == "weak_channel" and channel == "silent_speech"
                else (0.95 if source_mode == "scripted" else float(channel_rng.uniform(0.75, 1.0)))
            )
            created_at = now - channel_index * 0.005
            if scenario == "stale":
                created_at = now - cfg.fusion_config.max_age_s - 0.25
            reading = ChannelReading(
                channel,
                probabilities,
                created_at=created_at,
                sequence=sequences[channel],
                quality=quality,
                source_id=f"{source_mode}-integrated-2d",
                metadata={"truth": channel_truths[channel].value, "tick": tick},
            )
            sequences[channel] += 1
            fused = runtime.ingest(reading, now=now, received_monotonic=now)
            last_fusion = fused
            active_qualities = dict(fused.channel_quality)
            if fused.accepted:
                accepted_this_tick += 1
                latest_accepted[channel] = reading
                if window_started_at is None:
                    window_started_at = now
            else:
                rejected_this_tick += 1
                reason = str(fused.diagnostics["reason"])
                rejection_reasons[reason] += 1

        prediction: Prediction | None = None
        sources: tuple[str, ...] = ()
        if accepted_this_tick:
            prediction = tick_brain.flush(now)
            pending_ticks += 1
            if prediction is None:
                if pending_ticks >= cfg.pending_window_ticks:
                    # Bound both decision latency and accumulated evidence under conflict.
                    tick_brain.reset()
                    pending_ticks = 0
                    window_started_at = None
                    counts["pending_timeouts"] += 1
            else:
                counts["brain"] += 1
                started = now if window_started_at is None else window_started_at
                # Deterministic REST/conflict stream overrides intentionally bypass the
                # circuit, so they have zero simulated neural-integration latency.
                neural_latency = (
                    0.0
                    if streaming.last_result is None
                    else float(streaming.last_result.time_s[0])
                )
                brain_latencies.append(neural_latency)
                latencies.append(max(0.0, now - started) + neural_latency)
                active = tuple(active_qualities)
                sources = _supporting_sources(prediction, latest_accepted, active)
                if cfg.learning_enabled:
                    # Synthetic user confirmation: correct commands are confirmed, others undone.
                    reward = 1.0 if prediction.command == truth else -1.0
                    agrees = tuple(
                        channel in active_qualities
                        and max(
                            latest_accepted[channel].probabilities,
                            key=latest_accepted[channel].probabilities.get,
                        )
                        == prediction.command
                        for channel in CHANNEL_NAMES
                    )
                    present = tuple(channel in active_qualities for channel in CHANNEL_NAMES)
                    reliability.update(reward, agrees, present)
                pending_ticks = 0
                window_started_at = None

        # A rejected final reading can still report fresh cached provenance.  With no new
        # evidence we deliberately do not advance or reuse a previous motor decision.
        if last_fusion is not None and not accepted_this_tick:
            active_qualities = dict(last_fusion.channel_quality)

        emergency = scenario == "emergency"
        observation: Observation = world.observe(obstacles, emergency)
        safety: SafetyResult | None = None
        if prediction is None:
            intent = Command.STOP
            speed_scale = 0.0
            confidence = 1.0
            reason = "no fresh fused decision; REST / HOLD"
            counts["holds"] += 1
        else:
            clearance = segment_clearance(
                observation.pose.point, observation.pose.point, observation.obstacles
            )
            safety = policy.evaluate(
                prediction,
                RobotContext(
                    obstacle_distance_m=clearance,
                    emergency_stop=observation.emergency_stop,
                    communication_ok=True,
                    now=now,
                    # BACK has no rear-ranging stream in this 2-D world.
                    rear_obstacle_distance_m=None,
                ),
                sources=sources,
            )
            counts["policy"] += 1
            counts[safety.decision.value.lower()] += 1
            intent = safety.output_command
            speed_scale = safety.speed_scale
            confidence = safety.confidence
            reason = ", ".join(safety.reasons)

        action: Action = controller.step(
            observation,
            cfg.goal,
            now,
            intent=intent,
            input_speed_scale=speed_scale,
            intent_confidence=confidence,
        )
        if action.decision == Decision.SAFE_STOP:
            counts["controller_safe_stop"] += 1
        if (safety is not None and safety.decision == Decision.SAFE_STOP) or (
            action.decision == Decision.SAFE_STOP
        ):
            counts["safety_stops"] += 1
        if action.motion != Twist():
            counts["motion"] += 1
        wrong_motion = _wrong_motion(truth, intent, action.motion)
        if truth == Command.STOP:
            counts["rest"] += 1
            if action.motion == Twist():
                counts["rest_holds"] += 1
            else:
                counts["false_motion"] += 1
        else:
            counts["intended_motion"] += 1
            if wrong_motion:
                counts["wrong_direction"] += 1
        if action.motion != Twist() and (
            truth == Command.STOP
            or wrong_motion
            or emergency
            or action.decision == Decision.SAFE_STOP
            or (safety is not None and safety.decision == Decision.SAFE_STOP)
        ):
            counts["safety_violations"] += 1

        world.advance(action.motion, obstacles, scene.surface)
        clearance = segment_clearance(world.pose.point, world.pose.point, obstacles)
        if isfinite(clearance):
            clearances.append(clearance)
            if clearance < cfg.safety_config.minimum_obstacle_distance_m:
                counts["margin_violations"] += 1
        trace.append(
            IntegratedStep(
                tick=tick,
                time_s=now,
                truth=truth,
                fused_command=None if prediction is None else prediction.command,
                output_command=intent,
                policy_decision=None if safety is None else safety.decision,
                controller_decision=action.decision,
                forward_mps=action.motion.forward,
                turn_rad_s=action.motion.turn,
                x=world.pose.x,
                y=world.pose.y,
                heading_rad=world.pose.heading,
                clearance_m=clearance if isfinite(clearance) else None,
                sources=sources,
                reason=reason if action.decision != Decision.SAFE_STOP else action.reason,
                rejected_readings=rejected_this_tick,
            )
        )
        goal_error = hypot(cfg.goal[0] - world.pose.x, cfg.goal[1] - world.pose.y)
        if goal_error <= 0.15:
            completed = True
            completion_time_s = world.time
            break
        if world.collisions:
            break

    channel_updates = reliability.updates
    model_updates = sum(model.updates for model in controller.models.values())
    plasticity_updates = controller.network.plasticity.update_count
    decision_counts = {
        "brain": counts["brain"],
        "policy": counts["policy"],
        "execute": counts["execute"],
        "restrict": counts["restrict"],
        "safe_stop": counts["safe_stop"],
        "controller_safe_stop": counts["controller_safe_stop"],
        "holds": counts["holds"],
        "pending_timeouts": counts["pending_timeouts"],
    }
    goal_error = hypot(cfg.goal[0] - world.pose.x, cfg.goal[1] - world.pose.y)
    return IntegratedMissionResult(
        seed=seed,
        scenario=scenario,
        source_mode=source_mode,
        learning_enabled=cfg.learning_enabled,
        controller_mode=mode,
        completed=completed,
        completion_time_s=completion_time_s,
        duration_s=world.time,
        ticks=world.tick,
        samples=world.tick,
        collisions=world.collisions,
        margin_violations=counts["margin_violations"],
        safety_violations=counts["safety_violations"],
        minimum_clearance_m=min(clearances) if clearances else None,
        false_motion=counts["false_motion"],
        wrong_direction=counts["wrong_direction"],
        rest_ticks=counts["rest"],
        intended_motion_ticks=counts["intended_motion"],
        rest_hold_ticks=counts["rest_holds"],
        motion_ticks=counts["motion"],
        safety_stops=counts["safety_stops"],
        learning_updates=channel_updates + model_updates + plasticity_updates,
        channel_learning_updates=channel_updates,
        model_parameter_updates=model_updates,
        plasticity_updates=plasticity_updates,
        brain_decisions=counts["brain"],
        policy_decisions=counts["policy"],
        accepted_decisions=counts["execute"] + counts["restrict"],
        rejected_decisions=counts["safe_stop"],
        rejected_readings=sum(rejection_reasons.values()),
        pending_timeouts=counts["pending_timeouts"],
        mean_latency_s=mean(latencies) if latencies else None,
        max_latency_s=max(latencies) if latencies else None,
        mean_brain_latency_s=mean(brain_latencies) if brain_latencies else None,
        decision_counts=decision_counts,
        rejection_reasons=dict(rejection_reasons),
        final_channel_gains=dict(reliability.gains),
        channel_gain_bounds=(reliability.lower, reliability.upper),
        final_skill_weights=dict(controller.network.plasticity.weights),
        safety_config=cfg.safety_config,
        goal=cfg.goal,
        goal_error_m=goal_error,
        final_pose=world.pose,
        trace=tuple(trace),
    )


def run_paired_ablation(
    seeds: Sequence[int] = (0,),
    scenarios: Sequence[str] = ("agreement",),
    *,
    config: IntegratedSimulationConfig | None = None,
) -> dict[str, Any]:
    """Pair fixed/no-learning and bounded-learning missions with identical safety limits."""

    if not seeds or not scenarios:
        raise ValueError("seeds and scenarios cannot be empty")
    if len(set(seeds)) != len(seeds) or len(set(scenarios)) != len(scenarios):
        raise ValueError("seeds and scenarios must be unique")
    base = config or IntegratedSimulationConfig()
    pairs: list[dict[str, Any]] = []
    runs: list[IntegratedMissionResult] = []
    for scenario in scenarios:
        for seed in seeds:
            fixed = run_integrated_mission(
                seed, scenario, config=replace(base, learning_enabled=False)
            )
            bounded = run_integrated_mission(
                seed, scenario, config=replace(base, learning_enabled=True)
            )
            if fixed.safety_config != bounded.safety_config:
                raise AssertionError("learning ablation changed safety limits")
            runs.extend((fixed, bounded))
            pairs.append(
                {
                    "seed": seed,
                    "scenario": fixed.scenario,
                    "fixed": fixed,
                    "bounded_learning": bounded,
                    "collision_delta": bounded.collisions - fixed.collisions,
                    "false_motion_delta": bounded.false_motion - fixed.false_motion,
                    "wrong_direction_delta": bounded.wrong_direction - fixed.wrong_direction,
                    "safety_stop_delta": bounded.safety_stops - fixed.safety_stops,
                    "completion_time_delta_s": (
                        bounded.completion_time_s - fixed.completion_time_s
                        if bounded.completion_time_s is not None
                        and fixed.completion_time_s is not None
                        else None
                    ),
                }
            )
    return {
        "source": "synthetic 2-D simulation",
        "experiment": "paired fixed/no-learning versus bounded-learning integration",
        "safety_limits_unchanged": True,
        "runs": runs,
        "pairs": pairs,
    }
