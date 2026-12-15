"""Short-horizon motion candidates, event-driven spiking selection and adaptive body model."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field, replace
from heapq import heappop, heappush
from math import atan2, cos, exp, hypot, isfinite, pi, sin

from ..models import Command, Decision, Prediction, Recovery, RobotContext
from ..safety_gate import SafetyGate, SafetyGateConfig
from .plasticity import RewardModulatedPlasticity
from .world import (
    DT,
    Dynamics,
    Observation,
    Point,
    Twist,
    segment_clearance,
    swept_clearance,
    wrap,
)

MODES = ("fixed", "adaptive-periodic", "adaptive-spiking")
SKILLS = ("advance", "arc_left", "arc_right", "pivot_left", "pivot_right", "wait")
BRAKE_EPISODE_MAX = 40
BRAKE_EPISODE_MIN = 4  # braking ticks needed before a braking estimate is trusted
BRAKE_MIN_SPEED_MPS = 0.12  # slower than this the pose noise swamps the speed slope
BRAKE_DOUBT = 0.80  # only act if the measured limit is below this fraction of the belief
BRAKE_SAFETY = 0.90  # adopt slightly less braking than measured
MIN_STOP_TRAVEL_M = 0.02
CRUISE_MPS = 0.44  # fastest forward command the planner asks for
REVERSE_MPS = 0.18  # speed of an operator-requested reverse manoeuvre (never planned)
MAX_TURN_RPS = 1.25  # fastest turn command the planner asks for
GOVERNOR_SCALES = (0.7, 0.45, 0.25)  # speed fractions tried when braking distance is too long
STOP_TICKS_MAX = 30  # longest braking sweep checked when actuator dynamics are known
SAFE_MARGIN = 0.27
BUFFER_MARGIN = 0.41
# Recovery manoeuvre (phase 2d): a slow, gate-checked retreat out of the safety margin.
RECOVERY_SPEED_MPS = 0.08  # x1.3 braking gain floor stays under the gate cap of 0.12
RECOVERY_TURN_RPS = 0.12
RECOVERY_RELEASE_M = BUFFER_MARGIN + 0.02  # hand control back once the planner can route again
RECOVERY_STILL_MPS = 0.10  # brake first when moving faster than a recovery may move
RECOVERY_STILL_RPS = 0.15
FRESHNESS_S = 0.31
HORIZON_S = 0.65
MARKERS = ((1.55, 0.9), (3.7, 0.9), (1.55, -0.9), (3.7, -0.9))


def rate_code_probabilities(
    probabilities: dict[object, float], slots: int = 12
) -> dict[str, dict[str, object]]:
    """Convert recorded EEG class probabilities into a deterministic rate-coded pulse train.

    The returned bins are a visual/software encoding of classifier probabilities. They
    are not measured EEG spikes or physical-neuron activity.
    """

    if not isinstance(slots, int) or isinstance(slots, bool) or slots < 1:
        raise ValueError("slots must be a positive integer")
    normalised = {
        str(getattr(label, "value", label)).upper(): float(value)
        for label, value in probabilities.items()
    }
    output: dict[str, dict[str, object]] = {}
    for label in ("STOP", "LEFT", "RIGHT"):
        probability = normalised.get(label, 0.0)
        if not isfinite(probability) or not 0.0 <= probability <= 1.0:
            raise ValueError("EEG probabilities must be finite values in [0, 1]")
        event_count = min(slots, int(probability * slots + 0.5))
        bins = [False] * slots
        for pulse in range(event_count):
            index = min(slots - 1, int((pulse + 0.5) * slots / event_count))
            bins[index] = True
        output[label] = {
            "probability": probability,
            "event_count": event_count,
            "bins": bins,
        }
    return output


def limit(value: float, lower: float, upper: float) -> float:
    return min(upper, max(lower, value))


def plan_route(observation: Observation, destination: Point) -> tuple[Point, ...]:
    """Find a short route through visible free corridors around the known detections."""

    nodes = (observation.pose.point, destination, *MARKERS)
    frontier = [(0.0, (0,))]
    visited: set[int] = set()
    while frontier:
        cost, route = heappop(frontier)
        current = route[-1]
        if current in visited:
            continue
        if current == 1:
            return tuple(nodes[index] for index in route[1:])
        visited.add(current)
        for index, target in enumerate(nodes):
            if index in visited:
                continue
            origin = nodes[current]
            if segment_clearance(origin, target, observation.obstacles) >= BUFFER_MARGIN:
                length = hypot(target[0] - origin[0], target[1] - origin[1])
                heappush(frontier, (cost + length, (*route, index)))
    return ()


class BodyModel:
    """Estimate forward and turn gains from authorised commands and independent body feedback."""

    def __init__(self) -> None:
        self.forward = 1.0
        self.turn = 1.0
        self.updates = 0

    def observe(
        self, prior: Observation, current: Observation, motion: Twist, *, adapt: bool
    ) -> Feedback | None:
        dt = current.timestamp - prior.timestamp
        if not 0.01 <= dt <= DT * 1.25:
            return None
        pose, actual = prior.pose, current.pose
        forward = (
            (actual.x - pose.x) * cos(pose.heading) + (actual.y - pose.y) * sin(pose.heading)
        ) / dt
        rotation = wrap(actual.heading - pose.heading) / dt
        feedback = Feedback(
            self.forward * motion.forward, forward, self.turn * motion.turn, rotation
        )
        for attribute, command, measured, threshold in (
            ("forward", motion.forward, forward, 0.15),
            ("turn", motion.turn, rotation, 0.20),
        ):
            if adapt and abs(command) >= threshold:
                previous = getattr(self, attribute)
                residual = measured - previous * command
                corrected = previous + 0.14 * residual * command / (0.04 + command**2)
                setattr(self, attribute, limit(corrected, 0.40, 1.35))
                self.updates += 1
        return feedback

    def compensate(self, motion: Twist) -> Twist:
        return Twist(
            limit(motion.forward / self.forward, 0.0, 0.68),
            limit(motion.turn / self.turn, -1.85, 1.85),
        )


class SpikeSelector:
    """Quantised polarities trigger leaky integrate-and-fire updates with lateral inhibition."""

    def __init__(self, plasticity_enabled: bool = True) -> None:
        if not isinstance(plasticity_enabled, bool):
            raise TypeError("plasticity_enabled must be a boolean")
        self.plasticity_enabled = plasticity_enabled
        self.potential = dict.fromkeys(SKILLS, 0.0)
        self.encoded: dict[str, int] = {}
        self.last_time = -1.0
        self.selected = "wait"
        self.events = 0
        self.spikes = 0
        self.updates = 0
        self.last_input_scores: dict[str, float] = {}
        self.last_events: tuple[str, ...] = ()
        self.last_fired: tuple[str, ...] = ()
        self.last_update_time: float | None = None
        self.last_spike_time: float | None = None
        self.plasticity = RewardModulatedPlasticity(SKILLS)
        self.last_weighted_scores: dict[str, float] = {}

    def select(self, scores: dict[str, float], now: float) -> str:
        self.last_input_scores = dict(scores)
        weighted_scores = {
            skill: (
                self.plasticity.weighted_score(skill, score)
                if self.plasticity_enabled
                else float(score)
            )
            for skill, score in scores.items()
        }
        self.last_weighted_scores = weighted_scores
        current = {skill: round(12 * score) for skill, score in weighted_scores.items()}
        changes = [skill for skill in scores if self.encoded.get(skill) != current[skill]]
        removed = self.encoded.keys() - current.keys()
        for skill in removed:
            self.potential[skill] = 0.0
        due = now - self.last_time >= 0.29
        if not changes and not removed and not due:
            return self.selected
        self.updates += 1
        self.last_update_time = now
        self.last_events = (*changes, *sorted(removed))
        self.events += len(changes) + len(removed) + int(due)
        decay = exp(-(now - self.last_time) / 0.20)
        self.last_time = now
        self.encoded = current
        fired: dict[str, float] = {}
        for skill, score in weighted_scores.items():
            self.potential[skill] = decay * self.potential[skill] + 0.95 * score
            if self.potential[skill] >= 0.72:
                fired[skill] = self.potential[skill]
                self.potential[skill] -= 0.72
        self.last_fired = tuple(fired)
        if fired:
            self.last_spike_time = now
        self.spikes += len(fired)
        if fired:
            self.selected = max(fired, key=lambda skill: fired[skill] + weighted_scores[skill])
            for skill in scores.keys() - {self.selected}:
                self.potential[skill] *= 0.45
        elif (
            self.selected not in weighted_scores
            or weighted_scores[self.selected] + 0.22 < max(weighted_scores.values())
        ):
            self.selected = "wait"
        if self.plasticity_enabled and self.selected in fired:
            self.plasticity.record((self.selected,), now)
        return self.selected

    def reset(self) -> None:
        """Clear pending activity after an interlock, preserving cumulative telemetry."""

        self.potential = dict.fromkeys(SKILLS, 0.0)
        self.encoded.clear()
        self.selected = "wait"
        self.last_time = -1.0
        self.last_input_scores.clear()
        self.last_events = ()
        self.last_fired = ()
        self.last_update_time = None
        self.last_spike_time = None
        self.last_weighted_scores.clear()
        self.plasticity.clear_eligibility()

    def reinforce(self, reward: float, now: float) -> dict[str, object]:
        if not self.plasticity_enabled:
            return self.plasticity.diagnostics()
        return self.plasticity.apply_reward(reward, now)

    def discard_eligibility(self) -> None:
        self.plasticity.clear_eligibility()


class BrakeEstimator:
    """One-sided online estimate of the braking limit from measured speed during hard braking.

    The belief may only be lowered: believing the body brakes harder than it does is the
    dangerous error, so a higher measurement never raises it.
    """

    def __init__(self, dynamics: Dynamics) -> None:
        if dynamics.brake is None:
            raise ValueError("a braking estimate needs a finite believed braking limit")
        self.dynamics = dynamics
        self.updates = 0
        self._episode: deque[tuple[float, float]] = deque(maxlen=BRAKE_EPISODE_MAX)
        self._pending = False
        self._previous: Observation | None = None

    def step(self, observation: Observation | None, velocity: Twist, command: Twist,
             gain: float) -> Twist:
        """Advance the believed velocity by one tick and learn from the measured motion."""

        following = self.dynamics.slew(velocity, command)
        previous, self._previous = self._previous, observation
        measured = None
        if previous is not None and observation is not None:
            dt = observation.timestamp - previous.timestamp
            if 0.01 <= dt <= DT * 1.25:
                a, b = previous.pose, observation.pose
                measured = ((b.x - a.x) * cos(a.heading) + (b.y - a.y) * sin(a.heading)) / dt
        if self._pending and measured is not None:
            self._episode.append((observation.timestamp, measured))
        elif self._episode:
            self._finish(gain)
        # Hard braking this tick: the believed velocity is falling at the full braking limit.
        drop = velocity.forward - following.forward
        self._pending = drop > 0 and drop >= 0.95 * self.dynamics.brake * DT
        return following

    def _finish(self, gain: float) -> None:
        samples = list(self._episode)
        self._episode.clear()
        if len(samples) < BRAKE_EPISODE_MIN or samples[0][1] < BRAKE_MIN_SPEED_MPS:
            return
        n = len(samples)
        mean_t = sum(t for t, _ in samples) / n
        mean_v = sum(v for _, v in samples) / n
        spread = sum((t - mean_t) ** 2 for t, _ in samples)
        slope = sum((t - mean_t) * (v - mean_v) for t, v in samples) / spread
        measured = -slope / max(gain, 0.3)  # command units, like Dynamics.brake
        if measured < BRAKE_DOUBT * self.dynamics.brake:
            self.dynamics = replace(self.dynamics, brake=max(BRAKE_SAFETY * measured, 0.05))
            self.updates += 1


@dataclass(frozen=True)
class Action:
    skill: str
    motion: Twist
    decision: Decision
    reason: str
    target: Point | None = None
    scores: dict[str, float] = field(default_factory=dict)
    clearance_m: float | None = None


@dataclass(frozen=True)
class Feedback:
    predicted_forward: float
    measured_forward: float
    predicted_turn: float
    measured_turn: float


def embodied_progress_reward(
    previous: Observation, current: Observation, action: Action | None
) -> float | None:
    """Reward waypoint progress and heading alignment from fresh odometry only."""

    if (
        action is None
        or action.skill == "wait"
        or action.decision not in (Decision.EXECUTE, Decision.RESTRICT)
        or action.motion == Twist()
        or action.target is None
    ):
        return None
    dt = current.timestamp - previous.timestamp
    if not isfinite(dt) or not 0.01 <= dt <= DT * 1.25:
        return None
    target_x, target_y = action.target
    if not all(isfinite(value) for value in (target_x, target_y)):
        return None

    before_distance = hypot(target_x - previous.pose.x, target_y - previous.pose.y)
    after_distance = hypot(target_x - current.pose.x, target_y - current.pose.y)
    before_bearing = atan2(target_y - previous.pose.y, target_x - previous.pose.x)
    after_bearing = atan2(target_y - current.pose.y, target_x - current.pose.x)
    before_heading_error = abs(wrap(before_bearing - previous.pose.heading))
    after_heading_error = abs(wrap(after_bearing - current.pose.heading))
    distance_progress = limit(
        (before_distance - after_distance) / max(before_distance, 0.25), -1.0, 1.0
    )
    heading_progress = limit(
        (before_heading_error - after_heading_error) / pi, -1.0, 1.0
    )
    return limit(0.70 * distance_progress + 0.30 * heading_progress, -1.0, 1.0)


class MotorController:
    def __init__(
        self,
        mode: str,
        gate_config: SafetyGateConfig | None = None,
        *,
        plasticity_enabled: bool = True,
        predictive_clearance: bool = False,
        dynamics: Dynamics | None = None,
        braking_gain_floor: float = 1.0,
        sight_m: float | None = None,
        stop_margin_m: float = 0.0,
        learn_braking: bool = False,
        recovery: bool = False,
        cruise_mps: float = CRUISE_MPS,
        max_turn_rps: float = MAX_TURN_RPS,
        command_cap_mps: float | None = None,
        reverse_mps: float = REVERSE_MPS,
    ) -> None:
        if mode not in MODES:
            raise ValueError(f"Unknown mode: {mode}")
        # Planner speed limits. The defaults keep every earlier result unchanged; a slower
        # platform (an assistive wheelchair) lowers them so the planner never asks for more.
        for name, value, ceiling in (("cruise_mps", cruise_mps, CRUISE_MPS),
                                     ("max_turn_rps", max_turn_rps, MAX_TURN_RPS)):
            if not (isfinite(value) and 0 < value <= ceiling):
                raise ValueError(f"{name} must be in (0, {ceiling}]")
        self.cruise_mps = float(cruise_mps)
        self.max_turn_rps = float(max_turn_rps)
        # Speed of the operator-requested BACK manoeuvre. The planner never reverses on its own.
        if not (isfinite(reverse_mps) and 0 < reverse_mps <= cruise_mps):
            raise ValueError("reverse_mps must be positive, finite and no faster than cruise_mps")
        self.reverse_mps = float(reverse_mps)
        # Limits the terrain policy sets at run time. They may only lower speed and add margin.
        self.terrain_cap_mps: float | None = None
        self.terrain_margin_m = 0.0
        # Largest forward command, even when a stale body model over-compensates for a slow
        # floor. None keeps the earlier behaviour.
        if command_cap_mps is not None and not (isfinite(command_cap_mps) and command_cap_mps > 0):
            raise ValueError("command_cap_mps must be positive and finite or None")
        self.command_cap_mps = command_cap_mps
        if not isinstance(predictive_clearance, bool):
            raise TypeError("predictive_clearance must be a boolean")
        if dynamics is not None and not isinstance(dynamics, Dynamics):
            raise TypeError("dynamics must be a Dynamics instance or None")
        self.mode = mode
        # Known actuator inertia (from the platform datasheet). When set, the controller tracks
        # its own effective velocity and only accepts motion it can still brake out of before the
        # safety margin. None keeps the phase-1/2 assumption of an instant-response body.
        self.dynamics = dynamics
        if not (isfinite(braking_gain_floor) and braking_gain_floor > 0):
            raise ValueError("braking_gain_floor must be positive and finite")
        # The surface may have changed before the body model notices. Braking is therefore
        # checked with at least this forward gain, so a stale low-gain model (e.g. mud) cannot
        # hide that the body is really moving faster on firm ground.
        self.braking_gain_floor = braking_gain_floor
        # Free clearance the platform guarantees at the moment a hazard becomes visible (sensor
        # range limits, occlusions). Speed is capped so the body can stop within it.
        if sight_m is not None and not (isfinite(sight_m) and sight_m > 0):
            raise ValueError("sight_m must be positive and finite or None")
        self.sight_m = sight_m
        # Distance to keep free after stopping. The safety gate hard-stops inside SAFE_MARGIN and
        # the planner needs BUFFER_MARGIN to route, so stopping inside the margin is a dead end.
        if not (isfinite(stop_margin_m) and stop_margin_m >= 0):
            raise ValueError("stop_margin_m must be non-negative and finite")
        self.stop_margin_m = stop_margin_m
        # One-sided online braking estimate: the believed braking limit may only be lowered,
        # because believing the body brakes harder than it does is the dangerous error.
        if not isinstance(learn_braking, bool):
            raise TypeError("learn_braking must be a boolean")
        self.learn_braking = learn_braking
        self._estimator = (
            BrakeEstimator(dynamics) if learn_braking and dynamics is not None else None
        )
        self._velocity = Twist()
        self._issued = Twist()
        # When enabled, clearance sweeps use the motion the body model predicts the floor will
        # produce (gain x command) instead of the raw command. Off by default so earlier
        # published benchmark numbers stay reproducible.
        self.predictive_clearance = predictive_clearance
        self.models = {"base": BodyModel()}
        self.zone = "base"
        self.network = SpikeSelector(plasticity_enabled=plasticity_enabled)
        if not isinstance(recovery, bool):
            raise TypeError("recovery must be a boolean")
        # Opt-in: lets the safety gate accept a slow retreat while the body is inside the margin.
        self.recovery = recovery
        self._recovering = False
        config = gate_config or SafetyGateConfig(minimum_obstacle_distance_m=SAFE_MARGIN)
        if recovery:
            config = replace(config, recovery_enabled=True)
        self.gate = SafetyGate(config)
        self.route: tuple[Point, ...] = ()
        self._map: tuple = ()
        self._destination: Point | None = None
        self._prior: Observation | None = None
        self._applied = Twist()
        self._last_action: Action | None = None
        self.periodic_evaluations = 0
        self.feedback: Feedback | None = None

    @property
    def model(self) -> BodyModel:
        return self.models[self.zone]

    @property
    def effective_motion(self) -> Twist:
        """Velocity the body is expected to have followed during the latest tick."""

        return self._issued if self.dynamics is None else self._velocity

    def clearance_for(self, pose, motion: Twist, obstacles) -> float:
        """Clearance of ``motion`` over the lookahead, plus (with known inertia) the path the
        body still travels while braking to a stop after this tick."""

        clearance = swept_clearance(pose, self.physical_motion(motion), HORIZON_S, obstacles)
        if self.dynamics is None or not obstacles:
            return clearance
        gain_f, gain_t = (self.model.forward, self.model.turn) if self.predictive_clearance \
            else (1.0, 1.0)
        gain_f = max(gain_f, self.braking_gain_floor)
        velocity = self.dynamics.slew(self._velocity, motion)
        for _ in range(STOP_TICKS_MAX):
            step = Twist(velocity.forward * gain_f, velocity.turn * gain_t)
            clearance = min(clearance, swept_clearance(pose, step, DT, obstacles))
            pose = pose.advance(step, DT)
            if velocity == Twist():
                break
            velocity = self.dynamics.slew(velocity, Twist())
        return clearance

    def recovery_context(self, pose, motion: Twist, obstacles) -> Recovery | None:
        """Describe ``motion`` as a retreat: clearance now, clearance after the lookahead, speeds.

        Only built while the body is inside, or just outside, the margin (before hand-back). The roll-out follows the same inertia and
        gain assumptions as ``clearance_for``, so a heavy body does not look like it retreats
        faster than it can.
        """

        if not obstacles:
            return None
        start = segment_clearance(pose.point, pose.point, obstacles)
        if not start < RECOVERY_RELEASE_M:
            return None
        gain_f, gain_t = (self.model.forward, self.model.turn) if self.predictive_clearance \
            else (1.0, 1.0)
        gain_f = max(gain_f, self.braking_gain_floor)
        velocity = self._velocity if self.dynamics is not None else Twist()
        for _ in range(max(1, round(HORIZON_S / DT))):
            velocity = motion if self.dynamics is None else self.dynamics.slew(velocity, motion)
            pose = pose.advance(Twist(velocity.forward * gain_f, velocity.turn * gain_t), DT)
        end = segment_clearance(pose.point, pose.point, obstacles)
        return Recovery(start, end, abs(motion.forward) * gain_f, abs(motion.turn) * gain_t)

    def _recover(
        self, observation: Observation, standby: Action, now: float, *, unroutable: bool = False
    ) -> Action | None:
        """Leave the margin slowly; None when the normal planner should act.

        ``unroutable`` also starts a retreat from the band between the safety margin and the
        planner's buffer, where the planner finds no route although the gate would allow motion.
        """

        pose, obstacles = observation.pose, observation.obstacles
        start = segment_clearance(pose.point, pose.point, obstacles)
        if self._recovering and start >= RECOVERY_RELEASE_M:
            self._recovering = False
            self.route = ()
            return None
        trigger = RECOVERY_RELEASE_M if unroutable else SAFE_MARGIN
        if not self._recovering and not start < trigger:
            return None
        self._recovering = True
        velocity = self._velocity if self.dynamics is not None else Twist()
        if abs(velocity.forward) > RECOVERY_STILL_MPS or abs(velocity.turn) > RECOVERY_STILL_RPS:
            return self._remember(
                observation, Action("recover", Twist(), Decision.EXECUTE, "recovery: braking first")
            )
        options = []
        for forward in (-RECOVERY_SPEED_MPS, RECOVERY_SPEED_MPS):
            for turn in (0.0, RECOVERY_TURN_RPS, -RECOVERY_TURN_RPS):
                context = self.recovery_context(pose, Twist(forward, turn), obstacles)
                if context is not None:
                    options.append((context.end_distance_m, forward, turn))
        for _, forward, turn in sorted(options, reverse=True):
            proposal = Action("recover", Twist(forward, turn), Decision.EXECUTE,
                              "recovery: retreating from the obstacle")
            guarded = self.guard(observation, now, proposal)
            if guarded.decision != Decision.SAFE_STOP:
                return self._remember(observation, guarded)
        return self._remember(
            observation, replace(standby, decision=Decision.SAFE_STOP,
                                 reason="no safe recovery manoeuvre")
        )

    def physical_motion(self, motion: Twist) -> Twist:
        """Motion used for clearance sweeps: predicted physical motion when enabled."""

        if not self.predictive_clearance:
            return motion
        model = self.model
        return Twist(motion.forward * model.forward, motion.turn * model.turn)

    def guard(self, observation: Observation | None, now: float, decision: Action) -> Action:
        valid = (
            observation is not None
            and all(
                isfinite(value)
                for value in (
                    observation.timestamp,
                    observation.pose.x,
                    observation.pose.y,
                    observation.pose.heading,
                )
            )
            and all(
                all(isfinite(value) for value in (item.x, item.y, item.radius)) and item.radius >= 0
                for item in observation.obstacles
            )
        )
        fresh = valid and 0 <= now - observation.timestamp <= FRESHNESS_S
        valid_motion = all(
            isfinite(value)
            for value in (
                decision.motion.forward,
                decision.motion.turn,
            )
        )
        moving = decision.motion != Twist()
        command = Command.FORWARD if moving else Command.STOP
        clearance = (
            self.clearance_for(
                observation.pose, decision.motion, self._path_obstacles(observation, decision)
            )
            if fresh and moving and valid_motion
            else None
        )
        result = self.gate.evaluate(
            Prediction(command, {command: 1.0} if valid_motion else {}, now),
            RobotContext(
                obstacle_distance_m=clearance,
                emergency_stop=observation is not None and observation.emergency_stop,
                communication_ok=fresh,
                now=now,
                recovery=(
                    self.recovery_context(observation.pose, decision.motion, observation.obstacles)
                    if self.recovery and fresh and moving and valid_motion else None
                ),
            ),
        )
        if result.decision == Decision.SAFE_STOP:
            return replace(
                decision,
                motion=Twist(),
                decision=Decision.SAFE_STOP,
                reason=", ".join(result.reasons),
                clearance_m=clearance,
            )
        if clearance is not None and clearance < BUFFER_MARGIN and decision.skill != "recover":
            return replace(
                decision,
                motion=decision.motion.scaled(self.gate.config.restricted_speed_scale),
                decision=Decision.RESTRICT,
                reason="reduced speed near clearance boundary",
                clearance_m=clearance,
            )
        return replace(decision, clearance_m=clearance)

    def step(
        self,
        observation: Observation | None,
        goal: Point,
        now: float,
        *,
        intent: Command | None = None,
        input_speed_scale: float = 1.0,
        intent_confidence: float = 1.0,
    ) -> Action:
        action = self._limit_command(
            self._decide(
                observation,
                goal,
                now,
                intent=intent,
                input_speed_scale=input_speed_scale,
                intent_confidence=intent_confidence,
            )
        )
        self._issued = action.motion
        if self.dynamics is not None:
            if self._estimator is not None:
                self._velocity = self._estimator.step(
                    observation, self._velocity, action.motion, self.model.forward
                )
                self.dynamics = self._estimator.dynamics
            else:
                self._velocity = self.dynamics.slew(self._velocity, action.motion)
            self._applied = self._velocity  # what the body actually followed this tick
        return action

    def set_terrain_limits(self, cap_mps: float | None, margin_m: float = 0.0) -> None:
        """Apply the terrain policy's current limits (None / 0 removes them)."""

        if cap_mps is not None and not (isfinite(cap_mps) and cap_mps > 0):
            raise ValueError("terrain cap must be positive and finite or None")
        if not (isfinite(margin_m) and margin_m >= 0):
            raise ValueError("terrain margin must be non-negative and finite")
        self.terrain_cap_mps = cap_mps
        self.terrain_margin_m = float(margin_m)

    def speed_cap(self) -> float | None:
        """Largest forward command that still stops within the guaranteed sight distance."""

        if self.dynamics is None or self.dynamics.brake is None or self.sight_m is None:
            return None
        gain = max(self.model.forward, self.braking_gain_floor)
        travel = max(self.sight_m - self.stop_margin_m - self.terrain_margin_m, MIN_STOP_TRAVEL_M)
        return (2 * self.dynamics.brake * travel) ** 0.5 / gain

    def _limit_command(self, action: Action) -> Action:
        cap = self.speed_cap()
        if self.command_cap_mps is not None:
            cap = self.command_cap_mps if cap is None else min(cap, self.command_cap_mps)
        if self.terrain_cap_mps is not None:
            cap = self.terrain_cap_mps if cap is None else min(cap, self.terrain_cap_mps)
        if cap is not None and action.motion.forward > cap:
            return replace(action, motion=action.motion.scaled(cap / action.motion.forward))
        return action

    def _decide(
        self,
        observation: Observation | None,
        goal: Point,
        now: float,
        *,
        intent: Command | None = None,
        input_speed_scale: float = 1.0,
        intent_confidence: float = 1.0,
    ) -> Action:
        self.feedback = None
        if not isfinite(input_speed_scale) or not 0.0 <= input_speed_scale <= 1.0:
            self._prior = None
            self._applied = Twist()
            self._last_action = None
            self.network.reset()
            return Action(
                "wait", Twist(), Decision.SAFE_STOP, "invalid external intent speed scale"
            )

        if not isfinite(intent_confidence) or not 0.0 <= intent_confidence <= 1.0:
            self._prior = None
            self._applied = Twist()
            self._last_action = None
            self.network.reset()
            return Action(
                "wait", Twist(), Decision.SAFE_STOP, "invalid EEG intent confidence"
            )

        standby = Action("wait", Twist(), Decision.EXECUTE, "waiting for a usable action")
        permit = self.guard(observation, now, standby)
        if permit.decision == Decision.SAFE_STOP:
            self._prior = None
            self._applied = Twist()
            self._last_action = None
            self.network.reset()
            return permit
        assert observation is not None
        if observation.floor_zone != self.zone:
            self.zone = observation.floor_zone
            if self.zone not in self.models:
                self.models[self.zone] = BodyModel()
            self._prior = None
            self._last_action = None
            self.network.discard_eligibility()
        if intent == Command.STOP:
            self.network.reset()
            return self._remember(
                observation, replace(standby, reason="external intent requested REST / HOLD")
            )
        if self._prior is not None and observation.timestamp > self._prior.timestamp:
            previous_observation = self._prior
            previous_action = self._last_action
            self.feedback = self.model.observe(
                previous_observation, observation, self._applied, adapt=self.mode != "fixed"
            )
            if self.mode == "adaptive-spiking" and self.network.plasticity_enabled:
                reward = embodied_progress_reward(
                    previous_observation, observation, previous_action
                )
                if reward is None:
                    self.network.discard_eligibility()
                else:
                    self.network.reinforce(reward, now)

        if intent == Command.BACK:
            # Reversing is a deliberate operator manoeuvre. It does not need a route, and being
            # boxed in is exactly when it must still work, so it is decided before planning.
            self.network.discard_eligibility()
            return self._remember(
                observation, self._reverse(observation, now, input_speed_scale)
            )

        pose = observation.pose
        if hypot(goal[0] - pose.x, goal[1] - pose.y) <= 0.14:
            return self._remember(observation, replace(standby, reason="destination reached"))
        if self.recovery:
            recovered = self._recover(observation, standby, now)
            if recovered is not None:
                return recovered
        if observation.obstacles != self._map or self._destination != goal or not self.route:
            self.route = plan_route(observation, goal)
            self._map = observation.obstacles
            self._destination = goal
        while (
            len(self.route) > 1
            and hypot(self.route[0][0] - pose.x, self.route[0][1] - pose.y) < 0.23
        ):
            self.route = self.route[1:]
        if not self.route:
            if self.recovery:
                recovered = self._recover(observation, standby, now, unroutable=True)
                if recovered is not None:
                    return recovered
            self.network.reset()
            return self._remember(
                observation, replace(standby, decision=Decision.SAFE_STOP, reason="no clear route")
            )
        target = self.route[0]
        scores, motions = self._candidates(
            observation, target, intent, intent_confidence
        )
        if self.mode == "adaptive-spiking":
            skill = self.network.select(scores, now)
        else:
            self.periodic_evaluations += 1
            skill = max(scores, key=scores.get)
        applied_motion = motions[skill].scaled(input_speed_scale)
        proposed = Action(
            skill, applied_motion, Decision.EXECUTE, f"selected {skill}", target, scores
        )
        return self._remember(observation, self.guard(observation, now, proposed))

    @staticmethod
    def _path_obstacles(observation: Observation, decision: Action) -> tuple:
        """Obstacles that can still be hit while ``decision`` is carried out.

        A reverse manoeuvre moves away from everything ahead of the chair, so those obstacles are
        left out; otherwise a chair that is too close to something in front could never back away
        from it. Everything beside or behind the chair centre still counts.
        """

        if decision.skill != "reverse":
            return observation.obstacles
        pose = observation.pose
        direction = (cos(pose.heading), sin(pose.heading))
        return tuple(
            item for item in observation.obstacles
            if (item.x - pose.x) * direction[0] + (item.y - pose.y) * direction[1] <= 0.05
        )

    def _reverse(self, observation: Observation, now: float, input_speed_scale: float) -> Action:
        """Back straight up if the swept path behind the chair is clear, otherwise hold."""

        pose = observation.pose
        magnitude = limit(self.reverse_mps / self.model.forward, 0.05, self.cruise_mps)
        motion = Twist(-magnitude, 0.0)
        behind = self._path_obstacles(observation, Action("reverse", motion, Decision.EXECUTE, ""))
        clearance = self.clearance_for(pose, motion, behind)
        if self.dynamics is not None and clearance < SAFE_MARGIN:
            for scale in GOVERNOR_SCALES:
                slower = motion.scaled(scale)
                clearance = self.clearance_for(pose, slower, behind)
                if clearance >= SAFE_MARGIN:
                    motion = slower
                    break
        if clearance < SAFE_MARGIN:
            return Action("wait", Twist(), Decision.EXECUTE,
                          "reverse refused: no clear space behind", None, {}, clearance)
        proposed = Action("reverse", motion.scaled(input_speed_scale), Decision.EXECUTE,
                          "reverse (BACK intent)", None, {"reverse": 1.0})
        return self.guard(observation, now, proposed)

    def _remember(self, observation: Observation, output: Action) -> Action:
        self._prior = observation
        self._applied = output.motion
        if output.decision == Decision.SAFE_STOP:
            self.network.discard_eligibility()
            self._last_action = None
        elif output.skill == "wait" or output.motion == Twist():
            self.network.discard_eligibility()
            self._last_action = output
        else:
            self._last_action = output
        return output

    def _candidates(
        self,
        observation: Observation,
        target: Point,
        intent: Command | None = None,
        intent_confidence: float = 1.0,
    ) -> tuple[dict[str, float], dict[str, Twist]]:
        pose = observation.pose
        distance = hypot(target[0] - pose.x, target[1] - pose.y)
        angle = wrap(atan2(target[1] - pose.y, target[0] - pose.x) - pose.heading)
        velocity = min(self.cruise_mps, 1.25 * distance)
        shaped_turn = min(self.max_turn_rps, 2.8 * abs(angle))
        steer = min(0.58, self.max_turn_rps)
        options = (
            ("advance", Twist(velocity, limit(2.2 * angle, -steer, steer)), 0.91 - abs(angle)),
            ("arc_left", Twist(velocity * 0.60, shaped_turn), 0.79 - abs(angle - 0.64)),
            ("arc_right", Twist(velocity * 0.60, -shaped_turn), 0.79 - abs(angle + 0.64)),
            ("pivot_left", Twist(0.0, shaped_turn), 0.91 * limit(angle, 0.0, pi) / 1.3),
            ("pivot_right", Twist(0.0, -shaped_turn), 0.91 * limit(-angle, 0.0, pi) / 1.3),
        )
        scores = {"wait": 0.10}
        motions = {"wait": Twist()}
        for skill, nominal, drive in options:
            if drive <= 0.10:
                continue
            motion = self.model.compensate(nominal)
            clearance = self.clearance_for(pose, motion, observation.obstacles)
            if self.dynamics is not None and clearance < SAFE_MARGIN:
                # Stopping-distance governor: slow down until the body can still brake in time.
                for scale in GOVERNOR_SCALES:
                    slower = motion.scaled(scale)
                    clearance = self.clearance_for(pose, slower, observation.obstacles)
                    if clearance >= SAFE_MARGIN:
                        motion = slower
                        break
            if clearance >= SAFE_MARGIN:
                scores[skill] = limit(drive - (0.13 if clearance < BUFFER_MARGIN else 0), 0.11, 1)
                motions[skill] = motion

        # EEG intent raises the priority of an available safe motion candidate.
        preferred = {
            Command.LEFT: ("arc_left", "pivot_left"),
            Command.RIGHT: ("arc_right", "pivot_right"),
            Command.FORWARD: ("advance",),
        }.get(intent, ())
        intent_applied = False
        for skill in preferred:
            if skill not in scores:
                continue
            if intent in (Command.LEFT, Command.RIGHT):
                direction = 1.0 if intent == Command.LEFT else -1.0
                nominal = motions[skill]
                biased = Twist(
                    nominal.forward,
                    direction * max(abs(nominal.turn), 0.45),
                )
                if self.clearance_for(
                    observation.pose, biased, observation.obstacles
                ) < SAFE_MARGIN:
                    scores.pop(skill, None)
                    motions.pop(skill, None)
                    continue
                motions[skill] = biased
            # The quantised EEG rate code modulates the accepted intent's motor-cell drive.
            rate_coded_drive = 0.92 + 0.04 * intent_confidence
            scores[skill] = max(scores[skill], rate_coded_drive)
            intent_applied = True
            break

        if preferred:
            # A learned weight must never turn an authorised intent into its opposite.
            # Keep only the validated preferred candidate and the abstention channel.
            allowed = {"wait", skill} if intent_applied else {"wait"}
            for candidate in tuple(scores):
                if candidate not in allowed:
                    scores.pop(candidate)
                    motions.pop(candidate)
        return scores, motions
