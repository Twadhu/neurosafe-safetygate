"""Contextual motor memory and predictive control (phase 2).

Phase 1 keyed its body models to an oracle floor marker (``floor_zone``). A real robot rarely
gets such a label, so this module infers the body context from prediction error instead:

* ``ContextLibrary`` keeps a bounded set of body contexts (forward/turn gain pairs), scores each
  against recent measured motion, recalls a stored context when it explains the data, creates a
  new one when nothing does, and latches a stall when commanded motion is not achieved.
* ``predict_pose`` is the forward model: what pose a command should produce in this context.
* ``PredictiveMotorController`` plugs the inferred context into the phase-1 controller and checks
  clearance against the predicted physical motion rather than the raw command.

Everything here is software prior knowledge. No live sensor state or safety setting is stored.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, replace
from math import cos, isfinite, sin

from ..models import Decision
from .controller import Action, BodyModel, MotorController, limit
from .world import DT, Observation, Point, Pose, Twist, wrap

GAIN_MIN = 0.05
GAIN_MAX = 1.60
BODY_GAIN_MIN = 0.40  # phase-1 BodyModel bounds, kept for command compensation
BODY_GAIN_MAX = 1.35
MAX_CONTEXTS = 8


def predict_pose(pose: Pose, motion: Twist, forward_gain: float, turn_gain: float,
                 seconds: float = DT) -> Pose:
    """Forward model: the pose a command should produce under the given body gains."""

    return pose.advance(Twist(motion.forward * forward_gain, motion.turn * turn_gain), seconds)


@dataclass
class ContextRecord:
    name: str
    forward: float
    turn: float
    ticks: int = 0
    visits: int = 1


@dataclass(frozen=True)
class ContextEvent:
    """What the library concluded on the latest informative step."""

    kind: str  # none | recall | create | stall
    context: str


class ContextLibrary:
    """Infer which stored body context explains recent motion, or learn a new one."""

    def __init__(
        self,
        *,
        window: int = 8,
        forgetting: float = 0.85,
        switch_margin: float = 6.0,
        novelty_cost: float = 3.0,
        min_evidence: float = 2.5,
        fit_samples: int = 4,
        sigma_forward: float = 0.04,
        sigma_turn: float = 0.06,
        stall_gain: float = 0.25,
        refine_rate: float = 0.08,
        refine_cost: float = 2.5,
        create_patience: int = 2,
        merge_tolerance: float = 0.12,
        max_contexts: int = MAX_CONTEXTS,
    ) -> None:
        values = (forgetting, switch_margin, novelty_cost, min_evidence, sigma_forward,
                  sigma_turn, stall_gain, refine_rate, refine_cost, merge_tolerance)
        if not all(isfinite(value) and value > 0 for value in values):
            raise ValueError("library parameters must be finite and positive")
        if not 0 < forgetting < 1 or not 0 < refine_rate < 0.5:
            raise ValueError("forgetting must be in (0, 1) and refine_rate in (0, 0.5)")
        if window < 3 or fit_samples < 2 or fit_samples > window or not 2 <= max_contexts <= 32:
            raise ValueError("invalid window, fit_samples or max_contexts")
        if create_patience < 1 or merge_tolerance >= 1:
            raise ValueError("invalid create_patience or merge_tolerance")
        self.forgetting = forgetting
        self.switch_margin = switch_margin
        self.novelty_cost = novelty_cost
        self.min_evidence = min_evidence
        self.fit_samples = fit_samples
        self.sigma_forward = sigma_forward
        self.sigma_turn = sigma_turn
        self.stall_gain = stall_gain
        self.refine_rate = refine_rate
        self.refine_cost = refine_cost
        self.create_patience = create_patience
        self.merge_tolerance = merge_tolerance
        self.max_contexts = max_contexts
        self._novel_streak = 0
        self.contexts = [ContextRecord("ctx0", 1.0, 1.0)]
        self.active = 0
        self.created = 0
        self.recalled = 0
        self._counter = 1
        self._samples: deque[tuple[float | None, float, float | None, float]] = deque(
            maxlen=window
        )

    # ----- public API -------------------------------------------------------------------
    @property
    def current(self) -> ContextRecord:
        return self.contexts[self.active]

    def configure_sensors(self, pose_sigma: float, heading_sigma: float) -> None:
        """Set measurement noise from the pose sensor's specification (metres, radians)."""

        if not (isfinite(pose_sigma) and isfinite(heading_sigma)
                and pose_sigma > 0 and heading_sigma > 0):
            raise ValueError("sensor sigmas must be finite and positive")
        self.sigma_forward = 2**0.5 * pose_sigma / DT
        self.sigma_turn = 2**0.5 * heading_sigma / DT

    def start_mission(self) -> None:
        """Begin a mission on the stored context closest to nominal; keep what was learned."""

        self._samples.clear()
        self._novel_streak = 0
        self.active = min(
            range(len(self.contexts)),
            key=lambda i: abs(self.contexts[i].forward - 1) + abs(self.contexts[i].turn - 1),
        )

    def observe(self, prior: Observation, current: Observation, applied: Twist) -> ContextEvent:
        dt = current.timestamp - prior.timestamp
        if not 0.01 <= dt <= DT * 1.25:
            return ContextEvent("none", self.current.name)
        use_forward = abs(applied.forward) >= 0.15
        use_turn = abs(applied.turn) >= 0.20
        if not (use_forward or use_turn):
            return ContextEvent("none", self.current.name)
        a, b = prior.pose, current.pose
        measured_forward = ((b.x - a.x) * cos(a.heading) + (b.y - a.y) * sin(a.heading)) / dt
        measured_turn = wrap(b.heading - a.heading) / dt
        if not (isfinite(measured_forward) and isfinite(measured_turn)):
            return ContextEvent("none", self.current.name)
        self._samples.append((
            applied.forward if use_forward else None, measured_forward,
            applied.turn if use_turn else None, measured_turn,
        ))
        self.current.ticks += 1
        costs = [self._cost(context) for context in self.contexts]
        weight = costs[0][1]
        if weight < self.min_evidence:
            return ContextEvent("none", self.current.name)
        best = min(range(len(costs)), key=lambda i: costs[i][0])
        fits = costs[best][0] / weight <= self.novelty_cost
        if best != self.active and fits and costs[self.active][0] - costs[best][0] > self.switch_margin:
            self.active = best
            self.current.visits += 1
            self.recalled += 1
            return self._classify("recall")
        if not fits:
            self._novel_streak += 1
            if self._novel_streak >= self.create_patience:
                self._novel_streak = 0
                return self._create()
            return self._classify("none")
        self._novel_streak = 0
        self._refine()
        return self._classify("none")

    def to_dict(self, min_ticks: int = 5) -> dict:
        """Bounded checkpoint of contexts that had enough evidence to be trusted."""

        kept = [c for c in self.contexts if c.ticks >= min_ticks or c.name == "ctx0"]
        return {"contexts": [
            {"name": c.name, "forward": c.forward, "turn": c.turn, "visits": c.visits}
            for c in kept
        ]}

    @classmethod
    def from_dict(cls, data: dict, **parameters) -> ContextLibrary:
        library = cls(**parameters)
        rows = data.get("contexts")
        if not isinstance(rows, list) or not 1 <= len(rows) <= library.max_contexts:
            raise ValueError("invalid context checkpoint")
        records = []
        for row in rows:
            forward, turn = float(row["forward"]), float(row["turn"])
            if not all(isfinite(g) and GAIN_MIN <= g <= GAIN_MAX for g in (forward, turn)):
                raise ValueError("context gain outside bounds")
            if forward < library.stall_gain:
                raise ValueError("a stalled context cannot be stored as a skill")
            records.append(ContextRecord(str(row["name"]), forward, turn, 0,
                                         max(1, int(row.get("visits", 1)))))
        if len({r.name for r in records}) != len(records):
            raise ValueError("duplicate context names")
        library.contexts = records
        library._counter = 1 + max(
            (int(r.name[3:]) for r in records if r.name.startswith("ctx") and r.name[3:].isdigit()),
            default=0,
        )
        library.start_mission()
        return library

    # ----- internals --------------------------------------------------------------------
    def _classify(self, kind: str) -> ContextEvent:
        if self.current.forward < self.stall_gain:
            return ContextEvent("stall", self.current.name)
        return ContextEvent(kind, self.current.name)

    def _cost(self, context: ContextRecord) -> tuple[float, float]:
        total = weight = 0.0
        for age, (cmd_f, meas_f, cmd_t, meas_t) in enumerate(reversed(self._samples)):
            w = self.forgetting**age
            if cmd_f is not None:
                r = (meas_f - context.forward * cmd_f) / (self.sigma_forward + 0.05 * abs(cmd_f))
                total += w * r * r
                weight += w
            if cmd_t is not None:
                r = (meas_t - context.turn * cmd_t) / (self.sigma_turn + 0.05 * abs(cmd_t))
                total += w * r * r
                weight += w
        return total, weight

    def _fit(self) -> tuple[float, float]:
        """Least-squares gains through the origin over the newest samples."""

        recent = list(self._samples)[-self.fit_samples:]
        fwd = [(c, m) for c, m, _, _ in recent if c is not None]
        trn = [(c, m) for _, _, c, m in recent if c is not None]

        def gain(pairs: list[tuple[float, float]], fallback: float) -> float:
            denominator = sum(c * c for c, _ in pairs)
            if len(pairs) < 2 or denominator <= 1e-9:
                return fallback
            return limit(sum(c * m for c, m in pairs) / denominator, GAIN_MIN, GAIN_MAX)

        return gain(fwd, self.current.forward), gain(trn, self.current.turn)

    def _create(self) -> ContextEvent:
        forward, turn = self._fit()
        for index, known in enumerate(self.contexts):
            distance = (abs(known.forward - forward) / known.forward
                        + abs(known.turn - turn) / known.turn) / 2
            if distance < self.merge_tolerance:
                changed = index != self.active
                self.active = index
                if changed:
                    known.visits += 1
                    self.recalled += 1
                return self._classify("recall" if changed else "none")
        if len(self.contexts) >= self.max_contexts:
            victims = [i for i in range(len(self.contexts)) if i != self.active]
            drop = min(victims, key=lambda i: (self.contexts[i].visits, self.contexts[i].ticks))
            del self.contexts[drop]
            if drop < self.active:
                self.active -= 1
        self.contexts.append(ContextRecord(f"ctx{self._counter}", forward, turn))
        self._counter += 1
        self.active = len(self.contexts) - 1
        self.created += 1
        return self._classify("create")

    def _refine(self) -> None:
        context = self.current
        total, weight = self._cost(context)
        if weight < self.min_evidence or total / weight > self.refine_cost:
            return
        forward, turn = self._fit()
        context.forward += self.refine_rate * (forward - context.forward)
        context.turn += self.refine_rate * (turn - context.turn)


class _SyncedBodyModel(BodyModel):
    """Body model whose gains are owned by the context library, not by its own adaptation."""

    def observe(self, prior, current, motion, *, adapt):
        return super().observe(prior, current, motion, adapt=False)


class PredictiveMotorController(MotorController):
    """Phase-1 spiking controller driven by inferred (not oracle) body context."""

    def __init__(self, library: ContextLibrary | None = None, *, gate_config=None,
                 plasticity_enabled: bool = True, command_cap: float | None = None,
                 dynamics=None, **braking) -> None:
        super().__init__("adaptive-spiking", gate_config, plasticity_enabled=plasticity_enabled,
                         predictive_clearance=True, dynamics=dynamics, **braking)
        if command_cap is not None and not (isfinite(command_cap) and 0 < command_cap <= 0.68):
            raise ValueError("command_cap must be in (0, 0.68] m/s")
        # While a surface change is still undetected, a stale low-gain model over-commands.
        # The cap bounds the command, so the worst case is a known over-speed, not 0.68 m/s.
        self.command_cap = command_cap
        self.library = library or ContextLibrary()
        self.library.start_mission()
        self.stalled = False
        self.last_event = ContextEvent("none", self.library.current.name)
        self._last_obs: Observation | None = None
        self._last_cmd = Twist()

    def current_gains(self) -> tuple[float, float]:
        return self.library.current.forward, self.library.current.turn

    def step(self, observation: Observation | None, goal: Point, now: float, *,
             intent=None, input_speed_scale: float = 1.0, intent_confidence: float = 1.0) -> Action:
        if self.stalled:
            return Action("wait", Twist(), Decision.SAFE_STOP,
                          "latched: commanded motion was not achieved")
        if observation is not None and self._last_obs is not None \
                and observation.timestamp > self._last_obs.timestamp:
            self.last_event = self.library.observe(self._last_obs, observation, self._last_cmd)
            if self.last_event.kind == "stall":
                self.stalled = True
                self.network.reset()
                self._last_obs, self._last_cmd = None, Twist()
                return Action("wait", Twist(), Decision.SAFE_STOP,
                              "loss of traction: commanded motion was not achieved")
        context = self.library.current
        if observation is not None:
            model = self.models.get(context.name)
            if not isinstance(model, _SyncedBodyModel):
                model = self.models[context.name] = _SyncedBodyModel()
            model.forward = limit(context.forward, BODY_GAIN_MIN, BODY_GAIN_MAX)
            model.turn = limit(context.turn, BODY_GAIN_MIN, BODY_GAIN_MAX)
            observation = replace(observation, floor_zone=context.name)
        action = super().step(observation, goal, now, intent=intent,
                              input_speed_scale=input_speed_scale,
                              intent_confidence=intent_confidence)
        self._last_obs = observation
        # With known inertia the library must be shown the velocity the body followed, not the
        # raw command, or a slow start looks like a loss of traction.
        self._last_cmd = self.effective_motion
        return action

    def _limit_command(self, action: Action) -> Action:
        action = super()._limit_command(action)
        if self.command_cap is not None and action.motion.forward > self.command_cap:
            return replace(action, motion=action.motion.scaled(self.command_cap
                                                               / action.motion.forward))
        return action
