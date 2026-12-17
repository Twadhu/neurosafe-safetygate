"""A spiking decision circuit that fuses several intent channels.

Everything here is simulated neurons, not a statistical fusion rule:

* each channel (EEG, voice, silent speech) drives one population of Poisson afferents per
  command, at a rate set by that channel's probability for the command and its learned gain;
* one excitatory pool of leaky integrate-and-fire (LIF) neurons per command receives those
  afferents, excites itself through a slow NMDA-like current, and competes with the other pools
  through a shared inhibitory pool (a winner-take-all attractor, after Wang 2002);
* a decision is read out when a pool's smoothed firing rate crosses a threshold and leads the
  runner-up, so strong or agreeing evidence decides faster and conflicting evidence does not
  decide at all (the circuit then holds, which means STOP);
* channel gains adapt with a three-factor rule (activity of the channel x reward x homeostatic
  normalisation), so a channel that keeps agreeing with confirmed decisions is trusted more.

It is a model with documented simplifications (point neurons, current-based synapses, one
inhibitory pool, dimensionless units), written to be inspected and tested, not a claim about a
specific brain region. It decides *which command the evidence supports*; the SafetyGate still
checks every command afterwards.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from math import exp, isfinite

import numpy as np

from .models import Command, Prediction

COMMANDS: tuple[Command, ...] = (
    Command.LEFT,
    Command.RIGHT,
    Command.FORWARD,
    Command.BACK,
    Command.STOP,
)


@dataclass(frozen=True)
class BrainConfig:
    neurons_per_pool: int = 24
    inhibitory_neurons: int = 24
    dt_s: float = 0.002
    tau_m_s: float = 0.020
    tau_ampa_s: float = 0.005
    tau_nmda_s: float = 0.080
    tau_gaba_s: float = 0.010
    refractory_s: float = 0.004
    afferent_rate_hz: float = 1000.0  # summed afferent rate per neuron at probability 1, gain 1
    background_rate_hz: float = 150.0
    w_input: float = 0.18
    w_self: float = 1.10  # recurrent NMDA drive from the neuron's own pool
    w_cross: float = 0.0  # direct excitation between pools (inhibition does the competing)
    nmda_gain: float = 0.55
    nmda_saturation: float = 1.0
    w_exc_to_inh: float = 5.0
    w_inh: float = 3.0
    rate_tau_s: float = 0.060
    decision_rate_hz: float = 22.0
    decision_margin_hz: float = 8.0
    minimum_decision_s: float = 0.10
    segment_s: float = 0.40
    tail_s: float = 0.40

    def validate(self) -> None:
        for name in ("dt_s", "tau_m_s", "tau_ampa_s", "tau_nmda_s", "tau_gaba_s", "rate_tau_s",
                     "segment_s", "afferent_rate_hz", "decision_rate_hz"):
            value = getattr(self, name)
            if not isfinite(value) or value <= 0:
                raise ValueError(f"{name} must be finite and positive")
        if self.neurons_per_pool < 2 or self.inhibitory_neurons < 1:
            raise ValueError("pools need at least two excitatory and one inhibitory neuron")
        if self.decision_margin_hz < 0 or self.minimum_decision_s < 0 or self.tail_s < 0:
            raise ValueError("margin, minimum decision time and tail must be non-negative")


@dataclass
class CircuitResult:
    """Outcome for a batch of trials; ``decision`` is -1 where the circuit never decided."""

    decision: np.ndarray  # (B,) index into the command order, -1 = no decision
    time_s: np.ndarray  # (B,) seconds from onset to decision, NaN if none
    confidence: np.ndarray  # (B,) leader's share of the pool rates at the decision, NaN if none
    rates_hz: np.ndarray  # (B, K) smoothed pool rates at the end of the run
    evidence: np.ndarray  # (B, C) how strongly each channel voted for the decided command
    spikes: np.ndarray  # (B,) total excitatory spikes, an energy proxy
    commands: tuple[Command, ...] = COMMANDS
    raster: np.ndarray | None = None  # (T, K * neurons) spikes of trial 0 when run(trace=True)
    rate_trace: np.ndarray | None = None  # (T, K) smoothed pool rates of trial 0

    def command(self, index: int) -> Command:
        value = int(self.decision[index])
        return Command.STOP if value < 0 else self.commands[value]


def _conflicting_motion_trials(
    readings: np.ndarray,
    active: np.ndarray,
    commands: Sequence[Command],
) -> np.ndarray:
    """Mark trials whose latest strong channel leaders request different motion commands."""

    latest = readings[:, -1, :, :]
    batch, channels = active.shape
    conflict = np.zeros(batch, dtype=bool)
    for trial in range(batch):
        leaders: set[int] = set()
        for channel in range(channels):
            if not active[trial, channel]:
                continue
            values = latest[trial, channel]
            leader = int(values.argmax())
            runner_up = float(np.partition(values, -2)[-2])
            if (
                commands[leader] != Command.STOP
                and values[leader] >= 0.35
                and values[leader] - runner_up >= 0.05
            ):
                leaders.add(leader)
        conflict[trial] = len(leaders) > 1
    return conflict


class SpikingDecisionCircuit:
    """Batch simulation: every trial is an independent copy of the same circuit."""

    def __init__(self, config: BrainConfig | None = None, *,
                 commands: Sequence[Command] = COMMANDS, seed: int = 0) -> None:
        self.config = config or BrainConfig()
        self.config.validate()
        self.commands = tuple(commands)
        self.seed = int(seed)

    def run(
        self,
        readings: np.ndarray,
        gains: np.ndarray | Sequence[float],
        active: np.ndarray | None = None,
        *,
        trace: bool = False,
    ) -> CircuitResult:
        """Simulate ``readings`` of shape (B, S, C, K): S segments, C channels, K commands.

        ``active`` (B, C) marks which channels are present; an absent channel sends nothing.
        """

        cfg = self.config
        data = np.asarray(readings, dtype=float)
        if data.ndim != 4 or data.shape[-1] != len(self.commands):
            raise ValueError("readings must have shape (batch, segments, channels, commands)")
        if not np.all(np.isfinite(data)) or np.any(data < 0):
            raise ValueError("readings must be finite and non-negative")
        batch, segments, channels, kinds = data.shape
        weights = np.asarray(gains, dtype=float).reshape(-1)
        if weights.shape != (channels,) or not np.all(np.isfinite(weights)) or np.any(weights < 0):
            raise ValueError("gains must be finite, non-negative, one per channel")
        mask = np.ones((batch, channels), bool) if active is None else np.asarray(active, bool)
        if mask.shape != (batch, channels):
            raise ValueError("active must have shape (batch, channels)")
        conflict = _conflicting_motion_trials(data, mask, self.commands)

        rng = np.random.default_rng(self.seed)
        dt = cfg.dt_s
        ne, ni = cfg.neurons_per_pool, cfg.inhibitory_neurons
        decay_a = exp(-dt / cfg.tau_ampa_s)
        decay_n = exp(-dt / cfg.tau_nmda_s)
        decay_g = exp(-dt / cfg.tau_gaba_s)
        refractory_steps = max(1, round(cfg.refractory_s / dt))
        steps_per_segment = max(1, round(cfg.segment_s / dt))
        tail_steps = round(cfg.tail_s / dt)
        total_steps = segments * steps_per_segment + tail_steps
        alpha = dt / cfg.rate_tau_s

        # Drive per segment and pool: sum over channels of gain * probability * afferent rate.
        drive = np.einsum("bscK,bc,c->bsK", data, mask.astype(float), weights) * cfg.afferent_rate_hz
        drive = np.concatenate([drive, drive[:, -1:, :]], axis=1)  # the tail holds the last reading
        votes = data  # (B,S,C,K) for the evidence trace

        v_e = np.zeros((batch, kinds, ne))
        v_i = np.zeros((batch, ni))
        i_a = np.zeros((batch, kinds, ne))
        i_n = np.zeros((batch, kinds))
        i_g = np.zeros(batch)
        i_i = np.zeros((batch, ni))
        refractory = np.zeros((batch, kinds, ne), dtype=np.int16)
        rate = np.zeros((batch, kinds))
        decision = np.full(batch, -1)
        decided_at = np.full(batch, np.nan)
        confidence = np.full(batch, np.nan)
        spikes = np.zeros(batch)
        spikes_e_prev = np.zeros((batch, kinds))
        inhibitory_prev = np.zeros(batch)
        background = cfg.background_rate_hz
        raster: list[np.ndarray] = []
        rate_trace: list[np.ndarray] = []

        for step in range(total_steps):
            segment = min(step // steps_per_segment, segments)
            lam = (drive[:, segment, :] + background) * dt  # (B,K)
            counts = rng.poisson(np.broadcast_to(lam[:, :, None], (batch, kinds, ne)))
            i_a = i_a * decay_a + cfg.w_input * counts
            others = spikes_e_prev.sum(1, keepdims=True) - spikes_e_prev
            i_n = i_n * decay_n + (cfg.w_self * spikes_e_prev + cfg.w_cross * others) / ne
            i_g = i_g * decay_g + cfg.w_inh * inhibitory_prev / ni
            nmda = cfg.nmda_gain * cfg.nmda_saturation * np.tanh(i_n / cfg.nmda_saturation)
            current = i_a + nmda[:, :, None] - i_g[:, None, None]
            ready = refractory == 0
            v_e = np.where(ready, v_e + dt / cfg.tau_m_s * (current - v_e), 0.0)
            fired = v_e >= 1.0
            v_e = np.where(fired, 0.0, v_e)
            refractory = np.where(fired, refractory_steps, np.maximum(refractory - 1, 0))
            spikes_e = fired.sum(2)  # (B,K)

            inhibitory_input = cfg.w_exc_to_inh * spikes_e.sum(1) / ne
            i_noise = cfg.w_input * rng.poisson(background * dt, size=(batch, ni))
            i_i = i_i * decay_a + inhibitory_input[:, None] + i_noise
            ready_i = True
            v_i = np.where(ready_i, v_i + dt / cfg.tau_m_s * (i_i - v_i), 0.0)
            fired_i = v_i >= 1.0
            v_i = np.where(fired_i, 0.0, v_i)
            inhibitory_prev = fired_i.sum(1).astype(float)
            spikes_e_prev = spikes_e.astype(float)

            rate += alpha * (spikes_e / ne / dt - rate)
            spikes += spikes_e.sum(1)
            if trace:
                raster.append(fired[0].reshape(-1).copy())
                rate_trace.append(rate[0].copy())
            now = (step + 1) * dt
            if now >= cfg.minimum_decision_s:
                pending = (decision < 0) & ~conflict
                if pending.any():
                    leader = rate.argmax(1)
                    top = rate[np.arange(batch), leader]
                    second = np.partition(rate, -2, axis=1)[:, -2]
                    crossed = pending & (top >= cfg.decision_rate_hz) & (
                        top - second >= cfg.decision_margin_hz)
                    if crossed.any():
                        decision[crossed] = leader[crossed]
                        decided_at[crossed] = now
                        total = np.maximum(rate.sum(1), 1e-9)
                        confidence[crossed] = (top / total)[crossed]
            if ((decision >= 0) | conflict).all() and not trace:
                break

        evidence = np.zeros((batch, channels))
        decided = decision >= 0
        if decided.any():
            index = np.arange(batch)[decided]
            evidence[decided] = votes[index, :, :, decision[decided]].mean(1) * mask[decided]
        return CircuitResult(
            decision, decided_at, confidence, rate, evidence, spikes, self.commands,
            np.array(raster) if trace else None, np.array(rate_trace) if trace else None,
        )


@dataclass
class ChannelReliability:
    """One trust gain per channel, learned from the user's confirm / undo (multiplicative weights).

    After each decision the reward says whether the user confirmed (+1) or undid (-1) it, and
    ``agrees`` says which channels had voted for the decided command. A channel that sided with
    the outcome (agreed with a confirmed command, or disagreed with an undone one) gains trust;
    one that sided against it loses trust. This is the weighted-majority rule, a three-factor
    update (channel activity x reward x a bounded multiplicative step).

    By default trust can only fall below its starting value (``upper`` = 1), the same one-sided
    rule as the braking estimate: a channel may be doubted on evidence, but never becomes more
    persuasive than the circuit was designed for.
    """

    channels: tuple[str, ...]
    rate: float = 0.08
    lower: float = 0.25
    upper: float = 1.0
    gains: dict[str, float] = field(init=False)
    updates: int = field(default=0, init=False)

    def __post_init__(self) -> None:
        if not self.channels or len(set(self.channels)) != len(self.channels):
            raise ValueError("channel names must be unique and non-empty")
        if not (isfinite(self.rate) and 0 < self.rate <= 0.5):
            raise ValueError("rate must be in (0, 0.5]")
        if not 0 < self.lower < 1 <= self.upper:
            raise ValueError("bounds must satisfy 0 < lower < 1 <= upper")
        self.gains = dict.fromkeys(self.channels, 1.0)

    def vector(self) -> np.ndarray:
        return np.array([self.gains[name] for name in self.channels])

    def update(self, reward: float, agrees: Sequence[bool], active: Sequence[bool]) -> None:
        if not isfinite(reward) or not -1.0 <= reward <= 1.0:
            raise ValueError("reward must be finite and in [-1, 1]")
        votes = np.asarray(agrees, bool)
        present = np.asarray(active, bool)
        if votes.shape != (len(self.channels),) or present.shape != votes.shape:
            raise ValueError("agrees and active must have one entry per channel")
        if present.sum() < 2:
            return  # one channel alone has nothing to be compared with
        for index, name in enumerate(self.channels):
            if present[index]:
                side = 1.0 if votes[index] else -1.0
                step = exp(self.rate * reward * side)
                self.gains[name] = min(self.upper, max(self.lower, self.gains[name] * step))
        self.updates += 1


def _stream_leader(
    probabilities: dict[Command, float],
    commands: Sequence[Command],
    *,
    minimum_probability: float,
    minimum_margin: float,
) -> Command | None:
    """Return an unambiguous stream leader, or ``None`` for weak/uncertain evidence."""

    values = {command: float(probabilities.get(command, 0.0)) for command in commands}
    ordered = sorted(values, key=values.get, reverse=True)
    if len(ordered) < 2:
        return None
    leader, runner_up = ordered[:2]
    if (
        values[leader] >= minimum_probability
        and values[leader] - values[runner_up] >= minimum_margin
    ):
        return leader
    return None


def _stream_safety_override(
    readings: dict[str, dict[Command, float]],
    commands: Sequence[Command],
    now: float,
) -> tuple[bool, Prediction | None]:
    """Apply deterministic stream semantics before stochastic neural competition.

    A confident REST/STOP command from any one channel always wins. Strongly conflicting motion
    commands produce no prediction (HOLD) and clear accumulated evidence; random neural tie-breaking
    must never turn a left/right disagreement into an authorised direction.
    """

    for probabilities in readings.values():
        if _stream_leader(
            probabilities, commands, minimum_probability=0.50, minimum_margin=0.10
        ) != Command.STOP:
            continue
        total = sum(float(probabilities.get(command, 0.0)) for command in commands)
        if total <= 0.0:
            continue
        normalised = {
            command: float(probabilities.get(command, 0.0)) / total for command in commands
        }
        normalised[Command.STOP] += 1.0 - sum(normalised.values())
        return True, Prediction(Command.STOP, normalised, now)

    motion_leaders = set()
    for probabilities in readings.values():
        leader = _stream_leader(
            probabilities, commands, minimum_probability=0.35, minimum_margin=0.05
        )
        if leader is not None and leader != Command.STOP:
            motion_leaders.add(leader)
    if len(motion_leaders) > 1:
        return True, None
    return False, None


class StreamingBrain:
    """One-trial-at-a-time wrapper for a live loop (ROS node, demos).

    Feed readings with ``push``; when the circuit decides it returns a ``Prediction`` for the
    SafetyGate and restarts, otherwise ``None`` (the chair keeps holding).
    """

    def __init__(self, channels: Sequence[str], config: BrainConfig | None = None, *,
                 seed: int = 0, learner: ChannelReliability | None = None) -> None:
        self.channels = tuple(channels)
        self.circuit = SpikingDecisionCircuit(config, seed=seed)
        self.learner = learner or ChannelReliability(self.channels)
        self._readings: list[np.ndarray] = []
        self._active: list[np.ndarray] = []
        self.last_result: CircuitResult | None = None
        self.last_override: str | None = None
        self._rounds = 0

    def reset(self) -> None:
        self._readings.clear()
        self._active.clear()

    def push(
        self, readings: dict[str, dict[Command, float]], now: float
    ) -> Prediction | None:
        commands = self.circuit.commands
        frame = np.zeros((len(self.channels), len(commands)))
        present = np.zeros(len(self.channels), bool)
        clean_readings: dict[str, dict[Command, float]] = {}
        for index, name in enumerate(self.channels):
            probabilities = readings.get(name)
            if not probabilities:
                continue
            values = np.array([float(probabilities.get(command, 0.0)) for command in commands])
            if not np.all(np.isfinite(values)) or np.any(values < 0):
                continue  # a bad reading is treated as an absent channel, never as evidence
            frame[index] = values
            present[index] = True
            clean_readings[name] = {
                command: float(values[position]) for position, command in enumerate(commands)
            }
        self.last_override = None
        handled, override = _stream_safety_override(clean_readings, commands, now)
        if handled:
            self.reset()
            self.last_result = None
            self.last_override = "stop" if override is not None else "conflict"
            return override
        self._readings.append(frame)
        self._active.append(present)
        stacked = np.stack(self._readings)[None]
        mask = np.any(np.stack(self._active), axis=0)[None]
        self._rounds += 1
        circuit = SpikingDecisionCircuit(self.circuit.config, seed=self.circuit.seed + self._rounds)
        result = circuit.run(stacked, self.learner.vector(), mask)
        self.last_result = result
        if result.decision[0] < 0:
            return None
        self.reset()
        chosen = result.commands[int(result.decision[0])]
        confidence = float(result.confidence[0])
        rest = (1.0 - confidence) / (len(commands) - 1)
        probabilities = {command: rest for command in commands}
        probabilities[chosen] = confidence
        return Prediction(chosen, probabilities, now)
