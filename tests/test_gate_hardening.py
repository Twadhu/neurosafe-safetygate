"""Randomised property tests and fault injection for the SafetyGate and its opt-in guards.

The generator is seeded, so every failure is reproducible. The properties are the ones the gate
promises: a stop is always allowed, a motion needs fresh valid input and clearance, and nothing
extra (calibration, confirmation, health) can ever make the output more permissive.
"""

from dataclasses import replace
from math import inf, isfinite, isnan, nan
from random import Random

import pytest

from neurosafe.calibration import (
    TemperatureCalibrator,
    expected_calibration_error,
    fit_temperature,
    negative_log_likelihood,
)
from neurosafe.guard import GuardedGate, PersistenceRule
from neurosafe.health import HealthConfig, HealthMonitor
from neurosafe.models import Command, Decision, Prediction, Recovery, RobotContext
from neurosafe.safety_gate import SafetyGate, SafetyGateConfig

COMMANDS = list(Command)
SPECIAL = [nan, inf, -inf, -0.5, 0.0, 1.0, 1.5, 1e9, -1e9]


def pick_number(rng: Random, low: float, high: float) -> float:
    return rng.choice(SPECIAL) if rng.random() < 0.15 else rng.uniform(low, high)


def random_probabilities(rng: Random) -> dict[Command, float]:
    kind = rng.random()
    if kind < 0.05:
        return {}
    keys = rng.sample(COMMANDS, rng.randint(1, 4))
    if kind < 0.20:  # arbitrary, probably invalid
        return {key: pick_number(rng, -0.2, 1.2) for key in keys}
    weights = [rng.random() ** rng.choice([1, 3]) + 1e-9 for _ in keys]
    total = sum(weights)
    return {key: weight / total for key, weight in zip(keys, weights, strict=True)}


def random_case(rng: Random, now: float) -> tuple[Prediction, RobotContext]:
    probabilities = random_probabilities(rng)
    command = rng.choice(list(probabilities) or COMMANDS)
    if probabilities and rng.random() < 0.8:
        command = max(probabilities, key=lambda key: (probabilities[key] == probabilities[key],
                                                      probabilities[key]))
    created = now - rng.choice([0.0, 0.05, 0.3, 0.49, 0.6, 5.0]) if rng.random() < 0.85 \
        else pick_number(rng, now - 10, now + 10)
    distance = None if rng.random() < 0.1 else pick_number(rng, 0.0, 3.0)
    recovery = None
    if rng.random() < 0.2:
        recovery = Recovery(pick_number(rng, 0, 0.5), pick_number(rng, 0, 0.5),
                            pick_number(rng, 0, 0.3), pick_number(rng, 0, 0.4))
    context = RobotContext(
        obstacle_distance_m=distance,
        emergency_stop=rng.random() < 0.1,
        communication_ok=rng.random() > 0.1,
        now=now if rng.random() > 0.03 else pick_number(rng, now - 5, now + 5),
        blocked_commands=tuple(rng.sample(COMMANDS, rng.randint(0, 2))),
        recovery=recovery,
    )
    return Prediction(command, probabilities, created), context


def random_config(rng: Random) -> SafetyGateConfig:
    execute = rng.uniform(0.5, 0.99)
    return SafetyGateConfig(
        execute_threshold=execute,
        restrict_threshold=rng.uniform(0.3, execute),
        maximum_entropy=rng.uniform(0.2, 1.0),
        command_timeout_ms=rng.choice([100, 500, 1000]),
        minimum_obstacle_distance_m=rng.uniform(0.1, 0.8),
        restricted_speed_scale=rng.uniform(0.0, 1.0),
        normal_speed_mps=rng.uniform(0.1, 1.0),
        recovery_enabled=rng.random() < 0.3,
    )


def test_gate_invariants_hold_on_random_input():
    rng = Random(20261215)
    now = 1_000_000.0
    for _ in range(20000):
        config = random_config(rng)
        gate = SafetyGate(config)
        prediction, context = random_case(rng, now)
        result = gate.evaluate(prediction, context)

        assert result.output_command in (Command.STOP, prediction.command)
        assert 0.0 <= result.speed_scale <= 1.0
        if result.decision == Decision.SAFE_STOP:
            assert result.output_command == Command.STOP and result.speed_scale == 0.0
        if result.output_command == Command.STOP:
            continue
        # From here on the gate let a motion through: everything it needs must hold.
        assert prediction.valid
        assert not context.emergency_stop and context.communication_ok
        assert isfinite(context.now) and isfinite(prediction.created_at)
        age = context.now - prediction.created_at
        assert -0.05 <= age and age * 1000 <= config.command_timeout_ms
        assert prediction.command not in context.blocked_commands
        distance = context.obstacle_distance_m
        if distance is not None:
            assert not isnan(distance)
            if distance < config.minimum_obstacle_distance_m:
                assert result.decision == Decision.RESTRICT
                assert "recovery_manoeuvre" in result.reasons and config.recovery_enabled
                assert result.speed_scale <= config.restricted_speed_scale
        assert result.confidence >= config.restrict_threshold - 1e-12
        if result.decision == Decision.EXECUTE:
            assert result.confidence >= config.execute_threshold - 1e-12
            assert result.speed_scale == 1.0


@pytest.mark.parametrize(
    "created, now, reason",
    [(nan, 100.0, "invalid_timestamp"), (100.0, nan, "invalid_timestamp"),
     (inf, 100.0, "invalid_timestamp"), (1e6, 100.0, "timestamp_in_future"),
     (101.0, 100.0, "timestamp_in_future")],
)
def test_bad_timestamps_are_a_hard_stop(created, now, reason):
    probabilities = {Command.LEFT: 0.97, Command.RIGHT: 0.01, Command.FORWARD: 0.01,
                     Command.STOP: 0.01}
    result = SafetyGate().evaluate(Prediction(Command.LEFT, probabilities, created),
                                   RobotContext(now=now, obstacle_distance_m=2.0))
    assert result.output_command == Command.STOP
    assert reason in result.reasons


@pytest.mark.parametrize(
    "field",
    ["minimum_obstacle_distance_m", "command_timeout_ms", "normal_speed_mps",
     "execute_threshold", "restrict_threshold", "maximum_entropy", "restricted_speed_scale"],
)
@pytest.mark.parametrize("value", [nan, inf, -inf])
def test_config_rejects_non_finite_numbers(field, value):
    with pytest.raises(ValueError):
        SafetyGate(replace(SafetyGateConfig(), **{field: value}))


def test_config_rejects_non_positive_speed_and_timeout():
    for changes in ({"normal_speed_mps": 0.0}, {"normal_speed_mps": -1.0},
                    {"command_timeout_ms": 0}, {"minimum_obstacle_distance_m": -0.1}):
        with pytest.raises(ValueError):
            SafetyGate(replace(SafetyGateConfig(), **changes))


def make_prediction(command=Command.LEFT, top=0.93, created=100.0, rest=None):
    others = [c for c in COMMANDS if c != command]
    rest_share = (1 - top) / len(others)
    probabilities = {c: rest_share for c in others}
    probabilities[command] = top
    if rest is not None:
        probabilities = rest
    return Prediction(command, probabilities, created)


def ctx(now=100.0, distance=2.0):
    return RobotContext(now=now, obstacle_distance_m=distance)


def test_guard_without_extras_matches_the_plain_gate():
    rng = Random(7)
    for _ in range(3000):
        config = random_config(rng)
        prediction, context = random_case(rng, 1_000_000.0)
        assert repr(GuardedGate(config).evaluate(prediction, context)) == \
            repr(SafetyGate(config).evaluate(prediction, context))  # repr: NaN != NaN


def test_guard_never_more_permissive_than_the_plain_gate():
    rng = Random(11)
    for _ in range(4000):
        config = random_config(rng)
        plain = SafetyGate(config)
        calibrator = TemperatureCalibrator(rng.uniform(0.5, 3.0))
        guarded = GuardedGate(
            config,
            calibrator=calibrator,
            persistence=PersistenceRule(rng.randint(1, 3), 3),
            monitor=HealthMonitor(),
        )
        now = 1_000_000.0
        for step in range(6):
            prediction, context = random_case(rng, now + step * 0.4)
            result = guarded.evaluate(prediction, context)
            if result.output_command == Command.STOP:
                continue
            original = plain.evaluate(prediction, context)
            assert result.output_command == original.output_command
            assert result.speed_scale <= original.speed_scale
            seen = replace(prediction, probabilities=calibrator.apply(prediction.probabilities))
            reference = plain.evaluate(seen, context)
            assert reference.output_command == result.output_command == prediction.command
            assert result.speed_scale <= reference.speed_scale <= 1.0


def test_guard_hard_stops_cannot_be_overridden():
    guarded = GuardedGate(calibrator=TemperatureCalibrator(0.25), monitor=HealthMonitor(),
                          persistence=PersistenceRule(1, 1))
    for context in (RobotContext(now=100.0, obstacle_distance_m=0.01),
                    RobotContext(now=100.0, obstacle_distance_m=2.0, emergency_stop=True),
                    RobotContext(now=100.0, obstacle_distance_m=nan),
                    RobotContext(now=100.0, obstacle_distance_m=2.0, communication_ok=False)):
        assert guarded.evaluate(make_prediction(top=0.99), context).output_command == Command.STOP
        guarded.reset()


def test_calibrator_keeps_the_winner_and_the_sum():
    rng = Random(3)
    for _ in range(500):
        probabilities = random_probabilities(rng)
        if len(probabilities) < 2 or not Prediction(Command.STOP, probabilities).valid:
            continue
        calibrated = TemperatureCalibrator(rng.uniform(0.25, 5.0)).apply(probabilities)
        assert sum(calibrated.values()) == pytest.approx(1.0)
        assert max(calibrated, key=calibrated.get) == max(probabilities, key=probabilities.get) \
            or len({round(v, 9) for v in probabilities.values()}) < len(probabilities)
    broken = {Command.LEFT: nan, Command.RIGHT: 0.5}
    assert TemperatureCalibrator(2.0).apply(broken).keys() == broken.keys()


def test_temperature_fit_recovers_over_and_under_confidence():
    rng = Random(5)
    # Overconfident decoder: says 0.95 but is right only 70% of the time.
    rows, labels = [], []
    for _ in range(3000):
        truth = rng.randrange(3)
        guess = truth if rng.random() < 0.70 else (truth + 1) % 3
        row = [0.025] * 3
        row[guess] = 0.95
        rows.append(row)
        labels.append(truth)
    temperature = fit_temperature(rows, labels)
    assert temperature > 1.5
    assert expected_calibration_error(rows, labels, temperature) < \
        expected_calibration_error(rows, labels, 1.0)
    assert negative_log_likelihood(rows, labels, temperature) < \
        negative_log_likelihood(rows, labels, 1.0)
    with pytest.raises(ValueError):
        fit_temperature([], [])
    with pytest.raises(ValueError):
        TemperatureCalibrator(nan)


def test_persistence_needs_repeated_agreement_and_resets_on_stop():
    guarded = GuardedGate(persistence=PersistenceRule(3, 3))
    outputs = [guarded.evaluate(make_prediction(created=100 + 0.4 * i), ctx(100 + 0.4 * i))
               for i in range(3)]
    assert [r.output_command for r in outputs] == [Command.STOP, Command.STOP, Command.LEFT]
    assert "awaiting_confirmation" in outputs[0].reasons
    # A different command breaks the run.
    flip = guarded.evaluate(make_prediction(Command.RIGHT, created=101.6), ctx(101.6))
    assert flip.output_command == Command.STOP
    rest = guarded.evaluate(make_prediction(Command.STOP, created=102.0), ctx(102.0))
    assert rest.output_command == Command.STOP
    again = guarded.evaluate(make_prediction(created=102.4), ctx(102.4))
    assert again.output_command == Command.STOP


def feed(monitor, sequence):
    faults = []
    for created, prediction in sequence:
        faults.append(monitor.observe(prediction, created + 0.05))
    return faults


def varied(i, command=Command.LEFT):
    top = 0.6 + 0.01 * (i % 7)
    return make_prediction(command, top=top, created=100 + 0.4 * i)


def test_health_stays_quiet_on_a_normal_stream():
    monitor = HealthMonitor()
    faults = feed(monitor, [(100 + 0.4 * i, varied(i)) for i in range(60)])
    assert all(f == () for f in faults)


def test_health_detects_a_frozen_decoder_and_latches_until_clean():
    monitor = HealthMonitor(HealthConfig(frozen_repeats=4, clean_windows_to_recover=3))
    frozen = [(100 + 0.4 * i, make_prediction(created=100 + 0.4 * i)) for i in range(6)]
    faults = feed(monitor, frozen)
    assert "frozen_decoder" in faults[-1]
    recovery = feed(monitor, [(102.4 + 0.4 * i, replace(varied(i + 3), created_at=102.4 + 0.4 * i))
                              for i in range(5)])
    assert recovery[0] == ("health_latched",)
    assert recovery[-1] == ()


def test_health_detects_clock_faults_gaps_flapping_and_drift():
    monitor = HealthMonitor()
    monitor.observe(varied(0), 100.05)
    assert "time_went_backwards" in monitor.observe(replace(varied(1), created_at=99.0), 100.45)

    monitor = HealthMonitor(HealthConfig(max_gap_s=2.0))
    monitor.observe(varied(0), 100.05)
    assert "prediction_gap" in monitor.observe(replace(varied(1), created_at=104.0), 104.05)

    monitor = HealthMonitor()
    assert "timestamp_in_future" in monitor.observe(replace(varied(0), created_at=200.0), 100.0)
    assert "latency_over_budget" in HealthMonitor().observe(varied(0), 105.0)

    monitor = HealthMonitor(HealthConfig(max_flips_in_window=3, flip_window_s=10.0))
    flapped = []
    for i in range(8):
        command = Command.LEFT if i % 2 == 0 else Command.RIGHT
        flapped.append(monitor.observe(varied(i, command), 100 + 0.4 * i + 0.05))
    assert any("command_flapping" in faults for faults in flapped)

    monitor = HealthMonitor(HealthConfig(drift_window=10))
    sure = {Command.LEFT: 1.0, Command.RIGHT: 0.0, Command.FORWARD: 0.0, Command.STOP: 0.0}
    results = [monitor.observe(Prediction(Command.LEFT, dict(sure), 100 + 0.4 * i),
                               100 + 0.4 * i + 0.05) for i in range(12)]
    assert any("decoder_drift" in faults for faults in results)


def test_guard_stops_the_chair_when_the_stream_is_unhealthy():
    guarded = GuardedGate(monitor=HealthMonitor(HealthConfig(frozen_repeats=3)))
    outputs = []
    for i in range(5):
        created = 100 + 0.4 * i
        outputs.append(guarded.evaluate(make_prediction(created=created), ctx(created + 0.05)))
    assert outputs[0].output_command == Command.LEFT
    assert outputs[-1].output_command == Command.STOP
    assert any(reason.startswith("health:") for reason in outputs[-1].reasons)


def test_health_flip_limit_option_controls_the_flapping_check():
    # A command that changes at every step: the default limit stops it, a large limit does not.
    from neurosafe.guard import GuardedGate

    def run(limit):
        gate = GuardedGate.from_options(health=True, health_flip_limit=limit)
        stopped = 0
        for i in range(30):
            command = Command.LEFT if i % 2 else Command.RIGHT
            probs = dict.fromkeys((Command.LEFT, Command.RIGHT, Command.FORWARD, Command.STOP), 0.4 / 3)
            probs[command] = 0.6
            now = 100 + 0.4 * i
            prediction = Prediction(command, probs, now)
            result = gate.evaluate(prediction, RobotContext(obstacle_distance_m=3.0, now=now))
            stopped += result.decision is Decision.SAFE_STOP
        return stopped

    assert run(4) > 15
    assert run(99) < run(4)


@pytest.mark.parametrize("top, expected", [(0.55, Decision.SAFE_STOP), (0.70, Decision.RESTRICT)])
def test_sharpening_cannot_upgrade_the_original_decision(top, expected):
    guarded = GuardedGate.from_options(temperature=0.5)
    assert guarded.evaluate(make_prediction(top=top), ctx()).decision == expected


@pytest.mark.parametrize("required, window", [(2, 1), (1, 0), (0, 1)])
def test_invalid_confirmation_options_are_rejected(required, window):
    with pytest.raises(ValueError):
        GuardedGate.from_options(confirm_required=required, confirm_window=window)
