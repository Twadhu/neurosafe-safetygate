"""Channels, per-channel gate policy, reverse command and the spiking decision circuit."""

from dataclasses import replace

import numpy as np
import pytest

from neurosafe.channels import (
    EEG,
    THROAT,
    VOICE,
    ChannelModel,
    ChannelPolicy,
    PolicyGate,
    eeg_vector,
    simulate_channel,
)
from neurosafe.fusion_study import Trials, cluster_bootstrap, score
from neurosafe.models import Command, Decision, Prediction, RobotContext
from neurosafe.ros_adapter import command_to_velocity, shared_control_velocity
from neurosafe.safety_gate import SafetyGate, SafetyGateConfig
from neurosafe.spiking_brain import (
    COMMANDS,
    BrainConfig,
    ChannelReliability,
    SpikingDecisionCircuit,
    StreamingBrain,
)

K = len(COMMANDS)
IDX = {command: i for i, command in enumerate(COMMANDS)}


def prediction(command, confidence, now=100.0):
    others = [c for c in COMMANDS if c != command]
    probabilities = {c: (1 - confidence) / len(others) for c in others}
    probabilities[command] = confidence
    return Prediction(command, probabilities, now)


def context(**kwargs):
    base = {"obstacle_distance_m": 3.0, "rear_obstacle_distance_m": 3.0, "now": 100.0}
    base.update(kwargs)
    return RobotContext(**base)


# ---- reverse in the gate ---------------------------------------------------------------------

def test_reverse_needs_a_rear_reading_and_clearance():
    gate = SafetyGate()
    unknown = gate.evaluate(prediction(Command.BACK, 0.95), context(rear_obstacle_distance_m=None))
    assert unknown.output_command == Command.STOP and "rear_clearance_unknown" in unknown.reasons
    near = gate.evaluate(prediction(Command.BACK, 0.95), context(rear_obstacle_distance_m=0.3))
    assert near.output_command == Command.STOP and "rear_obstacle_too_close" in near.reasons
    nan = gate.evaluate(prediction(Command.BACK, 0.95),
                        context(rear_obstacle_distance_m=float("nan")))
    assert nan.output_command == Command.STOP and "invalid_rear_distance" in nan.reasons
    clear = gate.evaluate(prediction(Command.BACK, 0.95), context())
    assert clear.decision is Decision.EXECUTE and clear.output_command == Command.BACK
    assert clear.speed_scale <= SafetyGateConfig().reverse_speed_scale


def test_reverse_is_allowed_out_of_a_front_obstacle_but_forward_is_not():
    gate = SafetyGate()
    blocked_front = context(obstacle_distance_m=0.10)
    assert gate.evaluate(prediction(Command.BACK, 0.95), blocked_front).output_command == Command.BACK
    forward = gate.evaluate(prediction(Command.FORWARD, 0.95), blocked_front)
    assert forward.output_command == Command.STOP and "obstacle_too_close" in forward.reasons


def test_reverse_config_is_validated_and_velocity_goes_backwards():
    for bad in ({"minimum_rear_distance_m": float("nan")}, {"reverse_speed_scale": 0.0},
                {"reverse_speed_scale": 1.5}):
        with pytest.raises(ValueError):
            SafetyGate(replace(SafetyGateConfig(), **bad))
    assert command_to_velocity(Command.BACK, 0.4).linear_x < 0
    assert shared_control_velocity(Command.BACK, 0.4, obstacle_distance_m=0.1).linear_x < 0


# ---- per-channel policy ------------------------------------------------------------------------

def test_policy_relaxes_only_the_confidence_thresholds():
    gate = PolicyGate()
    middling = prediction(Command.LEFT, 0.65)
    assert gate.evaluate(middling, context(), (EEG,)).decision is Decision.RESTRICT
    assert gate.evaluate(middling, context(), (EEG, VOICE)).decision is Decision.EXECUTE
    # Every source meets the same physical checks.
    for sources in ((EEG,), (VOICE,), (THROAT,), (EEG, VOICE), (EEG, VOICE, THROAT)):
        near = gate.evaluate(prediction(Command.LEFT, 0.99), context(obstacle_distance_m=0.1),
                             sources)
        stale = gate.evaluate(prediction(Command.LEFT, 0.99, now=90.0), context(), sources)
        emergency = gate.evaluate(prediction(Command.LEFT, 0.99), context(emergency_stop=True),
                                  sources)
        assert near.output_command == stale.output_command == emergency.output_command \
            == Command.STOP


def test_policy_orders_sources_and_rejects_bad_pairs():
    policy = ChannelPolicy()
    assert policy.thresholds(frozenset({EEG}))[0] > policy.thresholds(frozenset({VOICE}))[0]
    assert policy.thresholds(frozenset({VOICE}))[0] > policy.thresholds(frozenset({EEG, VOICE}))[0]
    with pytest.raises(ValueError):
        PolicyGate(policy=ChannelPolicy(eeg_only=(0.5, 0.9)))


# ---- channels ----------------------------------------------------------------------------------

def test_eeg_vector_places_modes_on_the_five_command_axis():
    steering = eeg_vector([0.5, 0.3, 0.2], "steering")
    assert steering[IDX[Command.STOP]] == 0.5 and steering[IDX[Command.LEFT]] == 0.3
    assert steering[IDX[Command.RIGHT]] == 0.2 and steering[IDX[Command.FORWARD]] == 0
    longitudinal = eeg_vector([0.5, 0.3, 0.2], "longitudinal")
    assert longitudinal[IDX[Command.FORWARD]] == 0.3 and longitudinal[IDX[Command.BACK]] == 0.2
    for bad in ([0.5, 0.5], [0.5, float("nan"), 0.1], [-0.1, 0.6, 0.5]):
        with pytest.raises(ValueError):
            eeg_vector(bad, "steering")
    with pytest.raises(ValueError):
        eeg_vector([0.3, 0.3, 0.4], "sideways")


def test_simulated_channel_follows_its_error_model():
    truth = np.array([IDX[Command.LEFT]] * 400 + [IDX[Command.STOP]] * 400)
    rng = np.random.default_rng(0)
    perfect = ChannelModel(accuracy=1.0, speak_probability=1.0, false_activation=0.0)
    readings, present = simulate_channel(truth, perfect, 3, rng)
    assert present[:400].all() and not present[400:].any()
    assert (readings[:400].mean(1).argmax(1) == IDX[Command.LEFT]).mean() > 0.97
    assert np.allclose(readings.sum(2), 1.0)
    noisy = ChannelModel(accuracy=0.5, speak_probability=1.0, false_activation=0.5)
    readings, present = simulate_channel(truth, noisy, 3, np.random.default_rng(1))
    assert 0.4 < present[400:].mean() < 0.6  # false activations on rest trials
    heard_right = (readings[:400].mean(1).argmax(1) == IDX[Command.LEFT]).mean()
    assert 0.35 < heard_right < 0.65
    again, _ = simulate_channel(truth, noisy, 3, np.random.default_rng(1))
    assert np.array_equal(readings, again)
    with pytest.raises(ValueError):
        ChannelModel(accuracy=1.2)


# ---- spiking circuit ---------------------------------------------------------------------------

def vote(command, strength):
    vector = np.full(K, (1 - strength) / (K - 1))
    vector[IDX[command]] = strength
    return vector


def run(channels, n=60, seed=1, gains=None, active=None, config=None):
    block = np.tile(np.array(channels)[None, None], (n, 3, 1, 1))
    circuit = SpikingDecisionCircuit(config or BrainConfig(), seed=seed)
    return circuit.run(block, np.ones(len(channels)) if gains is None else gains, active)


def test_circuit_holds_without_evidence_and_decides_with_it():
    none = run([np.full(K, 1 / K)])
    assert (none.decision == -1).all()
    strong = run([vote(Command.LEFT, 0.8)])
    assert (strong.decision == IDX[Command.LEFT]).all()
    assert np.nanmedian(strong.time_s) < 0.4 and (strong.confidence > 0.5).all()


def test_two_weak_agreeing_channels_decide_where_one_does_not():
    weak = vote(Command.RIGHT, 0.35)
    alone = run([weak])
    together = run([weak, weak])
    assert (together.decision == IDX[Command.RIGHT]).mean() > 0.9
    assert (alone.decision == IDX[Command.RIGHT]).mean() < 0.2


def test_conflicting_channels_mostly_hold_and_never_pick_a_third_command():
    result = run([vote(Command.LEFT, 0.7), vote(Command.RIGHT, 0.7)], n=100)
    assert (result.decision == -1).mean() > 0.6
    third = ~np.isin(result.decision, (-1, IDX[Command.LEFT], IDX[Command.RIGHT]))
    assert not third.any()


def test_absent_channel_sends_nothing_and_runs_are_repeatable():
    loud = vote(Command.FORWARD, 0.9)
    block = np.tile(np.array([loud, loud])[None, None], (30, 3, 1, 1))
    mask = np.zeros((30, 2), bool)
    mask[:, 0] = True
    circuit = SpikingDecisionCircuit(seed=3)
    only_first = circuit.run(block[:, :, :1], np.ones(1))
    masked = circuit.run(block, np.ones(2), mask)
    assert np.array_equal(only_first.decision, masked.decision)
    assert np.array_equal(circuit.run(block, np.ones(2)).decision, circuit.run(block, np.ones(2)).decision)


def test_circuit_rejects_bad_input():
    circuit = SpikingDecisionCircuit()
    good = np.full((2, 3, 1, K), 1 / K)
    for bad in (np.where(True, np.nan, good), -good, good[..., :3], good[0]):
        with pytest.raises(ValueError):
            circuit.run(bad, np.ones(1))
    with pytest.raises(ValueError):
        circuit.run(good, np.array([-1.0]))
    with pytest.raises(ValueError):
        BrainConfig(dt_s=0.0).validate()


# ---- reliability learning ----------------------------------------------------------------------

def test_reliability_learning_moves_trust_towards_the_channel_that_sides_with_the_user():
    learner = ChannelReliability((EEG, VOICE, THROAT), rate=0.1)
    for _ in range(40):  # confirmed decisions: voice agreed with them, EEG did not
        learner.update(1.0, [False, True, False], [True, True, False])
    assert learner.gains[VOICE] == 1.0 and learner.gains[EEG] < 0.5  # one-sided: capped at 1
    assert learner.gains[THROAT] == 1.0  # an absent channel is untouched
    assert all(0.25 <= g <= 1.0 for g in learner.gains.values())
    undone = ChannelReliability((EEG, VOICE), rate=0.1)
    for _ in range(40):  # undone decisions: voice had voted for them, EEG had not
        undone.update(-1.0, [False, True], [True, True])
    assert undone.gains[VOICE] < undone.gains[EEG] == 1.0
    before = dict(learner.gains)
    learner.update(1.0, [True, False, False], [True, False, False])  # one channel: no comparison
    assert learner.gains == before
    with pytest.raises(ValueError):
        learner.update(2.0, [True, True, True], [True, True, True])
    with pytest.raises(ValueError):
        ChannelReliability(("a", "a"))
    two_sided = ChannelReliability((EEG, VOICE), rate=0.1, upper=2.0)
    for _ in range(10):
        two_sided.update(1.0, [True, False], [True, True])
    assert two_sided.gains[EEG] > 1.0


def test_streaming_brain_decides_and_ignores_corrupt_readings():
    brain = StreamingBrain((EEG, VOICE), seed=2)
    left = {c: (0.9 if c == Command.LEFT else 0.025) for c in COMMANDS}
    corrupt = {c: float("nan") for c in COMMANDS}
    result = None
    for step in range(6):
        result = brain.push({EEG: left, VOICE: corrupt}, now=100.0 + 0.4 * step)
        if result is not None:
            break
    assert result is not None and result.command == Command.LEFT and result.valid
    nothing = StreamingBrain((EEG,), seed=2).push({EEG: corrupt}, now=1.0)
    assert nothing is None


def test_streaming_brain_never_breaks_a_strong_motion_conflict_by_random_spiking():
    left = {c: (0.7 if c == Command.LEFT else 0.075) for c in COMMANDS}
    right = {c: (0.7 if c == Command.RIGHT else 0.075) for c in COMMANDS}
    for seed in range(4):
        brain = StreamingBrain((EEG, VOICE), seed=seed)
        for trial in range(12):
            assert brain.push({EEG: left, VOICE: right}, now=trial * 0.4) is None
            assert brain._readings == []


def test_streaming_brain_gives_a_confident_stop_priority_over_motion():
    left = {c: (0.9 if c == Command.LEFT else 0.025) for c in COMMANDS}
    stop = {c: (0.9 if c == Command.STOP else 0.025) for c in COMMANDS}
    brain = StreamingBrain((EEG, VOICE), seed=3)
    result = brain.push({EEG: left, VOICE: stop}, now=1.0)
    assert result is not None
    assert result.command == Command.STOP
    assert result.valid
    assert brain._readings == []


# ---- study helpers -----------------------------------------------------------------------------

def test_score_and_cluster_bootstrap_are_consistent():
    truth = np.array([IDX[Command.LEFT]] * 6 + [IDX[Command.STOP]] * 4)
    perfect = truth.copy()
    perfect[truth == IDX[Command.STOP]] = -1
    none = np.full(10, -1)
    metrics = score(truth, perfect)
    assert metrics["correct"] == 1.0 and metrics["rest_false_motion"] == 0.0
    trials = Trials(np.zeros((10, 3, 3, K)), np.ones((10, 3), bool), truth,
                    np.repeat(np.arange(5), 2), np.array(["test"] * 10))
    mean, low, high = cluster_bootstrap(trials, perfect, none, "correct", rounds=200)
    assert mean == 1.0 and low <= mean <= high


def synthetic_npz(path, mode_offset):
    rng = np.random.default_rng(mode_offset)
    labels = np.tile([0, 1, 2], 20)
    probabilities = rng.dirichlet(np.ones(3), size=(60, 3)) * 0.5
    for row, label in enumerate(labels):
        probabilities[row, :, label] += 0.5
    people = np.repeat(np.arange(6), 10)
    split = np.where(people < 3, "val", "test")
    np.savez(path, P=probabilities, y=labels, g=people + mode_offset, split=split)


def test_study_pipeline_runs_on_small_synthetic_data(tmp_path):
    from neurosafe import fusion_study as study

    steering, longitudinal = tmp_path / "s.npz", tmp_path / "l.npz"
    synthetic_npz(steering, 0)
    synthetic_npz(longitudinal, 100)
    trials = study.build_trials(steering, longitudinal)
    assert trials.readings.shape == (120, 3, 3, K) and set(trials.split) == {"val", "test"}
    again = study.build_trials(steering, longitudinal)
    assert np.array_equal(trials.readings, again.readings)  # seeded and repeatable
    validation = trials.subset(trials.split == "val")
    for decide, grid in (
        (lambda t, v: study.decide_rule(t, (EEG, VOICE), v), [0.4, 0.8]),
        (lambda t, v: study.decide_pool(t, (EEG, VOICE), v), [0.4, 0.8]),
        (lambda t, v: study.decide_spiking(t, (EEG, VOICE), v)[0], [20.0, 29.0]),
    ):
        assert study.choose_strictness(decide, validation, grid) in grid
    curve = study.operating_curve(lambda t, v: study.decide_pool(t, (EEG,), v), validation,
                                  [0.4, 0.6, 0.8, 0.95])
    assert [r["rest_false_motion"] for r in curve] == sorted(r["rest_false_motion"] for r in curve)
    level = study.correct_at_false_motion(curve, 0.5)
    assert level is None or 0.0 <= level <= 1.0
    assert study.correct_at_false_motion([{"rest_false_motion": 0.5, "correct": 0.5}], 0.1) is None
