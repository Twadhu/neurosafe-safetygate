from dataclasses import replace

import pytest

from neurosafe.embodied.controller import MotorController
from neurosafe.embodied.shift import (
    BRAKING_GAIN_FLOOR,
    INERTIA_PROFILES,
    SIGHT_M,
    ShiftMission,
    inertia_study,
    make_scenario,
)
from neurosafe.embodied.world import DT, Dynamics, Twist

HEAVY = INERTIA_PROFILES["heavy"]
AWARE = {"braking_gain_floor": BRAKING_GAIN_FLOOR, "sight_m": SIGHT_M}


def run(family, seed, arm, truth, believed, **options):
    scenario = replace(make_scenario(family, seed), dynamics=truth)
    return ShiftMission(family, seed, arm, scenario=scenario, dynamics=believed, **options).run()


def test_dynamics_validation_and_slew():
    with pytest.raises(ValueError):
        Dynamics(accel=0.0)
    with pytest.raises(ValueError):
        Dynamics(brake=float("nan"))
    assert Dynamics().ideal and not HEAVY.ideal
    ideal = Dynamics().slew(Twist(0.1, 0.2), Twist(0.4, -0.3))
    assert ideal == Twist(0.4, -0.3)
    speeding = HEAVY.slew(Twist(), Twist(0.44, 0.0))
    assert speeding.forward == pytest.approx(HEAVY.accel * DT)
    braking = HEAVY.slew(Twist(0.44, 0.0), Twist())
    assert braking.forward == pytest.approx(0.44 - HEAVY.brake * DT)
    assert HEAVY.stopping_distance(0.44) == pytest.approx(0.44**2 / (2 * HEAVY.brake))
    assert Dynamics().stopping_distance(1.0) == 0.0


def test_controller_options_are_validated():
    with pytest.raises(TypeError):
        MotorController("fixed", dynamics=0.3)
    with pytest.raises(ValueError):
        MotorController("fixed", braking_gain_floor=0.0)
    with pytest.raises(ValueError):
        MotorController("fixed", sight_m=-1.0)
    capped = MotorController("fixed", dynamics=HEAVY, sight_m=SIGHT_M)
    assert capped.speed_cap() == pytest.approx((2 * HEAVY.brake * SIGHT_M) ** 0.5)
    assert MotorController("fixed", sight_m=SIGHT_M).speed_cap() is None  # no dynamics known


def test_ideal_body_is_unchanged_by_the_inertia_machinery():
    plain = ShiftMission("recurring", 1001, "contextual").run()
    ideal = run("recurring", 1001, "contextual", Dynamics(), Dynamics())
    assert plain["reached_goal"] and ideal["reached_goal"] and not ideal["collisions"]
    assert ideal["time_s"] == pytest.approx(plain["time_s"], abs=0.5)


def test_unaware_contextual_controller_mistakes_inertia_for_lost_traction():
    naive = run("recurring", 1001, "contextual", HEAVY, None)
    aware = run("recurring", 1001, "contextual", HEAVY, HEAVY)
    assert naive["halted_safely"] and not naive["reached_goal"]
    assert aware["reached_goal"] and not aware["halted_safely"]


@pytest.mark.parametrize("seed", (1000, 1001, 1005))
def test_unaware_baseline_hits_a_late_hazard_but_the_aware_controller_does_not(seed):
    naive = run("popup", seed, "adaptive-spiking", HEAVY, None)
    aware = run("popup", seed, "adaptive-spiking", HEAVY, HEAVY, **AWARE)
    assert naive["collisions"] > 0
    assert aware["collisions"] == 0
    assert aware["peak_speed_mps"] <= (2 * HEAVY.brake * SIGHT_M) ** 0.5 + 0.02


def test_popup_hazard_is_hidden_until_close_and_recorded():
    mission = ShiftMission("popup", 1000, "fixed")
    assert mission.scenario.popup_range is not None
    mission.step()
    assert not mission._popped and mission.reveal is None
    row = mission.run()
    assert row["reveal_clearance_m"] is not None and row["reveal_speed_mps"] is not None


def test_inertia_study_structure_and_input_validation():
    report = inertia_study((1000,), {"heavy": HEAVY}, ("popup",), ("adaptive-spiking",))
    aggregate = report["aggregate"]["heavy"]
    assert set(aggregate) == {"naive", "aware", "mismatched"}
    assert aggregate["aware"]["adaptive-spiking"]["collided_missions"] == 0
    assert aggregate["naive"]["adaptive-spiking"]["missions"] == 1
    with pytest.raises(ValueError):
        inertia_study((1, 1))
