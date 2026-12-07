import pytest

from neurosafe.embodied.shift import (
    ARMS,
    FAMILIES,
    ShiftMission,
    _bootstrap_ci,
    make_scenario,
    memory_transfer_study,
    paired_against,
    shift_benchmark,
    stall_trial,
)


def test_scenarios_are_deterministic_and_seed_dependent():
    assert make_scenario("mud-ice", 5) == make_scenario("mud-ice", 5)
    assert make_scenario("mud-ice", 5) != make_scenario("mud-ice", 6)
    assert make_scenario("blocked-mud", 5).barrier is not None
    assert make_scenario("noisy", 5).pose_noise > make_scenario("mud-ice", 5).pose_noise
    with pytest.raises(ValueError):
        make_scenario("unknown", 1)
    with pytest.raises(ValueError):
        ShiftMission("mud-ice", 1, "unknown-arm")


@pytest.mark.parametrize("arm", ARMS)
def test_every_arm_completes_a_hidden_surface_mission_safely(arm):
    row = ShiftMission("recurring", 1001, arm).run()
    assert row["reached_goal"] and row["collisions"] == 0 and not row["halted_safely"]
    assert row["prediction_rmse_m"] is not None


def test_marker_is_hidden_except_for_oracle_arm():
    hidden = ShiftMission("mud-ice", 3, "adaptive-spiking").world
    zones = {hidden.observe((), False).floor_zone for _ in range(2)}
    assert zones == {"base"}
    hidden.pose = hidden.pose.__class__(1.0, 0.0, 0.0)
    assert hidden.observe((), False, oracle=True).floor_zone == "mud"


def test_benchmark_structure_and_no_false_halts():
    report = shift_benchmark((1000, 1001), ("mud-ice", "drift"))
    assert set(report["aggregate"]) == set(ARMS)
    assert all(row["halted_safely"] == 0 for row in report["aggregate"].values())
    assert {p["arm"] for p in report["paired"]} == set(ARMS) - {"adaptive-spiking"}
    assert report["paired"][0]["pairs"] == 4
    with pytest.raises(ValueError):
        shift_benchmark((1, 1))
    assert set(FAMILIES) >= set(report["by_family"])


def test_paired_statistics_use_only_jointly_completed_missions():
    def row(arm, seed, time, done=True):
        return {"family": "f", "arm": arm, "seed": seed, "time_s": time, "reached_goal": done,
                "prediction_rmse_m": 0.01 if arm == "x" else 0.02}

    rows = [row("adaptive-spiking", 1, 10.0), row("x", 1, 9.0),
            row("adaptive-spiking", 2, 10.0), row("x", 2, 11.0),
            row("adaptive-spiking", 3, 10.0), row("x", 3, 5.0, done=False)]
    result = paired_against(rows, "x")
    assert result["pairs"] == 3 and result["jointly_completed"] == 2
    assert result["mean_time_delta_s"] == 0.0
    assert (result["faster"], result["slower"], result["unchanged"]) == (1, 1, 0)
    assert result["mean_prediction_rmse_ratio"] == 0.5
    low, high = _bootstrap_ci([1.0, 1.0, 1.0])
    assert low == high == 1.0


def test_memory_transfer_requires_disjoint_seeds_and_reports_both_arms():
    with pytest.raises(ValueError):
        memory_transfer_study((1, 2), (2, 3))
    study = memory_transfer_study((1000,), (3000,), ("recurring",))
    assert set(study["aggregate"]) == {"cold", "warm"}
    assert study["checkpoint"]["contexts"]


def test_stall_trial_halts_instead_of_grinding():
    result = stall_trial((1000, 1001))
    base, ctx = result["aggregate"]["adaptive-spiking"], result["aggregate"]["contextual"]
    assert ctx["halted_safely"] == 2 and base["halted_safely"] == 0
    assert ctx["mean_commanded_distance_m"] < base["mean_commanded_distance_m"] / 4
    assert ctx["collisions"] == 0
    with pytest.raises(ValueError):
        stall_trial((1, 1))
