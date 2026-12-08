import json
from dataclasses import replace

import pytest

from neurosafe.embodied.checkpoint import (
    MAX_FILE_BYTES,
    ContextMemoryError,
    build_motor_controller,
    load_context_memory,
    load_or_new,
    save_context_memory,
)
from neurosafe.embodied.context import ContextLibrary, ContextRecord, PredictiveMotorController
from neurosafe.embodied.controller import MotorController
from neurosafe.embodied.shift import ShiftMission, make_scenario
from neurosafe.safety_gate import SafetyGateConfig


def library():
    lib = ContextLibrary()
    lib.contexts = [ContextRecord("ctx0", 1.0, 1.0, 50, 3), ContextRecord("ctx1", 0.62, 0.7, 40, 2)]
    return lib


def rewrite(path, change):
    document = json.loads(path.read_text())
    change(document)
    path.write_text(json.dumps(document))


def test_round_trip_keeps_trusted_contexts(tmp_path):
    path = tmp_path / "memory.json"
    save_context_memory(library(), path)
    loaded = load_context_memory(path)
    assert [(c.name, c.forward, c.turn, c.visits) for c in loaded.contexts] == [
        ("ctx0", 1.0, 1.0, 3), ("ctx1", 0.62, 0.7, 2)]
    assert not list(tmp_path.glob("*.tmp"))


def test_contexts_with_little_evidence_are_not_saved(tmp_path):
    lib = library()
    lib.contexts.append(ContextRecord("ctx2", 0.9, 0.9, 1, 1))
    document = save_context_memory(lib, tmp_path / "m.json")
    assert [row["name"] for row in document["contexts"]] == ["ctx0", "ctx1"]


@pytest.mark.parametrize("change", [
    lambda d: d.update(version=2),
    lambda d: d.update(schema="other"),
    lambda d: d.update(extra=1),
    lambda d: d["contexts"][1].update(forward=0.5),  # tampered gain, checksum no longer matches
    lambda d: d["contexts"][1].update(extra=1),
    lambda d: d["contexts"][1].update(forward=9.0),
    lambda d: d["contexts"][1].update(forward=True),
    lambda d: d["contexts"][1].update(forward="0.6"),
    lambda d: d["contexts"][1].update(name="../evil"),
    lambda d: d["contexts"][1].update(visits=0),
    lambda d: d["contexts"][1].update(visits=True),
    lambda d: d.update(contexts=[]),
    lambda d: d.update(sha256="0" * 64),
])
def test_bad_or_tampered_files_are_rejected(tmp_path, change):
    path = tmp_path / "m.json"
    save_context_memory(library(), path)
    rewrite(path, change)
    with pytest.raises(ContextMemoryError):
        load_context_memory(path)


def test_non_json_oversized_and_missing_files(tmp_path):
    path = tmp_path / "m.json"
    path.write_text("not json")
    with pytest.raises(ContextMemoryError):
        load_context_memory(path)
    path.write_text("[" + " " * MAX_FILE_BYTES + "]")
    with pytest.raises(ContextMemoryError):
        load_context_memory(path)
    path.write_bytes(b"\xff\xfe\x00")
    with pytest.raises(ContextMemoryError):
        load_context_memory(path)
    with pytest.raises(ContextMemoryError):
        load_context_memory(tmp_path / "absent.json")


def test_a_stalled_context_cannot_be_loaded_as_a_skill(tmp_path):
    lib = library()
    lib.contexts[1] = ContextRecord("ctx1", 0.1, 0.7, 40, 2)  # below the stall gain
    path = tmp_path / "m.json"
    save_context_memory(lib, path)
    with pytest.raises(ContextMemoryError):
        load_context_memory(path)


def test_load_or_new_falls_back_to_a_cold_library_and_says_why(tmp_path):
    assert load_or_new(None)[1].startswith("cold")
    assert "not found" in load_or_new(tmp_path / "none.json")[1]
    bad = tmp_path / "bad.json"
    bad.write_text("{}")
    cold, status = load_or_new(bad)
    assert "rejected" in status and [c.name for c in cold.contexts] == ["ctx0"]
    good = tmp_path / "good.json"
    save_context_memory(library(), good)
    warm, status = load_or_new(good)
    assert status.startswith("warm") and len(warm.contexts) == 2


def test_factory_builds_the_requested_controller(tmp_path):
    plain, status = build_motor_controller("adaptive")
    assert type(plain) is MotorController and "no context memory" in status
    path = tmp_path / "m.json"
    save_context_memory(library(), path)
    smart, status = build_motor_controller("contextual", SafetyGateConfig(), checkpoint=path,
                                           recovery=True)
    assert isinstance(smart, PredictiveMotorController) and status.startswith("warm")
    assert smart.recovery and len(smart.library.contexts) == 2
    with pytest.raises(ValueError):
        build_motor_controller("magic")


def test_a_mission_can_hand_its_memory_to_the_next_one(tmp_path):
    scenario = make_scenario("mud-ice", 1001)
    first = ShiftMission("mud-ice", 1001, "contextual", scenario=scenario)
    first.run()
    path = tmp_path / "m.json"
    save_context_memory(first.controller.library, path, min_ticks=1)
    library_ = load_context_memory(path)
    second = ShiftMission("mud-ice", 1002, "contextual", library=library_,
                          scenario=replace(make_scenario("mud-ice", 1002)))
    row = second.run()
    assert row["reached_goal"] and not row["collisions"]
