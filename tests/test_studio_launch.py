import ast
import importlib.util
import sys
import xml.etree.ElementTree as ET
from pathlib import Path
from types import ModuleType, SimpleNamespace

import pytest

ROOT = Path(__file__).parents[1]
PACKAGE = ROOT / "ros2_ws" / "src" / "neurosafe_ros"
LAUNCH = PACKAGE / "launch"


def _source(name):
    path = LAUNCH / name
    source = path.read_text(encoding="utf-8")
    compile(source, str(path), "exec")
    return source


def _declared_arguments(source):
    tree = ast.parse(source)
    return {
        node.args[0].value
        for node in ast.walk(tree)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id == "DeclareLaunchArgument"
        and node.args
        and isinstance(node.args[0], ast.Constant)
    }


def test_all_launch_files_compile_and_export_studio_arguments():
    for path in LAUNCH.glob("*.launch.py"):
        compile(path.read_text(encoding="utf-8"), str(path), "exec")
    arguments = _declared_arguments(_source("studio.launch.py"))
    assert {
        "mode", "world_file", "start_gazebo", "profile", "scenario", "seed",
        "loop", "predictions_csv", "held_out_subject", "config_path", "port", "token",
    } <= arguments
    studio = _source("studio.launch.py")
    assert "integrated_simulation.launch.py" in studio
    assert "neurosafe_gazebo.launch.py" in studio
    assert 'executable="studio_bridge"' in studio
    assert '"basic": "neurosafe_world.sdf"' in studio
    assert '"terrain": "neurosafe_terrain_world.sdf"' in studio


def test_existing_launch_arguments_are_preserved_and_gazebo_is_conditional():
    integrated = _source("integrated_simulation.launch.py")
    integrated_arguments = _declared_arguments(integrated)
    assert {
        "config_path", "profile", "controller_kind", "context_checkpoint_path",
        "learning_checkpoint_path", "channel_learning_checkpoint_path", "scenario",
        "seed", "period_seconds", "batch_window_seconds", "loop",
    } <= integrated_arguments

    eeg = _source("neurosafe_gazebo.launch.py")
    eeg_arguments = _declared_arguments(eeg)
    assert {
        "predictions_csv", "held_out_subject", "config_path", "profile",
        "gate_temperature", "gate_confirm_required", "gate_confirm_window",
        "gate_health_monitor", "gate_health_flip_limit", "loop_replay", "guided_replay",
        "replay_seed", "low_gain_start_x", "low_gain_end_x", "low_gain_forward_scale",
        "low_gain_turn_scale", "controller_kind", "context_checkpoint_path", "enable_recovery",
    } <= eeg_arguments
    for source, arguments in ((integrated, integrated_arguments), (eeg, eeg_arguments)):
        assert {"world_file", "start_gazebo"} <= arguments
        assert 'DeclareLaunchArgument("world_file", default_value="neurosafe_world.sdf")' in source
        assert 'DeclareLaunchArgument("start_gazebo", default_value="true")' in source
        assert "condition=IfCondition(start_gazebo)" in source
        assert '"/scan_rear@sensor_msgs/msg/LaserScan[gz.msgs.LaserScan"' in source


def test_basic_world_adds_only_independent_rear_lidar_and_keeps_front_geometry():
    world = ET.parse(PACKAGE / "worlds" / "neurosafe_world.sdf").getroot()
    assert world.find("world").attrib["name"] == "neurosafe_world"
    sensors = {
        sensor.attrib["name"]: sensor
        for sensor in world.findall(".//model[@name='assistive_robot']/link/sensor")
    }
    assert set(sensors) == {"front_lidar", "rear_lidar"}
    assert sensors["front_lidar"].findtext("topic") == "/scan"
    assert sensors["front_lidar"].findtext("pose") == "0.28 0 0.08 0 0 0"
    assert sensors["rear_lidar"].findtext("topic") == "/scan_rear"
    assert sensors["rear_lidar"].findtext("pose").endswith("3.14159")
    assert world.findtext(
        ".//model[@name='assistive_robot']/link[@name='base_link']/"
        "collision[@name='base_collision']/geometry/box/size"
    ) == "0.55 0.42 0.18"


def test_terrain_world_is_supported_and_uses_the_gazebo_control_world_name():
    path = PACKAGE / "worlds" / "neurosafe_terrain_world.sdf"
    assert path.is_file()
    root = ET.parse(path).getroot()
    assert root.find("world").attrib["name"] == "neurosafe_world"
    assert root.find(".//sensor[@name='rear_lidar']/topic").text == "/scan_rear"
    assert root.find(".//model[@name='terrain_bump_0']") is not None


def test_package_metadata_installs_bridge_launch_worlds_config_and_dependencies():
    setup = (PACKAGE / "setup.py").read_text(encoding="utf-8")
    compile(setup, str(PACKAGE / "setup.py"), "exec")
    assert '"studio_bridge = neurosafe_ros.studio_bridge_node:main"' in setup
    assert 'glob("launch/*.launch.py")' in setup
    assert 'glob("worlds/*.sdf")' in setup
    assert 'glob("config/*.json")' in setup
    assert (PACKAGE / "config" / "default.json").is_file()
    assert (PACKAGE / "config" / "default.json").read_bytes() == (
        ROOT / "config" / "default.json"
    ).read_bytes()

    package = ET.parse(PACKAGE / "package.xml").getroot()
    dependencies = {element.text for element in package.findall("exec_depend")}
    assert {
        "rclpy", "launch", "launch_ros", "std_msgs", "sensor_msgs",
        "geometry_msgs", "nav_msgs", "ros_gz_sim", "ros_gz_bridge",
    } <= dependencies


class _LaunchDouble:
    def __init__(self, *args, **kwargs):
        self.args = args
        self.kwargs = kwargs


class _LaunchConfiguration:
    def __init__(self, name):
        self.name = name

    def perform(self, context):
        return context[self.name]


@pytest.fixture
def studio_launch(monkeypatch):
    modules = {
        "launch": SimpleNamespace(LaunchDescription=_LaunchDouble),
        "launch.actions": SimpleNamespace(
            DeclareLaunchArgument=_LaunchDouble,
            IncludeLaunchDescription=_LaunchDouble,
            OpaqueFunction=_LaunchDouble,
        ),
        "launch.launch_description_sources": SimpleNamespace(
            PythonLaunchDescriptionSource=_LaunchDouble
        ),
        "launch.substitutions": SimpleNamespace(
            LaunchConfiguration=_LaunchConfiguration,
            PathJoinSubstitution=_LaunchDouble,
        ),
        "launch_ros": ModuleType("launch_ros"),
        "launch_ros.actions": SimpleNamespace(Node=_LaunchDouble),
        "launch_ros.parameter_descriptions": SimpleNamespace(ParameterValue=_LaunchDouble),
        "launch_ros.substitutions": SimpleNamespace(FindPackageShare=_LaunchDouble),
    }
    for name, module in modules.items():
        monkeypatch.setitem(sys.modules, name, module)
    name = "neurosafe_studio_launch_under_test"
    spec = importlib.util.spec_from_file_location(name, LAUNCH / "studio.launch.py")
    module = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, name, module)
    spec.loader.exec_module(module)
    return module


def _launch_context(**changes):
    context = {
        "mode": "eeg",
        "world_file": "basic",
        "start_gazebo": "true",
        "config_path": "config/default.json",
        "profile": "wheelchair",
        "scenario": "agreement",
        "seed": "42",
        "loop": "false",
        "predictions_csv": "",
        "held_out_subject": "1",
        "port": "8765",
        "token": "",
    }
    context.update(changes)
    return context


def test_eeg_mode_rejects_empty_predictions_before_launch(studio_launch):
    with pytest.raises(ValueError, match="requires a non-empty predictions_csv"):
        studio_launch._launch_setup(_launch_context())


def test_eeg_mode_rejects_missing_absolute_predictions(studio_launch, tmp_path):
    missing = tmp_path / "missing.csv"
    with pytest.raises(ValueError, match="not an existing file"):
        studio_launch._launch_setup(_launch_context(predictions_csv=str(missing)))


def test_eeg_mode_accepts_available_predictions_file(studio_launch, tmp_path):
    predictions = tmp_path / "predictions.csv"
    predictions.write_text("participant,left_probability,right_probability\n", encoding="utf-8")
    actions = studio_launch._launch_setup(
        _launch_context(predictions_csv=str(predictions))
    )
    assert len(actions) == 2
    simulation = actions[0]
    assert dict(simulation.kwargs["launch_arguments"])["predictions_csv"] == str(predictions)
