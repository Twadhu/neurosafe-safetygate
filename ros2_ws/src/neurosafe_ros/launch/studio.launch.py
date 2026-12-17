"""Launch a NeuroSafe simulation and its loopback-only Studio companion."""

from pathlib import Path

from launch import LaunchDescription
from launch.actions import (
    DeclareLaunchArgument,
    IncludeLaunchDescription,
    OpaqueFunction,
)
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration, PathJoinSubstitution
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue
from launch_ros.substitutions import FindPackageShare

WORLD_FILES = {
    "basic": "neurosafe_world.sdf",
    "terrain": "neurosafe_terrain_world.sdf",
    "neurosafe_world.sdf": "neurosafe_world.sdf",
    "neurosafe_terrain_world.sdf": "neurosafe_terrain_world.sdf",
}


def _value(context, name):
    return LaunchConfiguration(name).perform(context)


def _launch_setup(context):
    mode = _value(context, "mode")
    if mode not in ("integrated", "eeg"):
        raise ValueError("mode must be 'integrated' or 'eeg'")
    requested_world = _value(context, "world_file")
    if requested_world not in WORLD_FILES:
        supported = ", ".join(sorted(WORLD_FILES))
        raise ValueError(f"unsupported world_file {requested_world!r}; choose: {supported}")
    world_file = WORLD_FILES[requested_world]
    package_share = FindPackageShare("neurosafe_ros")
    included_name = (
        "integrated_simulation.launch.py" if mode == "integrated" else "neurosafe_gazebo.launch.py"
    )
    common_arguments = {
        "world_file": world_file,
        "start_gazebo": _value(context, "start_gazebo"),
        "config_path": _value(context, "config_path"),
        "profile": _value(context, "profile"),
    }
    if mode == "integrated":
        common_arguments.update(
            scenario=_value(context, "scenario"),
            seed=_value(context, "seed"),
            loop=_value(context, "loop"),
        )
    else:
        predictions_csv = _value(context, "predictions_csv").strip()
        if not predictions_csv:
            raise ValueError("mode='eeg' requires a non-empty predictions_csv path")
        predictions_path = Path(predictions_csv).expanduser()
        if (predictions_path.is_absolute() or predictions_path.exists()) and not predictions_path.is_file():
            raise ValueError(f"predictions_csv is not an existing file: {predictions_path}")
        common_arguments.update(
            predictions_csv=predictions_csv,
            held_out_subject=_value(context, "held_out_subject"),
            loop_replay=_value(context, "loop"),
            replay_seed=_value(context, "seed"),
        )
    simulation = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(
            PathJoinSubstitution([package_share, "launch", included_name])
        ),
        launch_arguments=common_arguments.items(),
    )
    companion = Node(
        package="neurosafe_ros",
        executable="studio_bridge",
        parameters=[{
            "port": ParameterValue(LaunchConfiguration("port"), value_type=int),
            "token": LaunchConfiguration("token"),
        }],
        output="screen",
    )
    return [simulation, companion]


def generate_launch_description():
    return LaunchDescription([
        DeclareLaunchArgument("mode", default_value="integrated"),
        DeclareLaunchArgument("world_file", default_value="basic"),
        DeclareLaunchArgument("start_gazebo", default_value="true"),
        DeclareLaunchArgument("profile", default_value="wheelchair"),
        DeclareLaunchArgument("scenario", default_value="agreement"),
        DeclareLaunchArgument("seed", default_value="42"),
        DeclareLaunchArgument("loop", default_value="false"),
        DeclareLaunchArgument("predictions_csv", default_value=""),
        DeclareLaunchArgument("held_out_subject", default_value="1"),
        DeclareLaunchArgument("config_path", default_value="config/default.json"),
        DeclareLaunchArgument("port", default_value="8765"),
        DeclareLaunchArgument(
            "token",
            default_value="",
            description="Command token; empty keeps the companion read-only.",
        ),
        OpaqueFunction(function=_launch_setup),
    ])
