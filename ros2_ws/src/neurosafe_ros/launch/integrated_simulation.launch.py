"""Gazebo mission driven by three simulated intent channels and two safety stages.

No microphone, EEG headset, EMG sensor, or physical actuator is started by this launch file.
"""

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription, TimerAction
from launch.conditions import IfCondition
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration, PathJoinSubstitution
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue
from launch_ros.substitutions import FindPackageShare


def generate_launch_description():
    package_share = FindPackageShare("neurosafe_ros")
    world = PathJoinSubstitution(
        [package_share, "worlds", LaunchConfiguration("world_file")]
    )
    start_gazebo = LaunchConfiguration("start_gazebo")
    config_path = LaunchConfiguration("config_path")
    profile = LaunchConfiguration("profile")
    controller_kind = LaunchConfiguration("controller_kind")
    context_checkpoint_path = LaunchConfiguration("context_checkpoint_path")
    learning_checkpoint_path = LaunchConfiguration("learning_checkpoint_path")
    channel_learning_checkpoint_path = LaunchConfiguration("channel_learning_checkpoint_path")
    scenario = LaunchConfiguration("scenario")
    seed = LaunchConfiguration("seed")
    period_seconds = LaunchConfiguration("period_seconds")
    batch_window_seconds = LaunchConfiguration("batch_window_seconds")
    loop = LaunchConfiguration("loop")

    gazebo = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(
            PathJoinSubstitution([FindPackageShare("ros_gz_sim"), "launch", "gz_sim.launch.py"])
        ),
        launch_arguments={"gz_args": ["-r -v 3 \"", world, "\""]}.items(),
        condition=IfCondition(start_gazebo),
    )
    bridge = Node(
        package="ros_gz_bridge",
        executable="parameter_bridge",
        arguments=[
            "/cmd_vel@geometry_msgs/msg/Twist]gz.msgs.Twist",
            "/scan@sensor_msgs/msg/LaserScan[gz.msgs.LaserScan",
            "/scan_rear@sensor_msgs/msg/LaserScan[gz.msgs.LaserScan",
            "/odom@nav_msgs/msg/Odometry[gz.msgs.Odometry",
        ],
        output="screen",
    )
    motor = Node(
        package="neurosafe_ros",
        executable="neuromorphic_motor",
        parameters=[{
            "config_path": config_path,
            "profile": profile,
            "controller_kind": controller_kind,
            "context_checkpoint_path": context_checkpoint_path,
            "learning_checkpoint_path": learning_checkpoint_path,
            "prediction_topic": "/neurosafe/fused_prediction",
            "use_policy_gate": True,
        }],
        output="screen",
    )
    fusion = Node(
        package="neurosafe_ros",
        executable="intent_fusion",
        parameters=[{
            "seed": ParameterValue(seed, value_type=int),
            "batch_window_seconds": ParameterValue(batch_window_seconds, value_type=float),
            "learning_checkpoint_path": channel_learning_checkpoint_path,
        }],
        output="screen",
    )
    sources = TimerAction(
        period=4.0,
        actions=[Node(
            package="neurosafe_ros",
            executable="simulated_intent_sources",
            parameters=[{
                "scenario": scenario,
                "seed": ParameterValue(seed, value_type=int),
                "period_seconds": ParameterValue(period_seconds, value_type=float),
                "loop": ParameterValue(loop, value_type=bool),
            }],
            output="screen",
        )],
    )
    return LaunchDescription([
        DeclareLaunchArgument("world_file", default_value="neurosafe_world.sdf"),
        DeclareLaunchArgument("start_gazebo", default_value="true"),
        DeclareLaunchArgument("config_path", default_value="config/default.json"),
        DeclareLaunchArgument("profile", default_value="wheelchair"),
        DeclareLaunchArgument("controller_kind", default_value="adaptive"),
        DeclareLaunchArgument("context_checkpoint_path", default_value=""),
        DeclareLaunchArgument("learning_checkpoint_path", default_value=""),
        DeclareLaunchArgument("channel_learning_checkpoint_path", default_value=""),
        DeclareLaunchArgument("scenario", default_value="agreement"),
        DeclareLaunchArgument("seed", default_value="42"),
        DeclareLaunchArgument("period_seconds", default_value="0.4"),
        DeclareLaunchArgument("batch_window_seconds", default_value="0.05"),
        DeclareLaunchArgument("loop", default_value="false"),
        gazebo,
        bridge,
        motor,
        fusion,
        sources,
    ])
