from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription, TimerAction
from launch.conditions import IfCondition, UnlessCondition
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration, PathJoinSubstitution
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue
from launch_ros.substitutions import FindPackageShare


def generate_launch_description():
    package_share = FindPackageShare("neurosafe_ros")
    world = PathJoinSubstitution([package_share, "worlds", LaunchConfiguration("world_file")])
    terrain_course_path = LaunchConfiguration("terrain_course_path")
    terrain_seed = LaunchConfiguration("terrain_seed")
    terrain_aware = LaunchConfiguration("terrain_aware")
    terrain_sensor_miss_rate = LaunchConfiguration("terrain_sensor_miss_rate")
    fusion_enabled = LaunchConfiguration("fusion_enabled")
    fusion_channels = LaunchConfiguration("fusion_channels")
    fusion_decision_rate_hz = LaunchConfiguration("fusion_decision_rate_hz")
    hub_windows_dir = LaunchConfiguration("hub_windows_dir")
    hub_intent_script = LaunchConfiguration("hub_intent_script")
    hub_guided = LaunchConfiguration("hub_guided")
    hub_seed = LaunchConfiguration("hub_seed")
    hub_voice_accuracy = LaunchConfiguration("hub_voice_accuracy")
    hub_throat_accuracy = LaunchConfiguration("hub_throat_accuracy")
    predictions_csv = LaunchConfiguration("predictions_csv")
    held_out_subject = LaunchConfiguration("held_out_subject")
    config_path = LaunchConfiguration("config_path")
    profile = LaunchConfiguration("profile")
    gate_temperature = LaunchConfiguration("gate_temperature")
    gate_confirm_required = LaunchConfiguration("gate_confirm_required")
    gate_confirm_window = LaunchConfiguration("gate_confirm_window")
    gate_health_monitor = LaunchConfiguration("gate_health_monitor")
    gate_health_flip_limit = LaunchConfiguration("gate_health_flip_limit")
    loop_replay = LaunchConfiguration("loop_replay")
    guided_replay = LaunchConfiguration("guided_replay")
    replay_seed = LaunchConfiguration("replay_seed")
    low_gain_start_x = LaunchConfiguration("low_gain_start_x")
    low_gain_end_x = LaunchConfiguration("low_gain_end_x")
    low_gain_forward_scale = LaunchConfiguration("low_gain_forward_scale")
    low_gain_turn_scale = LaunchConfiguration("low_gain_turn_scale")
    controller_kind = LaunchConfiguration("controller_kind")
    context_checkpoint_path = LaunchConfiguration("context_checkpoint_path")
    enable_recovery = LaunchConfiguration("enable_recovery")

    gazebo = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(
            PathJoinSubstitution([FindPackageShare("ros_gz_sim"), "launch", "gz_sim.launch.py"])
        ),
        launch_arguments={"gz_args": ["-r -v 3 ", LaunchConfiguration("gz_extra_args"), " ", world]}.items(),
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
    neuromorphic_motor = Node(
        package="neurosafe_ros",
        executable="neuromorphic_motor",
        parameters=[
            {
                "config_path": config_path,
                "profile": profile,
                "gate_temperature": ParameterValue(gate_temperature, value_type=float),
                "gate_confirm_required": ParameterValue(gate_confirm_required, value_type=int),
                "gate_confirm_window": ParameterValue(gate_confirm_window, value_type=int),
                "gate_health_monitor": ParameterValue(gate_health_monitor, value_type=bool),
                "gate_health_flip_limit": ParameterValue(gate_health_flip_limit, value_type=int),
                "low_gain_start_x": ParameterValue(low_gain_start_x, value_type=float),
                "low_gain_end_x": ParameterValue(low_gain_end_x, value_type=float),
                "low_gain_forward_scale": ParameterValue(
                    low_gain_forward_scale, value_type=float
                ),
                "low_gain_turn_scale": ParameterValue(
                    low_gain_turn_scale, value_type=float
                ),
                "controller_kind": ParameterValue(controller_kind, value_type=str),
                "context_checkpoint_path": ParameterValue(
                    context_checkpoint_path, value_type=str
                ),
                "enable_recovery": ParameterValue(enable_recovery, value_type=bool),
                "terrain_course_path": ParameterValue(terrain_course_path, value_type=str),
                "terrain_seed": ParameterValue(terrain_seed, value_type=int),
                "terrain_aware": ParameterValue(terrain_aware, value_type=bool),
                "terrain_sensor_miss_rate": ParameterValue(
                    terrain_sensor_miss_rate, value_type=float
                ),
                "fusion_enabled": ParameterValue(fusion_enabled, value_type=bool),
                "fusion_channels": ParameterValue(fusion_channels, value_type=str),
                "fusion_decision_rate_hz": ParameterValue(
                    fusion_decision_rate_hz, value_type=float
                ),
            }
        ],
        output="screen",
    )
    channel_hub = TimerAction(
        period=4.0,
        actions=[
            Node(
                package="neurosafe_ros",
                executable="channel_hub",
                condition=IfCondition(fusion_enabled),
                parameters=[
                    {
                        "windows_dir": ParameterValue(hub_windows_dir, value_type=str),
                        "enabled_channels": ParameterValue(fusion_channels, value_type=str),
                        "intent_script": ParameterValue(hub_intent_script, value_type=str),
                        "guided": ParameterValue(hub_guided, value_type=bool),
                        "seed": ParameterValue(hub_seed, value_type=int),
                        "voice_accuracy": ParameterValue(hub_voice_accuracy, value_type=float),
                        "throat_accuracy": ParameterValue(hub_throat_accuracy, value_type=float),
                    }
                ],
                output="screen",
            )
        ],
    )
    replay = TimerAction(
        period=4.0,
        actions=[
            Node(
                package="neurosafe_ros",
                executable="eeg_replay",
                condition=UnlessCondition(fusion_enabled),
                parameters=[
                    {
                        "predictions_csv": predictions_csv,
                        "held_out_subject": held_out_subject,
                        "period_seconds": 0.4,
                        "loop_replay": ParameterValue(loop_replay, value_type=bool),
                        "guided": ParameterValue(guided_replay, value_type=bool),
                        "seed": ParameterValue(replay_seed, value_type=int),
                    }
                ],
                output="screen",
            )
        ],
    )

    return LaunchDescription(
        [
            DeclareLaunchArgument("predictions_csv", default_value=""),
            DeclareLaunchArgument("world_file", default_value="neurosafe_world.sdf"),
            # "-s --headless-rendering" runs the simulator without a window (servers, CI).
            DeclareLaunchArgument("gz_extra_args", default_value=""),
            DeclareLaunchArgument("terrain_course_path", default_value=""),
            DeclareLaunchArgument("terrain_seed", default_value="0"),
            DeclareLaunchArgument("terrain_aware", default_value="true"),
            DeclareLaunchArgument("terrain_sensor_miss_rate", default_value="0.0"),
            DeclareLaunchArgument("fusion_enabled", default_value="false"),
            DeclareLaunchArgument("fusion_channels", default_value="eeg,voice,throat"),
            DeclareLaunchArgument("fusion_decision_rate_hz", default_value="29.0"),
            DeclareLaunchArgument("hub_windows_dir", default_value="reports/fusion_study"),
            DeclareLaunchArgument("hub_intent_script", default_value=""),
            DeclareLaunchArgument("hub_guided", default_value="false"),
            DeclareLaunchArgument("hub_seed", default_value="0"),
            DeclareLaunchArgument("hub_voice_accuracy", default_value="0.90"),
            DeclareLaunchArgument("hub_throat_accuracy", default_value="0.85"),
            DeclareLaunchArgument("held_out_subject", default_value="1"),
            DeclareLaunchArgument("config_path", default_value="config/default.json"),
            DeclareLaunchArgument("profile", default_value=""),
            DeclareLaunchArgument("gate_temperature", default_value="1.0"),
            DeclareLaunchArgument("gate_confirm_required", default_value="1"),
            DeclareLaunchArgument("gate_confirm_window", default_value="1"),
            DeclareLaunchArgument("gate_health_monitor", default_value="false"),
            DeclareLaunchArgument("gate_health_flip_limit", default_value="4"),
            DeclareLaunchArgument("loop_replay", default_value="false"),
            DeclareLaunchArgument("guided_replay", default_value="false"),
            DeclareLaunchArgument("replay_seed", default_value="0"),
            DeclareLaunchArgument("low_gain_start_x", default_value="1.2"),
            DeclareLaunchArgument("low_gain_end_x", default_value="3.55"),
            DeclareLaunchArgument("low_gain_forward_scale", default_value="0.63"),
            DeclareLaunchArgument("low_gain_turn_scale", default_value="0.68"),
            DeclareLaunchArgument("controller_kind", default_value="adaptive"),
            DeclareLaunchArgument("context_checkpoint_path", default_value=""),
            DeclareLaunchArgument("enable_recovery", default_value="false"),
            gazebo,
            bridge,
            neuromorphic_motor,
            replay,
            channel_hub,
        ]
    )
