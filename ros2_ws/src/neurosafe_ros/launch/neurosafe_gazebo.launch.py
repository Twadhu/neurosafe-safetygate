from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription, TimerAction
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration, PathJoinSubstitution
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue
from launch_ros.substitutions import FindPackageShare


def generate_launch_description():
    package_share = FindPackageShare("neurosafe_ros")
    world = PathJoinSubstitution([package_share, "worlds", "neurosafe_world.sdf"])
    predictions_csv = LaunchConfiguration("predictions_csv")
    held_out_subject = LaunchConfiguration("held_out_subject")
    config_path = LaunchConfiguration("config_path")
    loop_replay = LaunchConfiguration("loop_replay")

    gazebo = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(
            PathJoinSubstitution([FindPackageShare("ros_gz_sim"), "launch", "gz_sim.launch.py"])
        ),
        launch_arguments={"gz_args": ["-r -v 3 ", world]}.items(),
    )
    bridge = Node(
        package="ros_gz_bridge",
        executable="parameter_bridge",
        arguments=[
            "/cmd_vel@geometry_msgs/msg/Twist]gz.msgs.Twist",
            "/scan@sensor_msgs/msg/LaserScan[gz.msgs.LaserScan",
            "/odom@nav_msgs/msg/Odometry[gz.msgs.Odometry",
        ],
        output="screen",
    )
    neuromorphic_motor = Node(
        package="neurosafe_ros",
        executable="neuromorphic_motor",
        parameters=[{"config_path": config_path}],
        output="screen",
    )
    replay = TimerAction(
        period=4.0,
        actions=[
            Node(
                package="neurosafe_ros",
                executable="eeg_replay",
                parameters=[
                    {
                        "predictions_csv": predictions_csv,
                        "held_out_subject": held_out_subject,
                        "period_seconds": 0.4,
                        "loop_replay": ParameterValue(loop_replay, value_type=bool),
                    }
                ],
                output="screen",
            )
        ],
    )

    return LaunchDescription(
        [
            DeclareLaunchArgument("predictions_csv"),
            DeclareLaunchArgument("held_out_subject", default_value="1"),
            DeclareLaunchArgument("config_path", default_value="config/default.json"),
            DeclareLaunchArgument("loop_replay", default_value="false"),
            gazebo,
            bridge,
            neuromorphic_motor,
            replay,
        ]
    )
