from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ROS_PACKAGE = ROOT / "ros2_ws" / "src" / "neurosafe_ros"


def test_integrated_gazebo_launch_uses_only_simulated_intent_sources():
    launch = ROS_PACKAGE / "launch" / "integrated_simulation.launch.py"
    source = launch.read_text(encoding="utf-8")
    compile(source, str(launch), "exec")
    assert 'executable="intent_fusion"' in source
    assert 'executable="simulated_intent_sources"' in source
    assert 'executable="neuromorphic_motor"' in source
    assert '"prediction_topic": "/neurosafe/fused_prediction"' in source
    assert '"use_policy_gate": True' in source
    assert '"learning_checkpoint_path": learning_checkpoint_path' in source
    assert '"learning_checkpoint_path": channel_learning_checkpoint_path' in source
    assert 'DeclareLaunchArgument("channel_learning_checkpoint_path"' in source
    assert '"batch_window_seconds": ParameterValue(batch_window_seconds' in source
    assert 'executable="eeg_replay"' not in source
    assert 'executable="voice_input"' not in source
    assert 'executable="silent_speech_input"' not in source
    assert 'executable="live_eeg_input"' not in source


def test_every_registered_ros_entry_point_has_an_implementation():
    setup = (ROS_PACKAGE / "setup.py").read_text(encoding="utf-8")
    for module in (
        "fusion_node",
        "simulated_intent_sources_node",
        "voice_input_node",
        "silent_speech_input_node",
        "live_eeg_input_node",
    ):
        assert module in setup
        assert (ROS_PACKAGE / "neurosafe_ros" / f"{module}.py").is_file()
