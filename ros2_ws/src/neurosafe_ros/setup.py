from glob import glob

from setuptools import find_packages, setup

package_name = "neurosafe_ros"

setup(
    name=package_name,
    version="1.0.0",
    packages=find_packages(),
    data_files=[
        ("share/ament_index/resource_index/packages", ["resource/" + package_name]),
        ("share/" + package_name, ["package.xml"]),
        ("share/" + package_name + "/launch", glob("launch/*.launch.py")),
        ("share/" + package_name + "/worlds", glob("worlds/*.sdf")),
        ("share/" + package_name + "/config", glob("config/*.json")),
    ],
    install_requires=["setuptools"],
    zip_safe=True,
    maintainer="Abdullah Faisal Abdo Othman Abbas",
    maintainer_email="b26dcdk900@stu.ptit.edu.vn",
    description="ROS 2 and Gazebo integration for NeuroSafe SafetyGate.",
    license="MIT",
    entry_points={
        "console_scripts": [
            "eeg_replay = neurosafe_ros.eeg_replay_node:main",
            "safety_gate = neurosafe_ros.safety_gate_node:main",
            "neuromorphic_motor = neurosafe_ros.neuromorphic_motor_node:main",
            "intent_fusion = neurosafe_ros.fusion_node:main",
            "simulated_intent_sources = neurosafe_ros.simulated_intent_sources_node:main",
            "voice_input = neurosafe_ros.voice_input_node:main",
            "silent_speech_input = neurosafe_ros.silent_speech_input_node:main",
            "live_eeg_input = neurosafe_ros.live_eeg_input_node:main",
            "studio_bridge = neurosafe_ros.studio_bridge_node:main",
        ],
    },
)
