import sys
from types import ModuleType, SimpleNamespace
from unittest.mock import MagicMock

from neurosafe.live_telemetry import RosTelemetryBridge


def test_bridge_imports_jazzy_rcl_error_from_extension(monkeypatch):
    class RCLError(Exception):
        pass

    class ExternalShutdownException(Exception):
        pass

    modules = {
        "rclpy": ModuleType("rclpy"),
        "rclpy.exceptions": ModuleType("rclpy.exceptions"),
        "rclpy.impl": ModuleType("rclpy.impl"),
        "rclpy.impl.implementation_singleton": SimpleNamespace(
            rclpy_implementation=SimpleNamespace(RCLError=RCLError)
        ),
        "rclpy.executors": SimpleNamespace(
            ExternalShutdownException=ExternalShutdownException,
            SingleThreadedExecutor=MagicMock(),
        ),
        "rclpy.qos": SimpleNamespace(qos_profile_sensor_data=object()),
    }
    for package, message in [
        ("geometry_msgs", "Twist"), ("nav_msgs", "Odometry"),
        ("sensor_msgs", "LaserScan"), ("std_msgs", "String"),
    ]:
        modules[package] = ModuleType(package)
        modules[f"{package}.msg"] = SimpleNamespace(**{message: object()})
    ros = modules["rclpy"]
    ros.ok = MagicMock(return_value=True)
    ros.create_node = MagicMock()
    ros.shutdown = MagicMock()
    for name, module in modules.items():
        monkeypatch.setitem(sys.modules, name, module)
    bridge = RosTelemetryBridge()
    try:
        assert RCLError in bridge._ros_errors
        assert len(bridge._subscriptions) == 5
        assert bridge.snapshot()["ages_s"] == {}
    finally:
        bridge.close()
    ros.shutdown.assert_called_once()
