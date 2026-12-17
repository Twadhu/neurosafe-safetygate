from __future__ import annotations

import importlib.util
import os
import unittest
from pathlib import Path
from unittest.mock import Mock

from neurosafe_studio.config import StudioConfig

PYSIDE_AVAILABLE = importlib.util.find_spec("PySide6") is not None
if PYSIDE_AVAILABLE:
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")


class FakeExperiments:
    stop = Mock()


class FakeBackend:
    def __init__(self):
        self.config = StudioConfig(
            repository_root=Path("."),
            repository_wsl="/repo",
            workspace_wsl="/repo/ros2_ws",
            companion_token="ui-test-token-with-entropy",
        )
        self.experiments = FakeExperiments()
        self.closed = False

    def telemetry(self):
        return {
            "data": None,
            "companion_connected": False,
            "ros_ready": False,
            "gazebo_ready": False,
            "freshness": {name: "unavailable" for name in ("status", "eeg", "odometry", "front_lidar", "rear_lidar", "cmd_vel")},
            "ages_s": {},
            "nodes": {},
        }

    def close(self):
        self.closed = True


@unittest.skipUnless(PYSIDE_AVAILABLE, "PySide6 is optional for backend/unit tests")
class StudioUiTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from PySide6.QtWidgets import QApplication

        cls.app = QApplication.instance() or QApplication([])

    def setUp(self):
        from neurosafe_studio.ui import MainWindow

        self.backend = FakeBackend()
        self.window = MainWindow(self.backend)

    def tearDown(self):
        self.window.timer.stop()
        self.window.deleteLater()
        self.app.processEvents()

    def test_defaults_and_unavailable_telemetry(self):
        self.assertEqual(self.window.seed_spin.value(), 1)
        self.assertEqual(self.window.seeds_edit.text(), "1, 2, 3, 4, 5, 6, 7, 8, 9, 10")
        self.assertFalse(self.window.predictions_edit.isEnabled())
        self.assertIn("unavailable", self.window.details.toPlainText())
        self.assertEqual(self.window.telemetry_table.item(0, 1).text(), "unavailable")

    def test_mode_enables_eeg_path_and_spec_is_typed(self):
        index = self.window.mode_combo.findData("eeg_replay")
        self.window.mode_combo.setCurrentIndex(index)
        self.assertTrue(self.window.predictions_edit.isEnabled())
        self.window.predictions_edit.setText("/tmp/predictions.csv")
        self.window.seed_spin.setValue(9)
        spec = self.window._spec()
        self.assertEqual(spec.mode, "eeg_replay")
        self.assertEqual(spec.predictions_csv, "/tmp/predictions.csv")
        self.assertEqual(spec.seed, 9)


if __name__ == "__main__":
    unittest.main()
