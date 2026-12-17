"""NeuroSafe Studio: a simulation-only ROS 2 / Gazebo desktop controller.

Importing this package has no PySide6, ROS 2, or WSL dependency.  The desktop UI is
loaded lazily by :mod:`neurosafe_studio.app`.
"""

from .config import LaunchSpec, StudioConfig, parse_seeds

__all__ = ["LaunchSpec", "StudioConfig", "parse_seeds"]
__version__ = "0.1.0"
