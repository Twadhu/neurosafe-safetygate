#!/usr/bin/env python3
"""Record the chair's position and /neurosafe/status for a while and save them as JSON.

Run it with ROS 2 sourced (it needs rclpy), while the launch file is running:

    python3 scripts/record_gazebo_status.py OUT.json 120

Then summarise the run with ``python scripts/summarize_terrain_run.py OUT.json``.
"""

from __future__ import annotations

import json
import sys
import time

import rclpy
from nav_msgs.msg import Odometry
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from std_msgs.msg import String


class Recorder(Node):
    def __init__(self) -> None:
        super().__init__("neurosafe_status_recorder")
        self.rows: list[dict[str, object]] = []
        self.pose: tuple[float, float] | None = None
        self.speed = 0.0
        self.create_subscription(Odometry, "/odom", self.on_odom, qos_profile_sensor_data)
        self.create_subscription(String, "/neurosafe/status", self.on_status, 10)

    def on_odom(self, message: Odometry) -> None:
        position = message.pose.pose.position
        self.pose = (position.x, position.y)
        self.speed = message.twist.twist.linear.x

    def on_status(self, message: String) -> None:
        if self.pose is None:
            return
        status = json.loads(message.data)
        terrain = status.get("terrain") or {}
        self.rows.append({
            "wall": round(time.time(), 2),
            "x": round(self.pose[0], 3),
            "y": round(self.pose[1], 3),
            "v": round(self.speed, 3),
            "skill": status.get("motor_skill"),
            "reason": status.get("motor_reason"),
            "gate": status.get("eeg_gate_decision"),
            "rear_m": status.get("rear_clearance_m"),
            "true_surface": terrain.get("true_surface"),
            "estimated_surface": terrain.get("estimated_surface"),
            "speed_cap_mps": terrain.get("speed_cap_mps"),
        })


def main() -> int:
    if len(sys.argv) != 3:
        print(__doc__)
        return 2
    out, seconds = sys.argv[1], float(sys.argv[2])
    rclpy.init()
    node = Recorder()
    end = time.time() + seconds
    while time.time() < end and rclpy.ok():
        rclpy.spin_once(node, timeout_sec=0.05)
    with open(out, "w", encoding="utf-8") as handle:
        json.dump(node.rows, handle)
    print(f"rows {len(node.rows)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
