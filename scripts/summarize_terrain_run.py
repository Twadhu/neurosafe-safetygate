#!/usr/bin/env python3
"""Summarise a run recorded by record_gazebo_status.py: speed per surface, bump, pothole, goal."""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

POTHOLE = (3.0, 0.0, 0.25)  # x, y, radius of the reference course (config/terrain_course.json)
BUMP_X = (3.3, 3.6)
GOAL = (4.8, 0.0)
GOAL_TOLERANCE_M = 0.15


def summarize(rows: list[dict]) -> dict:
    if not rows:
        raise ValueError("no rows recorded")
    by_surface: dict[str, list[float]] = {}
    for row in rows:
        if row.get("true_surface"):
            by_surface.setdefault(row["true_surface"], []).append(abs(row["v"]))
    moving = [row for row in rows if abs(row["v"]) > 0.02]
    reached = [row for row in rows if math.hypot(row["x"] - GOAL[0], row["y"] - GOAL[1])
               <= GOAL_TOLERANCE_M]
    bump = [abs(row["v"]) for row in rows if BUMP_X[0] <= row["x"] <= BUMP_X[1]]
    hole = [math.hypot(row["x"] - POTHOLE[0], row["y"] - POTHOLE[1]) for row in rows]
    return {
        "mean_speed_mps_by_surface": {k: round(sum(v) / len(v), 3) for k, v in by_surface.items()},
        "bump_speed_mps": round(sum(bump) / len(bump), 3) if bump else None,
        "closest_to_pothole_centre_m": round(min(hole), 3),
        "entered_pothole": min(hole) < POTHOLE[2],
        "time_to_goal_s": round(reached[0]["wall"] - moving[0]["wall"], 1)
        if reached and moving else None,
    }


def main() -> int:
    if len(sys.argv) < 2:
        print(__doc__)
        return 2
    for name in sys.argv[1:]:
        rows = json.loads(Path(name).read_text(encoding="utf-8"))
        print(name, json.dumps(summarize(rows), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
