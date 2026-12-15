# Terrain: surfaces, bump and pothole

The chair drives over a course with asphalt, mud, slippery ground, water, a speed bump and a
pothole. It is **not told** which surface it is on. It works the surface out from how it actually
moves, and it only ever slows down or adds margin.

**What is real and what is simulated.** Everything on this page is simulation. The surface effects
are numbers chosen by us (table below), not measured friction. Gazebo's wheel friction is not
changed per zone: the motor node applies the effect between the controller and the robot
(`TerrainPlant`). The pothole has no depth in Gazebo. A simulated ground sensor reports it.
Nothing here was tested on a person or on a real chair.

## 1. The surfaces (`neurosafe/terrain.py`)

| Surface | Forward gain | Turn gain | Jitter | Braking | Speed cap | Extra margin |
| --- | --- | --- | --- | --- | --- | --- |
| asphalt | 1.00 | 1.00 | 0.01 | 1.00 | none | 0 |
| mud | 0.60 | 0.65 | 0.06 | 0.80 | 0.22 m/s | 0.05 m |
| slippery | 0.90 | 0.45 | 0.10 | 0.35 | 0.18 m/s | 0.25 m |
| water | 0.72 | 0.80 | 0.04 | 0.60 | 0.20 m/s | 0.10 m |

*Gain* is how much of the commanded motion happens (0.60 means a 0.35 m/s command gives 0.21 m/s).
*Jitter* is random wobble in the motion. *Braking* is how well the chair stops (0.35 means it
stops with only 35% of the normal braking force, so it slides). Each run draws the gains within
±10% of the table.

Two local features sit on the course: a **bump** (comfort: slow to 0.15 m/s within 0.9 m of it) and
a **pothole** (a hazard: reported to the planner as an obstacle, so the chair drives around it).

The reference course (`config/terrain_course.json`): asphalt to x = 1.0 m, mud 1.0–1.8, slippery
1.8–2.4, water 2.4–3.1, asphalt 3.1–6.0; bump at x = 3.45; pothole at (3.0, 0.0), radius 0.25, on the centre line. The terrain world has no pole (the base world's pole
would leave no room, with the chair's safety margins, to pass between it and the pothole).

## 2. How the chair learns the surface

`TerrainEstimator` compares what the controller **commanded** with what the odometry **measured**:
forward gain, turn gain, jitter and how fast the chair slows when told to stop. It never reads the
course. It keeps a probability for each surface, and the belief stays uniform until it has enough
evidence.

`TerrainPolicy` turns the belief into limits, and is **one-sided**:

* the speed cap is the *lowest* cap among all surfaces that are still plausible (probability
  ≥ 0.15), so doubt makes the chair slower, never faster;
* a stopping-distance bound from the estimated braking is added;
* the bump cap applies near a bump.

The controller takes the cap as a minimum and the margin as an addition (`set_terrain_limits`), so
a terrain limit can never speed the chair up or shrink a safety distance. SafetyGate is unchanged
and still has the last word.

## 3. Study results (`python -m neurosafe.terrain_study`)

Test seeds 100–139 (40 runs per surface; validation seeds 0–19 were used for tuning).
Output: `reports/terrain_study/terrain_study_results.json`.

**How often the estimate is right**, while the chair weaves left and right as normal driving does:

| True surface | Correct | Main mistake |
| --- | --- | --- |
| asphalt | 99.6% | none dangerous |
| mud | 66.5% | called water (the safe direction) |
| slippery | 100% | none |
| water | 95.1% | 4.9% called mud (slightly less cautious) |
| all | 90.3% | |

Driving **only straight** is worse (75.5% overall; asphalt is often called slippery, and some
water/slippery are mistaken for less cautious surfaces), because turning is the clearest sign of
slipperiness. So the chair needs to turn a little to know the ground well.

**How fast it notices a new surface** (median, with weaving): slippery 0.4 s, water 0.9 s,
mud 2.8 s. In 1 of 40 mud entries it never decided.

**Stopping.** An obstacle first seen 0.35 m ahead, 0.3 s of delay before braking:

| Surface | Blind chair stops outside the free distance | Estimating chair |
| --- | --- | --- |
| asphalt | 0% | 0% |
| mud | 0% | 0% |
| slippery | **80%** (mean 0.40 m) | **0%** (mean 0.12 m) |
| water | 0% | 0% |

**Crossing the whole course** (all reach the goal): blind 16.7 s, estimating 25.6 s, and a chair
that is told the surface (oracle) 25.3 s. So awareness costs about **+50% time**, and the
estimate is nearly as good as being told. At the bump the blind chair goes 0.35 m/s, the aware
one 0.15 m/s.

## 4. Gazebo run

One run each of the full 3D stack (Gazebo Harmonic, ROS 2 Jazzy, terrain world, EEG + voice +
throat channels with `hub_guided:=true`, `hub_intent_script:=0-200:FORWARD`, seed 3). The data
files are `reports/terrain_study/gazebo_aware_run.json` and `gazebo_blind_run.json`; summarise them
with `python scripts/summarize_terrain_run.py reports/terrain_study/gazebo_*_run.json`.

| | Blind chair (`terrain_aware:=false`) | Aware chair (`terrain_aware:=true`) |
| --- | --- | --- |
| Pothole | drove **through** it (0.001 m from its centre) | stayed out (closest 0.87 m from its centre) |
| Speed on mud | 0.20 m/s | 0.13 m/s |
| Speed on slippery | 0.33 m/s | 0.17 m/s |
| Speed on water | 0.12 m/s | 0.10 m/s |
| Speed on the bump | 0.38 m/s | 0.16 m/s |
| Time to goal (x = 4.8 m) | 23.4 s | 32.8 s (+40%) |

Both reached the goal. This is **one run with one seed**, so read it as "the wiring works and the
effects point the right way", not as a measured rate. The 40-seed numbers are in section 3.

What went wrong on the way, and the fixes that are now in the patch:

* A square bump held the rear caster on its edge, the chair tilted nose-down, the lidar read the
  floor as a wall and the chair stopped for good. The bump is now a rounded ridge.
* The base world's pole beside the pothole left no room for the safety margins, so the planner
  found "no clear route". The terrain world has no pole, and the pothole sits on the centre line.
* The ground sensor sees only 2.2 m in a cone. Without memory the chair turned, lost the pothole,
  turned back and hunted left and right. `HazardMemory` keeps a seen pothole (it can only add
  obstacles).
* `operator_need` can only say LEFT or RIGHT, so a chair that was already on course kept hunting.
  The status now also carries `operator_intent` (FORWARD when on course) and the guided hub uses it.


## 5. How to run it

Test data: the committed course `config/terrain_course.json`, EEG windows in `reports/fusion_study`.

1. Build and source the workspace (see `docs/ros2_gazebo.md`).
2. Run input (aware chair; use `terrain_aware:=false` for the blind chair). On a machine without a
   display add `"gz_extra_args:=-s --headless-rendering"`. This exact command was run headless and the
   chair reached x = 4.69 m:

```bash
ros2 launch neurosafe_ros neurosafe_gazebo.launch.py profile:=wheelchair \
  world_file:=neurosafe_terrain_world.sdf \
  terrain_course_path:=$(ros2 pkg prefix neurosafe_ros)/share/neurosafe_ros/config/terrain_course.json \
  fusion_enabled:=true hub_guided:=true hub_intent_script:=0-200:FORWARD \
  terrain_aware:=true \
  hub_windows_dir:=/path/to/repo/reports/fusion_study
```

3. Expected result: the chair drives forward, steers around the pothole (up and over, through the planner's waypoints), slows on
   mud / slippery / water, crosses the bump slowly and ends near x = 4.8 m.
4. Verify (in a second terminal):

```bash
ros2 topic echo /neurosafe/status --field terrain   # true_surface, estimated_surface, speed_cap_mps
```

   `estimated_surface` should follow `true_surface` within a few seconds, and `speed_cap_mps`
   should be about 0.15–0.22 on the rough zones.

Offline (no Gazebo): `python -m neurosafe.terrain_study` and `python -m pytest tests/test_terrain.py`.
`python scripts/make_terrain_world.py --check` confirms the committed world matches the course file.

## 6. Limits you should know

* The surface effects are our assumptions. Real mud or ice would differ.
* Gazebo friction is not changed per zone, and the pothole has no depth.
* Mud is often confused with water (safe). A few water entries are read as mud (slightly less
  cautious); the stopping-distance bound limits the harm.
* Straight-only driving is clearly worse than weaving.
* The planner uses a few fixed waypoints (`MARKERS`), so a pothole can only be passed on the routes
  they allow. With the chair's safety margins a pothole needs about 0.8 m of room on the passing
  side. Where no route has that room the chair says "no clear route" and waits. That is safe but
  not helpful. This is why the course has no pole beside the pothole.
* A square-edged bump can leave the chair's rear caster resting on its edge, with the nose tilted
  down so the lidar sees the floor as a wall. The world therefore uses a rounded ridge.
* Voice and throat channels in the same runs are simulated (`docs/multichannel_brain.md`).
