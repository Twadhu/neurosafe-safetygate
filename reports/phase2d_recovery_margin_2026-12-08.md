# Phase 2d: recovery manoeuvre inside the safety margin, 2026-12-08

Simulator only. Nothing here is evidence about EEG decoding, physical robots or clinical benefit.
Follows `phase2c_braking_margin_2026-12-08.md`. Numbers come from `python -m neurosafe.embodied.shift`
(`artifacts/shift_recovery_study.json`).

## The problem phase 2c left open

After a late-revealed hazard a body with inertia can still stop inside the 0.27 m safety margin.
There the gate vetoes every motion and the planner needs 0.41 m to route, so the robot idles until
the clock runs out. Phase 2c avoided the case by braking earlier (slower). Phase 2d removes the dead
end itself. The project owner explicitly allowed a change to `SafetyGate` for this.

## What was built

`SafetyGate` (`recovery_enabled`, off by default; with it off, behaviour is identical to before):

- A new `Recovery` description (clearance now, clearance after the lookahead, linear speed, turn
  rate) travels in `RobotContext`. The hard stop `obstacle_too_close` is lifted only when all of
  these hold: the body is at least `recovery_floor_m` (0.05) from the obstacle and inside the
  margin; the whole swept path, braking tail included, never gets closer than the current
  clearance; the end clearance is at least `recovery_min_gain_m` (0.02) larger; speed is at most
  0.12 m/s; turn rate is at most 0.20 rad/s. Granted moves are returned as `RESTRICT` with the reason
  `recovery_manoeuvre`.
- Everything else is untouched: emergency stop, communication loss, stale commands, blocked
  directions, confidence and entropy checks still stop a recovery move, and STOP is always allowed.
- Related fix found on the way: a NaN `obstacle_distance_m` compared false with every threshold and
  was read as "no obstacle". It is now a hard stop (`invalid_obstacle_distance`). This also applies
  with recovery off.

`MotorController(recovery=True)`:

- Starts when the body is inside the gate margin, or when the planner finds no route while the body
  is still inside the 0.41 m planner buffer (found on the first held-out pass, below).
- Brakes first when moving faster than a recovery may move, then tries slow forward and reverse
  moves (0.08 m/s command, small turn) and takes the one with the largest end clearance that the
  gate accepts. If none is accepted the robot stays stopped.
- Hands control back to the normal planner at 0.43 m and clears the stale route.
- The recovery speed is checked with the 1.3 braking gain floor, so 0.08 m/s commanded counts as 0.104.

## Results

Controllers: `aware` (phase 2b), `aware-recovery` (2b plus recovery), `aware-margin-recovery`
(2c margin-keeping stop plus recovery as a backstop). Families popup / blocked-mud / recurring,
two arms (adaptive-spiking, contextual), 20 seeds, so 60 missions per cell.

First pass, seeds 4000-4019 (480 missions per controller): `aware` finished 419, `aware-recovery`
finished 479. All 60 margin entries were resolved. The one unfinished mission stopped at 0.29 m,
outside the gate margin but inside the planner buffer, where the planner finds no route, so the
trigger was extended (above). Seeds 4000-4019 were used for that diagnosis and are not a clean test
any more.

Final pass, fresh seeds 5000-5019, run once with the final code. Completed missions / 60, collided
missions in brackets, then missions that entered the 0.27 m margin and left it again.

| Profile | arm | aware | aware-recovery | entered / left | aware-margin-recovery |
| --- | --- | --- | --- | --- | --- |
| light | adaptive | 59 (0) | 60 (0) | 1 / 1 | 60 (0) |
| light | contextual | 59 (0) | 60 (0) | 1 / 1 | 60 (0) |
| medium | adaptive | 53 (0) | 60 (0) | 7 / 7 | 60 (0) |
| medium | contextual | 58 (0) | 60 (0) | 2 / 2 | 60 (0) |
| heavy | adaptive | 51 (0) | 60 (0) | 9 / 9 | 60 (0) |
| heavy | contextual | 51 (0) | 60 (0) | 9 / 9 | 60 (0) |
| sluggish | adaptive | 52 (0) | 60 (0) | 8 / 8 | 40 (0) |
| sluggish | contextual | 52 (0) | 60 (0) | 8 / 8 | 40 (0) |

- Every mission that entered the margin without recovery stayed there until the time limit (0 exits
  of 45 entries over the 8 `aware` cells). With recovery all 45 entries left the margin and finished.
- Largest speed during a recovery move: 0.0871 m/s (gate cap 0.12). The faster speeds seen while
  entering the margin (up to 0.38 m/s in light inertia) are the body still braking, not the recovery.
- Smallest clearance reached: 0.18 m. No mission touched the hazard.
- Time cost: mean completed time rises by about 0.1 to 1.6 s against `aware` (heavy 18.8 s to 20.4 s),
  because the missions that now finish include ones that needed the retreat. The
  margin-keeping stop is still slower (heavy 28.8 s) and on the sluggish body still fails 20 of 60
  within 42 s. Recovery is the cheaper answer in speed terms, margin-keeping is the one that never
  enters the margin.

## Honest reading

- The recovery needs the hazard to be observed and a free retreat direction. A circular obstacle in
  an open arena is the easy case. A corridor, a second obstacle behind the robot, or a hazard that
  moves toward the robot are not tested.
- The body is assumed able to reverse at low speed. A platform without reverse can only turn and
  creep forward, and then the gate rule will refuse most cases.
- Inside the margin the safety argument rests on the retreat staying monotone in the controller's own
  model. A wrong body model (surface, braking) is the same weakness as everywhere else, only with
  a slow speed limit to bound the damage.
- Recovery does not prevent the entry. The case studied here is entry at moderate speed with enough
  room left to brake; a hazard that appears inside the stopping distance still collides.
- The 0.05 m floor, 0.12 m/s cap and 0.02 m minimum gain are design inputs, not measured values.
- Development seeds 1000-1011 were used to build the controller; 4000-4019 were used to diagnose
  the band case; 5000-5019 were not used for any change.
