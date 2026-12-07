# Phase 2c: braking calibration and margin-keeping stops, 2026-12-08

Simulator only. Nothing here is evidence about EEG decoding, physical robots or clinical benefit.
Follows `phase2b_inertia_stress_2026-12-08.md`. Numbers come from `python -m neurosafe.embodied.shift`
(`artifacts/shift_inertia_study.json`).

## Two open items from phase 2b

1. Aware controllers still stopped inside the 0.27 m safety margin after a late hazard. The safety
   gate hard-stops there and the planner needs 0.41 m to route, so the robot sat until the clock ran out.
2. A wrong braking belief (2x too optimistic) brought collisions back.

## What was built

- `stop_margin_m`: the speed cap now keeps `sight_m - stop_margin_m` for stopping, so the body can
  stop with the margin still free. Set to `SAFE_MARGIN` in the `aware-margin` variant.
- `BrakeEstimator`: measures speed during hard braking (least-squares slope over 4+ ticks) and may
  only lower the believed braking limit, never raise it. Gentle slowdowns never count.
- `calibrate_braking`: a start-up brake test in free space (speed up, stop), because the first hard
  stop in a mission is usually an emergency and learning from it is too late.
- Not built, on purpose: a recovery manoeuvre inside the margin. It would need the safety gate to
  accept motion at distances it currently hard-stops, which changes safety semantics. That is the
  project owner's decision. Keeping the margin free (above) removes the need for the design cases.

## Results (held-out seeds 3000-3019, run once; 60 missions per cell, arms: fixed / adaptive / contextual)

Collided missions | missions that entered the 0.27 m margin | completed.

| Profile | naive | aware (2b) | aware-margin | mismatched | mismatched-calibrated |
| --- | --- | --- | --- | --- | --- |
| light | 0,0,0 \| 0,2,1 \| 59,57,39 | 0,0,0 \| 0,1,1 \| 59,58,59 | 0,0,0 \| 0,0,0 \| 59,59,59 | 0,0,0 \| 0,1,1 \| 59,58,59 | 0,0,0 \| 0,1,1 \| 59,58,59 |
| medium | 0,0,0 \| 2,9,10 \| 58,51,35 | 0,0,0 \| 2,4,1 \| 58,56,59 | 0,0,0 \| 0,0,0 \| 60,60,60 | 0,0,0 \| 2,10,6 \| 58,50,54 | 0,0,0 \| 2,10,6 \| 58,50,53 |
| heavy | 0,10,1 \| 9,18,2 \| 51,42,2 | 0,0,0 \| 6,6,6 \| 54,54,54 | 0,0,0 \| 0,0,0 \| 60,60,60 | 0,3,1 \| 10,18,18 \| 50,42,42 | 0,0,0 \| 3,3,3 \| 57,57,57 |
| sluggish | 9,18,0 \| 17,20,0 \| 43,41,0 | 0,0,0 \| 6,6,6 \| 54,54,54 | 0,0,0 \| 0,0,0 \| 41,41,41 | 4,4,4 \| 18,18,18 \| 42,42,42 | 0,0,0 \| 4,4,4 \| 55,56,56 |

Naive contextual still halts falsely (19, 15, 56 and 60 missions on light/medium/heavy/sluggish).
Mean completed time (s), heavy, fixed / adaptive / contextual: naive 17.0 / 12.8 / 11.2 (survivors
only), aware 19.0 / 19.1 / 19.2, aware-margin 28.8 / 28.6 / 28.6, mismatched-calibrated 23.2 / 22.6 / 22.3.

## Honest reading

- Keeping the margin free removes every collision and every margin entry in all four profiles. The
  price is speed: heavy takes about 28.6 s against 19.1 s for 2b-aware, and on the sluggish body 19
  of 60 missions do not finish within the 42 s limit (all unfinished, none collided).
- The brake test fixes most of the wrong-belief damage: zero collisions (vs 3-4 of 60 for the
  uncorrected belief) and far fewer margin entries (3-4 vs 18). It is not perfect: calibrated stops
  still enter the margin in a few missions, and the estimate is deliberately 10% pessimistic, so it is slower than 2b-aware.
- The brake test only teaches a one-sided correction. It cannot discover surface-dependent braking
  (mud versus ice braking differently), payload changes, or wear.
- `sight_m` is still a design input taken from the popup generator (closest reveal 0.43 m clear).
  A real platform needs a measured sensing and occlusion spec.
- Development seeds 1000-1011 were used to build and check the variants; the seeds above were not
  used for any tuning. The 2b table (seeds 2000-2019) is a different seed set and is not directly
  comparable to this one.
- Still missing: sensor latency, wheel slip dynamics, a recovery manoeuvre (needs a gate decision),
  and any hardware.
