# Phase 2b: inertia stress test, 2026-12-08

Simulator only. Nothing here is evidence about EEG decoding, physical robots or clinical benefit.
Numbers come from `python -m neurosafe.embodied.shift` (`artifacts/shift_inertia_study.json`).

## Why

Phase 2 assumed the body follows commands instantly, so stopping distance never mattered. This
test gives the body inertia (limited acceleration, braking and turn rate) and adds a hidden hazard
that only becomes visible 0.9-1.2 m away. It asks whether the phase-2 results survive.

## What was found (phase 2 did not survive unchanged)

1. **The contextual controller mistook inertia for lost traction.** A slow start looks like
   "commanded motion not achieved", so the stall latch halted healthy missions.
2. **Collisions appeared.** The controller sweeps clearance as if it could stop at once, and a stale
   low-gain model (after leaving mud) hides that the body is really moving faster.

## What was built

- `Dynamics`: acceleration, braking and turn limits (`None` = instant, the old behaviour).
- Controllers can be told their `Dynamics`. They then track their own effective velocity (this
  fixes finding 1), check the braking path as well as the lookahead sweep, slow down until they can
  still brake in time, check braking with a gain floor (default 1.0, study uses 1.3) and optionally
  cap speed to what can be stopped within `sight_m`.
- Default is unchanged: all 246 earlier tests and every earlier number still hold.
- `popup` scenario family (kept out of `FAMILIES` so phase-2 results stay reproducible).
- `inertia_study`: four body profiles, three arms, three controller beliefs. `naive` assumes an
  instant body. `aware` knows the real limits. `mismatched` believes it can brake 2x harder.

| Profile | accel / brake (m/s^2) | Stop distance from 0.44 m/s |
| --- | --- | --- |
| light | 1.0 / 1.0 | 0.10 m |
| medium | 0.6 / 0.6 | 0.16 m |
| heavy | 0.4 / 0.3 | 0.32 m |
| sluggish | 0.3 / 0.15 | 0.65 m |

## Results (final seeds 2000-2019, run once; 60 missions per cell = 3 families x 20 seeds)

Collided missions / false halts / completed, per arm: fixed, adaptive-spiking, contextual.

| Profile | naive | aware | mismatched |
| --- | --- | --- | --- |
| light | 0,0,0 / 0,0,17 / 60,60,42 | 0 / 0 / 60,60,60 | 0 / 0 / 60,60,60 |
| medium | 0,0,0 / 0,0,19 / 60,53,35 | 0 / 0 / 60,55,59 | 0 / 0 / 60,52,54 |
| heavy | 0,8,0 / 0,0,56 / 51,41,3 | 0 / 0 / 55,54,54 | 0,1,1 / 0 / 51,43,47 |
| sluggish | 9,18,0 / 0,0,60 / 45,39,0 | 0 / 0 / 54,54,54 | 2,2,2 / 0 / 44,44,44 |

Mean time of completed missions (s), heavy: naive 16.8 / 12.7 / 11.5 (survivors only), aware
19.1 / 19.2 / 19.3. Sluggish aware: about 25 s.

## Honest reading

- Awareness removed every collision and every false halt, but it costs speed and some completions.
  Aware controllers are slower than naive ones; the naive times are survivors only.
- The `sight_m` cap (0.43 m) was derived from the popup generator's closest reveal. It is a design
  input a real platform would have to specify, so the aware rows are partly true by construction.
- A 2x braking misbelief brings collisions back (heavy 1-2, sluggish 2 of 60). The braking limit
  should be learned online, not read from a datasheet.
- Up to 6 aware missions per cell stop inside the 0.27 m margin after a late reveal and then wait,
  because the route planner needs 0.41 m of room and the safety gate is not weakened for recovery.
  They are counted as blocked, not completed. A recovery manoeuvre is still missing.
- Development seeds 1000-1011 were used to pick the gain floor (1.0 vs 1.3: 1.3 removed the last
  sluggish collision) and to diagnose failures. In dev diagnostics most naive popup collisions had a
  straight-line stopping distance longer than the clearance at reveal, i.e. unavoidable without
  slowing earlier.
- Still missing: sensor latency, payload changes, slope, wheel slip dynamics, real hardware.
