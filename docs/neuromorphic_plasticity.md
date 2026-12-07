# Reward-modulated neuromorphic motor-skill plasticity

## Purpose

The embodied controller now has a second learning path alongside the adaptive body model.
The body model estimates how the robot responds to forward and turning commands. The
reward-modulated plasticity layer adjusts which motor-skill channels are preferred after the
robot's measured motion shows whether the last skill helped it approach the current waypoint
and align its heading.

This is a bounded software learning rule inspired by reward-modulated eligibility traces. It is
not a biological synapse model, a measured neural signal, or a neuromorphic hardware implementation.

## Learning rule

For each motor-skill channel (i), a firing event increases its eligibility trace:

[
e_i(t) = \exp(-\Delta t / \tau)e_i(t-\Delta t) + 0.65 I_i(t)
]

where (I_i(t)=1) only when that skill neuron fired and won the selector competition,
otherwise zero. Losing co-active neurons receive no credit for the executed skill.
The trace is capped at 1.0 and decays with a 0.75 second time constant.

After fresh odometry arrives, the controller computes a bounded reward from waypoint-distance
progress and heading-error reduction:

[
r(t) = \operatorname{clip}\left(
0.70\frac{d_t-d_{t+1}}{\max(d_t,0.25)}
+0.30\frac{\theta_t-\theta_{t+1}}{\pi},
-1,1\right)
]

The synaptic weight is updated only for eligible motor skills:

[
w_i(t+1)=\operatorname{clip}(w_i(t)+0.025r(t)e_i(t),0.75,1.25)
]

The learned weight scales the next candidate drive before the leaky integrate-and-fire update.
The `wait` channel is not reinforced.

## Safety and learning boundaries

- Learning is active only in the `adaptive-spiking` controller mode.
- Reward requires a prior `EXECUTE` or `RESTRICT` action, a non-zero applied motion, a known
  waypoint, and a valid odometry interval.
- A `SAFE_STOP`, explicit HOLD, invalid input, stale observation, or missing feedback discards
  pending eligibility traces.
- Learned weights are bounded between 0.75 and 1.25. The learner cannot bypass either SafetyGate.
- The input EEG gate and the independent motion-level gate retain their existing authority.
- This update learns from simulated robot progress in the software-in-the-loop controller. It
  does not train on new human EEG recordings and does not establish physical-robot safety.

## What the live demonstration exposes

The ROS status payload and Live Demonstration page expose:

- Each motor-skill synaptic weight.
- The plasticity-adjusted candidate drive.
- Current eligibility traces.
- Last measured motor reward.
- Positive and negative update counts.
- A time-series plot of the learned skill weights.

The dashboard labels these values as software controller state, not biological neuron or synapse
measurements.

## Evaluation protocol

The new unit tests verify that:

1. Positive feedback strengthens only the selected, recently fired motor skill.
2. Negative feedback weakens recently fired motor skills.
3. Weights remain inside their configured bounds.
4. A safety interlock clears eligibility without erasing previously learned weights.
5. The embodied controller updates a skill only after measured waypoint progress.
6. A safety stop prevents pending credit assignment.

For a research comparison, run identical scene and seed sets with the plasticity layer enabled
and with plasticity disabled. Report mission completion, collision count, goal error,
completion time, safety-stop count, skill-weight trajectories and update counts. Do not infer
physical performance, energy efficiency or clinical benefit from the simulator.


## Paired simulator ablation

Use the same scene and random seed for both controller runs:

```bash
neurosafe embodied-ablation --scene delivery --seed 42 \
  --output artifacts/embodied_plasticity_ablation.json
```

The report runs adaptive-spiking twice, once with plasticity disabled and once enabled. It exports
per-run completion time, goal error, collision and safety-stop counts, plasticity update counts,
last reward and final skill weights. The paired comparison reports deltas for completion time,
goal error and collisions.

A positive reward or a higher final weight is not, by itself, evidence of better control. Compare
mission completion, collision count, goal error, safety stops and completion time across multiple
scenes and seeds. Keep the seed pairs identical. The experiment is a software-in-the-loop
ablation only.


## Intent invariance and expanded evidence

An accepted external LEFT, RIGHT or FORWARD intent restricts the candidate set to a validated
preferred skill and WAIT. Learned weights cannot introduce an unrelated motion. A confirmed
HOLD is handled before reward assignment, and crossing a body-model context clears pending
eligibility. The independent motion SafetyGate still checks the actual proposed motion.

CI evaluates all five existing simulator scenarios with ten fixed seeds, yielding 50 matched
pairs (100 missions). The JSON report includes per-scene and overall completion rates, collision
and clearance-margin counts, learning updates, and paired time differences only for pairs where
both missions completed. Failed missions are not treated as fast completions. These are
within-simulation comparisons; seeds are not human participants or independent physical trials.
