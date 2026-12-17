# Multi-channel spiking brain

Intent can arrive on three channels: **EEG** (motor imagery), **voice** and **silent speech**
(throat / jaw muscle sensors). Each can drive the chair alone; any two or three together confirm
each other. A spiking circuit fuses them, then the SafetyGate checks the result.

```
EEG / voice / silent speech -> spiking decision circuit -> SafetyGate (per-source policy) -> chair
```

**What is real and what is simulated.** The EEG channel is real: the decoder's probabilities on
held-out people from PhysioNet EEGMMIDB (two imagery modes, below). The voice and silent-speech
channels are **simulated** with the error models in `neurosafe/channels.py` (no microphone or
throat sensor was available). Every number below that involves them holds under those
assumptions only. Nothing here was tested on a person.

## 1. The circuit (`neurosafe/spiking_brain.py`)

Simulated cells, 2 ms steps, 5 commands (LEFT, RIGHT, FORWARD, BACK, STOP):

* **LIF neurons.** A leaky integrate-and-fire neuron is a voltage that charges with input, leaks
  back toward rest, and emits a spike when it crosses a threshold. 24 per command (120) plus 24
  inhibitory neurons.
* **Inputs.** Each channel drives each command's pool with random (Poisson) spikes whose rate is
  that channel's probability for the command times the channel's trust gain.
* **Slow recurrent current (NMDA-like, 80 ms).** A pool excites itself, so evidence is held and
  summed over time, not read once.
* **Competition.** All pools drive one inhibitory pool that suppresses every pool (winner-take-all,
  after Wang 2002). Disagreeing channels keep two pools fighting, and nothing wins.
* **Decision.** A pool wins when its smoothed rate passes the rate threshold (22 Hz by default) and leads. No
  winner within 1.6 s means hold (STOP). The leader's share of the rates is its confidence.
* **Energy proxy.** `spikes` counts every spike, as an estimate of the cost on neuromorphic
  hardware.

![circuit](figures/circuit_behaviour.png)

Measured behaviour (`tests/test_fusion_brain.py`): no evidence gives no decision; a clear command
(0.8) is decided in about 0.13 s; a weak one (0.35) alone is never decided, but **two channels
each at 0.35 agreeing are** (inverse effectiveness: weak cues combine more than they add, as in
multisensory neurons); conflicting channels hold in most runs and never pick a third command.

## 2. Channels (`neurosafe/channels.py`)

* **EEG, two modes.** *Steering* decodes rest / left fist / right fist. *Longitudinal* decodes
  rest / both fists (FORWARD) / both feet (BACK), runs 6, 10, 14 of the same dataset. They are
  separate imagery sets, so the chair needs a mode switch; a single five-class decoder was not
  trained. Balanced accuracy on held-out people: steering 0.47, longitudinal 0.43 (chance 0.33).
* **Voice** (assumed: 90% accuracy, speaks on 90% of motion trials, 5% false activations on rest
  trials from other speakers or noise) and **silent speech** (85%, 95%, 3%).
* **Per-source gate policy** (`ChannelPolicy`, `PolicyGate`): the confidence needed is higher for
  EEG alone (0.80 / 0.60 execute / restrict), lower for voice or silent speech alone (0.70 / 0.50),
  lower again when two channels agree (0.60 / 0.45) or three do (0.55 / 0.40). The physical checks
  are the same code for every source, and a test confirms an obstacle, stale data or the emergency
  stop stop every combination.
* **Reverse.** `Command.BACK` is new. The gate refuses it unless a rear distance is supplied,
  keeps 0.50 m behind, caps speed at 0.40 of normal, and does not apply the front-obstacle rule
  (reversing away from a front obstacle is allowed). The current Gazebo lidar only sees the front
  half plane, so reversing in the 3D world needs a rear sensor first.

## 3. Results (`python -m neurosafe.fusion_study`)

These archived batch-study numbers predate the deterministic stream-level conflict guard and STOP
override. They describe the earlier circuit configuration, not the current live-stream safety
semantics; rerun the study before using the table for a new performance comparison. Strongly
conflicting current stream inputs hold instead of selecting a random crossed winner.

Operating points chosen on 10 validation people (loosest setting with at most 10% false motion
on rest trials), reported on 10 other people, 900 trials per imagery mode. "Correct" and "wrong"
are shares of motion trials; "false motion" is the share of rest trials that moved. `rule` is
confirm-or-hold, `pool` multiplies the channels' probabilities (naive Bayes). Full table:
`reports/fusion_study/fusion_study_results.json`.

| channels | method | rest false motion | correct | wrong | median time |
| --- | --- | --- | --- | --- | --- |
| EEG | pool | 6.2% | 10.1% | 4.2% | - |
| EEG | spiking | 1.9% | 3.1% | 1.1% | 0.52 s |
| voice (sim) | pool | 3.9% | 82.6% | 6.6% | - |
| voice (sim) | spiking | 3.7% | 82.2% | 5.9% | 0.11 s |
| silent speech (sim) | spiking | 2.4% | 85.4% | 8.8% | 0.11 s |
| EEG + voice | pool | 7.0% | 80.0% | 1.8% | - |
| EEG + voice | spiking | 4.1% | 81.1% | 3.4% | 0.15 s |
| EEG + silent speech | pool | 7.9% | 82.7% | 2.6% | - |
| EEG + silent speech | spiking | 3.7% | 83.1% | 5.1% | 0.15 s |
| voice + silent speech | spiking | 6.1% | 95.6% | 3.4% | 0.10 s |
| all three | pool | 5.6% | 95.7% | 0.3% | - |
| all three | spiking | 6.8% | 96.9% | 1.7% | 0.10 s |

Same false-motion level, no threshold choice (test people, `matched_false_motion_curves.json`):

| channels | false motion | pool correct / wrong | spiking correct / wrong |
| --- | --- | --- | --- |
| EEG + voice | 5% | 78.0% / 1.2% | 81.9% / 3.8% |
| EEG + voice | 10% | 82.0% / 1.9% | 83.8% / 4.9% |
| EEG + silent speech | 5% | 80.3% / 1.6% | 83.5% / 5.7% |
| EEG alone | 10% | 14.6% / 6.2% | 13.6% / 5.5% |

What this says, plainly:

* **Adding EEG to a speech channel lowers wrong commands** (voice alone 5.9-6.8% wrong, with EEG
  1.8-3.4%; with all three 0.3-1.7%), and a speech channel makes the chair move at all when EEG is
  weak. The EEG channel alone moves only 3-14% of the time at 10% false motion, which is the real
  limit of the 3-class decoders (43-47% balanced accuracy); fusion does not change that.
* **The spiking circuit does not beat the naive-Bayes pool.** At equal false motion it gets 1-6
  points more correct commands but 2-4 points more wrong ones, and the pool stays safer. Both are
  far better than confirm-or-hold. What the circuit adds is neuron-level dynamics, a decision
  time (0.1-0.5 s), a spike count and the behaviours above. It is the neuroscience contribution,
  not an accuracy gain.
* At the validation-chosen points, spiking against the pool (people resampled, 95% intervals in
  the JSON): EEG + voice has 1.7 points more wrong commands (0.6 to 2.4) and 2.9 points less false
  motion (-5.6 to -0.7), since the two settle at different false-motion levels. With only 10 test
  people, treat all of these differences as suggestive, not settled.

## 4. Learning channel trust (negative result)

`ChannelReliability` adapts one gain per channel from confirm / undo feedback (weighted-majority
rule; trust can only fall below its start). Test: the voice channel is accurate (92%), then a
loud room drops it to 35%; 5 seeds, feedback flipped 10% of the time.

| after the drop | correct | wrong | false motion |
| --- | --- | --- | --- |
| equal gains | 51.0% | 18.0% | 5.2% |
| learned trust | 42.2% | 12.8% | 3.1% |
| equal gains, stricter threshold (30; 3 seeds) | 48.8% | 12.9% | 2.9% |

Learning does reduce wrong commands, but a simply stricter threshold reaches the same wrong rate
with more correct commands, so **the learning adds nothing over a fixed threshold here.** The
two-sided variant (trust above 1, renormalised) was tried first and raised false motion (25%), so
it was dropped. It is kept as a tested module, off by default.

## 5. Run it

```bash
python -m neurosafe.fusion_study reports/fusion_study/eeg_steering_window_probs.npz \
    reports/fusion_study/eeg_longitudinal_window_probs.npz --out /tmp/fusion.json   # about 15 min
python scripts/make_circuit_figure.py          # regenerates the figure above
pytest tests/test_fusion_brain.py              # 16 tests
```

Verification: the table values for `eeg+voice` above must appear in `/tmp/fusion.json` under
`"eeg+voice" -> "spiking"` (seeded, so identical on a rerun).

## 6. Limits and next steps

* The benchmark numbers above still come from simulated voice and silent-speech error models.
  Optional local Vosk and serial-EMG adapters now exist, but their hardware accuracy, correlated
  noise, accents and contact conditions have not been measured. The adapters do not retroactively
  turn these simulated results into hardware evidence.
* The EEG decoders are per-person cross-validated on 10 sources each, not a deployed system.
  A separate live LSL adapter enforces calibration and quality checks; it does not establish
  headset compatibility or online decoding accuracy.
* `FusionRuntime`, the ROS `intent_fusion` node and the motor node's optional `PolicyGate` path now
  connect `StreamingBrain` to the existing embodied controller. The integrated Gazebo launch uses
  simulated intent sources by default and retains the independent motion SafetyGate.
* Reverse remains unavailable: the current six-skill motor controller is forward-only and `BACK`
  fails closed. Safe reverse needs a rear-aware controller and rear sensing. Terrain work (slip,
  mud, bump, hole, water) and physical validation remain open. This is a research prototype, not a
  safety-certified system, and no person or physical input device was tested in this integration.
