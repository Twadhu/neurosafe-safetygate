# NeuroSafe SafetyGate
## Confidence-Aware EEG Command Filtering for Assistive Mobile Robots
### NEXUS 2026 · Innovation & Application Track · Round 2 Progress Report
**Reporting cut-off:** 5 December 2026

## Abstract

NeuroSafe SafetyGate is a Python research prototype designed to reduce the risk of unintended movement commands in an EEG-driven assistive mobile-robot workflow. The system places a confidence-aware decision layer between a motor-imagery classifier and the robot command interface. It evaluates classifier confidence together with operating constraints such as obstacle distance, command freshness, communication status, probability validity and emergency-stop state. It returns one of three decisions: EXECUTE, RESTRICT or SAFE_STOP.

The current prototype combines a configurable SafetyGate, public PhysioNet EEG evaluation, a deterministic differential-drive simulator, a Streamlit monitoring dashboard and a ROS 2/Gazebo replay path. The primary scientific evidence comprises a 10-participant, 450-trial cross-subject EEG baseline and a separate 900-window steering/abstention experiment. In the latter, the mean false-motion rate during rest decreased from 54.7% with three-class argmax output to 14.0% with score-based abstention, while correct movement output also decreased from 33.1% to 12.2%. This result demonstrates a measurable risk/utility trade-off, not a validated controller.

A separate seeded synthetic experiment with 2,000 scenarios showed a 51.74% relative reduction in unsafe simulated commands, but this is software-behaviour evidence only. The system has not been tested with patients, a live EEG headset or a physical robot. Primary user interviews and usability testing are not yet evidenced in the repository and remain a priority before the final round.

**Keywords:** assistive robotics; EEG; motor imagery; confidence-aware control; selective prediction; SafetyGate.

## 1. Problem and objectives

### 1.1 Practical problem

Assistive mobile robots operate in environments where an incorrect or stale command may cause unwanted movement. A motor-imagery EEG classifier is not a deterministic command source: its outputs can be uncertain and can vary across people. Passing every top-scoring class directly to a robot ignores this uncertainty.

NeuroSafe addresses the system-level question: can an independent safety layer reject or constrain uncertain EEG-derived commands before they reach a simulated robot, while making the resulting safety/utility trade-off measurable?

### 1.2 Research question

**Can a confidence-aware SafetyGate reduce unsafe EEG-derived movement commands in an assistive mobile-robot prototype while preserving a measurable level of useful command availability?**

### 1.3 Objectives

1. Establish a reproducible public-EEG baseline with participant-disjoint evaluation.
2. Implement a separate safety decision layer with confidence and hard-context checks.
3. Compare direct classifier output with score-based abstention on identical held-out EEG windows.
4. Connect the safety decisions to a differential-drive robot simulator and a documented ROS 2/Gazebo replay path.
5. Preserve trial-level evidence, test results, limitations and reproducibility instructions.

### 1.4 Hypotheses

- **H1:** score-based abstention will reduce false movement outputs during rest compared with the same three-class model's argmax output.
- **H2:** reducing false movement outputs will also reduce the number of correct movement commands that are passed through.
- **H3:** participant-disjoint evaluation will reveal generalization limits that are hidden by within-participant or randomly mixed trial splits.

These are evaluated as exploratory software and offline-data hypotheses, not clinical hypotheses.

## 2. User research and problem evidence

### 2.1 Target users

The intended user group is people with substantial mobility limitations who may benefit from assistive mobility technologies. Secondary stakeholders include caregivers, rehabilitation or assistive-technology professionals, and operators responsible for configuring or supervising an assistive robot.

The prototype's current evaluation uses public EEG recordings. It does not collect data from the intended users.

### 2.2 Secondary-source evidence

The World Health Organization reports that more than 2.5 billion people need one or more assistive products and estimates that this could rise to 3.5 billion by 2050. Assistive technology spans mobility, communication, self-care and other functional domains (World Health Organization, 2024). This establishes broad societal relevance, but it does not quantify demand for this specific EEG-controlled robot.

A systematic review of motor-imagery EEG decoding identifies inter-individual variability and low signal-to-noise ratio as important barriers to practical decoding (Hameed et al., 2025). These limitations motivate participant-disjoint evaluation and explicit rejection of uncertain commands.

Research on service-robot safety emphasizes the need for risk-aware control in unstructured environments and human-robot interaction (Zhang et al., 2026). NeuroSafe implements a small software prototype of a confidence and context gate; it does not claim compliance with ISO 13482 or any safety certification.

### 2.3 User needs translated into provisional requirements

The following are **desk-research-derived requirements and design assumptions**, not findings from completed interviews:

| Provisional need | Design response | Current evidence |
|---|---|---|
| Avoid movement when the input is unreliable | SAFE_STOP on low confidence, invalid probabilities or excessive uncertainty | Unit tests and offline EEG replay |
| Slow down when confidence is intermediate | RESTRICT with a reduced simulated speed scale | SafetyGate implementation and simulation tests |
| Stop when the environment or communication channel is unsafe | Obstacle, timeout, communication and emergency-stop overrides | Python SafetyGate and ROS 2/Gazebo software path |
| Make decisions explainable to an operator | Reason codes and trial-level audit logs | Dashboard and CSV/JSON outputs |
| Allow the system to be tested without a physical robot | Deterministic simulator and offline replay | Existing Python simulation and test suite |

### 2.4 Primary user research status

No verified interviews, caregiver survey, clinician feedback, patient observations or usability-test dataset was found in the current repository or supplied project records. The team must not describe primary user research as completed. A structured, ethics-aware plan is provided in `docs/nexus_round2_user_research_plan.md`.

## 3. Existing approaches and limitations

### 3.1 Direct classifier-to-command mapping

A direct argmax policy always selects the highest-scoring class. In the committed 900-window steering pilot, the three-class argmax policy produced movement outputs during 54.7% of rest windows. This is a measured limitation of this particular pilot model and protocol, not a universal rate for all EEG systems.

### 3.2 Score-based abstention

The same three-class model can abstain when its top score is below a validation-selected threshold. This reduced false movement during rest in the held-out evaluation, but also withheld many correct movement cues. The result shows why safety must be reported together with command availability.

### 3.3 Physical emergency stops and obstacle sensors

A physical emergency stop and independent sensing remain important safeguards in a real robot. NeuroSafe's current implementation tests software-level emergency-stop and obstacle-context logic. The repository does not show a completed, independently tested physical emergency-stop circuit connected to a mobile robot. No physical safety claim is made.

### 3.4 Research gap addressed

The project's contribution is not a claim to have invented EEG decoding or robot emergency stops. Its application contribution is a reproducible software integration that exposes classifier uncertainty, hard safety context, three explicit decision states and trial-level audit evidence in one assistive-robot research workflow.

## 4. Proposed solution and system design

### 4.1 Architecture

1. **EEG data source:** public PhysioNet EEGMMIDB recordings.
2. **Preprocessing/features:** documented filtering and channel-wise log-variance features.
3. **Classifier:** produces class labels and scores for REST, LEFT_FIST and RIGHT_FIST.
4. **Safety context:** obstacle distance, command age, communication state, probability validity and emergency-stop state.
5. **SafetyGate:** returns EXECUTE, RESTRICT or SAFE_STOP.
6. **Robot interface:** maps accepted outputs to mobile-robot steering commands.
7. **Demonstrator:** deterministic differential-drive simulation and ROS 2/Gazebo offline replay.
8. **Audit:** records input, confidence, decision, reason and output command.

### 4.2 Safety policy

The default software configuration uses an execute threshold of 0.80, restrict threshold of 0.60, maximum normalized entropy of 0.95, command timeout of 500 ms, minimum obstacle distance of 0.35 m and restricted speed scale of 0.35. A hard safety condition overrides classifier confidence. These are experimental settings, not certified engineering limits.

### 4.3 Interface and implementation

The Streamlit dashboard exposes a safety overview, real-EEG metrics, threshold trade-offs, a robot demonstration and an event audit log. The ROS 2/Gazebo path replays held-out predictions while Gazebo provides simulated lidar context. It fails closed when lidar is unavailable and publishes zero velocity when the prediction stream becomes stale, as documented in the repository.

The supplementary Assistive Communication page is a manually operated phrase board with explicit confirmation. The supplementary Robotics Studio provides an upper-limb digital twin. Neither supplementary prototype changes the registered mobile-robot research question.

## 5. Prototype and technologies

| Component | Technology | Status at reporting cut-off |
|---|---|---|
| Safety decision engine | Python | Implemented and unit-tested |
| EEG processing and evaluation | MNE-Python, NumPy, SciPy, scikit-learn | Offline public-data experiments completed |
| Experiment and monitoring interface | Streamlit, Pandas | Implemented |
| Differential-drive simulator | Python | Implemented |
| Robot replay integration | ROS 2 Jazzy, Gazebo Harmonic | Software integration code documented; workstation demonstration still needs to be recorded |
| Automated verification | pytest, Ruff, GitHub Actions | Separate PR CI runs passed; combined-branch CI is pending |
| Physical mobile robot | ESP32/motor/sensor prototype | No verified completed physical test evidence in the current repository |

## 6. Experimental method and results

### 6.1 Experiment A: synthetic SafetyGate software validation

**Purpose:** test the decision engine and risk/coverage behaviour under a declared synthetic generator.

- 2,000 generated scenarios.
- Random seed: 42.
- The synthetic generator intentionally assigns different confidence ranges to correct and incorrect predictions.
- The experiment compares direct control with SafetyGate under the same generated scenarios.

| Metric | Result |
|---|---:|
| Synthetic prediction accuracy | 72.20% |
| Direct unsafe rate | 31.60% |
| SafetyGate unsafe rate | 15.25% |
| Relative unsafe reduction | 51.74% |
| Coverage | 83.65% |
| Selective accuracy | 81.77% |
| False rejection rate | 5.26% |

**Interpretation:** the experiment verifies software behaviour under the declared generator. It is not a real-EEG, clinical, hardware or real-world robot-safety result.

### 6.2 Experiment B: participant-disjoint PhysioNet baseline

**Dataset:** PhysioNet EEG Motor Movement/Imagery Dataset v1.0.0. The pilot uses participants S001-S010, imagined unilateral fist runs 4, 8 and 12, and 45 trials per participant (450 trials total). The pipeline uses 7-30 Hz filtering, 1-4 second epochs after cue onset, channel-wise log variance and standardized logistic regression. A CSP plus shrinkage LDA model is evaluated on the same folds.

**Evaluation:** leave-one-participant-out. All learned preprocessing and model parameters are fitted on the nine training participants. A separate validation participant is used for threshold selection, without using the held-out test participant.

| Metric | Log-variance logistic regression |
|---|---:|
| Mean balanced accuracy | 52.55% |
| Mean accuracy | 52.00% |
| Expected calibration error | 0.0503 |
| Brier score | 0.2552 |
| SafetyGate coverage | 6.89% |
| Selective accuracy | 48.39% |
| SAFE_STOP rate | 93.11% |

The CSP plus shrinkage LDA comparison achieved 51.88% mean balanced accuracy on the same participant folds. The cross-subject result is weak and the selected SafetyGate is highly conservative. It does not support autonomous robot control.

### 6.3 Experiment C: 900-window steering and abstention pilot

**Purpose:** quantify the trade-off between unwanted movement outputs during rest and retained movement commands.

- Participants: S001-S010.
- Total windows: 900.
- Cue distribution: 450 REST, 230 LEFT_FIST and 220 RIGHT_FIST.
- Runs: 4, 8 and 12.
- Window: 2.5 seconds, from 1.0 to 3.5 seconds after cue onset.
- Features: log variance in 8-13 Hz and 13-30 Hz bands.
- Each outer fold holds out one participant, uses two other participants for validation and seven for fitting.
- Threshold is selected using validation data only, with a target mean false-motion rate no greater than 10% on validation rest windows.

| Policy | False motion on rest | Correct output on movement cues | Wrong direction on movement cues | Held on movement cues |
|---|---:|---:|---:|---:|
| Always hold | 0.0% | 0.0% | 0.0% | 100.0% |
| Forced two-way movement | 100.0% | 54.0% | 46.0% | 0.0% |
| Three-class argmax | 54.7% | 33.1% | 28.0% | 38.9% |
| Three-class with abstention | 14.0% | 12.2% | 9.6% | 78.2% |

**Finding:** compared with the same three-class argmax model, abstention reduced false movement during rest by 40.7 percentage points. Correct movement output also fell by 20.9 percentage points. The held-out rest false-motion rate exceeded the 10% validation target. The defensible conclusion is a measurable safety/utility trade-off, not a reliable controller. REST is a dataset cue between prompted tasks; it is not evidence that a participant intentionally issued an emergency STOP.

### 6.4 Supplementary experiments not pooled with the primary results

- **Limb Lab v4:** 60 held-out windows from one previously calibrated participant (S008); 32/60 top-class decisions were correct (53.3%). The validation-selected gate accepted 2 correct and 6 wrong movements from 30 movement cues, and produced 2 false movement decisions from 30 rest windows. This is a separate upper-limb software replay, not the mobile-robot primary result.
- **Assistive Communication replay:** on the same 900-window source file, a fixed SafetyGate setting of 0.80 reduced suggestions during rest from 246/450 to 11/450, but correct candidate suggestions on movement cues fell from 149/450 to 16/450. Only the top class and score were stored; the remaining probability mass was distributed uniformly for the entropy check. This is not communication accuracy, usability or patient evidence. Board messages require manual confirmation.

### 6.5 Engineering verification

The consolidated Round 2 branch passed GitHub Actions CI run #97: 118 tests passed, total coverage 90.62% (above the 85% requirement), Ruff lint, Python compileall, ROS package/world XML parsing and package build all passed. The earlier PR #2 and PR #3 CI runs also passed separately. These are software-verification results; they do not replace a graphical Gazebo demonstration, physical robot test or user study.

## 7. Testing, impact and user validation

### 7.1 What has been tested

- SafetyGate unit tests for confidence thresholds, hard-stop conditions and valid/invalid predictions.
- Synthetic direct-versus-gated simulation with a fixed seed.
- Participant-disjoint offline EEG evaluation and saved trial-level predictions.
- Offline replay through the robot software path.
- Separate Robotics Studio signal parsing, kinematics and replay tests.
- Separate communication-board state and manual-confirmation tests.

### 7.2 What has not been tested

- No patient or caregiver usability study is documented.
- No live EEG acquisition or continuous online decoding is documented.
- No verified physical mobile-robot test is documented.
- No collision-injury, clinical efficacy or medical-device validation is claimed.
- A successful CI run does not replace an end-to-end Gazebo demonstration or user test.

### 7.3 Expected application value

If future validation supports the design, an independent confidence-and-context gate could make assistive robot interfaces more transparent and conservative when command quality or environmental context is poor. The current contribution is a reproducible software prototype and measured offline trade-off, not a proven clinical benefit.

## 8. Limitations and risks

1. The real EEG pilot covers only ten participants from a much larger public dataset.
2. Cross-subject balanced accuracy is close to chance for the three-class task, and the SafetyGate coverage is low.
3. The abstention study reduces false movement but also rejects many correct movement cues.
4. The validation target of 10% false movement was exceeded on held-out participants.
5. Cue-aligned offline windows do not establish continuous BCI performance or intentional stop detection.
6. The ROS 2/Gazebo path has not been demonstrated as a live synchronized EEG loop.
7. No physical robot or patient testing is verified.
8. The upper-limb digital twin and communication board are supplementary modules and should not be presented as the primary registered prototype.
9. No compliance with ISO 13482 or other safety standard is claimed.

## 9. Improvement plan to the final

| Period | Planned action | Evidence to produce |
|---|---|---|
| 5-7 Dec | Freeze the registered mobile-robot scope; integrate the tested communication and Robotics Studio branches without changing the core research question | One coherent repository, scope note, integrated CI result |
| 6-10 Dec | Conduct documented expert/stakeholder feedback or a formative interface test, subject to consent and institutional requirements | Interview notes or anonymized task results; no fabricated responses |
| 8-12 Dec | Capture a reproducible mobile-robot simulation and ROS 2/Gazebo replay with normal, low-confidence, stale-command and obstacle scenarios | Short demo video, scenario table, event logs |
| 10-14 Dec | Improve the abstention trade-off and report validation/test metrics on the same fixed protocol | Frozen comparison table, threshold and participant-level analysis |
| 14-16 Dec | Re-run tests, verify references, freeze results and rehearse the English presentation | CI link, final report, slides, Q&A sheet and backup video |

## 10. Conclusion

NeuroSafe has progressed from a SafetyGate concept to a working Python research platform with public-EEG evaluation, an auditable confidence-aware decision engine, robot simulation and a documented ROS 2/Gazebo replay path. The 900-window experiment shows that abstention can reduce false movement during rest, but it also demonstrates a substantial loss of correct movement availability and a remaining held-out false-motion rate above the validation target.

The strongest Round 2 contribution is therefore a transparent, reproducible **risk/utility evaluation and safety-gated robot-control prototype**, accompanied by explicit limitations and a concrete validation plan. The project is not yet ready for real-world or clinical deployment.

## References

American Speech-Language-Hearing Association. (n.d.). *Communication access resources: Communication aids*. https://www.asha.org/practice/communication-access/communication-aids/

Hameed, I., Khan, D. M., Ahmed, S. M., Aftab, S. S., & Fazal, H. (2025). Enhancing motor imagery EEG signal decoding through machine learning: A systematic review of recent progress. *Computers in Biology and Medicine, 185*, 109534. https://doi.org/10.1016/j.compbiomed.2024.109534

International Organization for Standardization. (2014). *ISO 13482:2014: Robots and robotic devices—Safety requirements for personal care robots*. https://www.iso.org/standard/53820.html

Schalk, G. (2009). *EEG Motor Movement/Imagery Dataset* (version 1.0.0). PhysioNet. https://doi.org/10.13026/C28G6P

Schalk, G., McFarland, D. J., Hinterberger, T., Birbaumer, N., & Wolpaw, J. R. (2004). BCI2000: A general-purpose brain-computer interface (BCI) system. *IEEE Transactions on Biomedical Engineering, 51*(6), 1034–1043.

World Health Organization. (2024, January 2). *Assistive technology*. https://www.who.int/en/news-room/fact-sheets/detail/assistive-technology

Zhang, L., Shi, P., Wang, S., & Su, X. (2026). A survey of safety control for service robots. *Journal of Automation and Intelligence, 5*(2), 112–125. https://doi.org/10.1016/j.jai.2025.10.002
