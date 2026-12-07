# Metrics and interpretation

## Safety metrics

| Metric | Meaning | Direction |
|---|---|---|
| Direct unsafe rate | Fraction of predictions that would be wrong or violate the obstacle constraint if executed directly | Lower |
| Gated unsafe rate | Fraction still executed or restricted after SafetyGate despite being unsafe | Lower |
| Unsafe reduction | Relative decrease from direct unsafe cases | Higher |
| Weighted risk | Wrong commands receive weight 1 and obstacle hazards receive additional weight 2; restricted motion scales severity by speed | Lower |

## Utility metrics

| Metric | Meaning | Direction |
|---|---|---|
| Coverage | Fraction of commands not rejected with SAFE_STOP | Context-dependent |
| Selective accuracy | Prediction accuracy among commands not rejected | Higher |
| False rejection rate | Correct predictions rejected by SAFE_STOP | Lower |

## Calibration metrics

| Metric | Meaning | Direction |
|---|---|---|
| Expected calibration error | Difference between confidence and observed correctness across confidence bins | Lower |
| Multiclass Brier score | Mean squared probability error across classes | Lower |

No single metric is sufficient. A threshold can improve safety by rejecting nearly every command,
which would make the robot unusable. Report risk and coverage together and select thresholds on a
validation set, never on the final test set.



## Hierarchical EEG metrics

| Metric | Meaning | Interpretation |
|---|---|---|
| Motion coverage | Fraction of true movement trials accepted by the first and second stages | Higher preserves more usable movement |
| False motion on REST | Fraction of REST trials that produce an accepted movement | Lower reduces unintended movement outputs |
| Wrong direction on movement | Fraction of all movement trials that produce the opposite direction | Lower |
| Accepted direction accuracy | Correct direction among accepted movement trials | Higher, but always report with coverage |
| Accepted wrong-direction rate | Wrong direction among accepted movement trials | Lower |
| Motion held rate | Fraction of movement trials converted to HOLD | Lower preserves utility |
| Model-selection score | Mean participant-level balanced accuracy on selection-only participants | Used to choose the candidate family, not reported as test accuracy |

The hierarchical decoder calibrates the motion and direction stages separately using two calibration participants per outer fold. The selected threshold must satisfy the declared risk limit for each calibration participant individually, rather than hiding one participant's poor result in a pooled average. Its default validation constraints (10% false motion on REST and 20% wrong direction among accepted movement) are experimental targets, not safety standards. A result with near-zero coverage must not be described as a successful controller.
