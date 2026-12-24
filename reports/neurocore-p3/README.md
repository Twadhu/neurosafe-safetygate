# NeuroSafe P3 experimental result

Three training-order seeds, two epochs, 900 training and 900 held-out trials. The recorded PhysioNet split is participant-disjoint (10 training and 10 test participants). P2 consumes the declared three-window average; P3 consumes the same three probability windows in order. No SafetyGate or application decision threshold was changed.

| Mean metric | Recorded baseline | P2 | P3 |
|---|---:|---:|---:|
| Balanced accuracy (abstention counts as error) | 46.88% | 13.11% | 20.12% |
| Overall accuracy | 47.33% | 19.67% | 27.07% |
| Coverage | 100.00% | 41.56% | 58.15% |
| REST false-motion rate | 51.11% | 0.00% | 8.59% |
| Missed-motion rate | 28.44% | 100.00% | 88.59% |
| Mean neural inference | — | 6.76 ms | 15.52 ms |
| Training time | — | 22.39 s | 204.55 s |

P3 improves balanced accuracy, coverage, and missed motion relative to P2, and its first-seed training replay accuracy reached 33% versus 20.5%. This is a measurable neural-learning improvement over P2, **not superiority over the existing decoder**: P3 still misses 88.59% of motion and its overall accuracy remains 27.07%. Higher compute cost is also a regression.

The 100-trial post-checkpoint behavior comparison was exact, including temporal EMA and learned weights. Seeds shuffle training order; network initialization is deterministic. Results use stored decoder probabilities, not a raw EDF retraining run. The raw participant-fold pipeline and Colab notebook are included for external execution, but no raw result is claimed here.

See `metrics.json` for every seed, per-class-aware metrics, learning curves, p95 latencies, participant IDs, and limitations. `comparison.png` shows aggregate performance and the first-seed learning curves. `eeg-temporal-session.json` is the checksummed temporal/neural checkpoint. SafetyGate remains authoritative and unchanged.
